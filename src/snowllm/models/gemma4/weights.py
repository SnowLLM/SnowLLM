# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import ABI_VERSION, lib
from ...checkpoint.gguf import Quant
from ...checkpoint.gguf.source import KQUANT_ID
from ...errors import SnowLLMError
from ...ops.allocation import empty
from ...ops.disk_moe import OffloadMoE, planning_copy
from ...ops.gemm import project_kquant_fanout
from ...ops.gemma4 import bind_disk_experts, pack_expert_weights
from ...ops.operation import operator
from ..geometry import pad_gemm_n
from ..placement import place
from ..projection import Linear

if TYPE_CHECKING:
    from ...checkpoint.gguf import Tensor
    from ...checkpoint.gguf.source import GGUFReader
    from ..placement import DeviceMap
    from .model import Gemma4TextModel


def validate_config(cfg: dict) -> None:
    expected = {
        "hidden_size": 2816, "num_hidden_layers": 30, "vocab_size": 262144,
        "num_attention_heads": 16, "num_key_value_heads": 8, "num_global_key_value_heads": 2,
        "head_dim": 256, "global_head_dim": 512, "intermediate_size": 2112,
        "moe_intermediate_size": 704, "num_experts": 128, "num_experts_per_tok": 8,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise SnowLLMError(f"Gemma 4 26B-A4B requires {key}={value}, got {cfg.get(key)!r}")
    if cfg["layer_types"] != (["sliding_attention"] * 5 + ["full_attention"]) * 5:
        raise SnowLLMError("Gemma 4 26B-A4B requires five sliding layers per global layer")
    required = (
        "gather_embedding_packed", "gemma4_heads", "gemma4_attention", "gemma4_attention_layout",
        "gemma4_decode_plan", "prefill_q_map_for", "paged_ring_window_view", "gemma4_pack_expert_weights",
        "gemma4_cached_experts", "gemma4_expert_plan_ints", "rmsnorm_f32_rows", "residual_add_scaled", "rope_cos_sin_half",
        "moe_topk_scaled", "mlp_geglu_rows",
    )
    missing = [name for name in required if not hasattr(lib, "snowllm_" + name)]
    if missing:
        raise SnowLLMError(f"Gemma 4 needs a matching SnowLLM-Kernels build (missing {', '.join(missing)})")


@operator
def linear_group(x: st.Tensor, *matrices: Linear[ops.KQuantProjWeight]) -> tuple[st.Tensor, ...]:
    has_fanout = ABI_VERSION >= 97 or hasattr(lib, "snowllm_gemm_kquant_fanout")
    if not (has_fanout and hasattr(lib, "snowllm_mlp_geglu_rows")):
        return tuple(p(None, x) for p in matrices)
    rows, k = x.shape
    if any(p.k != k or p.dtype != st.bfloat16 or p.quant is None for p in matrices):
        raise SnowLLMError("invalid Gemma grouped projection dimensions or dtype")
    outputs = [empty(rows, p.n, dtype=p.dtype, device=x.device) for p in matrices]
    workspace = empty(ops.gemm_kquant_a_ws_bytes(rows, k), dtype=st.uint8, device=x.device)
    if not x.is_meta:
        project_kquant_fanout(x, [p.quant for p in matrices], outputs, workspace)
    return tuple(out[:, :p.rows] for p, out in zip(matrices, outputs))


@dataclass
class ExpertMatrix:
    data: st.Tensor
    quant: Quant
    shape: tuple[int, int, int]
    meta: st.Tensor | None = None
    slots: int = 0


@dataclass
class Gemma4LayerWeights:
    q: Linear[ops.KQuantProjWeight]
    k: Linear[ops.KQuantProjWeight]
    v: Linear[ops.KQuantProjWeight] | None
    o: Linear[ops.KQuantProjWeight]
    gate: Linear[ops.KQuantProjWeight]
    up: Linear[ops.KQuantProjWeight] | None
    down: Linear[ops.KQuantProjWeight]
    router: st.Tensor
    router_scale: st.Tensor
    expert_scale: st.Tensor
    expert_gate_up: ExpertMatrix
    expert_down: ExpertMatrix
    attn_norm: st.Tensor
    q_norm: st.Tensor
    k_norm: st.Tensor
    post_attn_norm: st.Tensor
    ffn_norm: st.Tensor
    post_ffn_norm: st.Tensor
    pre_expert_norm: st.Tensor
    post_dense_norm: st.Tensor
    post_expert_norm: st.Tensor
    output_scale: st.Tensor
    expert_cache: OffloadMoE | None = None


@dataclass
class Gemma4Weights:
    layers: list[Gemma4LayerWeights]
    embed: Linear[ops.KQuantProjWeight]
    head: Linear[ops.KQuantProjWeight]
    norm: st.Tensor
    rope_freqs: st.Tensor

    def weight_tensors(self) -> Iterator[st.Tensor]:
        yield from self.embed.weight_tensors()
        if self.head is not self.embed:
            yield from self.head.weight_tensors()
        yield self.norm
        yield self.rope_freqs
        for layer in self.layers:
            for field in fields(layer):
                value = getattr(layer, field.name)
                if isinstance(value, Linear):
                    yield from value.weight_tensors()
                elif isinstance(value, ExpertMatrix):
                    yield value.data
                    if value.meta is not None:
                        yield value.meta
                elif isinstance(value, st.Tensor):
                    yield value


def _tensor(rd: GGUFReader, name: str, shape: tuple[int, ...]) -> Tensor:
    t = rd.gguf[name]
    if t.shape != shape:
        raise SnowLLMError(f"{name}: expected shape {shape}, got {t.shape}")
    return t


def _dense(rd: GGUFReader, name: str, shape: tuple[int, ...], dtype: st.dtype) -> st.Tensor:
    _tensor(rd, name, shape)
    out = ops.empty_shaped(shape, dtype)
    return rd.tensor(name, dtype, out=out)


def _router(rd: GGUFReader, name: str, experts: int, hidden: int) -> st.Tensor:
    _tensor(rd, name, (experts, hidden))
    if rd.gguf.is_bf16_exact(name):
        return ops.gemm_bf16_shuffle_b(rd.tensor(name, st.bfloat16), experts, hidden)
    out = ops.empty_shaped((hidden, experts), st.float32)
    out.copy_(rd.tensor(name, st.float32).T)
    return out


def _matrix_blocks(rd: GGUFReader, name: str | tuple[str, ...],
                   shape: tuple[int, int]) -> tuple[st.Tensor, int, int, int]:
    names = (name,) if isinstance(name, str) else name
    tensors = [_tensor(rd, key, shape) for key in names]
    t = tensors[0]
    rows, k = len(names) * shape[0], shape[1]
    fmt = KQUANT_ID.get(t.quant.name)
    if fmt is None:
        raise SnowLLMError(f"{name}: unsupported Gemma 4 projection format {t.quant.name}")
    n = pad_gemm_n(rows)
    if len(names) == 1 and n == rows:
        raw = rd.raw(names[0])
    else:
        raw = snow.zeros(n * t.quant.nbytes(k), device="cuda", dtype=st.uint8)
        offset = 0
        for key, part in zip(names, tensors):
            rd.raw(key, out=raw[offset:offset + part.nbytes])
            offset += part.nbytes
    return raw, fmt, rows, k


def _matrix(rd: GGUFReader, name: str | tuple[str, ...], shape: tuple[int, int],
            dtype: st.dtype = st.bfloat16) -> Linear[ops.KQuantProjWeight]:
    raw, fmt, rows, k = _matrix_blocks(rd, name, shape)
    return Linear.from_kquant(raw, fmt, pad_gemm_n(rows), k, rows=rows, dtype=dtype, compact=True)


def _experts(rd: GGUFReader, name: str, shape: tuple[int, int, int],
             formats: tuple[str, ...], layer: int) -> ExpertMatrix:
    t = _tensor(rd, name, shape)
    if t.quant.name not in formats:
        raise SnowLLMError(f"{name}: expected {' or '.join(formats)}, got {t.quant.name}")
    return ExpertMatrix(pack_expert_weights(rd.raw(name), t.quant, layer), t.quant, shape)


def _load_layer(rd: GGUFReader, cfg: dict, i: int, dmap: DeviceMap | None) -> Gemma4LayerWeights:
    p = f"blk.{i}."
    local = cfg["layer_types"][i] == "sliding_attention"
    dim = cfg["head_dim" if local else "global_head_dim"]
    kv = cfg["num_key_value_heads" if local else "num_global_key_value_heads"]
    hidden, qdim = cfg["hidden_size"], cfg["num_attention_heads"] * dim
    ff, inter, experts = cfg["intermediate_size"], cfg["moe_intermediate_size"], cfg["num_experts"]

    def matrix(key: str, rows: int, k: int) -> Linear[ops.KQuantProjWeight]:
        return _matrix(rd, p + key + ".weight", (rows, k))

    def fp32(name: str, *shape: int) -> st.Tensor:
        return _dense(rd, p + name, shape, st.float32)

    with place(dmap, "dense", i):
        q, k = matrix("attn_q", qdim, hidden), matrix("attn_k", kv * dim, hidden)
        v = matrix("attn_v", kv * dim, hidden) if local or p + "attn_v.weight" in rd.gguf else None
        o = matrix("attn_output", hidden, qdim)
        attn_norm, q_norm, k_norm = (fp32("attn_norm.weight", hidden), fp32("attn_q_norm.weight", dim),
                                     fp32("attn_k_norm.weight", dim))
        post_attn_norm = fp32("post_attention_norm.weight", hidden)
        ffn_norm = fp32("ffn_norm.weight", hidden)
        post_ffn_norm = fp32("post_ffw_norm.weight", hidden)
        pre_expert_norm = fp32("pre_ffw_norm_2.weight", hidden)
        post_dense_norm = fp32("post_ffw_norm_1.weight", hidden)
        post_expert_norm = fp32("post_ffw_norm_2.weight", hidden)
        output_scale = fp32("layer_output_scale.weight", 1)
        router = _router(rd, p + "ffn_gate_inp.weight", experts, hidden)
        router_scale = fp32("ffn_gate_inp.scale", hidden).div_(math.sqrt(hidden))
        expert_scale = fp32("ffn_down_exps.scale", experts)
    with place(dmap, "shared.gate_up", i):
        names = (p + "ffn_gate.weight", p + "ffn_up.weight")
        if hasattr(lib, "snowllm_mlp_geglu_rows") and all(
                _tensor(rd, key, (ff, hidden)).quant.name == "Q4_K" for key in names):
            gate, up = _matrix(rd, names, (ff, hidden)), None
        else:
            gate, up = (_matrix(rd, key, (ff, hidden)) for key in names)
    with place(dmap, "shared.down", i):
        down = matrix("ffn_down", hidden, ff)
    with place(dmap, "experts.gate_up", i):
        gate_up = _experts(rd, p + "ffn_gate_up_exps.weight", (experts, 2 * inter, hidden), ("Q4_K",), i)
    with place(dmap, "experts.down", i):
        expert_down = _experts(rd, p + "ffn_down_exps.weight", (experts, hidden, inter), ("Q5_0", "Q5_1", "Q8_0"), i)
    layer = Gemma4LayerWeights(
        q, k, v, o, gate, up, down, router, router_scale, expert_scale, gate_up, expert_down,
        attn_norm, q_norm, k_norm, post_attn_norm, ffn_norm, post_ffn_norm, pre_expert_norm,
        post_dense_norm, post_expert_norm, output_scale)
    return bind_disk_experts(layer, i)


def _weights(rd: GGUFReader, cfg: dict, layers: Sequence[int], dmap: DeviceMap | None) -> Gemma4Weights:
    vocab_shape = cfg["vocab_size"], cfg["hidden_size"]
    with place(dmap, "head"):
        quant = rd.gguf["token_embd.weight"].quant.name
        if not lib.snowllm_packed_embedding_supported(KQUANT_ID.get(quant, -1), *vocab_shape):
            raise SnowLLMError(f"unsupported Gemma 4 token embedding format {quant}")
        embed = _matrix(rd, "token_embd.weight", vocab_shape, st.float32)
        head = embed if cfg["tie_word_embeddings"] else _matrix(rd, "output.weight", vocab_shape, st.float32)
        norm = _dense(rd, "output_norm.weight", (cfg["hidden_size"],), st.float32)
    freqs = _dense(rd, "rope_freqs.weight", (cfg["global_head_dim"] // 2,), st.float32)
    return Gemma4Weights([_load_layer(rd, cfg, i, dmap) for i in layers], embed, head, norm, freqs)


def load_gguf_weights(rd: GGUFReader, cfg: dict, layers: Sequence[int], *, device_map: DeviceMap | None = None,
                      mtp: bool = False, mtp_rd: GGUFReader | None = None, mtp_head_shortlist: bool = False,
                      mtp_head_shortlist_quant: str = "q4") -> Gemma4TextModel:
    from .assistant import load_assistant
    from .model import Gemma4TextModel

    if mtp_head_shortlist and (not mtp or mtp_rd is None):
        raise SnowLLMError("MTP head shortlisting requires the Gemma 4 assistant")

    if tuple(layers) != tuple(range(cfg["num_hidden_layers"])):
        raise SnowLLMError("Gemma 4 serving requires all trunk layers")

    def build() -> Gemma4TextModel:
        weights = _weights(rd, cfg, layers, device_map)
        assistant = (load_assistant(mtp_rd, cfg, device_map, shortlist=mtp_head_shortlist,
                                    shortlist_quant=mtp_head_shortlist_quant)
                     if mtp and mtp_rd is not None else None)
        return Gemma4TextModel(cfg, weights, assistant)

    model = build()
    model.device_map = device_map
    if not model.weights.norm.is_meta:
        with ops.dry_load(), planning_copy():
            model.planning_model = build()
    return model
