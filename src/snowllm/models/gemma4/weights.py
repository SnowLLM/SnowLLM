# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, fields
import math

import torch

from ... import ops
from ..._capi import lib
from ...checkpoint.gguf import Quant
from ...checkpoint.gguf.source import KQUANT_ID
from ...errors import SnowLLMError
from ...ops.allocation import empty
from ...ops.embedding import gather_embedding_packed
from ...ops.gemm import project_kquant_fanout
from ...ops.disk_moe import OffloadMoE, planning_copy
from ...ops.gemma4 import bind_disk_experts, pack_expert_weights
from ...ops.operation import operator
from ..geometry import pad_gemm_n
from ..projection import pack_kquant
from ..placement import place


def validate_config(cfg):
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
        "gemma4_grouped_experts", "rmsnorm_f32_rows", "residual_add_scaled", "rope_cos_sin_half",
        "moe_topk_scaled", "mlp_geglu",
    )
    missing = [name for name in required if not hasattr(lib, "snowllm_" + name)]
    if missing:
        raise SnowLLMError(f"Gemma 4 needs a matching SnowLLM-Kernels build (missing {', '.join(missing)})")


@dataclass
class DenseMatrix:
    weight: ops.KQuantProjWeight
    rows: int
    columns: int
    output_dtype: torch.dtype = torch.bfloat16

    @operator
    def linear(self, x):
        n, k = pad_gemm_n(self.rows), self.columns
        out = empty(x.size(0), n, device=x.device, dtype=self.output_dtype)
        workspace = empty(ops.projection_workspace_bytes(self.weight, len(x), k), dtype=torch.uint8, device=x.device)
        if not x.is_meta:
            ops.project_packed(x, self.weight, out, n, k, workspace)
        if n != self.rows:
            out = out[:, :self.rows]
        if out.is_contiguous():
            return out
        compact = empty(len(x), self.rows, dtype=out.dtype, device=x.device)
        if not x.is_meta:
            ops.copy_tensor(compact, out)
        return compact

    def lookup(self, ids, scale):
        return gather_embedding_packed(ids, self.weight, self.rows, self.columns, scale)

    def weight_tensors(self):
        yield self.weight.quant
        yield self.weight.meta


@operator
def linear_group(x, *matrices):
    if not (hasattr(lib, "snowllm_gemm_kquant_fanout") and hasattr(lib, "snowllm_mlp_geglu_rows")):
        return tuple(p.linear(x) for p in matrices)
    rows, k = x.shape
    if any(p.columns != k or p.output_dtype != torch.bfloat16 for p in matrices):
        raise SnowLLMError("invalid Gemma grouped projection dimensions or dtype")
    outputs = [empty(rows, pad_gemm_n(p.rows), dtype=p.output_dtype, device=x.device) for p in matrices]
    workspace = empty(ops.gemm_kquant_a_ws_bytes(rows, k), dtype=torch.uint8, device=x.device)
    if not x.is_meta:
        project_kquant_fanout(x, [p.weight for p in matrices], outputs, workspace)
    return tuple(out[:, :p.rows] for p, out in zip(matrices, outputs))


@dataclass
class ExpertMatrix:
    data: torch.Tensor
    quant: Quant
    shape: tuple
    meta: torch.Tensor | None = None
    slots: int = 0


@dataclass
class Gemma4LayerWeights:
    q: DenseMatrix
    k: DenseMatrix
    v: DenseMatrix | None
    o: DenseMatrix
    gate: DenseMatrix
    up: DenseMatrix | None
    down: DenseMatrix
    router: torch.Tensor
    router_scale: torch.Tensor
    expert_scale: torch.Tensor
    expert_gate_up: ExpertMatrix
    expert_down: ExpertMatrix
    attn_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    pre_expert_norm: torch.Tensor
    post_dense_norm: torch.Tensor
    post_expert_norm: torch.Tensor
    output_scale: torch.Tensor
    expert_cache: OffloadMoE | None = None


@dataclass
class Gemma4Weights:
    layers: list
    embed: DenseMatrix
    head: DenseMatrix
    norm: torch.Tensor
    rope_freqs: torch.Tensor

    def weight_tensors(self):
        yield from self.embed.weight_tensors()
        if self.head is not self.embed:
            yield from self.head.weight_tensors()
        yield self.norm
        yield self.rope_freqs
        for layer in self.layers:
            for field in fields(layer):
                value = getattr(layer, field.name)
                if isinstance(value, DenseMatrix):
                    yield from value.weight_tensors()
                elif isinstance(value, ExpertMatrix):
                    yield value.data
                    if value.meta is not None:
                        yield value.meta
                elif isinstance(value, torch.Tensor):
                    yield value


def _tensor(rd, name, shape):
    t = rd.gguf[name]
    if t.shape != shape:
        raise SnowLLMError(f"{name}: expected shape {shape}, got {t.shape}")
    return t


def _dense(rd, name, shape, dtype):
    t = _tensor(rd, name, shape)
    out = ops.empty_shaped(shape, dtype)
    if t.quant.torch_dtype == str(dtype).removeprefix("torch."):
        rd.raw(name, out=out.view(torch.uint8).reshape(-1))
    else:
        out.copy_(rd.tensor(name, dtype))
    return out


def _router(rd, name, experts, hidden):
    _tensor(rd, name, (experts, hidden))
    if rd.gguf.is_bf16_exact(name):
        return ops.gemm_bf16_shuffle_b(rd.tensor(name, torch.bfloat16), experts, hidden)
    out = ops.empty_shaped((hidden, experts), torch.float32)
    out.copy_(rd.tensor(name, torch.float32).T)
    return out


def _matrix_blocks(rd, name, shape):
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
        raw = torch.zeros(n * t.quant.nbytes(k), device="cuda", dtype=torch.uint8)
        offset = 0
        for key, part in zip(names, tensors):
            rd.raw(key, out=raw[offset:offset + part.nbytes])
            offset += part.nbytes
    return raw, fmt, rows, k


def _matrix(rd, name, shape, dtype=torch.bfloat16):
    raw, fmt, rows, k = _matrix_blocks(rd, name, shape)
    return DenseMatrix(pack_kquant(raw, fmt, pad_gemm_n(rows), k), rows, k, dtype)


def _experts(rd, name, shape, formats, layer):
    t = _tensor(rd, name, shape)
    if t.quant.name not in formats:
        raise SnowLLMError(f"{name}: expected {' or '.join(formats)}, got {t.quant.name}")
    return ExpertMatrix(pack_expert_weights(rd.raw(name), t.quant, layer), t.quant, shape)


def _load_layer(rd, cfg, i, dmap):
    p = f"blk.{i}."
    local = cfg["layer_types"][i] == "sliding_attention"
    dim = cfg["head_dim" if local else "global_head_dim"]
    kv = cfg["num_key_value_heads" if local else "num_global_key_value_heads"]
    hidden, qdim = cfg["hidden_size"], cfg["num_attention_heads"] * dim
    ff, inter, experts = cfg["intermediate_size"], cfg["moe_intermediate_size"], cfg["num_experts"]

    def matrix(key, rows, k):
        return _matrix(rd, p + key + ".weight", (rows, k))

    def fp32(name, *shape):
        return _dense(rd, p + name, shape, torch.float32)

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


def _weights(rd, cfg, layers, dmap):
    vocab_shape = cfg["vocab_size"], cfg["hidden_size"]
    with place(dmap, "head"):
        quant = rd.gguf["token_embd.weight"].quant.name
        if not lib.snowllm_packed_embedding_supported(KQUANT_ID.get(quant, -1), *vocab_shape):
            raise SnowLLMError(f"unsupported Gemma 4 token embedding format {quant}")
        embed = _matrix(rd, "token_embd.weight", vocab_shape, torch.float32)
        head = embed if cfg["tie_word_embeddings"] else _matrix(rd, "output.weight", vocab_shape, torch.float32)
        norm = _dense(rd, "output_norm.weight", (cfg["hidden_size"],), torch.float32)
    freqs = _dense(rd, "rope_freqs.weight", (cfg["global_head_dim"] // 2,), torch.float32)
    return Gemma4Weights([_load_layer(rd, cfg, i, dmap) for i in layers], embed, head, norm, freqs)


def load_gguf_weights(rd, cfg, layers, *, device_map=None, mtp=False, mtp_rd=None,
                      mtp_head_shortlist=False, mtp_head_shortlist_quant="q4"):
    from .assistant import load_assistant
    from .model import Gemma4TextModel

    if mtp_head_shortlist and (not mtp or mtp_rd is None):
        raise SnowLLMError("MTP head shortlisting requires the Gemma 4 assistant")

    if tuple(layers) != tuple(range(cfg["num_hidden_layers"])):
        raise SnowLLMError("Gemma 4 serving requires all trunk layers")

    def build():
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
