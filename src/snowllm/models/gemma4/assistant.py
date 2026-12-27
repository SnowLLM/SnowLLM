# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops
from ...errors import SnowLLMError
from ...ops.allocation import active_arena, empty
from ...ops.gemma4_attention import attention
from ...ops.inkling import add_residual, normalize_rows
from ...ops.metadata import copy_tensor
from ...ops.mlp import geglu
from ...ops.operation import operator
from ...ops.rope import rope_cos_sin_half
from ..placement import place
from ..projection import Linear
from .weights import _dense, _matrix, _matrix_blocks, linear_group

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFReader
    from ...ops.gemma4_attention import AttentionPlan
    from ..placement import DeviceMap


@dataclass
class AssistantLayer:
    q: Linear[ops.KQuantProjWeight]
    o: Linear[ops.KQuantProjWeight]
    gate: Linear[ops.KQuantProjWeight]
    up: Linear[ops.KQuantProjWeight]
    down: Linear[ops.KQuantProjWeight]
    attn_norm: st.Tensor
    q_norm: st.Tensor
    post_attn_norm: st.Tensor
    ffn_norm: st.Tensor
    post_ffn_norm: st.Tensor
    scale: st.Tensor


@operator
def _input(embedding: st.Tensor, hidden: st.Tensor) -> st.Tensor:
    if embedding.shape != hidden.shape:
        raise SnowLLMError("Gemma assistant expects one target embedding and hidden state per token")
    rows, width = hidden.shape
    out = empty(rows, 2 * width, dtype=st.bfloat16, device=hidden.device)
    if not out.is_meta:
        copy_tensor(out[:, :width], embedding)
        copy_tensor(out[:, width:], hidden)
    return out


@dataclass
class Gemma4Assistant:
    layers: list[AssistantLayer]
    local: tuple[bool, ...]
    heads: int
    eps: float
    inverse: dict[bool, st.Tensor]
    pre: Linear[ops.KQuantProjWeight]
    post: Linear[ops.KQuantProjWeight]
    head: Linear[ops.KQuantProjWeight]
    norm: st.Tensor
    shortlist_head: Linear[ops.KQuantProjWeight] | None = None
    shortlist_q2: st.Tensor | None = None

    def weight_tensors(self) -> Iterator[st.Tensor]:
        yield self.norm
        yield from self.inverse.values()
        for matrix in (self.pre, self.post, self.head):
            yield from matrix.weight_tensors()
        if self.shortlist_head is not None:
            yield from self.shortlist_head.weight_tensors()
        if self.shortlist_q2 is not None:
            yield self.shortlist_q2
        for layer in self.layers:
            for field in fields(layer):
                tensor = getattr(layer, field.name)
                if isinstance(tensor, Linear):
                    yield from tensor.weight_tensors()
                else:
                    yield tensor

    def __call__(self, hidden: st.Tensor, ids: st.Tensor, positions: st.Tensor,
                 cache_for: Callable[[bool], tuple[st.Tensor, AttentionPlan]],
                 target_embedding: Callable[[st.Tensor], st.Tensor], *,
                 state_out: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
        x = self.pre(None, _input(target_embedding(ids), hidden))
        angles = {local: rope_cos_sin_half(positions, inv) for local, inv in self.inverse.items()}
        arena = active_arena()
        frame = arena.frame if arena is not None else nullcontext
        for layer, local in zip(self.layers, self.local):
            cache, plan = cache_for(local)
            with frame():
                norm = normalize_rows(x, self.eps, layer.attn_norm)
                q = layer.q(None, norm).view(len(x), self.heads, -1)
                ctx = attention(q, None, None, layer.q_norm, None, angles[local], None, cache, plan, self.eps)
                projected = normalize_rows(layer.o(None, ctx), self.eps, layer.post_attn_norm)
                add_residual(x, projected, st.float32, inplace=True)
            with frame():
                norm = normalize_rows(x, self.eps, layer.ffn_norm)
                gate, up = linear_group(norm, layer.gate, layer.up)
                projected = normalize_rows(layer.down(None, geglu(gate, up)), self.eps, layer.post_ffn_norm)
                add_residual(x, projected, st.float32, scale=layer.scale, inplace=True)
        x = normalize_rows(x, self.eps, self.norm)
        state = self.post(None, x, out=state_out)
        weight = self.head.quant
        assert weight is not None
        if self.shortlist_q2 is not None:
            logits = empty(len(x), self.head.rows, dtype=st.float32, device=x.device)
            need = ops.mtp_head_q2_bytes(self.head.k, self.head.rows, weight.fmt, workspace=True)
            workspace = empty(need, dtype=st.uint8, device=x.device)
            ops.mtp_head_q2(x, self.shortlist_q2, weight, logits, workspace)
            return state, logits
        if self.shortlist_head is None:
            return state, self.head(None, x)
        logits = self.shortlist_head(None, x)
        need = ops.mtp_head_refine_bytes(self.head.k, self.head.rows, weight.fmt)
        workspace = empty(need, dtype=st.uint8, device=x.device)
        ops.mtp_head_refine(x, weight, logits, workspace)
        return state, logits


def load_assistant(rd: GGUFReader, cfg: dict, dmap: DeviceMap | None, *,
                   shortlist: bool = False, shortlist_quant: str = "q4") -> Gemma4Assistant:
    from .model import inverse_frequencies

    g = rd.gguf
    if g.arch != "gemma4-assistant":
        raise SnowLLMError(f"expected Gemma 4 assistant GGUF, got {g.arch!r}")

    def need(key: str) -> str | int | float | list:
        return g.need("{arch}." + key)

    hidden, target, heads = cast(int, need("embedding_length")), cfg["hidden_size"], cfg["num_attention_heads"]
    local = tuple(cast(list[bool], need("attention.sliding_window_pattern")))
    expected = {
        "block_count": 4, "attention.shared_kv_layers": 4, "embedding_length_out": target,
        "attention.head_count": heads, "attention.sliding_window": cfg["sliding_window"],
        "attention.head_count_kv": [cfg["num_key_value_heads"] if sliding else
                                    cfg["num_global_key_value_heads"] for sliding in local],
    }
    for key, value in expected.items():
        if need(key) != value:
            raise SnowLLMError(f"Gemma 4 assistant {key} must match {value!r}")
    if hidden != 1024 or local != (True, True, True, False):
        raise SnowLLMError("incompatible Gemma 4 26B-A4B assistant layers")
    for sliding, suffix in ((True, "_swa"), (False, "")):
        dim = cfg["head_dim" if sliding else "global_head_dim"]
        kind = "sliding_attention" if sliding else "full_attention"
        if (need("attention.key_length" + suffix) != dim or need("attention.value_length" + suffix) != dim or
                need("rope.freq_base" + suffix) != cfg["rope_parameters"][kind]["rope_theta"]):
            raise SnowLLMError("Gemma 4 assistant head dimensions and RoPE base must match the target KV")
    ff = cast(int, need("feed_forward_length"))

    def norm(name: str, size: int) -> st.Tensor:
        return _dense(rd, name + ".weight", (size,), st.float32)

    layers = []
    with place(dmap, "head"):
        pre = _matrix(rd, "nextn.pre_projection.weight", (hidden, 2 * target), st.float32)
        post = _matrix(rd, "nextn.post_projection.weight", (target, hidden))
        raw, fmt, vocab, _ = _matrix_blocks(rd, "token_embd.weight", (cfg["vocab_size"], hidden))
        head = Linear.from_kquant(raw, fmt, vocab, hidden, dtype=st.float32)
        proxy_head = q2 = None
        if shortlist and shortlist_quant == "q2":
            q2 = ops.mtp_head_proxy_q2(raw, hidden, vocab, fmt)
        elif shortlist:
            proxy = ops.mtp_head_proxy_q4(raw, hidden, vocab, fmt)
            proxy_head = Linear.from_kquant(proxy, 4, vocab, hidden, dtype=st.float32)
            del proxy
        del raw
        out_norm = norm("output_norm", hidden)
        dim = cfg["global_head_dim"]
        freqs = norm("rope_freqs", dim // 2)
        inverse = inverse_frequencies(cfg, freqs)
    for i, sliding in enumerate(local):
        p = f"blk.{i}."
        dim = cfg["head_dim" if sliding else "global_head_dim"]
        with place(dmap, "dense", cfg["num_hidden_layers"] + i):
            def matrix(name: str, rows: int, k: int) -> Linear[ops.KQuantProjWeight]:
                return _matrix(rd, p + name + ".weight", (rows, k))

            layers.append(AssistantLayer(
                matrix("attn_q", heads * dim, hidden), matrix("attn_output", hidden, heads * dim),
                matrix("ffn_gate", ff, hidden), matrix("ffn_up", ff, hidden), matrix("ffn_down", hidden, ff),
                norm(p + "attn_norm", hidden), norm(p + "attn_q_norm", dim),
                norm(p + "post_attention_norm", hidden), norm(p + "ffn_norm", hidden),
                norm(p + "post_ffw_norm", hidden), norm(p + "layer_output_scale", 1),
            ))
    return Gemma4Assistant(layers, local, heads, cast(float, need("attention.layer_norm_rms_epsilon")),
                           inverse, pre, post, head, out_norm, proxy_head, q2)
