# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ..._capi import SnowLLMError
from ...ops.disk_moe import planning_disk
from ...ops.vq_moe import (
    VQExpertWeight,
    execute_vq,
    normalized_supported,
    resident_vq,
    vq_moe_workspace_bytes,
)
from .. import placement
from ..geometry import V41_MOE_CHUNK

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFReader
    from ...engine.forward_context import Dsv4Context
    from ...ops.disk_moe import OffloadVQMoE
    from ...ops.vq_moe import ResidentVQMoE
    from ..geometry import DeepSeekV4Geometry
    from ..norm import RMSNormRows


class VQMoE(nn.Module):
    vision_bias: st.Tensor

    def __init__(self, router: st.Tensor, bias: st.Tensor | None, experts: VQExpertWeight,
                 shared_gate: st.Tensor, shared_up: st.Tensor, shared_down: st.Tensor, norm: RMSNormRows,
                 *, topk: int = 6, scale: float = 1.5, limit: float = 10.0, normalize: bool = True,
                 chunk_size: int = 0, backend: ResidentVQMoE | OffloadVQMoE = resident_vq) -> None:
        super().__init__()
        self.router, self.bias, self.experts = router, bias, experts
        self.shared_gate, self.shared_up, self.shared_down = shared_gate, shared_up, shared_down
        self.norm = norm
        self.topk, self.scale, self.limit, self.normalize = topk, scale, limit, normalize
        self.chunk_size = chunk_size
        self.backend = backend

    @property
    def cache(self) -> ResidentVQMoE | OffloadVQMoE | None:
        return None if self.backend is resident_vq else self.backend

    def forward(self, ctx: Dsv4Context, folded: st.Tensor) -> st.Tensor:
        cur = self.norm(ctx, folded)
        out = ctx.arena.new(cur.shape[0], self.experts.layout.hidden)
        if not cur.shape[0]:
            return out
        chunk = self.backend.chunk_rows(self.chunk_size or len(cur))
        runs = getattr(ctx, 'modality_runs', ()) or ((0, len(cur), False),)
        parts = [(start, min(start + chunk, hi), image) for lo, hi, image in runs
                 for start in range(lo, hi, chunk)]
        widths = {end - start for start, end, _ in parts}
        if planning_disk():
            widths.add(min(self.chunk_size or len(cur), len(cur)))
        with ctx.arena.frame():
            size = max(vq_moe_workspace_bytes(n, self.experts, self.topk) for n in widths)
            workspace = ctx.arena.flat(size, st.uint8)
            for start, end, image in parts:
                bias = self.vision_bias if image else self.bias
                execute_vq(self.backend, cur[start:end], self.router, bias, self.experts, self.shared_gate,
                           self.shared_up, self.shared_down, out[start:end], workspace, topk=self.topk,
                           scale=self.scale, limit=self.limit, normalize=self.normalize)
        return out


def load(rd: GGUFReader, prefix: str, geo: DeepSeekV4Geometry, norm: RMSNormRows,
         dmap: placement.DeviceMap | None = None, layer: int | None = None) -> VQMoE:
    if geo.scoring_func not in ("sqrtsoftplus", "sqrt_softplus"):
        raise SnowLLMError("VQ MoE currently requires sqrt(softplus) routing")
    if geo.moe_num_shared != 1 or geo.is_hashed(layer or 0):
        raise SnowLLMError("VQ MoE requires one shared expert and non-hashed routing")
    if geo.swiglu_limit != geo.swiglu_limit_shexp:
        raise SnowLLMError("VQ MoE requires the same clamp for routed and shared experts")
    if dmap is not None and (dmap.on_host("experts.gate_up", layer) !=
                             dmap.on_host("experts.down", layer)):
        raise SnowLLMError("VQ gate/up/down share one blob; place the whole expert group together")
    if getattr(geo, "v41", False) and dmap is not None and "experts" not in dmap.host and any(
            group in dmap.host for group in ("experts.gate_up", "experts.down")):
        raise SnowLLMError("V4.1 VQ experts move as whole blobs; use the experts placement group")
    name = prefix + "ffn_exps_vq.blob"
    g = rd.gguf
    if g[name].quant.name != "VQ":
        raise SnowLLMError(f"{name} is not stored as a VQ blob")
    layout = g.vq_layout(name)
    if (layout.hidden, layout.intermediate, layout.experts) != (
            geo.hidden, geo.moe_inter, geo.moe_num_experts):
        raise SnowLLMError(f"{name} dimensions disagree with the model configuration")

    def tensor(name: str, shape: tuple[int, ...], dtype: st.dtype = st.bfloat16) -> st.Tensor:
        dst = ops.empty_shaped(shape, dtype)
        return dst.copy_(rd.tensor(name, dtype).reshape(shape))

    with placement.place(dmap, "experts" if getattr(geo, "v41", False) else "experts.gate_up", layer):
        from ...ops.disk_moe import vq_blob
        blob, layout, cache = vq_blob(rd, name, layout, layer)
    normalized_book = None
    with placement.place(dmap, "dense", layer):
        if normalized_supported(layout):
            book = layout.normalized_codebook(lambda offset, count: g.read(name, offset, count))
            if book is not None:
                normalized_book = ops.empty_bytes(len(book))
                normalized_book.copy_(st.frombuffer(bytearray(book), dtype=st.uint8))
        router = tensor(prefix + "ffn_gate_inp.weight", (layout.experts, layout.hidden))
        bias_name = prefix + "exp_probs_b.bias"
        bias = tensor(bias_name, (layout.experts,), st.float32) if bias_name in g else None
    with placement.place(dmap, "shared.gate_up", layer):
        gate = tensor(prefix + "ffn_gate_shexp.weight", (layout.intermediate, layout.hidden))
        up = tensor(prefix + "ffn_up_shexp.weight", (layout.intermediate, layout.hidden))
    with placement.place(dmap, "shared.down", layer):
        down = tensor(prefix + "ffn_down_shexp.weight", (layout.hidden, layout.intermediate))
    return VQMoE(router, bias, VQExpertWeight(blob, layout, normalized_book), gate, up, down, norm,
                 topk=geo.moe_topk, scale=geo.routed_scaling_factor,
                 limit=geo.swiglu_limit, normalize=geo.norm_topk_prob,
                 chunk_size=V41_MOE_CHUNK if getattr(geo, "v41", False) else 0,
                 backend=cache or resident_vq)
