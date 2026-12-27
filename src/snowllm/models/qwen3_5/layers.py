# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import ForwardContext
from ...trace import span
from ..attention import PagedAttention
from ..geometry import ModelGeometry
from ..moe import MLPNorm

ProjWeight = st.Tensor | ops.KQuantProjWeight
ProjectionNorm = tuple[st.Tensor | None, st.Tensor, float, st.Tensor | None] | tuple[()]


class QKVProj(nn.Module):
    def __init__(self, w: ProjWeight, scale: st.Tensor | None = None,
                 v: ops.KQuantProjWeight | None = None,
                 kv: ProjWeight | None = None) -> None:
        super().__init__()
        self.w, self.scale, self.v, self.kv = w, scale, v, kv
        self.kquant = hasattr(w, "fmt")
        self.split = v is not None
        self.index, self.index_n = None, 0

    def bind_index(self, w: st.Tensor, n: int) -> None:
        self.index, self.index_n = w, n

    def forward(self, ctx: ForwardContext, x: st.Tensor, out: st.Tensor | None = None,
                norm: ProjectionNorm = (), index_out: st.Tensor | None = None) -> st.Tensor:
        residual, gamma, eps, residual_out = norm or (None, None, 0., None)
        return ops.inference_qkv(x, self.w, self.scale, self.v, self.kv, path=ctx.path, out=out,
                                 residual=residual, gamma=gamma, eps=eps, residual_out=residual_out,
                                 index_w=self.index, index_out=index_out, arena=ctx.arena)


class OProj(nn.Module):
    def __init__(self, w: ProjWeight, scale: st.Tensor | None = None) -> None:
        super().__init__()
        self.w, self.scale = w, scale

    def forward(self, ctx: ForwardContext, attn_out: st.Tensor, proj: st.Tensor,
                out: st.Tensor | None = None) -> st.Tensor:
        return ops.attn_output_project(attn_out, proj, self.w, self.scale, out=out,
                                       prefill=ctx.batch.is_prefill, kv_int8=ctx.kv_int8, arena=ctx.arena)


class QKNormRope(nn.Module):
    def __init__(self, q_gamma: st.Tensor, k_gamma: st.Tensor) -> None:
        super().__init__()
        self.q_gamma, self.k_gamma = q_gamma, k_gamma


_Extra = TypeVar("_Extra")


class FullAttentionBase(PagedAttention, Generic[_Extra]):
    def __init__(self, qkv: QKVProj, qk_norm_rope: QKNormRope, o_proj: OProj,
                 geo: ModelGeometry) -> None:
        super().__init__(geo.head_size)
        self.qkv_proj, self.qk_norm_rope, self.o_proj = qkv, qk_norm_rope, o_proj
        self.qkv_proj_n = geo.qkv_proj_n
        self.q_shape = (geo.num_heads, geo.head_size)

    def _forward(self, ctx: ForwardContext, x: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                 out: st.Tensor | None = None, norm: ProjectionNorm = (), *,
                 extra: _Extra | None = None) -> st.Tensor:
        b, a, M = ctx.batch, ctx.arena, ctx.M
        if out is None:
            out = a.new(M, x.shape[-1])
        with a.frame():
            n_index = self.qkv_proj.index_n
            index_out = a.new(M, n_index) if n_index else None
            with span("qkv_proj"):
                proj_buf = self._project(ctx, x, norm=norm, index_out=index_out, extra=extra)
            proj, k_proj, v, _ = self._blocks(ctx, proj_buf)
            index_q = self._index(ctx, index_out, rope=rope)
            assert self.kv is not None
            scales = self.kv_scale if ctx.kv_int8 else None
            assert not ctx.kv_int8 or scales is not None
            pools = self.kv + (scales or ())

            with span("qk_norm_rope_cache"):
                q = ops.qk_norm_rope_cache(
                    proj, self.qk_norm_rope.q_gamma, self.qk_norm_rope.k_gamma, *rope,
                    v=v, k_cache=self.kv[0], v_cache=self.kv[1], slots=b.slot_mapping,
                    eps=ctx.eps, block_size=ctx.block_size, k_proj=k_proj, qsa_format=ctx.qsa_format,
                    k_scale=scales[0] if scales else None, v_scale=scales[1] if scales else None, arena=a)
            with span("paged_attn"):
                attn_out = self._attend(ctx, q, pools, proj=proj, index_q=index_q)
            with span("out_scale_oproj"):
                return self._output(ctx, attn_out, proj, out, extra=extra)

    def _output(self, ctx: ForwardContext, attn_out: st.Tensor, proj: st.Tensor, out: st.Tensor | None, *,
                extra: _Extra | None = None) -> st.Tensor:
        return self.o_proj(ctx, attn_out, proj, out=out)

    def _project(self, ctx: ForwardContext, x: st.Tensor, proj_buf: st.Tensor | None = None,
                 norm: ProjectionNorm = (), index_out: st.Tensor | None = None, *,
                 extra: _Extra | None = None) -> st.Tensor:
        return self.qkv_proj(ctx, x, out=proj_buf, norm=norm, index_out=index_out)

    def _index(self, ctx: ForwardContext, index_out: st.Tensor | None, *,
               rope: tuple[st.Tensor, st.Tensor]) -> st.Tensor | None:
        return None

    def _blocks(self, ctx: ForwardContext,
                p: st.Tensor) -> tuple[st.Tensor, st.Tensor | None, st.Tensor, int]:
        return ops.qkv_projection_blocks(self.qkv_proj.w,self.qkv_proj.v,self.qkv_proj.kv,p)



class FullAttention(FullAttentionBase[None]):
    if TYPE_CHECKING:
        def forward(self, ctx: ForwardContext, x: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                    out: st.Tensor | None = None, norm: ProjectionNorm = ()) -> st.Tensor: ...
    else:
        forward = FullAttentionBase._forward


class GatedDeltaNetBase(nn.Module):
    cache_role = 'linear'

    def __init__(self, w: ops.LinearAttnWeights) -> None:
        super().__init__()
        self.w = w
        self.state: tuple[st.Tensor, st.Tensor] | None = None
        self.ckpt: tuple[st.Tensor, st.Tensor] | None = None
        self.retain: tuple | None = None


class GatedDeltaNet(GatedDeltaNetBase):
    def forward(self, ctx: ForwardContext, x: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                out: st.Tensor | None = None, norm: ProjectionNorm = ()) -> st.Tensor:
        assert self.state is not None
        b, (conv, rec) = ctx.batch, self.state
        slots = b.state_indices if b.linear_start is None else b.linear_start
        retain = self.retain if b.roll_forward or b.linear_start is not None else None
        ckpt = ((b.ckpt_at, b.ckpt_slots, b.ckpt_n, *self.ckpt)
                if b.ckpt_n and self.ckpt is not None else None)
        residual, gamma, eps, residual_out = norm or (None, None, 0., None)
        with span("fused_linear_attn"):
            return ops.fused_linear_attn(
                x, self.w, b.cu_seqlens, b.has_state, slots, conv, rec, B=b.batch_size,
                path=ctx.path, num_accepted=b.num_accepted, ckpt=ckpt, retain=retain,
                residual=residual, gamma=gamma, eps=eps, residual_out=residual_out, out=out, arena=ctx.arena)


class DenseMLP(nn.Module):
    def __init__(self, gate_up_w: ProjWeight, down_w: ProjWeight,
                 gate_up_scale: st.Tensor | None = None,
                 down_scale: st.Tensor | None = None,
                 up_w: ProjWeight | None = None) -> None:
        super().__init__()
        self.gate_up_w, self.down_w, self.up_w = gate_up_w, down_w, up_w
        self.gate_up_scale, self.down_scale = gate_up_scale, down_scale

    def forward(self, ctx: ForwardContext, x: st.Tensor, out: st.Tensor | None = None,
                norm: MLPNorm = ()) -> st.Tensor:
        if norm:
            residual, gamma, hidden = norm
            x = ops.rmsnorm_residual(x, residual, gamma, eps=ctx.eps, out=hidden, arena=ctx.arena)
        return ops.inference_mlp(x, self.gate_up_w, self.down_w, out=out, decode=ctx.decode,
                                 gate_scale=self.gate_up_scale, down_scale=self.down_scale,
                                 up=self.up_w, arena=ctx.arena)


class DecoderLayerBase(nn.Module):
    def __init__(self, attn: nn.Module, mlp: nn.Module, is_full: bool,
                 layer_idx: int | str = 0) -> None:
        super().__init__()
        self.is_full, self.layer_idx = is_full, layer_idx
        if is_full:
            self.self_attn = attn
        else:
            self.linear_attn = attn
        self.attn = attn
        self.mlp = mlp
        self._attn_span = f"L{layer_idx} {'attn.full' if is_full else 'attn.linear'}"
        self._mlp_span = f"L{layer_idx} mlp"
