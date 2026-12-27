# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ..._capi import lib
from ...engine.forward_context import ForwardContext
from ...ops.allocation import result_tensor
from ...ops.lfm2 import project_qkv, short_conv
from ...ops.lfm2 import rope as apply_rope
from ..attention import PagedAttention
from ..moe import FusedMoE
from ..projection import Linear

if TYPE_CHECKING:
    from ...ops.pools import Slabs
    from ..geometry import ModelGeometry
    from ..minicpm5.layers import Attention as MiniCPM5Attention

    Projection = Linear[st.Tensor] | Linear[ops.KQuantProjWeight]


class ShortConv(nn.Module):
    cache_role = 'conv'

    def allocate_state(self, slabs: Slabs | None, rows: int, width: int,
                       hidden: int, roll_forward: bool) -> tuple[st.Tensor]:
        from ...engine.cache import tensor
        self.state = (tensor(slabs, (rows, 2, hidden), st.bfloat16),)
        self.retain = tensor(slabs, (rows, width + 2, hidden), st.bfloat16) if roll_forward else None
        return self.state

    def advance(self, state_indices: st.Tensor, accepted: st.Tensor) -> None:
        from ...ops.lfm2 import conv_advance
        assert self.state is not None
        conv_advance(self.retain, self.state[0], state_indices, accepted)

    def __init__(self, inp: Projection, weight: st.Tensor, out: Projection) -> None:
        super().__init__()
        self.in_proj, self.weight, self.out_proj = inp, weight, out
        self.state: tuple[st.Tensor] | None = None
        self.ckpt: tuple[st.Tensor, ...] | None = None
        self.retain: st.Tensor | None = None

    def forward(self, ctx: ForwardContext, x: st.Tensor, out: st.Tensor | None = None) -> st.Tensor:
        assert self.state is not None
        out = result_tensor(out, x, ctx.M, self.out_proj.n, arena=ctx.arena)
        with ctx.arena.frame():
            bcx = self.in_proj(ctx, x)
            y = short_conv(bcx, self.weight, self.state[0], batch=ctx.batch,
                           checkpoint=self.ckpt[0] if self.ckpt else None, retain=self.retain, arena=ctx.arena)
            return self.out_proj(ctx, y, out=out)


class Attention(PagedAttention):
    def __init__(self, q: Projection, k: Projection, v: Projection, out: Projection,
                 qnorm: st.Tensor | None, knorm: st.Tensor | None, geo: ModelGeometry) -> None:
        super().__init__(geo.head_size)
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = q, k, v, out
        self.qnorm, self.knorm, self.geo = qnorm, knorm, geo

    def forward(self, ctx: ForwardContext, x: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                out: st.Tensor | None = None) -> st.Tensor:
        b, a, g, M = ctx.batch, ctx.arena, self.geo, ctx.M
        out = result_tensor(out, x, M, self.out_proj.n, arena=a)
        assert self.kv is not None
        scales = self.kv_scale if ctx.kv_int8 else ()
        assert scales is not None
        with a.frame():
            if (hasattr(lib, "snowllm_lfm2_qkv_project") and self.qnorm is not None
                    and self.knorm is not None and ctx.block_size == ops.geo().block_size):
                q, k, v = project_qkv(x, (self.q_proj, self.k_proj, self.v_proj), arena=a)
                ks, vs = scales if scales else (None, None)
                q = ops.qk_norm_rope_cache(q, self.qnorm, self.knorm, *rope, v=v,
                                            k_cache=self.kv[0], v_cache=self.kv[1], slots=b.slot_mapping,
                                            eps=ctx.eps, block_size=ctx.block_size, k_proj=k,
                                            k_scale=ks, v_scale=vs, arena=a)
            else:
                q = self.q_proj(ctx, x)
                k = self.k_proj(ctx, x)
                v = self.v_proj(ctx, x)
                q, k, v = (q.view(M, g.num_heads, g.head_size),
                           k.view(M, g.num_kv_heads, g.head_size),
                           v.view(M, g.num_kv_heads, g.head_size))
                if self.qnorm is not None:
                    rows = q.view(-1, g.head_size)
                    ops.rmsnorm_rows(rows, self.qnorm, eps=ctx.eps, out=rows, round_before_weight=True)
                if self.knorm is not None:
                    rows = k.view(-1, g.head_size)
                    ops.rmsnorm_rows(rows, self.knorm, eps=ctx.eps, out=rows, round_before_weight=True)
                apply_rope(q, *rope)
                apply_rope(k, *rope)
                if scales:
                    ops.reshape_and_cache_int8(k,v,*self.kv,*scales,b.slot_mapping,
                                               g.kv_dim,g.kv_dim,ctx.block_size)
                else:
                    ops.reshape_and_cache(k,v,*self.kv,b.slot_mapping,g.kv_dim,g.kv_dim,ctx.block_size)
            y = self._attend(ctx, q, self.kv + scales)
            return self.out_proj(ctx, y.view(M, g.q_dim), out=out)


class DenseMLP(nn.Module):
    def __init__(self, gate: Projection, up: Projection, down: Projection) -> None:
        super().__init__()
        self.gate, self.up, self.down = gate, up, down

    def forward(self, ctx: ForwardContext, x: st.Tensor, out: st.Tensor | None = None) -> st.Tensor:
        out = result_tensor(out, x, ctx.M, self.down.n, arena=ctx.arena)
        with ctx.arena.frame():
            gate = self.gate(ctx, x)
            up = self.up(ctx, x)
            hidden = ops.swiglu(gate, up, out=gate, round_silu=True)
            return self.down(ctx, hidden, out=out)


class Layer(nn.Module):
    def __init__(self, attn: ShortConv | Attention | MiniCPM5Attention, mlp: DenseMLP | FusedMoE,
                 operator_norm: st.Tensor, ffn_norm: st.Tensor) -> None:
        super().__init__()
        self.attn, self.mlp = attn, mlp
        self.operator_norm, self.ffn_norm = operator_norm, ffn_norm

    def forward(self, ctx: ForwardContext, x: st.Tensor, residual: st.Tensor,
                rope: tuple[st.Tensor, st.Tensor], next_norm: st.Tensor, *,
                residual_buf: st.Tensor | None = None, tap: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
        # A previous layer's tap must remain intact for the draft model.
        if residual_buf is None:
            residual_buf = residual
        with ctx.arena.frame():
            attn = self.attn(ctx, x) if isinstance(self.attn, ShortConv) else self.attn(ctx, x, rope)
            x = ops.rmsnorm_residual(attn, residual, self.ffn_norm, eps=ctx.eps,
                                     out=x, residual_out=residual_buf, round_before_weight=True)
        residual_out = tap if tap is not None else residual_buf
        with ctx.arena.frame():
            mlp = self.mlp(ctx, x)
            x = ops.rmsnorm_residual(mlp, residual_buf, next_norm, eps=ctx.eps,
                                     out=x, residual_out=residual_out, round_before_weight=True)
        return x, residual_out
