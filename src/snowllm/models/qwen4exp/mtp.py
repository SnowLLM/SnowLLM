# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ..._capi import GEO_QWEN4_35B_A3B
from ...engine.forward_context import Qwen4ExpContext, with_forward_context
from ...ops.allocation import add_into
from ..head import LMHead
from ..projection import Linear
from .layers import HcHead, Qwen4ExpDecoderLayer
from .model import Qwen4ExpForConditionalGeneration


class Qwen4ExpMTP(nn.Module):
    shortlist_head: LMHead
    shortlist_q2: st.Tensor

    def __init__(self, layer: Qwen4ExpDecoderLayer, eh_embed: Linear[st.Tensor], eh_hidden: Linear[st.Tensor],
                 enorm: st.Tensor, hnorm: st.Tensor, head_fold: HcHead) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer])
        self.eh_embed, self.eh_hidden = eh_embed, eh_hidden
        self.enorm, self.hnorm = enorm, hnorm
        self.head_fold = head_fold
        layer.next_norm = head_fold.mix.gamma

    @property
    def layer(self) -> Qwen4ExpDecoderLayer:
        return self.layers[0]

    @with_forward_context
    def forward(self, ctx: Qwen4ExpContext, parent: Qwen4ExpForConditionalGeneration, hidden: st.Tensor,
                next_ids: st.Tensor, *, out: st.Tensor | None = None, selected_out: st.Tensor | None = None
                ) -> tuple[st.Tensor, st.Tensor] | tuple[None, None]:
        a, M, geo = ctx.arena, ctx.M, parent.geo
        E, n_hc = geo.hidden, geo.hc_count
        b = ctx.batch
        streams = a.new(M, n_hc, E) if out is None else out
        with a.frame():
            e = parent.model.embed_tokens(next_ids)
            if ops.mtp_norm_project_available:
                ops.mtp_norm_project(hidden, self.hnorm, self.eh_hidden.weight, out=streams.view(M * n_hc, E),
                                     n_hc=n_hc, eps=ctx.eps, prefill=b.is_prefill)
                e = ops.mtp_norm_project(e, self.enorm, self.eh_embed.weight, out=e,
                                         eps=ctx.eps, prefill=b.is_prefill)
            else:
                en = ops.rmsnorm(e, self.enorm, eps=ctx.eps)
                h = ops.qwen4exp_hc_norm(hidden, self.hnorm, eps=ctx.eps)
                self.eh_hidden(ctx, h.view(M * n_hc, E), out=streams.view(M * n_hc, E))
                self.eh_embed(ctx, en, out=e)
            add_into(streams, streams, e.unsqueeze(1))
        rope = ops.rope_cos_sin(b.positions, parent.inv_freq, mscale=ctx.mscale)
        from . import mtp_tail
        if ctx.plan_key in (mtp_tail.PLAN, mtp_tail.PREFILL_SUFFIX):
            return mtp_tail.tail_prefill(self, ctx, streams, rope)
        if ctx.decode and b.last_row is not None and ops.geometry_id() == GEO_QWEN4_35B_A3B:
            folded = a.new(b.last_row.numel(), n_hc, E) if selected_out is None else selected_out
            with a.frame():
                folded, _, _ = self.layer(ctx, streams, rope, selected=(b.last_row, folded))
            return folded, self.head_fold(ctx, folded)
        norm_out = a.like(streams) if ctx.decode else None
        with a.frame():
            folded, _, xn = self.layer(ctx, streams, rope, norm_out=norm_out)
        if b.last_row is not None:
            folded = ops.gather_rows(folded, b.last_row, out=selected_out)
            xn = None
        return folded, self.head_fold(ctx, folded, xn)
