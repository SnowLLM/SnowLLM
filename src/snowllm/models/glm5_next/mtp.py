# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, cast

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops, snow
from ...engine.forward_context import Glm5NextContext, with_forward_context
from ...ops.glm5_next import prepare_embedding
from .layers import _activation, _head_io, add, gather_rows, norm

if TYPE_CHECKING:
    from .layers import MoE, Projection, SparseAttention, SparseMetadata
    from .model import Glm5NextForConditionalGeneration


class Glm5NextMTP(nn.Module):
    def __init__(self, attention: SparseAttention, mlp: MoE, fc: Projection, enorm: st.Tensor, hnorm: st.Tensor,
                 anorm: st.Tensor, fnorm: st.Tensor, head_norm: st.Tensor, eps: float) -> None:
        super().__init__()
        self.attention, self.mlp, self.fc = attention, mlp, fc
        self.enorm, self.hnorm = enorm, hnorm
        self.anorm, self.fnorm, self.head_norm, self.eps = anorm, fnorm, head_norm, eps

    @with_forward_context
    def forward(self, ctx: Glm5NextContext, parent: Glm5NextForConditionalGeneration, hidden: st.Tensor,
                next_ids: st.Tensor, *, hidden_out: st.Tensor | None = None,
                logits_out: st.Tensor | None = None) -> tuple[st.Tensor | None, st.Tensor]:
        embed, sparse = prepare_embedding(ctx.batch, parent.embed, ctx.max_pools, next_ids, ctx.arena)
        sparse = cast("SparseMetadata", sparse)
        cat = ops.mtp_pre_fc(embed, hidden, self.enorm, self.hnorm, eps=self.eps,
                             round_before_weight=True, arena=ctx.arena)
        del embed
        x = self.fc(ctx, cat)
        del cat
        x = add(x, self.attention(ctx, norm(x, self.anorm, self.eps, ctx), sparse), ctx)
        # The cache needs every row; the position-wise FFN/head needs only the last
        # accepted row in each sequence, just like the shared prefill runner.
        if ctx.batch.last_row is not None:
            x = gather_rows(x,ctx.batch.last_row,ctx)
        x = add(x, self.mlp(ctx, norm(x, self.fnorm, self.eps, ctx)), ctx)
        hidden = norm(x, self.head_norm, self.eps, ctx,
                      out=hidden_out[:len(x)] if hidden_out is not None else None)
        logits = snow.when(ctx.batch.need_logits, self._logits, ctx, parent, hidden, logits_out)
        return logits, hidden

    def _logits(self, ctx: Glm5NextContext, parent: Glm5NextForConditionalGeneration, hidden: st.Tensor,
                logits_out: st.Tensor | None) -> st.Tensor:
        hidden, logits = _head_io(hidden, logits_out)
        head = parent.lm_head
        proxy = head.shortlist_q2
        if proxy is None:
            return head(ctx, hidden, out=logits, dtype=st.float32)
        if logits is None:
            logits = _activation(hidden, len(hidden), head.n, ctx=ctx, dtype=st.float32)
        target = head.quant
        assert target is not None
        workspace = ctx.workspace(ops.mtp_head_q2_bytes(head.k, head.n, target.fmt, workspace=True))
        ops.mtp_head_q2(hidden, proxy, target, logits, workspace)
        return logits
