# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import torch
from torch import nn

from ... import ops
from ..._capi import GEO_QWEN4_35B_A3B
from ...engine.forward_context import Qwen4ExpContext
from .layers import Dense, HcHead, Qwen4ExpDecoderLayer


class Qwen4ExpMTP(nn.Module):
    def __init__(self, layer: Qwen4ExpDecoderLayer, eh_embed: Dense, eh_hidden: Dense,
                 enorm: torch.Tensor, hnorm: torch.Tensor, head_fold: HcHead) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer])
        self.eh_embed, self.eh_hidden = eh_embed, eh_hidden
        self.enorm, self.hnorm = enorm, hnorm
        self.head_fold = head_fold
        layer.next_norm = head_fold.mix.gamma

    @property
    def layer(self) -> Qwen4ExpDecoderLayer:
        return self.layers[0]

    def forward(self, ctx: Qwen4ExpContext, parent: nn.Module, hidden: torch.Tensor,
                next_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, M, geo = ctx.arena, ctx.M, parent.geo
        E, n_hc = geo.hidden, geo.hc_count
        ctx.open()
        try:
            b, streams = ctx.batch, ctx.residual
            with a.frame():
                e = a.new(M, E)
                parent.model.embed_tokens(next_ids, e)
                if ops.mtp_norm_project_available:
                    with a.frame():
                        ws = a.flat(ops.mtp_norm_project_workspace_bytes(M,n_hc,E,prefill=b.is_prefill),torch.uint8)
                        ops.mtp_norm_project(hidden,self.hnorm,self.eh_hidden.w,
                            streams.view(M*n_hc,E),ws,n_hc,ctx.eps,prefill=b.is_prefill)
                    with a.frame():
                        ws = a.flat(ops.mtp_norm_project_workspace_bytes(M,1,E,prefill=b.is_prefill),torch.uint8)
                        ops.mtp_norm_project(e,self.enorm,self.eh_embed.w,e,ws,1,ctx.eps,prefill=b.is_prefill)
                else:
                    en = a.new(M, E)
                    ops.rmsnorm(e, self.enorm, en, ctx.eps)
                    h = a.new(M, n_hc, E)
                    ops.qwen4exp_hc_norm(hidden, self.hnorm, h, ctx.eps)
                    self.eh_hidden(ctx, h.view(M * n_hc, E), M * n_hc, out=streams.view(M * n_hc, E))
                    self.eh_embed(ctx, en, M, out=e)
                streams += e.unsqueeze(1)
            ops.rope_cos_sin(b.positions, parent.inv_freq, ctx.cos, ctx.sin, mrope=True,
                             mscale=ctx.mscale)
            from . import mtp_tail
            if mtp_tail.enabled(self,b,M,ctx.kv_int8):
                return mtp_tail.tail_prefill(self,ctx,streams)
            if (not b.is_prefill and ctx.max_prefill_seqs == 1 and b.last_row is not None
                    and b.last_row.numel() == 1 and ops.geometry_id() == GEO_QWEN4_35B_A3B):
                folded = a.new(1, n_hc, E)
                self.layer(ctx, streams, selected=(b.last_row, folded))
                return folded, self.head_fold(ctx, folded)
            self.layer(ctx, streams)

            folded = streams
            if b.last_row is not None:
                ctx.take_xn()
                folded = a.new(b.last_row.numel(), n_hc, E)
                ops.gather_rows(streams,b.last_row,out=folded)
            out = self.head_fold(ctx, folded, ctx.take_xn())
            return folded, out
        finally:
            ctx.close()
