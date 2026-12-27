# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mtp import Qwen4ExpMTP
    from .ple import PleTable
    from .runtime import Qwen4ExpRuntime

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import Qwen4ExpContext, with_forward_context
from ...trace import span
from ..embedding import VocabEmbedding
from ..geometry import Qwen4ExpGeometry
from ..head import LMHead
from .layers import HcHead, Qwen4ExpDecoderLayer


class Qwen4ExpModel(nn.Module):
    def __init__(self, layers: list[Qwen4ExpDecoderLayer], embed_tokens: VocabEmbedding,
                 head_fold: HcHead, inv_freq: st.Tensor, geo: Qwen4ExpGeometry) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.embed_tokens = embed_tokens
        self.head_fold = head_fold
        for i, layer in enumerate(layers):
            nxt = layers[i + 1] if i + 1 < len(layers) else None
            layer.next_norm = (head_fold.mix.gamma if nxt is None else
                               nxt.ple.norm_query if nxt.ple is not None else nxt.attn_hc.gamma)
            layer.next_mix = nxt.attn_hc.w if nxt is not None and nxt.ple is None else None
        self.hc_columns = max(hc.down.n for layer in layers for hc in (layer.attn_hc,layer.mlp_hc))
        self.inv_freq = inv_freq
        self.geo = geo
        self.eps = geo.eps

    @with_forward_context
    def forward(self, ctx: Qwen4ExpContext, *, out: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
        a, b = ctx.arena, ctx.batch
        with span("embed+rope"):
            hidden = self.embed_tokens(b.input_ids)
            if b.embeds is not None:
                ops.index_copy(hidden, 0, b.embed_rows, b.embeds)
            streams = ops.dsv4_hc_broadcast(hidden, out=out, hc=self.geo.hc_count)
            del hidden
            rope = ops.rope_cos_sin(b.positions, self.inv_freq, mscale=ctx.mscale)

        activation = ops.HcActivation.allocate(a, ctx.M, self.geo.hidden, ctx.path)
        lo = a.new(ctx.M * self.hc_columns)
        norm_out = a.like(streams) if ctx.decode else None
        input_ready, xn = False, None
        for i, layer in enumerate(self.layers):
            with a.frame():
                streams, input_ready, xn = layer(ctx, streams, rope, activation, lo,
                                                 input_ready, xn=xn, norm_out=norm_out)
            # The drafter reads completed layer outputs averaged over the residual streams.
            ctx.tap_streams(streams, i)

        selected = streams
        if b.last_row is not None:
            selected = ops.gather_rows(streams, b.last_row)
            xn = None
        return self.head_fold(ctx, selected, xn), streams


class Qwen4ExpForConditionalGeneration(nn.Module):
    tunable_rope = True

    def __init__(self, model: Qwen4ExpModel, lm_head: LMHead, config: dict,
                 geo: Qwen4ExpGeometry, mtp: Qwen4ExpMTP | None = None) -> None:
        super().__init__()
        self.model, self.lm_head, self.mtp = model, lm_head, mtp
        self.config, self.geo = config, geo
        self.layers, self.eps, self.inv_freq = model.layers, model.eps, model.inv_freq

    @staticmethod
    def runtime() -> Qwen4ExpRuntime:
        from .runtime import Qwen4ExpRuntime
        return Qwen4ExpRuntime()

    def forward(self, ctx: Qwen4ExpContext, *, out: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
        return self.model(ctx, out=out)

    share_draft_logits = True
    ple_table: PleTable | None = None


class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    pass
