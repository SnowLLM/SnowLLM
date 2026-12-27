# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, cast

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops, snow
from ...engine.forward_context import Glm5NextContext, with_forward_context
from ...ops.glm5_next import hc_mean, prepare_embedding
from ..geometry import Glm5NextGeometry
from ..placement import DeviceMap
from .layers import Layer, Projection, _head_io, gather_rows, norm
from .mtp import Glm5NextMTP

if TYPE_CHECKING:
    from .layers import GlmConfig, SparseMetadata
    from .runtime import GlmRuntime


class Glm5NextForConditionalGeneration(nn.Module):
    @staticmethod
    def runtime() -> GlmRuntime:
        from .runtime import GlmRuntime
        return GlmRuntime()

    visual = vision_config = image_token_id = None
    device_map: DeviceMap | None = None

    def __init__(self, cfg: GlmConfig, layers: list[Layer], embed: st.Tensor, output_norm: st.Tensor,
                 head: Projection) -> None:
        super().__init__()
        self.config, self.geo = cfg, Glm5NextGeometry.from_config(cfg)
        self.layers = nn.ModuleList(layers)
        self.embed, self.output_norm, self.lm_head = embed, output_norm, head
        self.mtp: Glm5NextMTP | None = None

    @with_forward_context
    def forward(self, ctx: Glm5NextContext, *, hidden_out: st.Tensor | None = None,
                head_input: st.Tensor | None = None,
                logits_out: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
        batch = ctx.batch
        x, sparse = prepare_embedding(batch, self.embed, ctx.max_pools, arena=ctx.arena)
        sparse = cast("SparseMetadata", sparse)
        if batch.embeds is not None:
            ops.index_copy(x, 0, batch.embed_rows, batch.embeds)
        streams = ops.dsv4_hc_broadcast(x, hc=self.geo.hc_mult, arena=ctx.arena)
        del x
        for layer in self.layers:
            streams = layer(ctx, streams, sparse)
        # NextN consumes the post-norm hidden state for every prefill row.
        rows = None if ctx.num_spec else batch.last_row
        folded = hc_mean(streams, ids=rows, arena=ctx.arena)
        hidden = norm(folded, self.output_norm, self.geo.eps, ctx,
                      out=hidden_out[:len(folded)] if hidden_out is not None else None)
        logits = snow.when(batch.need_logits, self._logits, ctx, hidden, head_input, logits_out)
        return (hidden if logits is None else logits), hidden

    def _logits(self, ctx: Glm5NextContext, hidden: st.Tensor, head_input: st.Tensor | None,
                logits_out: st.Tensor | None) -> st.Tensor:
        if ctx.num_spec and ctx.batch.last_row is not None:
            rows = ctx.batch.last_row
            hidden = gather_rows(hidden, rows, ctx,
                                 out=head_input[:rows.numel()] if head_input is not None else None)
        hidden, out = _head_io(hidden, logits_out)
        return self.lm_head(ctx, hidden, out=out, dtype=st.float32)
