# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterable
from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops, snow
from ...engine.forward_context import ForwardContext, with_forward_context
from ..embedding import VocabEmbedding
from ..geometry import ModelGeometry
from ..head import LMHead
from .layers import Layer

if TYPE_CHECKING:
    from ..placement import DeviceMap


class Lfm2MoeForCausalLM(nn.Module):
    thinking_required = True
    device_map: "DeviceMap | None"

    def __init__(self, cfg: dict, geo: ModelGeometry, layers: Iterable[Layer],
                 embed: VocabEmbedding, norm: st.Tensor, head: LMHead) -> None:
        super().__init__()
        self.config, self.geo = cfg, geo
        self.layers = nn.ModuleList(layers)
        self.embed_tokens, self.norm, self.lm_head = embed, norm, head
        self.eps, self.mtp = cfg['norm_eps'], None
        self.inv_freq = snow.to_device(ops.base_inv_freq(cfg['rope_theta'], geo.head_size))

    @with_forward_context
    def forward(self, ctx: ForwardContext, *, out: st.Tensor | None = None) -> st.Tensor:
        residual_buf = self.embed_tokens(ctx.batch.input_ids)
        residual = residual_buf
        rope = ops.rope_cos_sin(ctx.batch.positions, self.inv_freq, mrope=False)
        x = ops.rmsnorm_rows(residual, self.layers[0].operator_norm, eps=ctx.eps,
                             out=out, round_before_weight=True)
        for i, layer in enumerate(self.layers):
            next_norm = self.layers[i + 1].operator_norm if i + 1 < len(self.layers) else self.norm
            tap = None
            j = ctx.tap_at.get(i) if ctx.tap_at else None
            if j is not None:
                assert ctx.taps is not None
                width = self.geo.hidden
                tap = ctx.taps[:, j * width:(j + 1) * width]
            x, residual = layer(ctx, x, residual, rope, next_norm, residual_buf=residual_buf, tap=tap)
        return x
