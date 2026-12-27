# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import Dsv4Context, with_forward_context
from ...trace import span
from ..embedding import VocabEmbedding
from ..geometry import DeepSeekV4Geometry
from ..head import LMHead
from ..norm import RMSNormRows
from .layers import HCHead, Layer, NormProjection, Rope

if TYPE_CHECKING:
    from ...ops.disk_moe import Store
    from ...ops.expert_cache import ExpertStore
    from .runtime import DeepSeekRuntime


class DeepSeekV4Model(nn.Module):
    def __init__(self, geo: DeepSeekV4Geometry, layers: list[Layer], embed: st.Tensor,
                 norm: RMSNormRows, hc_head_fn: NormProjection, hc_head_scale: st.Tensor,
                 hc_head_base: st.Tensor, rope: Rope | None = None) -> None:
        super().__init__()
        self.geo = geo
        self.layers = nn.ModuleList(layers)
        self.embed = VocabEmbedding(embed)
        self.rope = rope if rope is not None else Rope(geo)
        self.head_fold = HCHead(geo, norm, hc_head_fn, hc_head_scale, hc_head_base)

    @with_forward_context
    def forward(self, ctx: Dsv4Context, *, embedded: st.Tensor | None = None,
                pre_head: st.Tensor | None = None) -> st.Tensor:
        a, b, cache = ctx.arena, ctx.batch, ctx.cache
        assert cache is not None and cache.plan is not None
        with span("embed+rope"):
            rotations = (self.rope(ctx, b.positions, False), self.rope(ctx, b.positions, True))
            hidden = embedded if embedded is not None else self.embed(b.input_ids, arena=a)
            streams = ops.dsv4_hc_broadcast(hidden, hc=self.geo.hc_mult, arena=a)
        spare = a.like(streams)
        for i, layer in enumerate(self.layers):
            ctx.tap_streams(streams, i)
            rot = rotations[bool(layer.attn.ratio)]
            streams = layer(ctx, cache.layers[i], streams, spare, rot)

        ctx.tap_streams(streams, len(self.layers))

        cache.plan.slide(b.plans)

        if b.last_row is not None:
            streams = ops.gather_rows(streams, b.last_row)
        return self.head_fold(ctx, streams, pre_head)


class DeepSeekV4ForCausalLM(nn.Module):
    @staticmethod
    def runtime() -> DeepSeekRuntime:
        from .runtime import DeepSeekRuntime
        return DeepSeekRuntime()

    mtp: object = None
    moe_cache_store: ExpertStore | None
    moe_offload_plan: Store | ExpertStore | None

    def __init__(self, geo: DeepSeekV4Geometry, layers: list[Layer], embed: st.Tensor,
                 norm: RMSNormRows, head: ops.KQuantExpertWeight, hc_head_fn: NormProjection,
                 hc_head_scale: st.Tensor, hc_head_base: st.Tensor,
                 rope: Rope | None = None) -> None:
        super().__init__()
        self.model = DeepSeekV4Model(geo, layers, embed, norm, hc_head_fn, hc_head_scale,
                                     hc_head_base, rope)
        self.head = head
        self.lm_head = LMHead(head, geo.vocab_size)
        self.config: dict = {}
        self.geo, self.layers = geo, self.model.layers
        self.embed, self.rope = self.model.embed, self.model.rope

    def forward(self, ctx: Dsv4Context, *, embedded: st.Tensor | None = None,
                pre_head: st.Tensor | None = None) -> st.Tensor:
        return self.model(ctx, embedded=embedded, pre_head=pre_head)
