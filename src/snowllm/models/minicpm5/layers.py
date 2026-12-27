# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops
from ...engine.forward_context import ForwardContext
from ...ops.allocation import result_tensor
from ...ops.inkling import sigmoid_gate
from ..attention import PagedAttention
from ..geometry import ModelGeometry
from ..projection import Linear

if TYPE_CHECKING:
    QuantizedLinear = Linear[ops.KQuantProjWeight]


class Attention(PagedAttention):
    def __init__(self, q: QuantizedLinear, k: QuantizedLinear, v: QuantizedLinear,
                 gate: QuantizedLinear, output: QuantizedLinear, geo: ModelGeometry) -> None:
        super().__init__(geo.head_size)
        self.q, self.k, self.v = q, k, v
        self.gate, self.output, self.geo = gate, output, geo

    def forward(self, ctx: ForwardContext, x: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                out: st.Tensor | None = None) -> st.Tensor:
        assert self.kv is not None
        g, a, rows = self.geo, ctx.arena, ctx.M
        out = result_tensor(out, x, rows, self.geo.hidden, arena=a)
        with a.frame():
            q = self.q(ctx, x)
            k = self.k(ctx, x)
            v = self.v(ctx, x)
            q = q.view(rows, g.num_heads, g.head_size)
            k = k.view(rows, g.num_kv_heads, g.head_size)
            ops.rope_apply(q, k, *rope)
            slots = ctx.batch.slot_mapping
            scales = self.kv_scale if ctx.kv_int8 else ()
            assert scales is not None
            if scales:
                ops.reshape_and_cache_int8(k, v, *self.kv, *scales, slots,
                                           g.kv_dim, g.kv_dim, ctx.block_size)
            else:
                ops.reshape_and_cache(k, v, *self.kv, slots, g.kv_dim, g.kv_dim, ctx.block_size)
            values = self._attend(ctx, q, self.kv + scales)
            gate = self.gate(ctx, x)
            return self.output(ctx, sigmoid_gate(values.view(rows, g.q_dim), gate), out=out)
