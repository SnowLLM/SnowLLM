# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from snowllm import tensor as st
from snowllm.tensor import nn

from .. import ops
from ..engine.forward_context import ForwardContext


class RMSNorm(nn.Module):
    def __init__(self, gamma: st.Tensor) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, ctx: ForwardContext, x: st.Tensor, out: st.Tensor | None = None) -> st.Tensor:
        return ops.rmsnorm(x, self.gamma, out=out, eps=ctx.eps, arena=ctx.arena)

    def add_residual(self, ctx: ForwardContext, x: st.Tensor, residual: st.Tensor,
                     out: st.Tensor | None = None, *, residual_out: st.Tensor | None = None) -> st.Tensor:
        return ops.rmsnorm_residual(x, residual, self.gamma, out=out, eps=ctx.eps,
                                    residual_out=residual_out, arena=ctx.arena)


class RMSNormRows(RMSNorm):
    def forward(self, ctx: ForwardContext, x: st.Tensor, out: st.Tensor | None = None) -> st.Tensor:
        if out is None and x.dtype == st.bfloat16 and x.is_contiguous():
            out = x
        return ops.dsv4_rmsnorm(x, self.gamma, out=out, eps=ctx.eps, arena=ctx.arena)
