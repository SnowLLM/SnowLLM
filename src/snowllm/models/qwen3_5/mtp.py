# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import ForwardContext, with_forward_context
from ..head import LMHead
from ..norm import RMSNorm
from .model import Qwen3_5DecoderLayer, Qwen3_5MoeForCausalLM


class Qwen3_5MoeMTP(nn.Module):
    shortlist_head: LMHead
    shortlist_q2: st.Tensor

    def __init__(self, layer: Qwen3_5DecoderLayer, fc_w: st.Tensor,
                 pre_fc_norm_embedding: RMSNorm, pre_fc_norm_hidden: RMSNorm,
                 norm: RMSNorm) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer])
        self.fc_w = fc_w
        self.pre_fc_norm_embedding = pre_fc_norm_embedding
        self.pre_fc_norm_hidden = pre_fc_norm_hidden
        self.norm = norm

    @property
    def layer(self) -> Qwen3_5DecoderLayer:
        return self.layers[0]

    @with_forward_context
    def forward(self, ctx: ForwardContext, parent: Qwen3_5MoeForCausalLM,
                hidden: st.Tensor, next_ids: st.Tensor, *, out: st.Tensor | None = None) -> st.Tensor:
        a = ctx.arena
        x = out if out is not None else a.like(hidden)
        residual = a.like(x)
        with a.frame():
            embed = parent.model.embed_tokens(next_ids, arena=a)
            cat = ops.mtp_pre_fc(embed, hidden, self.pre_fc_norm_embedding.gamma,
                                  self.pre_fc_norm_hidden.gamma, eps=ctx.eps, arena=a)
            residual = ops.mtp_fc(cat, self.fc_w, out=residual, decode=ctx.decode)
        rope = ops.rope_cos_sin(ctx.batch.positions, parent.inv_freq, mscale=ctx.mscale)
        block = self.layer(ctx, residual, None, x, rope)
        return self.norm.add_residual(ctx, block, residual, out=x)
