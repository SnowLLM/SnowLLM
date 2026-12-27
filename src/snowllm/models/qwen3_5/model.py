# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import ForwardContext, with_forward_context
from ...trace import span
from ..embedding import VocabEmbedding
from ..geometry import ModelGeometry
from ..head import LMHead
from ..moe import FusedMoE
from ..norm import RMSNorm
from .layers import (
    DecoderLayerBase,
    DenseMLP,
    FullAttention,
    GatedDeltaNet,
)

if TYPE_CHECKING:
    from .mtp import Qwen3_5MoeMTP


class Qwen3_5DecoderLayer(DecoderLayerBase):
    attn: FullAttention | GatedDeltaNet
    mlp: FusedMoE | DenseMLP

    def __init__(self, attn: FullAttention | GatedDeltaNet, mlp: FusedMoE | DenseMLP,
                 input_layernorm: RMSNorm, post_attention_layernorm: RMSNorm, is_full: bool,
                 layer_idx: int | str = 0) -> None:
        super().__init__(attn, mlp, is_full, layer_idx)
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm

    def forward(self, ctx: ForwardContext, x: st.Tensor, residual: st.Tensor | None,
                hidden: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                tap: st.Tensor | None = None) -> st.Tensor:
        # Input norm finishes the previous layer's residual. Post-attention must leave its tap intact.
        tap_dst = tap if ops.residual_io_available else None
        with span(self._attn_span):
            attn = self.attn(ctx, x, rope=rope, out=x if residual is not None else None,
                             norm=(residual, self.input_layernorm.gamma, ctx.eps, tap_dst))
        if residual is None:
            residual = x
        if tap is not None and tap_dst is None:
            ops.copy_rows(tap, residual)
        post_input = tap_dst if tap_dst is not None else residual
        with span(self._mlp_span):
            if isinstance(self.mlp, FusedMoE) and ops.inference_moe_norm_available:
                return self.mlp(ctx, attn, out=attn,
                                norm=(post_input, self.post_attention_layernorm.gamma, hidden),
                                residual_out=residual)
            norm = self.post_attention_layernorm.add_residual(ctx, attn, post_input, out=hidden,
                                                               residual_out=residual)
            return self.mlp(ctx, norm, out=attn)


class Qwen3_5Model(nn.Module):
    def __init__(self, layers: list[Qwen3_5DecoderLayer], embed_tokens: VocabEmbedding,
                 norm: RMSNorm, inv_freq: st.Tensor, eps: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.embed_tokens = embed_tokens
        self.norm = norm
        self.inv_freq = inv_freq
        self.eps = eps

    @with_forward_context
    def forward(self, ctx: ForwardContext, *, out: st.Tensor | None = None) -> st.Tensor:
        b = ctx.batch
        with span("embed+rope"):
            residual = self.embed_tokens(b.input_ids)
            if b.embeds is not None:
                ops.index_copy(residual, 0, b.embed_rows, b.embeds)
            rope = ops.rope_cos_sin(b.positions, self.inv_freq, mscale=ctx.mscale)

        n = len(self.layers)
        H = residual.shape[1]
        slot: list[st.Tensor | None] = [None] * (n + 1)
        for i, j in (ctx.tap_at or {}).items():
            assert ctx.taps is not None
            slot[i + 1] = ctx.taps[:, j * H:(j + 1) * H]
        hidden = out if out is not None else ctx.arena.like(residual)
        x = residual
        for i, layer in enumerate(self.layers):
            x = layer(ctx, x, residual if i else None, hidden, rope, slot[i])
        last = slot[-1]
        hidden = self.norm.add_residual(ctx, x, residual, out=hidden,
                                        residual_out=last if ops.residual_io_available else None)
        if last is not None and not ops.residual_io_available:
            ops.copy_rows(last, residual)
        return hidden


class Qwen3_5MoeForCausalLM(nn.Module):
    multimodal_type: str
    tunable_rope = True

    def __init__(self, model: Qwen3_5Model, lm_head: LMHead, config: dict,
                 geo: ModelGeometry, mtp: "Qwen3_5MoeMTP | None" = None) -> None:
        super().__init__()
        self.model = model
        self.lm_head = lm_head
        self.config = config
        self.geo = geo
        self.mtp = mtp
        self.layers, self.eps, self.inv_freq = model.layers, model.eps, model.inv_freq

    def forward(self, ctx: ForwardContext, *, out: st.Tensor | None = None) -> st.Tensor:
        return self.model(ctx, out=out)
