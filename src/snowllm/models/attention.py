# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from snowllm import tensor as st
from snowllm.tensor import nn

from .. import ops
from ..engine.forward_context import ForwardContext


class PagedAttention(nn.Module):
    cache_role = "kv"

    def __init__(self, head_size: int) -> None:
        super().__init__()
        self.attn_scale = head_size**-0.5
        self.kv: tuple[st.Tensor, st.Tensor] | None = None
        self.kv_scale: tuple[st.Tensor, st.Tensor] | None = None

    def _attend(
        self,
        ctx: ForwardContext,
        q: st.Tensor,
        pools: tuple[st.Tensor, ...],
        attn_out: st.Tensor | None = None,
        proj: st.Tensor | None = None,
        *,
        index_q: st.Tensor | None = None,
    ) -> st.Tensor:
        b = ctx.batch
        if attn_out is None:
            shape = q.shape if proj is None else ops.attn_output_shape(ctx.M, b.is_prefill, ctx.kv_int8)
            attn_out = ctx.arena.new(*shape)
        with ctx.arena.frame():
            decode_ws = ctx.arena.workspace(0 if b.is_prefill else ctx.decode_ws_bytes)
            scratch = ctx.attention_prepared
            if scratch is None:
                scratch = ctx.arena.flat(
                    ops.paged_attention_scratch_bytes(b.batch_size, b.tokens_per_req, b.varlen_attn), st.uint8
                )
            ops.paged_attention(
                q,
                pools,
                attn_out,
                b.cu_seqlens,
                b.block_tables,
                b.seq_lens,
                b.q_block_map,
                b.total_q_blocks,
                ctx.decode_plan,
                decode_ws,
                ctx.num_slots,
                b.tokens_per_req,
                ctx.block_size,
                self.attn_scale,
                b.varlen_attn,
                scratch,
                self.shuf(ctx, proj),
                host_seq_lens=b.host_seq_lens,
                prepared=ctx.attention_prepared is not None,
            )
        return attn_out

    def shuf(self, ctx: ForwardContext, proj: st.Tensor | None, row0: int = 0) -> tuple:
        if proj is None:
            return 0, 0, 0
        return ops.attn_output_gating(proj, ctx.batch.is_prefill, ctx.kv_int8, row0)
