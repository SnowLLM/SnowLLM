# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

import math
from dataclasses import replace
from typing import NamedTuple, cast

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import ForwardContext, Qwen4ExpContext
from ...trace import span
from ..geometry import Qwen4ExpGeometry
from ..moe import FusedMoE
from ..projection import Linear
from ..qwen3_5.layers import (
    DecoderLayerBase,
    FullAttentionBase,
    GatedDeltaNetBase,
    OProj,
    QKNormRope,
    QKVProj,
)


class HcQuant(NamedTuple):
    n: int
    quant: st.Tensor
    meta: st.Tensor
    fmt: int


class HyperMix(nn.Module):
    def __init__(self, gamma: st.Tensor, down: Linear[st.Tensor] | HcQuant, up: st.Tensor | HcQuant,
                 has_inject: bool, geo: Qwen4ExpGeometry,
                 inject_weight: st.Tensor | None = None) -> None:
        super().__init__()
        self.gamma, self.down, self.up, self.has_inject = gamma, down, up, has_inject
        self.inject_weight = inject_weight
        self.n_hc, self.hidden, self.lowrank = geo.hc_count, geo.hidden, geo.hc_lowrank
        if isinstance(down, HcQuant) and isinstance(up, HcQuant):
            self.w = ops.HcMixWeights(gamma, down.quant, down.meta, up.quant, up.meta,
                                      down.fmt, down.n, geo.hc_lowrank, geo.eps, up.fmt, inject_weight)
        elif isinstance(down, Linear) and isinstance(up, st.Tensor):
            self.w = ops.HcMixWeights(gamma, down.weight, None, up, None,
                                      0, down.n, geo.hc_lowrank, geo.eps, 0, inject_weight)
        else:
            raise ValueError("HC up and down must both be quantized or both dense")

    def forward(self, ctx: ForwardContext, streams: st.Tensor,
                xn: st.Tensor | None = None, *, lo: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor | None]:
        a, M, E, n_hc, lr = ctx.arena, streams.shape[0], self.hidden, self.n_hc, self.lowrank
        mixed = a.new(M, E)
        if lo is None:
            lo = a.new(M, self.down.n)
        with a.frame():
            ws = a.flat(ops.qwen4exp_hc_mix_ws_bytes(M, n_hc, E, lr), st.uint8)
            ops.inference_hc(streams,self.gamma,self.down,self.up,lo,mixed,lr,ctx.eps,ws,xn,self.inject_weight)
        return mixed, lo[:, lr:lr + n_hc] if self.has_inject else None


class HcCombine(nn.Module):
    def forward(self, ctx: Qwen4ExpContext, streams: st.Tensor, block: st.Tensor,
                inject: st.Tensor, gamma: st.Tensor | None = None, *,
                norm_out: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor | None]:
        if gamma is None or norm_out is None:
            return ops.qwen4exp_hc_combine(streams, block, inject, out=streams), None
        return ops.qwen4exp_hc_combine_norm(
            streams, block, inject, out=streams, gamma=gamma, xn=norm_out, eps=ctx.eps)


class HcHead(nn.Module):
    def __init__(self, mix: HyperMix) -> None:
        super().__init__()
        self.mix = mix

    def forward(self, ctx: ForwardContext, streams: st.Tensor,
                xn: st.Tensor | None = None) -> st.Tensor:
        mixed, _ = self.mix(ctx, streams, xn)
        return mixed


class Ple(nn.Module):
    cache_role = 'ple'

    def allocate_state(self, slabs: ops.Slabs, rows: int, hc_dim: int) -> None:
        from ...engine.cache import tensor
        self.state = tensor(slabs, (rows, self.hist, hc_dim), st.bfloat16)

    def __init__(self, key: Linear[st.Tensor], value: Linear[st.Tensor], norm_key: st.Tensor,
                 norm_query: st.Tensor, norm_conv: st.Tensor, conv_w: st.Tensor,
                 geo: Qwen4ExpGeometry) -> None:
        super().__init__()
        self.key, self.value = key, value
        self.norm_key, self.norm_query, self.norm_conv = norm_key, norm_query, norm_conv
        self.conv_w = conv_w
        self.n_hc, self.hidden = geo.hc_count, geo.hidden
        self.dilation = geo.ngram_size
        self.hist = (geo.ple_conv_k - 1) * geo.ngram_size
        self.state: st.Tensor | None = None
        self.ckpt: st.Tensor | None = None

    def _project(self, ctx: Qwen4ExpContext, rows: int) -> tuple[st.Tensor, st.Tensor]:
        a = ctx.arena
        prepared = getattr(ctx, 'ple_prepared', None)
        emb = prepared if prepared is not None else cast(st.Tensor, ctx.ple_emb)[:rows]
        key = a.new(rows, self.key.n)
        value = a.new(rows, self.value.n)
        with a.frame():
            if getattr(ctx, 'ple_fused', False):
                ws = a.flat(ops.ple_project_workspace_bytes(rows), st.uint8)
                ops.ple_project(emb, self.key.weight, self.value.weight, key, value, ws, rows, prepared is not None)
            else:
                ws = a.flat(ops.gemm_bf16_a_ws_bytes(rows, self.key.k), st.uint8)
                ops.gemm_bf16_a2(emb, self.key.weight, self.value.weight, key, value, rows,
                                  self.key.n, self.value.n, self.key.k, ws)
        return key, value

    def forward(self, ctx: Qwen4ExpContext, streams: st.Tensor, *,
                query: st.Tensor | None = None) -> st.Tensor:
        a, M, E, n_hc = ctx.arena, streams.shape[0], self.hidden, self.n_hc
        b, C = ctx.batch, n_hc * E
        if b.ple_ready is not None:
            st.cuda.current_stream().wait_event(b.ple_ready)
            b.ple_ready = None
        with a.frame():
            key_raw, value_raw = self._project(ctx, M)
            key = ops.qwen4exp_hc_norm(key_raw.view(M, n_hc, E), self.norm_key, eps=ctx.eps, arena=a)
            if query is None:
                query = ops.qwen4exp_hc_norm(streams, self.norm_query, eps=ctx.eps, arena=a)
            if self.value.n == E:
                gated = ops.qwen4exp_ple_gate(key, query, value_raw, arena=a)
            else:
                # A single padded row also reports contiguous. Keep the same slots at every M.
                gated = a.like(key)
                with a.frame():
                    value = a.copy(value_raw[:, :E])
                    ops.qwen4exp_ple_gate(key, query, value, gated=gated)
            normed = ops.qwen4exp_hc_norm(gated, self.norm_conv, eps=ctx.eps, arena=a)
            cu = b.cu_seqlens if b.is_prefill else None
            if b.ckpt_n:
                assert self.state is not None and self.ckpt is not None
                assert b.ckpt_at is not None and b.ckpt_slots is not None
                ops.qwen4exp_ple_state_checkpoint(normed.view(M, C), self.state, b.state_indices,
                                                  cu, ctx.ple_has_state, b.ckpt_at, b.ckpt_slots,
                                                  self.ckpt, self.dilation)
            hidden = streams.view(M, C)
            updated = ops.ple_step(ctx, normed.view(M, C), self.state, self.conv_w, hidden,
                                   gated.view(M, C), out=hidden, dilation=self.dilation)
        return updated.view(M, n_hc, E)


class QsaIndexer(nn.Module):
    def __init__(self, q_gamma: st.Tensor, k_gamma: st.Tensor,
                 geo: Qwen4ExpGeometry) -> None:
        super().__init__()
        self.q_gamma, self.k_gamma = q_gamma, k_gamma
        self.heads, self.dim = geo.index_n_heads, geo.index_head_dim
        self.ratio, self.budget = geo.index_ratio, geo.index_topk
        self.topk = geo.index_topk // geo.index_ratio
        self.scale = 1.0 / math.sqrt(float(geo.index_head_dim))
        self.pool: st.Tensor | None = None
        self.carry: st.Tensor | None = None
        self.carry_pos: st.Tensor | None = None

    def forward(self, ctx: Qwen4ExpContext, qk: st.Tensor, rope: tuple[st.Tensor, st.Tensor]) -> st.Tensor:
        a, b, qs = ctx.arena, ctx.batch, ctx.qsa
        q = ops.qwen4exp_indexer_q(qk, self.q_gamma, *rope,
                                    heads=self.heads, eps=ctx.eps, arena=a)
        cu = b.cu_seqlens if b.is_prefill else ctx.qsa_cu_seqlens
        assert self.carry is not None and self.carry_pos is not None and self.pool is not None
        assert qs is not None and cu is not None and ctx.inv_freq is not None
        ops.qwen4exp_qsa_produce(qk[:, self.heads * self.dim:], self.carry, self.carry_pos,
                                 qs.resume, qs.snaps, cu, b.seq_lens, qs.pos, b.slot_mapping,
                                 self.k_gamma, ctx.inv_freq, self.pool, self.ratio, ctx.eps,
                                 mscale=ctx.mscale)
        return q

    def sel_stride(self) -> int:
        return max(ops.COMP_MASK_QUANTUM,
                   -(-self.topk // ops.COMP_MASK_QUANTUM) * ops.COMP_MASK_QUANTUM)

    def scores_stride(self, n_comp: int) -> int:
        return -(-n_comp // ops.COMP_MASK_QUANTUM) * ops.COMP_MASK_QUANTUM

    def select(self, ctx: ForwardContext, q: st.Tensor, cells: st.Tensor, n_comp: int,
               sel: st.Tensor, cnt: st.Tensor, scores: st.Tensor, weights: st.Tensor,
               comp: st.Tensor, seq_of_row: st.Tensor,
               table: st.Tensor | None = None) -> None:
        assert self.pool is not None
        ops.dsv4_indexer_scores(q, self.pool[:-1].view(-1, ctx.block_size // self.ratio, self.dim),
                                ctx.batch.block_tables if table is None else table, weights,
                                scores, comp, seq_of_row, cells, self.ratio, n_comp,
                                ctx.block_size)
        ops.dsv4_indexer_topk_mask(scores, None, cells, comp, seq_of_row, self.ratio, self.topk,
                                   sel, cnt)


class HcAttention(NamedTuple):
    streams: st.Tensor
    lo: st.Tensor
    mixed: ops.HcActivation | None = None
    next_mixed: st.Tensor | ops.HcActivation | None = None
    next_lo: st.Tensor | None = None
    xn: st.Tensor | None = None
    norm_out: st.Tensor | None = None


class Qwen4ExpFullAttention(FullAttentionBase[HcAttention]):
    def __init__(self, qkv: QKVProj, qk_norm_rope: QKNormRope, o_proj: OProj,
                 geo: Qwen4ExpGeometry, indexer: QsaIndexer) -> None:
        super().__init__(qkv, qk_norm_rope, o_proj, geo)
        self.hc: HyperMix
        self.post_hc: ops.HcMixWeights
        self.indexer = indexer
        self.compact: tuple[st.Tensor, st.Tensor] | None = None
        self.compact_table: st.Tensor | None = None
        self.plan: st.Tensor | None = None
        self.plan_ws: st.Tensor | None = None
        self.plan_slots = 0

    def forward(self, ctx: Qwen4ExpContext, streams: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                out: st.Tensor | None = None, *, lo: st.Tensor | None = None,
                mixed: ops.HcActivation | None = None, next_mixed: st.Tensor | ops.HcActivation | None = None,
                next_lo: st.Tensor | None = None, xn: st.Tensor | None = None,
                norm_out: st.Tensor | None = None) -> st.Tensor:
        if lo is None:
            lo = ctx.arena.new(ctx.M, self.hc.down.n)
        extra = HcAttention(streams, lo, mixed, next_mixed, next_lo, xn, norm_out)
        return self._forward(ctx, streams, out=out, rope=rope, extra=extra)

    def _output(self, ctx: ForwardContext, attn_out: st.Tensor, proj: st.Tensor, out: st.Tensor | None = None, *,
                extra: HcAttention | None = None) -> st.Tensor:
        assert extra is not None
        if extra.next_mixed is None:
            return super()._output(ctx, attn_out, proj, out)
        streams = extra.streams
        if out is None:
            out = ctx.arena.new(ctx.M, streams.shape[-1])
        with ctx.arena.frame():
            ws = ctx.arena.flat(ops.hc_output_project_workspace_bytes(ctx.M, self.post_hc,
                streams.shape[1], streams.shape[2], ctx.batch.is_prefill, ctx.kv_int8), st.uint8)
            inject = extra.lo[:, self.hc.lowrank:self.hc.lowrank + self.hc.n_hc]
            ops.hc_output_project(attn_out, proj, self.o_proj.w, self.o_proj.scale, streams,
                                  inject, self.post_hc, extra.next_lo, extra.next_mixed,
                                  out, ws, ctx.batch.is_prefill, ctx.kv_int8, extra.norm_out)
        return out

    def _project(self, ctx: ForwardContext, x: st.Tensor, proj_buf: st.Tensor | None = None,
                 norm: tuple = (), index_out: st.Tensor | None = None, *,
                 extra: HcAttention | None = None, query_rows: int | None = None) -> st.Tensor:
        assert extra is not None
        a = ctx.arena
        if proj_buf is None:
            proj_buf = a.new(ctx.M, self.qkv_proj_n)
        with a.frame():
            if extra.mixed is not None:
                ws = a.flat(ops.qkv_proj_scratch_bytes(ctx.M), st.uint8)
                qkv = self.qkv_proj
                ops.hc_mixed_qkv(extra.mixed, qkv.w, qkv.scale, qkv.v, qkv.kv, ws,
                                 proj_buf, qkv.index, index_out)
                return proj_buf
            if self.qkv_proj.split or self.qkv_proj.kv is not None or not self.qkv_proj.kquant:
                mixed, _ = self.hc(ctx, x, extra.xn, lo=extra.lo)
                return self.qkv_proj(ctx, mixed, out=proj_buf, norm=norm, index_out=index_out)
            ws = a.flat(ops.qwen4exp_hc_qkv_ws_bytes(ctx.M, self.hc.lowrank), st.uint8)
            return ops.qwen4exp_hc_qkv_proj_kquant(x, self.hc.w, extra.lo, self.qkv_proj.w,
                ws, proj_buf, ctx.path, self.qkv_proj.index, index_out, extra.xn, query_rows=query_rows)

    def _index(self, ctx: ForwardContext, index_out: st.Tensor | None, *,
               rope: tuple[st.Tensor, st.Tensor]) -> st.Tensor:
        with span("qsa_index"):
            assert index_out is not None
            return self.indexer(cast(Qwen4ExpContext, ctx), index_out, rope)

    def _attend(self, ctx: ForwardContext, q: st.Tensor, pools: tuple[st.Tensor, ...],
                attn_out: st.Tensor | None = None, proj: st.Tensor | None = None, *,
                index_q: st.Tensor | None = None) -> st.Tensor:
        assert index_q is not None
        with span("qsa_attn"):
            return ops.qsa_attention(ctx, self, q, index_q, pools, out=attn_out, proj=proj)


class Qwen4ExpLinearAttention(GatedDeltaNetBase):
    def __init__(self, w: ops.LinearAttnWeights) -> None:
        super().__init__(w)
        self.hc: HyperMix
        self.post_hc: ops.HcMixWeights

    def forward(self, ctx: Qwen4ExpContext, streams: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                out: st.Tensor | None = None, *, lo: st.Tensor | None = None,
                mixed: ops.HcActivation | None = None, next_mixed: st.Tensor | ops.HcActivation | None = None,
                next_lo: st.Tensor | None = None, xn: st.Tensor | None = None,
                norm_out: st.Tensor | None = None) -> st.Tensor:
        if lo is None:
            lo = ctx.arena.new(ctx.M, self.hc.down.n)
        if out is None:
            out = ctx.arena.new(ctx.M, streams.shape[-1])
        assert self.state is not None
        b, (conv, rec) = ctx.batch, self.state
        slots = b.state_indices if b.linear_start is None else b.linear_start
        retain = self.retain if b.roll_forward or b.linear_start is not None else None
        ckpt = ((b.ckpt_at, b.ckpt_slots, b.ckpt_n, *self.ckpt)
                if b.ckpt_n and self.ckpt is not None else None)
        with span("fused_linear_attn"), ctx.arena.frame():
            if next_mixed is not None:
                ws = ctx.arena.flat(ops.hc_linear_step_workspace_bytes(ctx.M,self.hc.w,self.post_hc,
                    streams.shape[1],streams.shape[2],mixed,ctx.path),st.uint8)
                ops.hc_linear_step(streams,self.hc.w,lo,mixed,self.post_hc,next_lo,next_mixed,
                    norm_out,self.w,b.cu_seqlens,b.has_state,slots,conv,rec,ws,out,
                    b.batch_size,ctx.path,b.num_accepted,ckpt,
                    retain,xn)
                return out
            ws = ctx.arena.flat(ops.qwen4exp_hc_linear_ws_bytes(ctx.M,self.hc.lowrank),st.uint8)
            return ops.qwen4exp_hc_linear_attn(
                streams, self.hc.w, lo, self.w, b.cu_seqlens, b.has_state, slots, conv, rec, ws,
                out=out, B=b.batch_size, path=ctx.path, num_accepted=b.num_accepted, ckpt=ckpt,
                retain=retain, xn=xn)


class Qwen4ExpDecoderLayer(DecoderLayerBase):
    attn: Qwen4ExpFullAttention | Qwen4ExpLinearAttention
    mlp: FusedMoE

    def __init__(self, attn: Qwen4ExpFullAttention | Qwen4ExpLinearAttention, mlp: FusedMoE, attn_hc: HyperMix,
                 mlp_hc: HyperMix, is_full: bool, layer_idx: int, ple: Ple | None = None) -> None:
        super().__init__(attn, mlp, is_full, layer_idx)
        self.attn_hc, self.mlp_hc, self.ple = attn_hc, mlp_hc, ple
        self.combine = HcCombine()
        self.next_norm: st.Tensor | None = None
        self.next_mix: ops.HcMixWeights | None = None
        attn.hc,attn.post_hc = attn_hc,mlp_hc.w

    def forward(self, ctx: Qwen4ExpContext, streams: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                activation: ops.HcActivation | None = None, lowrank: st.Tensor | None = None,
                input_ready: bool = False, *, xn: st.Tensor | None = None,
                norm_out: st.Tensor | None = None, selected: tuple[st.Tensor, st.Tensor] | None = None,
                ) -> tuple[st.Tensor, bool, st.Tensor | None]:
        a = ctx.arena
        if self.ple is not None:
            with span(f"L{self.layer_idx} ple"), a.frame():
                streams = self.ple(ctx, streams, query=xn)
            xn = None
        M, hc = streams.shape[0], self.attn_hc
        if activation is None:
            activation = ops.HcActivation(a.new(M, hc.hidden), ctx.path)
        # After attention reads its input, the post-attention mixer reuses the same storage for MoE.
        mixed = (self.mlp.hc_input(activation, M) if selected is None and ctx.batch.is_prefill
                 else activation.storage[:M])
        if lowrank is None:
            lowrank = a.new(M * max(hc.down.n, self.mlp_hc.down.n))
        lo = lowrank[:M * hc.down.n].view(M, hc.down.n)
        post_lo = lowrank[:M * self.mlp_hc.down.n].view(M, self.mlp_hc.down.n)
        with span(self._attn_span):
            blk = self.attn(ctx, streams, rope=rope, lo=lo, mixed=activation if input_ready else None,
                            next_mixed=mixed, next_lo=post_lo, xn=xn, norm_out=norm_out)
        if selected is not None:
            # Attention commits KV and carry for all rows. Only accepted rows feed the next proposal.
            rows, destination = selected
            streams = ops.gather_rows(streams, rows, out=destination)
            mixed = ops.gather_rows(cast(st.Tensor, mixed), rows)
            post_lo = ops.gather_rows(post_lo, rows)
            blk = blk[:rows.numel()]
            ctx = replace(ctx, M=rows.numel())
            norm_out = None
        with span(self._mlp_span), a.frame():
            blk = self.mlp(ctx, mixed, out=blk)
            inject = post_lo[:, self.mlp_hc.lowrank:self.mlp_hc.lowrank + self.mlp_hc.n_hc]
            if self.next_mix is not None:
                next_lo = lowrank[:M * self.next_mix.down_n].view(M, self.next_mix.down_n)
                ws = a.flat(ops.hc_combine_mix_workspace_bytes(M, self.next_mix, hc.n_hc, hc.hidden), st.uint8)
                ops.hc_combine_mix(streams, blk, inject, self.next_mix, next_lo, activation, ws, norm_out)
                return streams, True, None
            streams, xn = self.combine(ctx, streams, blk, inject, self.next_norm, norm_out=norm_out)
        return streams, False, xn
