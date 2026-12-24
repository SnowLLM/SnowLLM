# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import math
from dataclasses import replace

import torch
from torch import nn

from ... import ops
from ...engine.forward_context import ForwardContext, Qwen4ExpContext
from ...trace import span
from ..geometry import Qwen4ExpGeometry
from ..projection import pack_bf16, pack_kquant, project
from ..qwen3_5.layers import DecoderLayerBase, FullAttention, FusedMoE, GatedDeltaNet


class Dense(nn.Module):
    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.w, self.n, self.k, self.rows = pack_bf16(w)

    def forward(self, ctx: ForwardContext, x: torch.Tensor, M: int,
                dtype: torch.dtype = torch.bfloat16,
                out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            out = ctx.arena.new(M, self.n, dtype=dtype)
        project(ctx, x, self.w, out, self.n, self.k)
        return out


class KQuantDense(nn.Module):
    def __init__(self, fmt: int, gguf: torch.Tensor, n: int, k: int) -> None:
        super().__init__()
        self.fmt, self.n, self.k = fmt, n, k
        weight = pack_kquant(gguf, fmt, n, k)
        self.quant, self.meta, self.fmt = ops.flash_prepare_weight(
            0, weight.quant, weight.meta, fmt, n, k)


class HcUp(nn.Module):
    def __init__(self, weight: torch.Tensor, geo: Qwen4ExpGeometry, fmt: int | None = None) -> None:
        super().__init__()
        self.n, self.k = geo.hc_dim, geo.hc_lowrank
        if fmt is None:
            weight = weight.to(device="cuda", dtype=torch.bfloat16).contiguous()
        prepared, meta = ops.qwen4exp_hc_up_prepare(weight, geo.hc_count, geo.hidden, self.k, fmt)
        if fmt is None:
            self.w = prepared
        else:
            self.quant, self.meta, self.fmt = ops.flash_prepare_weight(
                2, prepared, meta, fmt, self.n, self.k)


class HyperMix(nn.Module):
    def __init__(self, gamma: torch.Tensor, down: Dense | KQuantDense, up: HcUp,
                 has_inject: bool, geo: Qwen4ExpGeometry,
                 inject_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma, self.down, self.up, self.has_inject = gamma, down, up, has_inject
        self.inject_weight = inject_weight
        self.n_hc, self.hidden, self.lowrank = geo.hc_count, geo.hidden, geo.hc_lowrank
        kq = isinstance(down, KQuantDense)
        self.w = ops.HcMixWeights(gamma, down.quant if kq else down.w,
                                  down.meta if kq else None, up.quant if kq else up.w,
                                  up.meta if kq else None, down.fmt if kq else 0, down.n,
                                  geo.hc_lowrank, geo.eps, up.fmt if kq else 0, inject_weight)

    def forward(self, ctx: ForwardContext, streams: torch.Tensor,
                xn: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        a, M, E, n_hc, lr = ctx.arena, streams.shape[0], self.hidden, self.n_hc, self.lowrank
        mixed,lo = a.new(M,E),a.new(M,self.down.n)
        with a.frame():
            ws = a.flat(ops.qwen4exp_hc_mix_ws_bytes(M, n_hc, E, lr), torch.uint8)
            ops.inference_hc(streams,self.gamma,self.down,self.up,lo,mixed,lr,ctx.eps,ws,xn,self.inject_weight)
        return mixed, lo[:, lr:lr + n_hc] if self.has_inject else None


class HcCombine(nn.Module):
    def forward(self, ctx: Qwen4ExpContext, streams: torch.Tensor, block: torch.Tensor,
                inject: torch.Tensor, gamma: torch.Tensor | None = None) -> None:
        if gamma is None or ctx.hc_xn is None:
            ops.qwen4exp_hc_combine(streams,block,inject,streams)
            return
        ops.qwen4exp_hc_combine_norm(streams,block,inject,streams,gamma,ctx.hc_xn,ctx.eps)
        ctx.xn_live = True


class HcHead(nn.Module):
    def __init__(self, mix: HyperMix) -> None:
        super().__init__()
        self.mix = mix

    def forward(self, ctx: ForwardContext, streams: torch.Tensor,
                xn: torch.Tensor | None = None) -> torch.Tensor:
        mixed, _ = self.mix(ctx, streams, xn)
        return mixed


class Ple(nn.Module):
    def __init__(self, key: Dense, value: Dense, norm_key: torch.Tensor,
                 norm_query: torch.Tensor, norm_conv: torch.Tensor, conv_w: torch.Tensor,
                 geo: Qwen4ExpGeometry) -> None:
        super().__init__()
        self.key, self.value = key, value
        self.norm_key, self.norm_query, self.norm_conv = norm_key, norm_query, norm_conv
        self.conv_w = conv_w
        self.n_hc, self.hidden = geo.hc_count, geo.hidden
        self.dilation = geo.ngram_size
        self.hist = (geo.ple_conv_k - 1) * geo.ngram_size
        self.state: torch.Tensor | None = None
        self.ckpt: torch.Tensor | None = None

    def forward(self, ctx: ForwardContext, streams: torch.Tensor) -> None:
        a, M, E, n_hc = ctx.arena, streams.shape[0], self.hidden, self.n_hc
        b, C = ctx.batch, n_hc * E
        if b.ple_ready is not None:
            torch.cuda.current_stream().wait_event(b.ple_ready)
            b.ple_ready = None
        with a.frame():
            prepared = getattr(ctx,'ple_prepared',None)
            emb = prepared if prepared is not None else ctx.ple_emb[:M]
            key_raw, value_raw = a.new(M, self.key.n), a.new(M, self.value.n)
            with a.frame():
                if getattr(ctx,'ple_fused',False):
                    ws=a.flat(ops.ple_project_workspace_bytes(M),torch.uint8)
                    ops.ple_project(emb,self.key.w,self.value.w,key_raw,value_raw,ws,M,
                                    prepared is not None)
                else:
                    ws = a.flat(ops.gemm_bf16_a_ws_bytes(M, self.key.k), torch.uint8)
                    ops.gemm_bf16_a2(emb, self.key.w, self.value.w, key_raw, value_raw, M,
                                     self.key.n, self.value.n, self.key.k, ws)
            key = a.new(M, n_hc, E)
            ops.qwen4exp_hc_norm(key_raw.view(M, n_hc, E), self.norm_key, key, ctx.eps)
            query = a.new(M, n_hc, E)
            ready = ctx.take_xn()
            if ready is None:
                ops.qwen4exp_hc_norm(streams, self.norm_query, query, ctx.eps)
            else:
                query = ready
            gated = a.new(M, n_hc, E)
            ops.qwen4exp_ple_gate(key, query, value_raw[:, :E].contiguous(), gated)
            normed = a.new(M, n_hc, E)
            ops.qwen4exp_hc_norm(gated, self.norm_conv, normed, ctx.eps)
            cu = b.cu_seqlens if b.is_prefill else None
            if b.ckpt_n:
                ops.qwen4exp_ple_state_checkpoint(normed.view(M, C), self.state, b.state_indices,
                                                  cu, ctx.ple_has_state, b.ckpt_at, b.ckpt_slots,
                                                  self.ckpt, self.dilation)
            ops.ple_step(ctx,normed.view(M,C),self.state,self.conv_w,streams.view(M,C),
                         gated.view(M,C),streams.view(M,C),self.dilation)


class QsaIndexer(nn.Module):
    def __init__(self, q_gamma: torch.Tensor, k_gamma: torch.Tensor,
                 geo: Qwen4ExpGeometry) -> None:
        super().__init__()
        self.q_gamma, self.k_gamma = q_gamma, k_gamma
        self.heads, self.dim = geo.index_n_heads, geo.index_head_dim
        self.ratio, self.budget = geo.index_ratio, geo.index_topk
        self.topk = geo.index_topk // geo.index_ratio
        self.scale = 1.0 / math.sqrt(float(geo.index_head_dim))
        self.pool: torch.Tensor | None = None
        self.carry: torch.Tensor | None = None
        self.carry_pos: torch.Tensor | None = None

    def forward(self, ctx: ForwardContext, qk: torch.Tensor, M: int) -> torch.Tensor:
        a, b, qs = ctx.arena, ctx.batch, ctx.qsa
        q = a.new(M, self.heads, self.dim)
        ops.qwen4exp_indexer_q(qk, self.q_gamma, ctx.cos[:M], ctx.sin[:M], q, ctx.eps)
        cu = b.cu_seqlens if b.is_prefill else ctx.qsa_cu_seqlens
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

    def select(self, ctx: ForwardContext, q: torch.Tensor, cells: torch.Tensor, n_comp: int,
               sel: torch.Tensor, cnt: torch.Tensor, scores: torch.Tensor, weights: torch.Tensor,
               comp: torch.Tensor, seq_of_row: torch.Tensor,
               table: torch.Tensor | None = None) -> None:
        ops.dsv4_indexer_scores(q, self.pool[:-1].view(-1, ctx.block_size // self.ratio, self.dim),
                                ctx.batch.block_tables if table is None else table, weights,
                                scores, comp, seq_of_row, cells, self.ratio, n_comp,
                                ctx.block_size)
        ops.dsv4_indexer_topk_mask(scores, None, cells, comp, seq_of_row, self.ratio, self.topk,
                                   sel, cnt)


class Qwen4ExpFullAttention(FullAttention):
    def __init__(self, qkv: object, qk_norm_rope: object, o_proj: object,
                 geo: Qwen4ExpGeometry, indexer: QsaIndexer) -> None:
        super().__init__(qkv, qk_norm_rope, o_proj, geo)
        self.hc: HyperMix | None = None
        self._lo: torch.Tensor | None = None
        self._input_mixed: ops.HcActivation | None = None
        self._post = None
        self.post_hc: ops.HcMixWeights | None = None
        self.indexer = indexer
        self.compact: tuple[torch.Tensor, torch.Tensor] | None = None
        self.compact_table: torch.Tensor | None = None
        self.plan: torch.Tensor | None = None
        self.plan_ws: torch.Tensor | None = None
        self.plan_slots = 0

    def forward(self, ctx: ForwardContext, streams: torch.Tensor, out: torch.Tensor,
                lo: torch.Tensor, mixed=None, next_mixed=None, next_lo=None) -> None:
        self._lo, self._input_mixed = lo,mixed
        self._post = (streams,next_mixed,next_lo) if next_mixed is not None else None
        try:
            super().forward(ctx,streams,out)
        finally:
            self._q_index = None
            self._lo = self._input_mixed = self._post = None

    def _output(self, ctx, attn_out, proj, out):
        if self._post is None:
            super()._output(ctx,attn_out,proj,out)
            return
        streams,mixed,lo = self._post
        with ctx.arena.frame():
            ws = ctx.arena.flat(ops.hc_output_project_workspace_bytes(ctx.M,self.post_hc,
                streams.shape[1],streams.shape[2],ctx.batch.is_prefill,ctx.kv_int8),torch.uint8)
            ops.hc_output_project(attn_out,proj,self.o_proj.w,self.o_proj.scale,streams,
                self._lo[:,self.hc.lowrank:self.hc.lowrank+self.hc.n_hc],self.post_hc,lo,mixed,
                out,ws,ctx.batch.is_prefill,ctx.kv_int8,ctx.hc_xn)

    def _project(self, ctx: ForwardContext, x: torch.Tensor, proj_buf: torch.Tensor,
                 norm: tuple, index_out: torch.Tensor | None, *,
                 query_rows: int | None = None) -> None:
        a = ctx.arena
        with a.frame():
            if self._input_mixed is not None:
                ws = a.flat(ops.qkv_proj_scratch_bytes(ctx.M),torch.uint8)
                qkv = self.qkv_proj
                ops.hc_mixed_qkv(self._input_mixed,qkv.w,qkv.scale,qkv.v,qkv.kv,ws,
                                 proj_buf,qkv.index,index_out)
                return
            if self.qkv_proj.split or self.qkv_proj.kv is not None or not self.qkv_proj.kquant:
                hc = self.hc
                mixed = a.new(ctx.M, hc.hidden)
                ws = a.flat(ops.qwen4exp_hc_mix_ws_bytes(
                    ctx.M, hc.n_hc, hc.hidden, hc.lowrank), torch.uint8)
                ops.inference_hc(x, hc.gamma, hc.down, hc.up, self._lo, mixed,
                                 hc.lowrank, ctx.eps, ws, ctx.take_xn(), hc.inject_weight)
                self.qkv_proj(ctx, mixed, proj_buf, norm, index_out)
                return
            ws = a.flat(ops.qwen4exp_hc_qkv_ws_bytes(ctx.M, self.hc.lowrank), torch.uint8)
            ops.qwen4exp_hc_qkv_proj_kquant(x, self.hc.w, self._lo, self.qkv_proj.w, ws, proj_buf,
                                            ctx.path, self.qkv_proj.index, index_out,
                                            ctx.take_xn(), query_rows=query_rows)

    def _index(self, ctx: ForwardContext, index_out: torch.Tensor) -> None:
        with span("qsa_index"):
            self._q_index = self.indexer(ctx, index_out, ctx.M)

    def _attend(self, ctx: ForwardContext, q: torch.Tensor, pools: tuple[torch.Tensor, ...],
                attn_out: torch.Tensor, proj: torch.Tensor) -> None:
        with span("qsa_attn"):
            ops.qsa_attention(ctx,self,q,self._q_index,pools,attn_out,proj)


class Qwen4ExpLinearAttention(GatedDeltaNet):
    def __init__(self, w: ops.LinearAttnWeights) -> None:
        super().__init__(w)
        self.hc: HyperMix | None = None
        self.post_hc: ops.HcMixWeights | None = None

    def forward(self, ctx: ForwardContext, streams: torch.Tensor, out: torch.Tensor,
                lo: torch.Tensor, mixed=None, next_mixed=None, next_lo=None) -> None:
        b, (conv, rec) = ctx.batch, self.state
        slots = b.state_indices if b.linear_start is None else b.linear_start
        retain = self.retain if b.roll_forward or b.linear_start is not None else None
        ckpt = ((b.ckpt_at, b.ckpt_slots, b.ckpt_n, *self.ckpt)
                if b.ckpt_n and self.ckpt is not None else None)
        with span("fused_linear_attn"), ctx.arena.frame():
            if next_mixed is not None:
                ws = ctx.arena.flat(ops.hc_linear_step_workspace_bytes(ctx.M,self.hc.w,self.post_hc,
                    streams.shape[1],streams.shape[2],mixed,ctx.path),torch.uint8)
                ops.hc_linear_step(streams,self.hc.w,lo,mixed,self.post_hc,next_lo,next_mixed,
                    ctx.hc_xn,self.w,b.cu_seqlens,b.has_state,slots,conv,rec,ws,out,
                    b.batch_size,ctx.path,b.num_accepted,ckpt,
                    retain,ctx.take_xn())
                return
            ws = ctx.arena.flat(ops.qwen4exp_hc_linear_ws_bytes(ctx.M,self.hc.lowrank),torch.uint8)
            ops.qwen4exp_hc_linear_attn(streams,self.hc.w,lo,self.w,b.cu_seqlens,b.has_state,
                slots,conv,rec,ws,out,b.batch_size,ctx.path,b.num_accepted,ckpt,
                retain,ctx.take_xn())



class Qwen4ExpDecoderLayer(DecoderLayerBase):
    def __init__(self, attn: nn.Module, mlp: FusedMoE, attn_hc: HyperMix, mlp_hc: HyperMix,
                 is_full: bool, layer_idx: int, ple: Ple | None = None) -> None:
        super().__init__(attn, mlp, is_full, layer_idx)
        self.attn_hc, self.mlp_hc, self.ple = attn_hc, mlp_hc, ple
        self.combine = HcCombine()
        self.next_norm: torch.Tensor | None = None
        self.next_mix: ops.HcMixWeights | None = None
        attn.hc,attn.post_hc = attn_hc,mlp_hc.w

    def forward(self, ctx: ForwardContext, streams: torch.Tensor, activation=None,
                lowrank=None, input_ready=False, selected=None) -> bool:
        a = ctx.arena
        if self.ple is not None:
            with span(f"L{self.layer_idx} ple"), a.frame():
                self.ple(ctx, streams)
        M,hc = streams.shape[0],self.attn_hc
        if activation is None:
            activation = ops.HcActivation(a.new(M, hc.hidden), ctx.path)
        # After attention reads its input, the post-attention mixer reuses the same storage for MoE.
        mixed = (self.mlp.hc_input(activation, M) if selected is None and ctx.batch.is_prefill
                 else activation.storage[:M])
        if lowrank is None:
            lowrank = a.new(M*max(hc.down.n,self.mlp_hc.down.n))
        lo = lowrank[:M*hc.down.n].view(M,hc.down.n)
        post_lo = lowrank[:M*self.mlp_hc.down.n].view(M,self.mlp_hc.down.n)
        blk = ctx.blk[:M]
        with span(self._attn_span), a.frame():
            self.attn(ctx,streams,blk,lo,activation if input_ready else None,mixed,post_lo)
        if selected is not None:
            # Attention commits KV and carry for all rows. Only accepted rows feed the next proposal.
            rows, destination = selected
            streams = ops.gather_rows(streams, rows, out=destination)
            mixed = ops.gather_rows(mixed, rows)
            post_lo = ops.gather_rows(post_lo, rows)
            blk = blk[:rows.numel()]
            ctx = replace(ctx, M=rows.numel(), residual=streams, blk=blk, hc_xn=None, xn_live=False)
        with span(self._mlp_span), a.frame():
            self.mlp(ctx,mixed,blk)
            inject = post_lo[:,self.mlp_hc.lowrank:self.mlp_hc.lowrank+self.mlp_hc.n_hc]
            if self.next_mix is not None:
                next_lo = lowrank[:M*self.next_mix.down_n].view(M,self.next_mix.down_n)
                ws = a.flat(ops.hc_combine_mix_workspace_bytes(M,self.next_mix,hc.n_hc,hc.hidden),torch.uint8)
                ops.hc_combine_mix(streams,blk,inject,self.next_mix,next_lo,activation,ws,ctx.hc_xn)
                ctx.xn_live = False
                return True
            self.combine(ctx,streams,blk,inject,self.next_norm)
        return False
