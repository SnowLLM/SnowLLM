# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import Dsv4Context
from ...trace import span
from .. import moe
from ..geometry import COFF, DeepSeekV4Geometry
from ..norm import RMSNormRows
from ..projection import Linear, pack_bf16
from .compression import RatioPlan, mask_stride
from .pools import Carry, Fp4Pool, IndexPool, LayerPools, Pool

if TYPE_CHECKING:
    from .vq_moe import VQMoE


ExpertWeight = ops.KQuantExpertWeight | ops.LowBitExpertWeight


def _ws(a: ops.Arena, dtype: st.dtype, rows: int, rows_cap: int, cols: int,
        cols_cap: int) -> st.Tensor:
    if rows > rows_cap or cols > cols_cap:
        raise ops.SnowLLMError(
            f"this walk wants a [{rows}, {cols}] scratch from a cache capped at "
            f"[{rows_cap}, {cols_cap}]: the cap is what the plan was traced against, and a plan "
            f"narrows downward only, so widening here would be served offsets packed for less")
    buf = a.flat(rows_cap * cols_cap, dtype)
    return buf[:rows * cols].view(rows, cols)


class NormProjection(nn.Module):
    def __init__(self, which: ops.Dsv4Proj, weight: st.Tensor, *, narrow: bool = False) -> None:
        super().__init__()
        self.which = which
        self.weight, self.n, self.k, self.rows = pack_bf16(weight)
        self.narrow = None
        if narrow and self.rows == ops.dsv4_narrow_proj_rows(which):
            self.narrow = ops.empty_shaped(weight.shape, st.bfloat16).copy_(weight)

    def forward(self, ctx: Dsv4Context, x: st.Tensor, eps: float) -> st.Tensor:
        arena, m = ctx.arena, x.shape[0]
        plan = ops.dsv4_projection_plan(m,ctx.decode_max_m,self.n,self.rows if self.narrow is not None else self.n)
        out = arena.new(m,plan.columns,dtype=plan.dtype)
        with arena.frame():
            ws = arena.flat(ops.dsv4_norm_proj_scratch_bytes(
                self.which, plan.scratch_rows, plan.path), st.uint8)
            ops.dsv4_norm_proj_bf16(self.which, arena.dense(x, st.bfloat16), None, eps, self.weight,
                                    self.narrow, out, ws, plan.path)
        return out[:m, :self.rows]


class Fan(NamedTuple):
    q_a: st.Tensor
    kv: st.Tensor
    comp: tuple[st.Tensor, st.Tensor] | None
    index_pair: tuple[st.Tensor, st.Tensor] | None
    proj: st.Tensor | None


class AttnFanout(nn.Module):
    def __init__(self, which: ops.Dsv4Proj, arm: ops.KQuantProjWeight, widths: tuple[int, ...],
                 q_a: Linear[ops.KQuantProjWeight], proj: NormProjection | None, gamma: st.Tensor, k: int,
                 eps: float) -> None:
        super().__init__()
        self.which, self.arm, self.k = which, arm, k
        self.gamma, self.eps = gamma, eps
        self.n = sum(widths)
        self.cuts = tuple(itertools.accumulate(widths))
        self.q_a, self.proj = q_a, proj

    def forward(self, ctx: Dsv4Context, x: st.Tensor) -> Fan:
        arena, m = ctx.arena, x.shape[0]
        plan = ops.dsv4_projection_plan(m,ctx.decode_max_m)
        wide = arena.new(m,self.n,dtype=plan.dtype)
        q_a = arena.new(m, self.q_a.n)
        proj = None
        if self.proj is not None:
            pplan = ops.dsv4_projection_plan(m,ctx.decode_max_m,self.proj.n,self.proj.rows)
            proj = arena.new(m,pplan.columns,dtype=pplan.dtype)
        with arena.frame():
            ws = arena.flat(ops.dsv4_attn_fanout_scratch_bytes(
                plan.scratch_rows, plan.path), st.uint8)
            ops.dsv4_attn_fanout(arena.dense(x, st.bfloat16), self.gamma, self.eps, self.which,
                                 self.arm, wide, self.q_a.weight, q_a,
                                 None if self.proj is None else self.proj.weight,
                                 None if self.proj is None else self.proj.narrow, proj, ws, plan.path)
        cut, live = self.cuts, wide[:m]
        return Fan(q_a[:m], live[:, :cut[0]],
                   (live[:, cut[0]:cut[1]], live[:, cut[1]:cut[2]]) if len(cut) > 2 else None,
                   (live[:, cut[2]:cut[3]], live[:, cut[3]:cut[4]]) if len(cut) > 4 else None,
                   None if proj is None or self.proj is None else proj[:m, :self.proj.rows])

    def kv(self, ctx: Dsv4Context, x: st.Tensor, gamma: st.Tensor,
           eps: float) -> st.Tensor:
        arena, m = ctx.arena, x.shape[0]
        plan = ops.dsv4_projection_plan(m,ctx.decode_max_m)
        out = arena.new(m,self.n,dtype=plan.dtype)
        with arena.frame():
            ws = arena.flat(ops.dsv4_norm_proj_kquant_scratch_bytes(
                self.which, plan.scratch_rows, plan.path), st.uint8)
            ops.dsv4_norm_proj_kquant(self.which, arena.dense(x, st.bfloat16), gamma, eps,
                                      self.arm, out, ws, plan.path)
        return out[:m, :self.cuts[0]]


class Rope(nn.Module):
    def __init__(self, geo: DeepSeekV4Geometry) -> None:
        super().__init__()
        dim, params = geo.qk_rope_head_dim, geo.rope
        plain = ops.rope_table(params["rope_theta"], dim, compute_dtype=st.float64)
        # Compressed layers use YaRN frequencies without its attention magnitude correction.
        compressed = ops.rope_table(
            geo.compress_rope_theta, dim, compute_dtype=st.float64, mscale=1.0,
            factor=params.get("factor", 1.0) if params.get("rope_type") == "yarn" else 1.0,
            original_context=params.get("original_max_position_embeddings"),
            beta_fast=params.get("beta_fast", 32.0), beta_slow=params.get("beta_slow", 1.0))
        self.plain = plain.to_device()
        self.compressed = compressed.to_device()

    def forward(self, ctx: Dsv4Context, positions: st.Tensor,
                compressed: bool) -> tuple[st.Tensor, st.Tensor]:
        table = self.compressed if compressed else self.plain
        return ops.dsv4_rope_cos_sin(positions, table.inv_freq, mscale=table.mscale, arena=ctx.arena)


class Compressor(nn.Module):
    def __init__(self, ape: st.Tensor | None, gamma: st.Tensor, head_dim: int,
                 ratio: int) -> None:
        super().__init__()
        self.ape, self.gamma = ape, gamma
        self.head_dim, self.ratio, self.coff = head_dim, ratio, COFF[ratio]

    def forward(self, ctx: Dsv4Context, carry: Carry, dest: "Pool | IndexPool | Fp4Pool | None",
                slots: st.Tensor, kv: st.Tensor, score: st.Tensor | None, plan: RatioPlan,
                rot: tuple[st.Tensor, st.Tensor] | None, fp8: int,
                out: st.Tensor | None = None) -> st.Tensor | None:
        if dest is None and out is None:
            rows = plan.cur_row.numel() if plan.n_new and plan.cur_row is not None else 0
            out = ctx.arena.new(rows, self.head_dim)
        with span("compressor"), ctx.arena.frame():
            projected = (kv,) if score is None else (kv, score)
            carried = (carry.kv,) if score is None else (carry.kv, carry.score)
            if plan.inplace:
                # Row copy converts BF16 projections directly into the FP32 carry.
                ops.copy_rows(carried, projected, dst_index=plan.new_dst, count=plan.n_rows)
                if plan.n_new:
                    assert ctx.cache is not None and plan.cur_row is not None
                    self.pool(ctx, carry.kv, None if score is None else carry.score,
                              plan.cur_row, plan.prev_row, ctx.eps,
                              plan.n_work_dev, rot, fp8, dest, slots, ctx.cache.block_size, out=out)
                return out
            if kv.dtype != st.float32:
                converted = tuple(ctx.arena.like(t, st.float32) for t in projected)
                ops.copy_rows(converted, projected)
                projected = converted
                kv = converted[0]
                score = None if score is None else converted[1]
            if plan.n_new:
                assert ctx.cache is not None and plan.cur_row is not None
                self.pool(ctx, carry.kv, None if score is None else carry.score,
                          plan.cur_row, plan.prev_row, ctx.eps,
                          plan.n_work_dev, rot, fp8, dest, slots, ctx.cache.block_size,
                          kv[:plan.n_rows], None if score is None else score[:plan.n_rows], plan.src_row,
                          out=out)
            if plan.keep_carry is not None:
                dst, src = plan.keep_carry
                ops.copy_rows(carried, carried, src_index=src, dst_index=dst)
            if plan.keep_new is not None:
                dst, src = plan.keep_new
                ops.copy_rows(carried, projected, src_index=src, dst_index=dst)
        return out

    def pool(self, ctx: Dsv4Context, kv: st.Tensor, score: st.Tensor | None,
             cur_row: st.Tensor, prev_row: st.Tensor | None, eps: float,
             n_work_dev: st.Tensor | None = None,
             rot: tuple[st.Tensor, st.Tensor] | None = None, n_rot: int = 0,
             dest: "Pool | IndexPool | Fp4Pool | None" = None,
             slots: st.Tensor | None = None, block_size: int = 0,
             kv_new: st.Tensor | None = None, score_new: st.Tensor | None = None,
             src_row: st.Tensor | None = None,
             out: st.Tensor | None = None) -> st.Tensor | None:
        packed = isinstance(dest, Fp4Pool)
        direct = dest if dest is not None and not packed else None
        out = None if direct is not None else (ctx.arena.new(cur_row.numel(), self.head_dim) if out is None else out)
        cos, sin = rot if rot is not None else (None, None)
        ops.dsv4_compressor_pool(kv, score, self.ape, self.gamma, out, cur_row, prev_row,
                                 self.coff, self.ratio, eps, block_size, n_work_dev,
                                 None if packed else cos, None if packed else sin,
                                 0 if packed else n_rot, direct.k if direct is not None else None,
                                 slots if direct is not None else None, direct is not None and direct.paged,
                                 kv_new, score_new, src_row)
        if packed:
            assert out is not None and slots is not None
            dest.write(out, slots, count=n_work_dev, cos=cos, sin=sin)
        return out


class Indexer(nn.Module):
    def __init__(self, wq_b: Linear[ops.KQuantProjWeight], compressor: Compressor,
                 n_heads: int, head_dim: int, topk: int) -> None:
        super().__init__()
        self.wq_b, self.compressor = wq_b, compressor
        self.n_heads, self.head_dim, self.topk = n_heads, head_dim, topk
        self.scale = 1.0 / math.sqrt(float(head_dim) * float(n_heads))

    def buffers(self, ctx: Dsv4Context, plan: RatioPlan,
                t: int) -> tuple[st.Tensor, st.Tensor, st.Tensor]:
        mask = _ws(ctx.arena, st.int8, t, t, plan.stride, plan.stride_cap)
        sel_stride = mask_stride(self.topk)
        sel = _ws(ctx.arena, st.int32, t, t, sel_stride, sel_stride)
        return mask, sel, _ws(ctx.arena, st.int32, t, t, 1, 1).view(t)

    def forward(self, ctx: Dsv4Context, lp: LayerPools, weights: st.Tensor,
                iq: st.Tensor, plan: RatioPlan, ratio: int, mask: st.Tensor,
                sel: st.Tensor, cnt: st.Tensor, rot: tuple[st.Tensor, st.Tensor]) -> None:
        b = ctx.batch
        t = iq.shape[0]
        with span("indexer"), ctx.arena.frame():
            ops.dsv4_rope_tail(iq, *rot)
            scores = ctx.arena.flat(ops.indexer_select_scratch_bytes(t,plan.stride_cap),st.uint8)
            assert lp.index_k is not None and ctx.cache is not None
            ops.indexer_select(iq,lp.index_k.k,plan.table,weights,plan.comp_lens,
                               b.seq_of_row,b.positions,ratio,plan.max_n_comp,self.topk,
                               mask,sel,cnt,scores,plan.stride,ctx.cache.block_size)


class Attention(nn.Module):
    def store_kv(self, ctx: Dsv4Context, raw: st.Tensor, cos: st.Tensor, sin: st.Tensor, dest: Pool,
                 slots: st.Tensor) -> None:
        ops.latent_norm_store(raw,self.kv_norm.gamma,dest.k,slots,cos,sin,
                              mode=1,eps=ctx.eps)

    def __init__(self, fanout: AttnFanout, q_norm: RMSNormRows, wq_b: Linear[ops.KQuantProjWeight],
                 kv_norm: RMSNormRows, wo_a: list[Linear],
                 wo_b: Linear, sinks: st.Tensor, ratio: int,
                 geo: DeepSeekV4Geometry, rope: Rope,
                 compressor: Compressor | None = None,
                 indexer: Indexer | None = None) -> None:
        super().__init__()
        self.fanout, self.q_norm, self.wq_b = fanout, q_norm, wq_b
        self.kv_norm = kv_norm
        self.wo_a, self.wo_b, self.sinks = wo_a, wo_b, sinks
        self.ratio, self.compressor, self.indexer = ratio, compressor, indexer
        self.rope = rope
        self.q_shape = (geo.num_heads, geo.head_size)
        self.kv_dim, self.rope_dim = geo.kv_dim, geo.qk_rope_head_dim
        self.hidden, self.window = geo.hidden, geo.sliding_window
        self.eps = geo.eps
        self.kq_scale = 1.0 / math.sqrt(geo.head_size)

    def forward(self, ctx: Dsv4Context, lp: LayerPools,
                cur: st.Tensor, rot: tuple[st.Tensor, st.Tensor]) -> st.Tensor:
        b = ctx.batch
        t = cur.shape[0]
        cos, sin = rot
        plan = None
        if self.ratio:
            assert b.plans is not None
            plan = b.plans[self.ratio]
        projection = ops.dsv4_projection_plan(t,ctx.decode_max_m)
        rows = t
        index = None
        if plan is not None and plan.max_n_comp and plan.mask is None:
            assert self.indexer is not None
            index = self.indexer

        folded = ctx.arena.new(rows, self.hidden)
        with ctx.arena.frame():
            qn = ctx.arena.new(rows, *self.q_shape)
            mask = plan.mask if plan is not None and plan.max_n_comp else None
            sel = cnt = None
            if index is not None:
                assert plan is not None
                mask, sel, cnt = index.buffers(ctx, plan, t)
            with ctx.arena.frame():
                iq = ctx.arena.new(rows, index.n_heads, index.head_dim) if index is not None else None
                iw = (None if self.indexer is None
                      else ctx.arena.new(t, self.indexer.n_heads, dtype=st.float32))
                with span("fanout"), ctx.arena.frame():
                    fan = self.fanout(ctx, cur)
                    with span("q_proj"):
                        self._q_proj(ctx, fan.q_a, qn, iq, projection)
                    with span("kv_proj"):
                        self.store_kv(ctx,fan.kv,cos,sin,lp.raw,b.slot_mapping)
                    if plan is not None:
                        self._compress(ctx, lp, fan, plan)
                    if iw is not None:
                        assert self.indexer is not None and fan.proj is not None
                        ops.dsv4_indexer_weights(fan.proj, out=iw, scale=self.indexer.scale)
                    del fan
                q = qn[:t]
                ops.latent_norm_store(q,None,q,cos=cos,sin=sin,
                                      mode=2,heads=q.shape[1],eps=self.eps)
                if index is not None:
                    assert iq is not None and iw is not None and plan is not None
                    assert mask is not None and sel is not None and cnt is not None
                    index(ctx, lp, iw, iq[:t], plan, self.ratio, mask, sel, cnt, rot)

            with span("mla_attn"):
                assert ctx.cache is not None
                comp = visible = None
                if mask is not None:
                    assert lp.comp is not None and plan is not None
                    comp, visible = lp.comp, plan
                out = ops.dsv4_attention(q, lp.raw.k, cu=b.cu_seqlens, table=b.block_tables,
                    lens=b.seq_lens, qmap=b.q_block_map, q_blocks=b.total_q_blocks,
                    scale=self.kq_scale, sinks=self.sinks, window=self.window,
                    page=ctx.cache.block_size, arena=ctx.arena, block_q=b.block_q,
                    comp_k=comp.k if comp is not None else None,
                    comp_table=visible.table if visible is not None else None,
                    comp_lens=visible.comp_lens if visible is not None else None,
                    mask=mask,selection=sel,counts=cnt)

            with span("o_proj"):
                self._o_proj(ctx, out, cos, sin, folded, projection)
        return folded[:t]

    def _q_proj(self, ctx: Dsv4Context, q_a: st.Tensor, qn: st.Tensor,
                iq: st.Tensor | None, plan: ops.Dsv4ProjectionPlan) -> None:
        m = plan.scratch_rows
        with ctx.arena.frame():
            ws = ctx.arena.flat(ops.dsv4_q_proj_scratch_bytes(m, plan.path), st.uint8)
            ops.dsv4_q_proj_kquant(ctx.arena.dense(q_a, st.bfloat16), self.q_norm.gamma,
                                   self.eps, self.wq_b.weight, qn,
                                   None if iq is None or self.indexer is None else self.indexer.wq_b.weight,
                                   iq, ws, plan.path)

    def _o_proj(self, ctx: Dsv4Context, out: st.Tensor, cos: st.Tensor, sin: st.Tensor,
                folded: st.Tensor, plan: ops.Dsv4ProjectionPlan) -> None:
        t = out.shape[0]
        m = plan.scratch_rows
        with ctx.arena.frame():
            ws = ctx.arena.flat(ops.dsv4_o_proj_scratch_bytes(m, plan.path), st.uint8)
            ops.dsv4_o_proj(out.reshape(t, -1), cos, sin, [p.weight for p in self.wo_a],
                            self.wo_b.weight, out=folded, scratch=ws, path=plan.path)

    def _compress(self, ctx: Dsv4Context, lp: LayerPools, fan: Fan, plan: RatioPlan) -> None:
        assert self.compressor is not None and fan.comp is not None and lp.carry is not None
        rot = self.rope(ctx, plan.positions, True) if plan.n_new and plan.positions is not None else None
        self.compressor(ctx, lp.carry, lp.comp, plan.out_slots, *fan.comp, plan, rot,
                        fp8=self.rope_dim)
        if self.indexer is not None:
            assert lp.index_carry is not None and fan.index_pair is not None
            self.indexer.compressor(ctx, lp.index_carry, lp.index_k, plan.out_slots, *fan.index_pair,
                                    plan, rot, fp8=0)


class MoE(moe.StandardMoE["moe.ExpertCache"]):
    vision_router: st.Tensor

    def __init__(self, router_w: st.Tensor, gate_up: ExpertWeight, down: ExpertWeight,
                 shared_gate_up: ops.KQuantExpertWeight, shared_down: ops.KQuantExpertWeight, norm: RMSNormRows,
                 geo: DeepSeekV4Geometry, tid2eid: st.Tensor | None = None) -> None:
        super().__init__(router_w, gate_up, down, shared_gate_up, shared_down)
        self.norm, self.tid2eid, self.hidden = norm, tid2eid, geo.hidden

    def forward(self, ctx: Dsv4Context, folded: st.Tensor) -> st.Tensor:
        cur = self.norm(ctx, folded)
        t = cur.shape[0]
        out = ctx.arena.new(t, self.hidden)
        with span("moe"), ctx.arena.frame():
            runs = getattr(ctx, "modality_runs", ()) or ((0, t, False),)
            need = max(self.backend.workspace_bytes(hi - lo) for lo, hi, _ in runs)
            ws = ctx.arena.flat(need, st.uint8)
            for lo, hi, image in runs:
                router = self.vision_router if image else self.router_w
                ids = ctx.batch.input_ids
                self.backend.forward(cur[lo:hi], router, self.shared_gate_up, self.shared_down,
                                     out[lo:hi], ws, None if ids is None else ids[lo:hi], self.tid2eid)
        return out


class HyperMix(nn.Module):
    def __init__(self, fn: NormProjection, scale: st.Tensor,
                 base: st.Tensor, hc: int,
                 iters: int, eps: float) -> None:
        super().__init__()
        self.fn, self.scale, self.base = fn, scale, base
        self.hc, self.iters, self.eps = hc, iters, eps
        self.mix_n = (2 + hc) * hc

    def forward(self, ctx: Dsv4Context,
                streams: st.Tensor) -> tuple[st.Tensor, st.Tensor, st.Tensor]:
        t, hc, e = streams.shape
        a = ctx.arena
        flat = streams.reshape(t, hc * e)
        split = a.new(t, self.mix_n, dtype=st.float32)
        with span("hc_mix"), a.frame():
            ops.dsv4_hc_split_sinkhorn(self.fn(ctx, flat, ctx.eps), self.scale, self.base,
                                       out=split, n_hc=hc, iters=self.iters, eps=self.eps)
        folded = ops.dsv4_hc_weighted_sum(streams, split[:, :hc], arena=a)
        return folded, split[:, hc:2 * hc], split[:, 2 * hc:]


class Layer(nn.Module):
    def __init__(self, attn: Attention, moe: MoE | VQMoE, hc_attn: HyperMix, hc_ffn: HyperMix,
                 layer_idx: int = 0) -> None:
        super().__init__()
        self.attn, self.moe = attn, moe
        self.hc_attn, self.hc_ffn = hc_attn, hc_ffn
        self._attn_span = f"L{layer_idx} attn"
        self._moe_span = f"L{layer_idx} moe"

    def forward(self, ctx: Dsv4Context, lp: LayerPools, streams: st.Tensor,
                spare: st.Tensor, rot: tuple[st.Tensor, st.Tensor]) -> st.Tensor:
        attended = self._sublayer(ctx, streams, self.hc_attn,
                                  lambda cur: self.attn(ctx, lp, cur, rot), self._attn_span, out=spare)
        return self._sublayer(ctx, attended, self.hc_ffn,
                              lambda cur: self.moe(ctx, cur), self._moe_span, out=streams)

    def _sublayer(self, ctx: Dsv4Context, residual: st.Tensor, hc: HyperMix,
                  body: Callable[[st.Tensor], st.Tensor], name: str, *, out: st.Tensor) -> st.Tensor:
        with span(name), ctx.arena.frame():
            folded, post, comb = hc(ctx, residual)
            return ops.dsv4_hc_expand(body(folded), residual, post, comb, out=out)


class HCHead(nn.Module):
    def __init__(self, geo: DeepSeekV4Geometry, norm: RMSNormRows, fn: NormProjection,
                 scale: st.Tensor, base: st.Tensor) -> None:
        super().__init__()
        self.norm, self.fn = norm, fn
        self.scale, self.base = scale, base
        self.hc_mult, self.hidden = geo.hc_mult, geo.hidden
        self.eps, self.hc_eps = geo.eps, geo.hc_eps

    def forward(self, ctx: Dsv4Context, streams: st.Tensor,
                pre_head: st.Tensor | None = None) -> st.Tensor:
        t = streams.shape[0]
        flat = streams.reshape(t, self.hc_mult * self.hidden)
        out = ctx.arena.new(t, self.hidden)
        with span("hc_head"), ctx.arena.frame():
            mixes = self.fn(ctx, flat, self.eps)
            pre = ops.dsv4_hc_gate(mixes[:, :self.hc_mult], self.scale, self.base,
                                   eps=self.hc_eps, arena=ctx.arena)
            folded = ops.dsv4_hc_weighted_sum(streams, pre, arena=ctx.arena)
            if pre_head is not None:
                ops.copy_tensor(pre_head[:t], folded)
            return self.norm(ctx, folded, out=out)
