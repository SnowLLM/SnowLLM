# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ...engine.forward_context import Batch, Qwen4ExpContext
    from .mtp import Qwen4ExpMTP

import math
import os
from contextlib import contextmanager
from dataclasses import replace

from snowllm import ops, snow
from snowllm import tensor as st
from snowllm._capi import lib
from snowllm.engine.forward_context import QsaStep

from .layers import HcAttention, Qwen4ExpFullAttention

PLAN = ('mtp-tail',)
PREFILL_SUFFIX = ('mtp-tail-suffix',)
_planning = False


def supported_rows(model: Qwen4ExpMTP | None, batch_size: int, kv_int8: bool) -> int:
    if model is None or not model.layer.is_full or model.layer.ple is not None:
        return 0
    return lib.snowllm_mtp_tail_rows(batch_size, kv_int8)


def enabled(model: Qwen4ExpMTP, batch: Batch, rows: int, kv_int8: bool) -> bool:
    return (batch.is_prefill and batch.last_row is not None
            and batch.last_row.numel() == 1 and rows > 0
            and rows == supported_rows(model, batch.batch_size, kv_int8)
            and batch.host_cu_seqlens == [0, rows]
            and (batch.host_seq_lens == [rows] if batch.need_logits else
                 batch.greedy_draft and not ops.planning() and not _planning)
            and (_planning or os.environ.get('SNOWLLM_MTP_PREFILL_TAIL', '1') != '0'))


@contextmanager
def planning() -> Iterator[None]:
    global _planning
    previous,_planning = _planning,True
    try:
        yield
    finally:
        _planning = previous


def suffix_rows(batch_size: int, kv_int8: bool, kv_format: int) -> int:
    query = getattr(lib, 'snowllm_mtp_prefill_suffix_rows', None)
    return query(batch_size, kv_int8, kv_format) if query is not None else 0


def use_suffix(model: Qwen4ExpMTP, b: Batch, rows: int, kv_int8: bool, kv_format: int) -> bool:
    return (b.is_prefill and b.need_logits and b.greedy_draft and b.last_row is not None
            and b.last_row.numel() == 1 and rows > 0 and b.host_cu_seqlens == [0, rows]
            and b.host_seq_lens is not None and len(b.host_seq_lens) == 1
            and b.host_seq_lens[0] > rows and suffix_rows(b.batch_size, kv_int8, kv_format) > 0
            and rows == supported_rows(model, b.batch_size, kv_int8)
            and (_planning or not ops.planning() and
                 os.environ.get('SNOWLLM_MTP_PREFILL_TAIL', '1') != '0'))


def _finish_suffix(model: Qwen4ExpMTP, ctx: Qwen4ExpContext, streams: st.Tensor, lo: st.Tensor,
                   proj_tail: st.Tensor, q: st.Tensor, index_q: st.Tensor, at: int) -> tuple[st.Tensor, st.Tensor]:
    layer, a, b = model.layer, ctx.arena, ctx.batch
    attn = cast(Qwen4ExpFullAttention, layer.attn)
    assert attn.kv is not None and b.last_row is not None
    assert ctx.qsa_lens is not None and ctx.qsa is not None
    n = ctx.M - at
    # Preserve the original QSA job boundaries and absolute cache positions.
    jobs = [(start - at, *job) for start, *job in ctx.qsa_lens if start >= at]
    blocks = sum(job[6] for job in jobs)
    cu, = ops.metadata_ranges([(st.int32, [(0, n, 2)])])
    qmap = b.q_block_map[:blocks] if b.q_block_map is not None else None
    qb = replace(b, num_tokens=n, cu_seqlens=cu, q_block_map=qmap, total_q_blocks=blocks,
                 host_cu_seqlens=[0, n], input_ids=b.input_ids[at:], slot_mapping=b.slot_mapping[at:],
                 positions=b.positions[:, at:], last_row=None)
    meta = ctx.qsa._replace(weights=ctx.qsa.weights[at:], cells=ctx.qsa.cells[at:])
    tail = streams[at:]
    job_row = ctx.qsa_job_row[at:] if ctx.qsa_job_row is not None else None
    tc = replace(ctx, M=n, batch=qb, qsa=meta, qsa_lens=jobs, qsa_job_row=job_row,
                 qsa_jobs=ops.qsa_job_descriptors(jobs))
    mixed = a.new(n, ctx.geo.hidden)
    post_lo = a.new(n, layer.mlp_hc.down.n)
    extra = HcAttention(tail, lo[at:], next_mixed=mixed, next_lo=post_lo)
    attn_out = attn._attend(tc, q[at:], attn.kv, proj=proj_tail, index_q=index_q[at:])
    block = attn._output(tc, attn_out, proj_tail, extra=extra)
    block = layer.mlp(tc, mixed, out=block)
    inject = post_lo[:, layer.mlp_hc.lowrank:layer.mlp_hc.lowrank + ctx.geo.hc_count]
    layer.combine(tc, tail, block, inject, layer.next_norm)
    folded = ops.gather_rows(streams, b.last_row)
    return folded, model.head_fold(ctx, folded)


def tail_prefill(model: Qwen4ExpMTP, ctx: Qwen4ExpContext, streams: st.Tensor,
                 rope: tuple[st.Tensor, st.Tensor]) -> tuple[st.Tensor, st.Tensor] | tuple[None, None]:
    if ctx.plan_key == PREFILL_SUFFIX:
        return _tail_prefill(model, ctx, streams, rope, True)
    return snow.cond(ctx.batch.need_logits,
                     lambda: _tail_prefill(model, ctx, streams, rope, True),
                     lambda: _tail_prefill(model, ctx, streams, rope, False))


def _tail_prefill(model: Qwen4ExpMTP, ctx: Qwen4ExpContext, streams: st.Tensor, rope: tuple[st.Tensor, st.Tensor],
                  need_logits: bool) -> tuple[st.Tensor, st.Tensor] | tuple[None, None]:
    a, b, M = ctx.arena, ctx.batch, ctx.M
    layer, attn = model.layer, cast(Qwen4ExpFullAttention, model.layer.attn)
    assert attn.kv is not None
    B, E, H = b.batch_size, ctx.geo.hidden, ctx.geo.hc_count
    lo = a.new(M, layer.attn_hc.down.n)
    proj_buf = a.new(M, attn.qkv_proj_n)
    proj, k_proj, v, _ = attn._blocks(ctx, proj_buf)
    index_out = a.new(M, attn.qkv_proj.index_n)
    projection_live = True
    try:
        n = B if need_logits else 0
        if ctx.plan_key == PREFILL_SUFFIX:
            n = suffix_rows(B, ctx.kv_int8, ctx.qsa_format)
        attn._project(ctx, streams, proj_buf, index_out=index_out, extra=HcAttention(streams, lo), query_rows=n)
        index_q = attn._index(ctx, index_out, rope=rope)
        q = ops.qk_norm_rope_cache(
            proj, attn.qk_norm_rope.q_gamma, attn.qk_norm_rope.k_gamma, *rope,
            v=v, k_cache=attn.kv[0], v_cache=attn.kv[1], slots=b.slot_mapping,
            eps=ctx.eps, block_size=ctx.block_size, k_proj=k_proj, qsa_format=ctx.qsa_format, arena=a)
        # Intermediate chunks only publish the KV and indexer state written above.
        if not need_logits:
            return None, None
        if ctx.plan_key == PREFILL_SUFFIX:
            at = M - n
            ids, = ops.metadata_ranges([(st.int32, [(at, 1, n)])])
            proj_tail = ops.attention_projection_rows(proj, ids)
            projection_live = False
            assert proj_tail is not None
            return _finish_suffix(model, ctx, streams, lo, proj_tail, q, index_q, at)
        last = b.last_row
        assert last is not None
        tail_pos = a.new(3, B, dtype=st.int64)
        for axis in range(3):
            ops.copy_rows(tail_pos[axis].view(B, 1), b.positions[axis].view(M, 1), src_index=last)
        seq, cu = ops.metadata_ranges([
            (st.int32, [(0, 1, B)]), (st.int32, [(0, 1, B + 1)])])
        tail_b = replace(b, input_ids=ops.gather_rows(b.input_ids, last),
            positions=tail_pos, slot_mapping=ops.gather_rows(b.slot_mapping, last),
            is_prefill=False, num_tokens=B, last_row=None, cu_seqlens=cu,
            num_accepted=None, chunk_decode=False, varlen_decode=False,
            roll_forward=False, q_block_map=None, total_q_blocks=0,
            ckpt_at=None, ckpt_slots=None, ckpt_n=0, embeds=None, embed_rows=None,
            host_ids=None, host_cu_seqlens=list(range(B + 1)), prev_ids=None)
        qsa = QsaStep(*ops.qsa_metadata(tail_b.state_indices, tail_pos, tail_b.seq_lens, B,
            ctx.geo.index_ratio, ctx.geo.index_n_heads,
            1.0 / math.sqrt(float(ctx.geo.index_head_dim)), False, a,
            max_prefill_seqs=ctx.max_prefill_seqs))
        tail_streams = ops.gather_rows(streams, last)
        mixed = a.new(B, E)
        post_lo = a.new(B, layer.mlp_hc.down.n)
        tail_ctx = replace(ctx, batch=tail_b, M=B, path=ops.Path.DECODE, qsa=qsa,
            qsa_seq_of_row=seq, qsa_cu_seqlens=cu, qsa_lens=None, qsa_jobs=None, qsa_job_row=None)
        q_tail = ops.gather_rows(q, last)
        index_tail = ops.gather_rows(index_q, last)
        proj_tail = ops.attention_projection_rows(proj, last)
        projection_live = False
        assert proj_tail is not None
        lo_tail = ops.gather_rows(lo, last)
        if tail_ctx.decode_plan is not None:
            ops.paged_attn_decode_plan(tail_b.seq_lens, tail_ctx.decode_plan,
                                       tail_ctx.num_slots, tail_ctx.block_size)
        extra = HcAttention(tail_streams, lo_tail, next_mixed=mixed, next_lo=post_lo)
        attn_out = attn._attend(tail_ctx, q_tail, attn.kv, proj=proj_tail, index_q=index_tail)
        block = attn._output(tail_ctx, attn_out, proj_tail, extra=extra)
        block = layer.mlp(tail_ctx, mixed, out=block)
        inject = post_lo[:, layer.mlp_hc.lowrank:layer.mlp_hc.lowrank + H]
        tail_streams, xn = layer.combine(tail_ctx, tail_streams, block, inject, layer.next_norm)
        return tail_streams, model.head_fold(tail_ctx, tail_streams, xn)
    finally:
        if projection_live:
            ops.attention_projection_rows(proj)
