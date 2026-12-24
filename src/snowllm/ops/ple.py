# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from .operation import operator, geometry_cache, workspace_capacity
import ctypes

from .allocation import empty
from .trace import tracing
import torch

from .._capi import SnowLLMError, check, lib
from ._common import _chk, _chk_dense, _chk_rows, _p, _stream
from .attention_full import _PagedAttentionStep


def ple_iq4nl_available():
    return hasattr(lib, 'snowllm_ple_iq4nl_to_bf16')


@operator
def ple_iq4nl_to_bf16(raw, out):
    _chk(raw, 'PLE IQ4_NL input', torch.uint8, out.numel() // 32 * 18)
    _chk(out, 'PLE BF16 output', torch.bfloat16)
    check(lib.snowllm_ple_iq4nl_to_bf16(_p(raw), raw.nbytes, _p(out), out.numel(), _stream()),
          'ple_iq4nl_to_bf16')


@operator
def qwen4exp_ple_gate(key: torch.Tensor, query: torch.Tensor, value: torch.Tensor,
                      gated: torch.Tensor, gate: torch.Tensor | None = None) -> None:
    T, n_hc, E = key.shape
    _chk(key, "key", torch.bfloat16, T, n_hc, E)
    _chk(query, "query", torch.bfloat16, T, n_hc, E)
    _chk(value, "value", torch.bfloat16, T, E)
    _chk(gated, "gated", torch.bfloat16, T, n_hc, E)
    if gate is not None:
        _chk(gate, "gate", torch.float32, T, n_hc)
    check(lib.snowllm_qwen4exp_ple_gate(_p(key), _p(query), _p(value), _p(gate), _p(gated), T,
                                        n_hc, E, _stream()), "qwen4exp_ple_gate")


@operator
def qwen4exp_ple_conv(x: torch.Tensor, state: torch.Tensor, state_indices: torch.Tensor,
                      cu_seqlens: torch.Tensor | None, has_state: torch.Tensor | None,
                      w: torch.Tensor, hidden: torch.Tensor, gated: torch.Tensor,
                      out: torch.Tensor, dilation: int) -> None:
    M, C = x.shape
    kernel = w.shape[1]
    B = state_indices.numel()
    _chk(x, "x", torch.bfloat16, M, C)
    _chk(state, "state", torch.bfloat16, state.shape[0], (kernel - 1) * dilation, C)
    _chk(state_indices, "state_indices", torch.int32, B)
    if cu_seqlens is not None:
        _chk(cu_seqlens, "cu_seqlens", torch.int32, B + 1)
    if has_state is not None:
        _chk(has_state, "has_state", torch.int32, B)
    _chk(w, "w", torch.float32, C, kernel)
    _chk(hidden, "hidden", torch.bfloat16, M, C)
    _chk(gated, "gated", torch.bfloat16, M, C)
    _chk(out, "out", torch.bfloat16, M, C)
    check(lib.snowllm_qwen4exp_ple_conv(_p(x), _p(state), _p(state_indices), _p(cu_seqlens),
                                        _p(has_state), _p(w), _p(hidden), _p(gated), _p(out), B, M,
                                        C, kernel, dilation, _stream()), "qwen4exp_ple_conv")


@operator
def qwen4exp_ple_state_checkpoint(x: torch.Tensor, state: torch.Tensor,
                                  state_indices: torch.Tensor, cu_seqlens: torch.Tensor | None,
                                  has_state: torch.Tensor | None, ckpt_at: torch.Tensor,
                                  ckpt_slots: torch.Tensor, ckpt: torch.Tensor,
                                  dilation: int) -> None:
    B, ckpt_max = ckpt_at.shape
    kernel = state.shape[1] // dilation + 1
    C = x.shape[1]
    _chk(x, "x", torch.bfloat16, x.shape[0], C)
    _chk(state, "state", torch.bfloat16, state.shape[0], (kernel - 1) * dilation, C)
    _chk(state_indices, "state_indices", torch.int32, B)
    _chk(ckpt_at, "ckpt_at", torch.int32, B, ckpt_max)
    _chk(ckpt_slots, "ckpt_slots", torch.int32, B, ckpt_max)
    _chk(ckpt, "ckpt", torch.bfloat16, ckpt.shape[0], (kernel - 1) * dilation, C)
    check(lib.snowllm_qwen4exp_ple_state_checkpoint(
        _p(x), _p(state), _p(state_indices), _p(cu_seqlens), _p(has_state), _p(ckpt_at),
        _p(ckpt_slots), ckpt_max, _p(ckpt), B, C, kernel, dilation, _stream()),
        "qwen4exp_ple_state_checkpoint")


@operator
def qwen4exp_indexer_pool_norm(raw: torch.Tensor, gamma: torch.Tensor, out: torch.Tensor,
                               ratio: int, eps: float) -> None:
    n_blocks, D = out.shape
    _chk(raw, "raw", torch.bfloat16, n_blocks * ratio, D)
    _chk(gamma, "gamma", torch.bfloat16, D)
    _chk(out, "out", torch.bfloat16, n_blocks, D)
    check(lib.snowllm_qwen4exp_indexer_pool_norm(_p(raw), _p(gamma), _p(out), n_blocks, D, ratio,
                                                 eps, _stream()), "qwen4exp_indexer_pool_norm")


@operator
def qwen4exp_indexer_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    M, heads = (x.shape[0], x.shape[1]) if x.dim() == 3 else (x.shape[0], 1)
    _chk(cos, "cos", torch.float32, M, cos.shape[1])
    _chk(sin, "sin", torch.float32, M, sin.shape[1])
    check(lib.snowllm_qwen4exp_indexer_rope(_p(x), _p(cos), _p(sin), M, heads, _stream()),
          "qwen4exp_indexer_rope")


@operator
def qwen4exp_qsa_gather(k_cache: torch.Tensor, v_cache: torch.Tensor,
                        block_tables: torch.Tensor, sel: torch.Tensor, sel_cnt: torch.Tensor,
                        positions: torch.Tensor, seq_of_row: torch.Tensor, out_k: torch.Tensor,
                        out_v: torch.Tensor, out_len: torch.Tensor, pages_per_row: int,
                        ratio: int, topk: int, block_size: int) -> None:
    rows, sel_stride = sel.shape
    B, max_blocks = block_tables.shape
    _chk(block_tables, "block_tables", torch.int32, B, max_blocks)
    _chk(sel, "sel", torch.int32, rows, sel_stride)
    _chk(sel_cnt, "sel_cnt", torch.int32, rows)
    _chk(positions, "positions", torch.int64, rows)
    _chk(seq_of_row, "seq_of_row", torch.int32, rows)
    _chk(out_len, "out_len", torch.int32, rows)
    check(lib.snowllm_qwen4exp_qsa_gather(
        _p(k_cache), _p(v_cache), _p(block_tables), _p(sel), _p(sel_cnt), _p(positions),
        _p(seq_of_row), _p(out_k), _p(out_v), _p(out_len), rows, sel_stride, pages_per_row,
        max_blocks, ratio, topk, block_size, _stream()), "qwen4exp_qsa_gather")


@geometry_cache
def _qsa_produce_workspace_bytes(batch, width, ratio):
    return workspace_capacity('qwen4exp_qsa_produce_workspace_bytes', batch,
                              lib.snowllm_qwen4exp_qsa_produce_workspace_bytes, width, ratio)


@operator
def qwen4exp_qsa_produce(k_raw: torch.Tensor, carry: torch.Tensor, carry_pos: torch.Tensor,
                         resume_slots: torch.Tensor, snap_slots: torch.Tensor,
                         cu_seqlens: torch.Tensor, seq_lens: torch.Tensor, positions: torch.Tensor,
                         slot_mapping: torch.Tensor, gamma: torch.Tensor, inv_freq: torch.Tensor,
                         pool: torch.Tensor, ratio: int, eps: float,
                         mscale: torch.Tensor | None = None) -> None:
    M, D = k_raw.shape
    B = resume_slots.numel()
    n_snap = snap_slots.numel() // B
    _chk_rows(k_raw, "k_raw", torch.bfloat16)
    _chk(carry, "carry", torch.bfloat16, carry.shape[0], ratio - 1, D)
    _chk(carry_pos, "carry_pos", torch.int64, carry.shape[0], ratio - 1, 3)
    _chk(resume_slots, "resume_slots", torch.int32, B)
    _chk(snap_slots, "snap_slots", torch.int32, B * n_snap)
    _chk(cu_seqlens, "cu_seqlens", torch.int32, B + 1)
    _chk(seq_lens, "seq_lens", torch.int32, B)
    _chk(positions, "positions", torch.int64, 3, M)
    _chk_dense(positions, "positions")
    _chk(slot_mapping, "slot_mapping", torch.int32, M)
    _chk(gamma, "gamma", torch.bfloat16, D)
    _chk(inv_freq, "inv_freq", torch.float32)
    _chk(pool, "pool", torch.bfloat16, pool.shape[0], D)
    need = _qsa_produce_workspace_bytes(B, D, ratio)
    workspace = empty(need, dtype=torch.uint8, device=k_raw.device)
    scaled = mscale is not None and hasattr(lib, 'snowllm_qwen4exp_qsa_produce_snapshot_scaled')
    if scaled:
        _chk(mscale, "RoPE scale", torch.float32, 1)
    fn = (lib.snowllm_qwen4exp_qsa_produce_snapshot_scaled if scaled
          else lib.snowllm_qwen4exp_qsa_produce_snapshot)
    check(fn(
        _p(k_raw), k_raw.stride(0), _p(carry), _p(carry_pos), _p(resume_slots), _p(snap_slots),
        _p(cu_seqlens), _p(seq_lens), _p(positions), _p(slot_mapping), _p(gamma), _p(inv_freq),
        *([_p(mscale)] if scaled else []), _p(pool), B, n_snap, M, D, ratio, eps,
        _p(workspace), need, _stream()), "qwen4exp_qsa_produce")


@operator
def qwen4exp_indexer_q(qk: torch.Tensor, gamma: torch.Tensor, cos: torch.Tensor,
                       sin: torch.Tensor, q: torch.Tensor, eps: float) -> None:
    M, heads, D = q.shape
    _chk_rows(qk, "qk", torch.bfloat16)
    _chk(gamma, "gamma", torch.bfloat16, D)
    _chk(cos, "cos", torch.float32, M, cos.shape[1])
    _chk(sin, "sin", torch.float32, M, sin.shape[1])
    _chk(q, "q", torch.bfloat16, M, heads, D)
    check(lib.snowllm_qwen4exp_indexer_q(_p(qk), qk.stride(0), _p(gamma), _p(cos), _p(sin), _p(q),
                                         M, heads, D, eps, _stream()), "qwen4exp_indexer_q")


@operator
def qwen4exp_qsa_tile_axis(sel: torch.Tensor, cnt: torch.Tensor, cells: torch.Tensor,
                           axis: torch.Tensor, axis_len: torch.Tensor, mask: torch.Tensor,
                           n_blocks: int, tile_rows: int, ratio: int) -> None:
    rows, sel_stride = sel.shape
    tiles, axis_stride = axis.shape
    _chk(sel, "sel", torch.int32, rows, sel_stride)
    _chk(cnt, "cnt", torch.int32, rows)
    _chk(cells, "cells", torch.int64, rows)
    _chk(axis, "axis", torch.int32, tiles, axis_stride)
    _chk(axis_len, "axis_len", torch.int32, tiles)
    _chk(mask, "mask", torch.int8, rows, mask.shape[1])
    check(lib.snowllm_qwen4exp_qsa_tile_axis(_p(sel), _p(cnt), _p(cells), _p(axis), _p(axis_len),
                                             _p(mask), rows, sel_stride, axis_stride,
                                             mask.shape[1], n_blocks, tile_rows, ratio,
                                             _stream()), "qwen4exp_qsa_tile_axis")


@operator
def qwen4exp_qsa_q_tile() -> int:
    return lib.snowllm_qwen4exp_qsa_q_tile()


@operator
def qwen4exp_qsa_attn_prefill(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                              out: torch.Tensor, cu_seqlens_q: torch.Tensor,
                              block_tables: torch.Tensor, seq_lens: torch.Tensor,
                              total_num_q_blocks: int, scale: float, q_block_map: torch.Tensor,
                              mask: torch.Tensor, axis: torch.Tensor, axis_len: torch.Tensor,
                              block_size: int, shuf: tuple = (0, 0, 0), out_row0: int = 0) -> None:
    _chk(q, "q", torch.bfloat16)
    _chk(out, "out", torch.bfloat16)
    for t, n in ((cu_seqlens_q, "cu_seqlens_q"), (block_tables, "block_tables"),
                 (seq_lens, "seq_lens"), (q_block_map, "q_block_map"), (axis, "axis"),
                 (axis_len, "axis_len")):
        _chk(t, n, torch.int32)
    _chk(mask, "mask", torch.int8, mask.shape[0], mask.shape[1])
    check(lib.snowllm_qwen4exp_qsa_attn_prefill(
        _p(q), _p(k_cache), _p(v_cache),
        lib.snowllm_attn_output_destination(_p(out),shuf[0],out_row0),
        _p(cu_seqlens_q), _p(block_tables),
        _p(seq_lens), block_tables.shape[1], total_num_q_blocks, scale, _p(q_block_map), _p(mask),
        mask.shape[1], _p(axis), _p(axis_len), axis.shape[1], block_size, *shuf, _stream()),
        "qwen4exp_qsa_attn_prefill")


# Host descriptors contain tensors and batch semantics only; native owns all tiling.

class _QsaJob(ctypes.Structure):
    _fields_=[(n,ctypes.c_int64) for n in ('at','rows','request','first','q_blocks')]+[
        (n,ctypes.c_void_p) for n in ('cu','length','qmap')]

class _QsaStep(ctypes.Structure):
    _fields_=[('attention',_PagedAttentionStep),('inputs',ctypes.c_void_p*6),
        ('compact',ctypes.c_void_p*5),('jobs',ctypes.c_void_p)]+[
        (n,ctypes.c_int64) for n in ('job_count','rows','n_comp','heads','dim','ratio','topk',
                                    'wave','compact_pages','compact_slots')]+[(n,ctypes.c_int) for n in
                                    ('prefill','kv_format','has_compact','has_row_map')]

class _PleStep(ctypes.Structure):
    _fields_=[('inputs',ctypes.c_void_p*8),('state',ctypes.c_void_p),('out',ctypes.c_void_p)]+[
        (n,ctypes.c_int64) for n in ('B','M','C','kernel','dilation','slot_count')]+[('prefill',ctypes.c_int)]


@operator
def qsa_group_rows():
    return lib.snowllm_qsa_group_rows()


@operator
def qsa_decode_rows(rows):
    return lib.snowllm_qsa_decode_rows(rows)


def qsa_job_descriptors(jobs):
    if jobs is None:
        return None
    return (_QsaJob*len(jobs))(*[
        _QsaJob(at,n,r,first,total,_p(cu),_p(seq),_p(qmap))
        for at,n,r,first,cu,seq,total,qmap in jobs])


def _qsa_workspace(step, jobs):
    fn = lib.snowllm_qsa_attention_scratch_bytes
    if tracing() is None:
        return fn(ctypes.byref(step))
    probe = _QsaStep.from_buffer_copy(step)
    a = probe.attention
    # Prefill scratch depends on the largest job. Decode requires rows == batch * tokens.
    job_rows = max((j.rows for j in jobs), default=0) if jobs is not None else 0
    key = ('qsa_attention', step.prefill, step.n_comp, step.heads, step.dim, step.ratio, step.topk,
           step.kv_format, step.has_compact, step.has_row_map, step.wave, a.page_size, a.gate_stride,
           bool(a.inputs[9]), a.scale, job_rows, a.batch if step.prefill else a.tokens)

    def query(width):
        if probe.prefill:
            probe.rows = width
        else:
            a.batch = width
            probe.rows = width * a.tokens
        size = fn(ctypes.byref(probe))
        if size < 0:
            raise SnowLLMError("the kernel does not support this sparse QSA batch")
        return size

    return workspace_capacity(key, step.rows if step.prefill else a.batch, query)


@operator
def qsa_attention(ctx, module, q, index_q, pools, out, proj):
    b = ctx.batch
    if ctx.kv_int8 or len(pools) != 2:
        raise SnowLLMError("QSA requires two BF16 or packed QSA KV pools")
    if b.is_prefill and not ctx.qsa_jobs:
        raise SnowLLMError("QSA prefill requires a job plan")
    ck, cv = module.compact or (None, None)
    if not b.is_prefill and (b.varlen_attn or ck is None or cv is None or
                             module.compact_table is None or ctx.qsa_seq_of_row is None):
        raise SnowLLMError("QSA decode requires equal widths, compact KV buffers and a row map")
    gate=module.shuf(ctx,proj)
    att=_PagedAttentionStep((ctypes.c_void_p*10)(*[_p(t) for t in
        (q,pools[0],pools[1],None,None,b.cu_seqlens,b.block_tables,b.seq_lens,b.q_block_map)],gate[0]),
        (ctypes.c_void_p*3)(_p(out),None,None),b.batch_size,
        b.block_tables.shape[1],b.total_q_blocks,ctx.num_slots,b.tokens_per_req,ctx.block_size,
        gate[1],gate[2],module.attn_scale,int(b.is_prefill))
    jobs = ctx.qsa_jobs
    table=module.compact_table
    ix=module.indexer
    step=_QsaStep(att,(ctypes.c_void_p*6)(*[_p(t) for t in
        (index_q,ix.pool,ctx.qsa.weights,ctx.qsa.comp,ctx.qsa.cells,ctx.qsa_job_row if b.is_prefill else ctx.qsa_seq_of_row)]),
        (ctypes.c_void_p*5)(*[_p(t) for t in (ck,cv,table,module.plan,module.plan_ws)]),
        ctypes.addressof(jobs) if jobs is not None else 0,len(jobs) if jobs is not None else 0,q.shape[0],
        ctx.qsa_max_blocks,ix.heads,ix.dim,ix.ratio,ix.topk,
        table.shape[0] if table is not None else 0,table.shape[1] if table is not None else 0,
        module.plan_slots,int(b.is_prefill),ctx.qsa_format,
        int(ck is not None),2 if b.is_prefill and ctx.qsa_job_row is not None else int(ctx.qsa_seq_of_row is not None))
    need = _qsa_workspace(step, jobs)
    if need < 0:
        raise SnowLLMError("the kernel does not support this sparse QSA batch")
    with ctx.arena.frame():
        ws=ctx.arena.flat(need,torch.uint8)
        check(lib.snowllm_qsa_attention(ctypes.byref(step),_p(ws),need,_stream()),'qsa_attention')


def _ple_workspace(step):
    fn = lib.snowllm_ple_step_scratch_bytes
    if tracing() is None:
        return fn(ctypes.byref(step))
    probe = _PleStep.from_buffer_copy(step)
    uniform = not step.prefill and step.B > 0 and not (step.M % step.B or step.slot_count % step.B)
    shape = (step.M // step.B, step.slot_count // step.B) if uniform else (step.B, step.slot_count, step.M == step.slot_count)
    key = ('ple_step', step.C, step.kernel, step.dilation, step.prefill, uniform, shape)

    def query(width):
        if uniform:
            probe.B, probe.M, probe.slot_count = width, width * shape[0], width * shape[1]
        else:
            probe.M = width
            if step.slot_count == step.M:
                probe.slot_count = width
        return fn(ctypes.byref(probe))

    return workspace_capacity(key, step.B if uniform else step.M, query)


@operator
def ple_step(ctx,x,state,w,hidden,gated,out,dilation):
    b=ctx.batch
    step=_PleStep((ctypes.c_void_p*8)(*[_p(t) for t in
        (x,b.state_indices,b.cu_seqlens,ctx.ple_has_state,w,hidden,gated,None)]),_p(state),_p(out),
        b.batch_size,x.shape[0],x.shape[1],w.shape[1],dilation,b.state_indices.numel(),int(b.is_prefill))
    need = _ple_workspace(step)
    with ctx.arena.frame():
        ws=ctx.arena.flat(need,torch.uint8)
        check(lib.snowllm_ple_step(ctypes.byref(step),_p(ws),need,_stream()),'ple_step')


@operator
def qsa_job_plan(cumulative_lengths,sequence_lengths):
    b=len(sequence_lengths)
    if len(cumulative_lengths)!=b+1:
        raise ValueError('QSA needs B+1 cumulative lengths')
    cu=(ctypes.c_int64*(b+1))(*cumulative_lengths)
    lengths=(ctypes.c_int64*b)(*sequence_lengths)
    n=lib.snowllm_qsa_job_plan(cu,lengths,b,None)
    out=(ctypes.c_int64*(n*5))()
    lib.snowllm_qsa_job_plan(cu,lengths,b,out)
    return [tuple(out[i:i+5]) for i in range(0,n*5,5)]
