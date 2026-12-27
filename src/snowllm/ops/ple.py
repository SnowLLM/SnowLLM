# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .operation import operator, geometry_cache, workspace_capacity
import ctypes

from .allocation import empty, result_tensor
from .trace import planning
from snowllm import tensor as st

from .._capi import SnowLLMError, check, lib
from ._common import _chk, _chk_dense, _chk_rows, _p, _stream
from .attention_full import _PagedAttentionStep, attn_output_shape


def ple_iq4nl_available():
    return hasattr(lib, 'snowllm_ple_iq4nl_to_bf16')


@operator
def ple_iq4nl_to_bf16(raw, out):
    _chk(raw, 'PLE IQ4_NL input', st.uint8, out.numel() // 32 * 18)
    _chk(out, 'PLE BF16 output', st.bfloat16)
    check(lib.snowllm_ple_iq4nl_to_bf16(_p(raw), raw.nbytes, _p(out), out.numel(), _stream()),
          'ple_iq4nl_to_bf16')


@operator
def qwen4exp_ple_gate(key: st.Tensor, query: st.Tensor, value: st.Tensor,
                      gated: st.Tensor | None = None, gate: st.Tensor | None = None,
                      *, arena=None) -> st.Tensor:
    gated = result_tensor(gated, key, arena=arena)
    T, n_hc, E = key.shape
    _chk(key, "key", st.bfloat16, T, n_hc, E)
    _chk(query, "query", st.bfloat16, T, n_hc, E)
    _chk(value, "value", st.bfloat16, T, E)
    _chk(gated, "gated", st.bfloat16, T, n_hc, E)
    if gate is not None:
        _chk(gate, "gate", st.float32, T, n_hc)
    check(lib.snowllm_qwen4exp_ple_gate(_p(key), _p(query), _p(value), _p(gate), _p(gated), T,
                                        n_hc, E, _stream()), "qwen4exp_ple_gate")
    return gated


@operator
def qwen4exp_ple_conv(x: st.Tensor, state: st.Tensor, state_indices: st.Tensor,
                      cu_seqlens: st.Tensor | None, has_state: st.Tensor | None,
                      w: st.Tensor, hidden: st.Tensor, gated: st.Tensor,
                      out: st.Tensor | None = None, dilation: int | None = None,
                      *, arena=None) -> st.Tensor:
    if dilation is None:
        raise TypeError("qwen4exp_ple_conv requires dilation")
    out = result_tensor(out, x, arena=arena)
    M, C = x.shape
    kernel = w.shape[1]
    B = state_indices.numel()
    _chk(x, "x", st.bfloat16, M, C)
    _chk(state, "state", st.bfloat16, state.shape[0], (kernel - 1) * dilation, C)
    _chk(state_indices, "state_indices", st.int32, B)
    if cu_seqlens is not None:
        _chk(cu_seqlens, "cu_seqlens", st.int32, B + 1)
    if has_state is not None:
        _chk(has_state, "has_state", st.int32, B)
    _chk(w, "w", st.float32, C, kernel)
    _chk(hidden, "hidden", st.bfloat16, M, C)
    _chk(gated, "gated", st.bfloat16, M, C)
    _chk(out, "out", st.bfloat16, M, C)
    check(lib.snowllm_qwen4exp_ple_conv(_p(x), _p(state), _p(state_indices), _p(cu_seqlens),
                                        _p(has_state), _p(w), _p(hidden), _p(gated), _p(out), B, M,
                                        C, kernel, dilation, _stream()), "qwen4exp_ple_conv")
    return out


@operator
def qwen4exp_ple_state_checkpoint(x: st.Tensor, state: st.Tensor,
                                  state_indices: st.Tensor, cu_seqlens: st.Tensor | None,
                                  has_state: st.Tensor | None, ckpt_at: st.Tensor,
                                  ckpt_slots: st.Tensor, ckpt: st.Tensor,
                                  dilation: int) -> None:
    B, ckpt_max = ckpt_at.shape
    kernel = state.shape[1] // dilation + 1
    C = x.shape[1]
    _chk(x, "x", st.bfloat16, x.shape[0], C)
    _chk(state, "state", st.bfloat16, state.shape[0], (kernel - 1) * dilation, C)
    _chk(state_indices, "state_indices", st.int32, B)
    _chk(ckpt_at, "ckpt_at", st.int32, B, ckpt_max)
    _chk(ckpt_slots, "ckpt_slots", st.int32, B, ckpt_max)
    _chk(ckpt, "ckpt", st.bfloat16, ckpt.shape[0], (kernel - 1) * dilation, C)
    check(lib.snowllm_qwen4exp_ple_state_checkpoint(
        _p(x), _p(state), _p(state_indices), _p(cu_seqlens), _p(has_state), _p(ckpt_at),
        _p(ckpt_slots), ckpt_max, _p(ckpt), B, C, kernel, dilation, _stream()),
        "qwen4exp_ple_state_checkpoint")


@operator
def qwen4exp_indexer_pool_norm(raw: st.Tensor, gamma: st.Tensor, out: st.Tensor | None = None,
                               ratio: int | None = None, eps: float | None = None,
                               *, arena=None) -> st.Tensor:
    if ratio is None or eps is None:
        raise TypeError("qwen4exp_indexer_pool_norm requires ratio and eps")
    out = result_tensor(out, raw, raw.shape[0] // ratio, raw.shape[1], arena=arena)
    n_blocks, D = out.shape
    _chk(raw, "raw", st.bfloat16, n_blocks * ratio, D)
    _chk(gamma, "gamma", st.bfloat16, D)
    _chk(out, "out", st.bfloat16, n_blocks, D)
    check(lib.snowllm_qwen4exp_indexer_pool_norm(_p(raw), _p(gamma), _p(out), n_blocks, D, ratio,
                                                 eps, _stream()), "qwen4exp_indexer_pool_norm")
    return out


@operator
def qwen4exp_indexer_rope(x: st.Tensor, cos: st.Tensor, sin: st.Tensor) -> st.Tensor:
    M, heads = (x.shape[0], x.shape[1]) if x.dim() == 3 else (x.shape[0], 1)
    _chk(cos, "cos", st.float32, M, cos.shape[1])
    _chk(sin, "sin", st.float32, M, sin.shape[1])
    check(lib.snowllm_qwen4exp_indexer_rope(_p(x), _p(cos), _p(sin), M, heads, _stream()),
          "qwen4exp_indexer_rope")
    return x


@operator
def qwen4exp_qsa_gather(k_cache: st.Tensor, v_cache: st.Tensor,
                        block_tables: st.Tensor, sel: st.Tensor, sel_cnt: st.Tensor,
                        positions: st.Tensor, seq_of_row: st.Tensor, out_k: st.Tensor,
                        out_v: st.Tensor, out_len: st.Tensor, pages_per_row: int,
                        ratio: int, topk: int, block_size: int) -> None:
    rows, sel_stride = sel.shape
    B, max_blocks = block_tables.shape
    _chk(block_tables, "block_tables", st.int32, B, max_blocks)
    _chk(sel, "sel", st.int32, rows, sel_stride)
    _chk(sel_cnt, "sel_cnt", st.int32, rows)
    _chk(positions, "positions", st.int64, rows)
    _chk(seq_of_row, "seq_of_row", st.int32, rows)
    _chk(out_len, "out_len", st.int32, rows)
    check(lib.snowllm_qwen4exp_qsa_gather(
        _p(k_cache), _p(v_cache), _p(block_tables), _p(sel), _p(sel_cnt), _p(positions),
        _p(seq_of_row), _p(out_k), _p(out_v), _p(out_len), rows, sel_stride, pages_per_row,
        max_blocks, ratio, topk, block_size, _stream()), "qwen4exp_qsa_gather")


@geometry_cache
def _qsa_produce_workspace_bytes(batch, width, ratio):
    return workspace_capacity('qwen4exp_qsa_produce_workspace_bytes', batch,
                              _workspace.qwen4exp_qsa_produce, width, ratio)


@operator
def qwen4exp_qsa_produce(k_raw: st.Tensor, carry: st.Tensor, carry_pos: st.Tensor,
                         resume_slots: st.Tensor, snap_slots: st.Tensor,
                         cu_seqlens: st.Tensor, seq_lens: st.Tensor, positions: st.Tensor,
                         slot_mapping: st.Tensor, gamma: st.Tensor, inv_freq: st.Tensor,
                         pool: st.Tensor, ratio: int, eps: float,
                         mscale: st.Tensor | None = None) -> None:
    M, D = k_raw.shape
    B = resume_slots.numel()
    n_snap = snap_slots.numel() // B
    _chk_rows(k_raw, "k_raw", st.bfloat16)
    _chk(carry, "carry", st.bfloat16, carry.shape[0], ratio - 1, D)
    _chk(carry_pos, "carry_pos", st.int64, carry.shape[0], ratio - 1, 3)
    _chk(resume_slots, "resume_slots", st.int32, B)
    _chk(snap_slots, "snap_slots", st.int32, B * n_snap)
    _chk(cu_seqlens, "cu_seqlens", st.int32, B + 1)
    _chk(seq_lens, "seq_lens", st.int32, B)
    _chk(positions, "positions", st.int64, 3, M)
    _chk_dense(positions, "positions")
    _chk(slot_mapping, "slot_mapping", st.int32, M)
    _chk(gamma, "gamma", st.bfloat16, D)
    _chk(inv_freq, "inv_freq", st.float32)
    _chk(pool, "pool", st.bfloat16, pool.shape[0], D)
    need = _qsa_produce_workspace_bytes(B, D, ratio)
    workspace = empty(need, dtype=st.uint8, device=k_raw.device)
    if mscale is not None:
        _chk(mscale, "RoPE scale", st.float32, 1)
    check(lib.snowllm_qwen4exp_qsa_produce_snapshot_scaled(
        _p(k_raw), k_raw.stride(0), _p(carry), _p(carry_pos), _p(resume_slots), _p(snap_slots),
        _p(cu_seqlens), _p(seq_lens), _p(positions), _p(slot_mapping), _p(gamma), _p(inv_freq),
        _p(mscale), _p(pool), B, n_snap, M, D, ratio, eps,
        _p(workspace), need, _stream()), "qwen4exp_qsa_produce")


@operator
def qwen4exp_indexer_q(qk: st.Tensor, gamma: st.Tensor, cos: st.Tensor,
                       sin: st.Tensor, q: st.Tensor | None = None, eps: float | None = None,
                       *, heads: int | None = None, arena=None) -> st.Tensor:
    if eps is None:
        raise TypeError("qwen4exp_indexer_q requires eps")
    if q is None:
        if heads is None:
            raise TypeError("qwen4exp_indexer_q requires heads when q is omitted")
        q = result_tensor(None, qk, qk.shape[0], heads, gamma.numel(), arena=arena)
    M, heads, D = q.shape
    _chk_rows(qk, "qk", st.bfloat16)
    _chk(gamma, "gamma", st.bfloat16, D)
    _chk(cos, "cos", st.float32, M, cos.shape[1])
    _chk(sin, "sin", st.float32, M, sin.shape[1])
    _chk(q, "q", st.bfloat16, M, heads, D)
    check(lib.snowllm_qwen4exp_indexer_q(_p(qk), qk.stride(0), _p(gamma), _p(cos), _p(sin), _p(q),
                                         M, heads, D, eps, _stream()), "qwen4exp_indexer_q")
    return q


@operator
def qwen4exp_qsa_tile_axis(sel: st.Tensor, cnt: st.Tensor, cells: st.Tensor,
                           axis: st.Tensor, axis_len: st.Tensor, mask: st.Tensor,
                           n_blocks: int, tile_rows: int, ratio: int) -> None:
    rows, sel_stride = sel.shape
    tiles, axis_stride = axis.shape
    _chk(sel, "sel", st.int32, rows, sel_stride)
    _chk(cnt, "cnt", st.int32, rows)
    _chk(cells, "cells", st.int64, rows)
    _chk(axis, "axis", st.int32, tiles, axis_stride)
    _chk(axis_len, "axis_len", st.int32, tiles)
    _chk(mask, "mask", st.int8, rows, mask.shape[1])
    check(lib.snowllm_qwen4exp_qsa_tile_axis(_p(sel), _p(cnt), _p(cells), _p(axis), _p(axis_len),
                                             _p(mask), rows, sel_stride, axis_stride,
                                             mask.shape[1], n_blocks, tile_rows, ratio,
                                             _stream()), "qwen4exp_qsa_tile_axis")


@operator
def qwen4exp_qsa_q_tile() -> int:
    return lib.snowllm_qwen4exp_qsa_q_tile()


@operator
def qwen4exp_qsa_attn_prefill(q: st.Tensor, k_cache: st.Tensor, v_cache: st.Tensor,
                              out: st.Tensor, cu_seqlens_q: st.Tensor,
                              block_tables: st.Tensor, seq_lens: st.Tensor,
                              total_num_q_blocks: int, scale: float, q_block_map: st.Tensor,
                              mask: st.Tensor, axis: st.Tensor, axis_len: st.Tensor,
                              block_size: int, shuf: tuple = (0, 0, 0), out_row0: int = 0) -> None:
    _chk(q, "q", st.bfloat16)
    _chk(out, "out", st.bfloat16)
    for t, n in ((cu_seqlens_q, "cu_seqlens_q"), (block_tables, "block_tables"),
                 (seq_lens, "seq_lens"), (q_block_map, "q_block_map"), (axis, "axis"),
                 (axis_len, "axis_len")):
        _chk(t, n, st.int32)
    _chk(mask, "mask", st.int8, mask.shape[0], mask.shape[1])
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
    if not planning():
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
def qsa_attention(ctx, module, q, index_q, pools, out=None, proj=None) -> st.Tensor:
    b = ctx.batch
    if ctx.kv_int8 or len(pools) != 2:
        raise SnowLLMError("QSA requires two BF16 or packed QSA KV pools")
    if b.is_prefill and not ctx.qsa_jobs:
        raise SnowLLMError("QSA prefill requires a job plan")
    ck, cv = module.compact or (None, None)
    if not b.is_prefill and (b.varlen_attn or ck is None or cv is None or
                             module.compact_table is None or ctx.qsa_seq_of_row is None):
        raise SnowLLMError("QSA decode requires equal widths, compact KV buffers and a row map")
    if out is None:
        out = ctx.arena.new(*attn_output_shape(q.shape[0], b.is_prefill, ctx.kv_int8))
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
        ws=ctx.arena.flat(need,st.uint8)
        check(lib.snowllm_qsa_attention(ctypes.byref(step),_p(ws),need,_stream()),'qsa_attention')
    return out


def _ple_workspace(step):
    fn = lib.snowllm_ple_step_scratch_bytes
    if not planning():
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
def ple_step(ctx, x, state, w, hidden, gated, out=None, dilation=None) -> st.Tensor:
    if dilation is None:
        raise TypeError("ple_step requires dilation")
    out = result_tensor(out, hidden, arena=ctx.arena)
    b=ctx.batch
    step=_PleStep((ctypes.c_void_p*8)(*[_p(t) for t in
        (x,b.state_indices,b.cu_seqlens,ctx.ple_has_state,w,hidden,gated,None)]),_p(state),_p(out),
        b.batch_size,x.shape[0],x.shape[1],w.shape[1],dilation,b.state_indices.numel(),int(b.is_prefill))
    need = _ple_workspace(step)
    with ctx.arena.frame():
        ws=ctx.arena.flat(need,st.uint8)
        check(lib.snowllm_ple_step(ctypes.byref(step),_p(ws),need,_stream()),'ple_step')
    return out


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
