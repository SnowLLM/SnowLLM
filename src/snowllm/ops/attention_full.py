# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .operation import operator, geometry_cache, workspace_capacity
import ctypes
import enum
from contextlib import nullcontext
from typing import NamedTuple

from .allocation import empty, result_tensor, scratch_buffer
from .trace import planning
from snowllm import tensor as st

from .. import snow
from .._capi import ABI_VERSION, GEO_QWEN38_FLASH_NEXT, GEO_QWEN4_35B_A3B, SnowLLMError, check, geometry_id, lib
from ._common import (geo, KQuantProjWeight, Path, _chk, _chk_rows, _p, _overlaps,
                      _proj_shuffle_kquant, _shuffle, _passthru, _stream, _projection_norm)

qsa_nvfp4_available = ABI_VERSION >= 101 or hasattr(lib, "snowllm_qk_norm_rope_cache_nvfp4")
qsa_int8_available = ABI_VERSION >= 101 or hasattr(lib, "snowllm_qk_norm_rope_cache_qsa_int8")
KV_NVFP4 = 2
KV_QSA_INT8 = 3

COMP_MASK_QUANTUM = 128

MASK_VISIBLE = 0
MASK_HIDDEN = 1
MASK_CUT = 2


class Dsv4Proj(enum.IntEnum):
    Q_A = 0
    Q_B = 1
    KV = 2
    COMPRESSOR_KV = 3
    O_A_GROUP = 4
    O_B = 5
    INDEX_Q_B = 6
    INDEX_KV = 7
    HC_FN = 8
    INDEX_PROJ = 9
    FANOUT_INDEXED = 10
    FANOUT_COMPRESSED = 11


class Dsv4ProjectionPlan(NamedTuple):
    path: Path
    scratch_rows: int
    columns: int
    dtype: st.dtype


@geometry_cache
@operator
def dsv4_projection_plan(m: int, decode_rows: int, wide_columns: int = 0,
                          narrow_columns: int = 0) -> Dsv4ProjectionPlan:
    out=(ctypes.c_int64*4)()
    check(lib.snowllm_dsv4_projection_plan(m,decode_rows,wide_columns,narrow_columns,out),
          'dsv4_projection_plan')
    return Dsv4ProjectionPlan(Path(out[0]),out[1],out[2],(st.bfloat16,st.float32)[out[3]])


@geometry_cache
def _attn_output_plan(geometry: int, m: int, prefill: bool, kv_int8: bool) -> tuple[int,int]:
    out=(ctypes.c_int64*2)()
    check(lib.snowllm_attn_output_plan(m,int(prefill),int(kv_int8),out),'attn_output_plan')
    return tuple(out)


@operator
def attn_output_plan(m: int, prefill: bool, kv_int8: bool) -> tuple[int,int]:
    from ._common import geometry_id
    geometry = geometry_id()
    elements, scratch = _attn_output_plan(geometry, m, prefill, kv_int8)
    if not planning():
        return elements, scratch
    need = workspace_capacity(('attn_output', prefill, kv_int8), m,
        lambda rows: _attn_output_plan.__wrapped__(geometry, rows, prefill, kv_int8)[1])
    return elements, need


@operator
def attn_output_shape(m: int, prefill: bool, kv_int8: bool) -> tuple[int,int,int]:
    g=geo();elements,_=attn_output_plan(m,prefill,kv_int8)
    return elements//(g.num_heads*g.head_size),g.num_heads,g.head_size


@operator
def attn_output_gating(proj: st.Tensor,prefill: bool,kv_int8: bool,row0: int = 0) -> tuple:
    return (lib.snowllm_attn_output_gate(_p(proj),int(prefill),int(kv_int8)) or 0,
            proj.shape[1],row0)


@operator
def attention_projection_rows(src: st.Tensor, ids: st.Tensor | None = None) -> st.Tensor | None:
    _chk(src,'projection source',st.bfloat16,*src.shape)
    if src.ndim != 2:
        raise SnowLLMError('projection selection requires a matrix source')
    rows,columns=src.shape
    out=None
    if ids is not None:
        if ids.dtype not in (st.int32,st.int64):
            raise SnowLLMError('projection selection needs int32 or int64 row indices')
        _chk(ids,'projection row indices',ids.dtype,ids.numel())
        out=empty((ids.numel(),columns),dtype=src.dtype,device=src.device)
    check(lib.snowllm_attention_projection_rows(_p(src),rows,columns,_p(ids),
          int(ids is not None and ids.dtype==st.int64),ids.numel() if ids is not None else 0,
          _p(out),_stream()),'attention_projection_rows')
    return out


@operator
def attn_output_project(a: st.Tensor,proj: st.Tensor,w: st.Tensor | KQuantProjWeight,
                         scale: st.Tensor | None, scratch: st.Tensor | None = None,
                         out: st.Tensor | None = None, prefill: bool | None = None,
                         kv_int8: bool = False, *, arena=None) -> st.Tensor:
    if prefill is None:
        raise TypeError("attn_output_project requires prefill")
    m = proj.shape[0]
    out = result_tensor(out, a, m, geo().hidden, arena=arena)
    _chk(a,'attention output',st.bfloat16)
    _chk(proj,'projection',st.bfloat16,m,proj.shape[1])
    _chk(out,'attention projection output',st.bfloat16,m,geo().hidden)
    elements,need=attn_output_plan(m,prefill,kv_int8)
    if a.numel()<elements:
        raise SnowLLMError(f'attention output needs {elements} elements')
    if scratch is not None and scratch.nbytes < need:
        raise SnowLLMError(f'attention output needs {need} scratch bytes')
    with scratch_buffer(scratch, need, a.device, arena) as ws:
        _project_output(a, proj, w, scale, ws, out, m, prefill, kv_int8)
    return out


_ATTN_ROWS = 2
_QKV_ROW_MAJOR = 256


def _project_output(a, proj, w, scale, scratch, out, m, prefill, layout):
    stride = proj.shape[1] if proj is not None else 0
    dense,q,meta,fmt=(None,w.quant,w.meta,w.fmt) if isinstance(w,KQuantProjWeight) else (w,None,None,8)
    check(lib.snowllm_attn_output_project(_p(a),_p(proj),stride,_p(dense),_p(q),
          _p(meta),_p(scale),fmt,_p(scratch),_p(out),m,int(prefill),int(layout),_stream()),
          'attn_output_project')


_PAGED_ATTENTION_PREPARED = 4


class _PagedAttentionStep(ctypes.Structure):
    _fields_=[('inputs',ctypes.c_void_p*10),('outputs',ctypes.c_void_p*3)]+[
        (n,ctypes.c_int64) for n in ('batch','pages','q_blocks','slots','tokens','page_size','gate_stride','gate_row0')]+[
        ('scale',ctypes.c_float),('varlen',ctypes.c_int)]


def _paged_capacity(name, query, batch, tokens, varlen, *args):
    if varlen or not planning():
        return workspace_capacity(name, batch, query, tokens, *args, int(varlen))

    # Adaptive decode can shorten both the batch and the per-request width.
    def for_width(width):
        return workspace_capacity(name, batch, query, width, *args, 0)

    return workspace_capacity((name, batch, args), tokens, for_width)


@geometry_cache
@operator
def paged_attention_scratch_bytes(batch: int,tokens: int,varlen: bool) -> int:
    return _paged_capacity('paged_attention', _workspace.paged_attention,
                           batch, tokens, varlen)


@geometry_cache
@operator
def paged_attention_varlen(prefill: bool,tokens: int,chunk_decode: bool) -> bool:
    return bool(lib.snowllm_paged_attention_varlen(int(prefill),tokens,int(chunk_decode)))


def paged_attention_uses_prepared(batch, tokens, varlen):
    return hasattr(lib, 'snowllm_paged_attention_prepare') and bool(
        _workspace.paged_attention(batch, tokens, int(varlen)))


@operator
def paged_attention_prepare(lens, tokens, slots, block_size, varlen, arena):
    if not hasattr(lib, 'snowllm_paged_attention_prepare'):
        return None
    batch = lens.numel()
    size = _workspace.paged_prepared(batch,tokens,slots,int(varlen))
    if not size:
        return None
    if planning():
        size = _paged_capacity('paged_attention_prepared', _workspace.paged_prepared,
                               batch, tokens, varlen, slots)
    result = arena.flat(size, st.uint8)
    check(lib.snowllm_paged_attention_prepare(_p(lens),_p(result),batch,tokens,slots,
          block_size,_stream()),'paged_attention_prepare')
    return result


@operator
def paged_attention(q,pools,out,cu,table,lens,qmap,total_blocks,plan,workspace,slots,tokens,
                     block_size,scale,varlen,scratch,gate=(0,0,0),*,host_seq_lens=None,prepared=False):
    batch=lens.numel()
    _chk(q,'attention Q',st.bfloat16)
    _chk(out,'attention output',st.bfloat16)
    _chk(table,'attention block table',st.int32)
    _chk(lens,'attention sequence lengths',st.int32,batch)
    need=paged_attention_scratch_bytes(batch,tokens,varlen)
    if need and (scratch is None or scratch.nbytes<need):
        raise SnowLLMError(f'paged attention needs {need} scratch bytes')
    ks,vs=pools[2:] if len(pools)==4 else (None,None)
    mode=int(varlen) | (_PAGED_ATTENTION_PREPARED if prepared else 0)
    if varlen and batch==1 and host_seq_lens is not None and host_seq_lens[0]==tokens:
        mode|=2  # Host metadata avoids reading sequence lengths back from the GPU.
    step=_PagedAttentionStep((ctypes.c_void_p*10)(*[_p(t) for t in
         (q,pools[0],pools[1],ks,vs,cu,table,lens,qmap)],gate[0]),
         (ctypes.c_void_p*3)(_p(out),_p(plan),_p(workspace)),batch,table.shape[1],total_blocks,
         slots,tokens,block_size,gate[1],gate[2],scale,mode)
    check(lib.snowllm_paged_attention(ctypes.byref(step),_p(scratch),
          scratch.nbytes if scratch is not None else 0,_stream()),'paged_attention')


class _Dsv4AttentionStep(ctypes.Structure):
    _fields_=[('inputs',ctypes.c_void_p*15)]+[(n,ctypes.c_int64) for n in
       ('batch','pages','q_blocks','page_size','window','comp_pages','mask_stride','sel_stride')]+[
       ('scale',ctypes.c_float),('block_q',ctypes.c_int),('comp_fp4',ctypes.c_int)]


@operator
def dsv4_attention_scratch_bytes(q_blocks: int,compressed: bool) -> int:
    query = _workspace.dsv4_attention
    size = query(q_blocks, int(compressed))
    # The split and unsplit walks have distinct plan keys.
    if not size or not planning():
        return size
    return workspace_capacity('dsv4_attention', q_blocks, query, int(compressed))


@operator
def dsv4_attention(q, k, out=None, cu=None, table=None, lens=None, qmap=None, q_blocks=None,
                   scale=None, sinks=None, window=None, page=None, scratch=None, *, block_q=False,
                   comp_k=None, comp_table=None, comp_lens=None, mask=None, selection=None,
                   counts=None, arena=None):
    out = result_tensor(out, q, arena=arena)
    _chk(q,'DeepSeek Q',st.bfloat16)
    _chk(out,'DeepSeek output',st.bfloat16,*q.shape)
    fp4 = comp_k is not None and comp_k.dtype == st.uint8
    if comp_k is not None:
        if mask is None and (selection is None or counts is None):
            raise SnowLLMError('compressed attention needs a mask or selection list')
        if fp4:
            _chk(comp_k,'FP4 compressed cache',st.uint8,comp_k.shape[0],
                 lib.snowllm_dsv41_fp4_row_bytes(0))
    need=dsv4_attention_scratch_bytes(q_blocks,comp_k is not None)
    if scratch is not None and scratch.nbytes < need:
        raise SnowLLMError(f'DeepSeek attention needs {need} scratch bytes')
    step=_Dsv4AttentionStep((ctypes.c_void_p*15)(*[_p(t) for t in
        (q,k,None,cu,table,lens,qmap,sinks,comp_k,None,comp_table,comp_lens,mask,selection,counts)]),
        lens.numel(),table.shape[1],q_blocks,page,window,
        0 if comp_table is None else comp_table.shape[1],0 if mask is None else mask.shape[1],
        0 if selection is None else selection.shape[1],scale,int(block_q),int(fp4))
    with arena.frame() if arena is not None else nullcontext():
        if scratch is None and arena is not None:
            scratch = arena.workspace(need)
        elif scratch is None and need:
            scratch = empty(need, dtype=st.uint8, device=q.device)
        check(lib.snowllm_dsv4_attention(ctypes.byref(step),_p(out),_p(scratch),
              scratch.nbytes if scratch is not None else 0,_stream()),'dsv4_attention')
    return out


@operator
def dsv4_norm_proj_scratch_bytes(which: Dsv4Proj, M: int, path: Path) -> int:
    return workspace_capacity(('dsv4_norm_proj', int(which), int(path)), M,
        _workspace.dsv4_norm_proj, int(which), int(path))


def _dsv4_project(which, x, weight, scratch, out, path, *, norm=False, gamma=None,
                  eps=0., narrow=None, row_major=False):
    quant = isinstance(weight, KQuantProjWeight)
    rows = x.shape[0]
    w = _p(weight.quant if quant else weight)
    meta = _p(weight.meta) if quant else 0
    fmt = weight.fmt if quant else -1
    if ABI_VERSION >= 102:
        mode = 2 if row_major else int(norm)
        status = lib.snowllm_dsv4_project(which, mode, fmt, _p(x), w, meta, _p(narrow), _p(gamma),
            eps, _p(out), _p(scratch), scratch.nbytes if scratch is not None else 0, rows, path, _stream())
    elif row_major:
        status = lib.snowllm_dsv4_narrow_proj_bf16(which, _p(x), w, _p(scratch), _p(out), rows, _stream())
    elif norm:
        args = (fmt, w, meta) if quant else (w, _p(narrow))
        kernel = lib.snowllm_dsv4_norm_proj_kquant if quant else lib.snowllm_dsv4_norm_proj_bf16
        status = kernel(which, _p(x), _p(gamma), eps, *args, _p(out), _p(scratch), rows, path, _stream())
    else:
        args = (fmt, _p(x), w, meta) if quant else (_p(x), w)
        kernel = lib.snowllm_dsv4_proj_kquant if quant else lib.snowllm_dsv4_proj_bf16
        status = kernel(which, *args, _p(scratch), _p(out), rows, path, _stream())
    check(status, "dsv4_project")


@operator
def dsv4_norm_proj_bf16(which: Dsv4Proj, x: st.Tensor, gamma: st.Tensor | None, eps: float,
                        w_shuffled: st.Tensor, w_narrow: st.Tensor | None,
                        out: st.Tensor, scratch: st.Tensor, path: Path) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(scratch, "scratch", st.uint8)
    want = dsv4_norm_proj_scratch_bytes(which, M, path)
    if scratch.numel() < want:
        raise SnowLLMError(f"dsv4_norm_proj_bf16 {which.name} at M={M} wants {want} bytes of "
                           f"scratch, got {scratch.numel()}")
    _dsv4_project(which, x, w_shuffled, scratch, out, path, norm=True, gamma=gamma, eps=eps, narrow=w_narrow)


@operator
def dsv4_norm_proj_kquant_scratch_bytes(which: Dsv4Proj, M: int, path: Path) -> int:
    return workspace_capacity(('dsv4_norm_proj_kquant', int(which), int(path)), M,
        _workspace.dsv4_norm_proj_kquant, int(which), int(path))


@operator
def dsv4_norm_proj_kquant(which: Dsv4Proj, x: st.Tensor, gamma: st.Tensor, eps: float,
                          w: KQuantProjWeight, out: st.Tensor, scratch: st.Tensor,
                          path: Path) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(gamma, "gamma", st.bfloat16, x.shape[1])
    _chk(out, "out", st.bfloat16 if path == Path.DECODE else st.float32, out.shape[0],
         out.shape[1])
    _chk(scratch, "scratch", st.uint8)
    want = dsv4_norm_proj_kquant_scratch_bytes(which, M, path)
    if scratch.numel() < want:
        raise SnowLLMError(f"dsv4_norm_proj_kquant {which.name} at M={M} wants {want} bytes of "
                           f"scratch, got {scratch.numel()}")
    _dsv4_project(which, x, w, scratch, out, path, norm=True, gamma=gamma, eps=eps)


@operator
def dsv4_attn_fanout_scratch_bytes(M: int, path: Path) -> int:
    return workspace_capacity('dsv4_attn_fanout', M, _workspace.dsv4_attn_fanout,
                              int(path))


@operator
def dsv4_attn_fanout(x: st.Tensor, gamma: st.Tensor, eps: float, which: Dsv4Proj,
                     arm: KQuantProjWeight, wide: st.Tensor, q_a_w: KQuantProjWeight,
                     q_a: st.Tensor, proj_w: st.Tensor | None,
                     proj_narrow: st.Tensor | None, proj: st.Tensor | None,
                     scratch: st.Tensor, path: Path) -> None:
    M, H = x.shape
    rows = wide.shape[0]
    _chk(x, "x", st.bfloat16, M, H)
    _chk(gamma, "gamma", st.bfloat16, H)
    _chk(wide, "wide", st.float32 if path != Path.DECODE else st.bfloat16, rows,
         wide.shape[1])
    _chk(q_a, "q_a", st.bfloat16, rows, q_a.shape[1])
    if (proj is None) != (proj_w is None) or (proj is None) != (proj_narrow is None):
        raise SnowLLMError("dsv4_attn_fanout: indexer.proj needs both of its weights and its "
                           "output, or none of them")
    _chk(scratch, "scratch", st.uint8)
    want = dsv4_attn_fanout_scratch_bytes(M, path)
    if scratch.numel() < want:
        raise SnowLLMError(f"dsv4_attn_fanout at M={M} wants {want} bytes of scratch, got "
                           f"{scratch.numel()}")
    check(lib.snowllm_dsv4_attn_fanout(
        _p(x), _p(gamma), eps, int(which), arm.fmt, _p(arm.quant), _p(arm.meta), _p(wide),
        q_a_w.fmt, _p(q_a_w.quant), _p(q_a_w.meta), _p(q_a),
        _p(proj_w) if proj_w is not None else 0,
        _p(proj_narrow) if proj_narrow is not None else 0,
        _p(proj) if proj is not None else 0, _p(scratch), M, int(path), _stream()),
        "dsv4_attn_fanout")


@operator
def dsv4_q_proj_scratch_bytes(M: int, path: Path) -> int:
    return workspace_capacity('dsv4_q_proj_scratch_bytes', M,
                              _workspace.dsv4_q_proj, int(path))


@operator
def dsv4_q_proj_kquant(x: st.Tensor, gamma: st.Tensor, eps: float, w: KQuantProjWeight,
                       qn: st.Tensor, w_index: KQuantProjWeight | None,
                       iq: st.Tensor | None, scratch: st.Tensor, path: Path) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(gamma, "gamma", st.bfloat16, x.shape[1])
    _chk(qn, "qn", st.bfloat16, qn.shape[0], qn.shape[1], qn.shape[2])
    if (iq is None) != (w_index is None):
        raise SnowLLMError("dsv4_q_proj_kquant: the indexer's q_b needs both its weight and its "
                           "output, or neither")
    _chk(scratch, "scratch", st.uint8)
    want = dsv4_q_proj_scratch_bytes(M, path)
    if scratch.numel() < want:
        raise SnowLLMError(f"dsv4_q_proj_kquant at M={M} wants {want} bytes of scratch, got "
                           f"{scratch.numel()}")
    check(lib.snowllm_dsv4_q_proj_kquant(
        _p(x), _p(gamma), eps, w.fmt, _p(w.quant), _p(w.meta), _p(qn),
        w_index.fmt if w_index is not None else w.fmt,
        _p(w_index.quant) if w_index is not None else 0,
        _p(w_index.meta) if w_index is not None else 0,
        _p(iq) if iq is not None else 0, _p(scratch), M, int(path), _stream()),
        "dsv4_q_proj_kquant")


@operator
def dsv4_o_proj_scratch_bytes(M: int, path: Path, low_capacity: int = 0) -> int:
    return workspace_capacity('dsv4_o_proj', M, _workspace.dsv4_o_proj,
                              int(path), low_capacity)


@operator
def dsv4_o_proj(attn_out: st.Tensor, cos: st.Tensor, sin: st.Tensor,
                 ws: list[KQuantProjWeight | st.Tensor], w_b: KQuantProjWeight | st.Tensor,
                 out: st.Tensor | None = None, scratch: st.Tensor | None = None, path: Path | None = None, *,
                 low: st.Tensor | None = None, fp8: bool = False, fp8_b: bool = False, arena=None) -> st.Tensor:
    if path is None or scratch is None:
        raise TypeError("dsv4_o_proj requires path and scratch")
    M, g = attn_out.shape[0], geo()
    out = result_tensor(out, attn_out, M, g.hidden, arena=arena)
    _chk(attn_out, "attn_out", st.bfloat16, M, g.num_heads * g.head_size)
    _chk(cos, "output projection cos", st.float32, M, 32)
    _chk(sin, "output projection sin", st.float32, M, 32)
    _chk(out, "out", st.bfloat16, M, g.hidden)
    _chk(scratch, "scratch", st.uint8)
    if low is not None:
        _chk(low, "output projection low buffer", st.bfloat16)
        for value in (attn_out, out, scratch):
            if _overlaps(low, value):
                raise SnowLLMError("output projection low buffer overlaps input or output")
    capacity = 0 if low is None else low.nbytes
    want = _workspace.dsv4_o_proj(M, int(path), capacity)
    if scratch.numel() < want:
        raise SnowLLMError(f"output projection at M={M} needs {want} scratch bytes")
    if len(ws) != g.num_heads * g.head_size // 4096:
        raise SnowLLMError("output projection group count does not match the geometry")
    quantized = isinstance(ws[0], KQuantProjWeight)
    if any(isinstance(w, KQuantProjWeight) != quantized for w in ws):
        raise SnowLLMError("output projection groups must share a storage family")
    if quantized:
        fmt = ws[0].fmt
        if any(w.fmt != fmt for w in ws):
            raise SnowLLMError("output projection groups must share a quantization format")
        weights = [w.quant for w in ws]
        meta = (ctypes.c_void_p * len(ws))(*[_p(w.meta) for w in ws])
    else:
        fmt, weights, meta = 0, ws, None
        for w in weights:
            _chk(w, "output group weight", st.bfloat16)
    quant = (ctypes.c_void_p * len(ws))(*[_p(w) for w in weights])
    if isinstance(w_b, KQuantProjWeight):
        fmt_b, weight_b, meta_b = w_b.fmt, w_b.quant, w_b.meta
    else:
        _chk(w_b, "output contraction weight", st.bfloat16)
        fmt_b, weight_b, meta_b = 0, w_b, None
    check(lib.snowllm_dsv4_o_proj(_p(attn_out), _p(cos), _p(sin), fmt, quant, meta,
          fmt_b, _p(weight_b), _p(meta_b), _p(out), _p(scratch), M, int(path), _p(low), capacity,
          int(fp8), int(fp8_b), _stream()), "dsv4_o_proj")
    return out


@operator
def dsv4_proj_scratch_bytes(which: Dsv4Proj, M: int) -> int:
    return workspace_capacity(('dsv4_proj', int(which)), M,
        _workspace.dsv4_proj, int(which))


@operator
def dsv4_proj_kquant(which: Dsv4Proj, hidden: st.Tensor, w: KQuantProjWeight,
                     scratch: st.Tensor, out: st.Tensor, path: Path) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _dsv4_project(which, hidden, w, scratch, out, path)


@operator
def dsv4_narrow_proj_rows(which: Dsv4Proj) -> int:
    return lib.snowllm_dsv4_narrow_proj_rows(int(which))


@operator
def dsv4_narrow_proj_partials_bytes(which: Dsv4Proj, M: int) -> int:
    return workspace_capacity(('dsv4_narrow', int(which)), M,
        _workspace.dsv4_partials, int(which))


@operator
def dsv4_narrow_proj_bf16(which: Dsv4Proj, x: st.Tensor, w: st.Tensor,
                          partials: st.Tensor, out: st.Tensor) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(w, "w", st.bfloat16, w.shape[0], x.shape[1])
    _chk(out, "out", st.bfloat16, M, w.shape[0])
    _dsv4_project(which, x, w, partials, out, Path.DECODE, row_major=True)


@operator
def dsv4_proj_kquant_grouped(hidden: st.Tensor, ws: list[KQuantProjWeight],
                             out: st.Tensor) -> None:
    G, M, _ = hidden.shape
    _chk(hidden, "hidden", st.bfloat16, G, M, hidden.shape[2])
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    if len(ws) != G:
        raise SnowLLMError(f"dsv4_proj_kquant_grouped: {G} groups of input against {len(ws)} "
                           f"weights")
    fmt = ws[0].fmt
    if any(w.fmt != fmt for w in ws):
        raise SnowLLMError("dsv4_proj_kquant_grouped: the groups are row slices of one tensor and "
                           "must share a format")
    quant = (ctypes.c_void_p * G)(*[_p(w.quant) for w in ws])
    meta = (ctypes.c_void_p * G)(*[_p(w.meta) for w in ws])
    check(lib.snowllm_dsv4_proj_kquant_grouped(fmt, _p(hidden), quant, meta, _p(out), M, _stream()),
          "dsv4_proj_kquant_grouped")


@operator
def dsv4_proj_bf16(which: Dsv4Proj, hidden: st.Tensor, w_shuffled: st.Tensor,
                   scratch: st.Tensor, out: st.Tensor, path: Path) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _dsv4_project(which, hidden, w_shuffled, scratch, out, path)


@operator
def qkv_proj_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "qkv w", st.bfloat16)
    return _shuffle(w, "qkv_proj_shuffle_w", geo().hidden)


@operator
def qkv_proj_index_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "indexer qk w", st.bfloat16)
    return _shuffle(w, "qkv_proj_index_shuffle_w", geo().hidden)


@operator
def qkv_proj_shuffle_w_fp8(w8: st.Tensor) -> st.Tensor:
    _chk(w8, "qkv w fp8", st.uint8)
    return _shuffle(w8, "qkv_proj_shuffle_w_fp8", geo().hidden)


@operator
def attn_out_scale_oproj_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "o_proj w", st.bfloat16)
    return _shuffle(w, "attn_out_scale_oproj_shuffle_w", geo().num_heads * geo().head_size)


@operator
def attn_out_scale_oproj_shuffle_w_fp8(w8: st.Tensor) -> st.Tensor:
    _chk(w8, "o_proj w fp8", st.uint8)
    return _shuffle(w8, "attn_out_scale_oproj_shuffle_w_fp8", geo().num_heads * geo().head_size)


@operator
def qkv_proj_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().qkv_proj_n, geo().hidden,
                                "qkv_proj_shuffle_w_kquant")


@operator
def qkv_proj_qk_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().qkv_off_v, geo().hidden,
                                "qkv_proj_qk_shuffle_w_kquant")


@operator
def qkv_proj_v_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().num_kv_heads * geo().head_size, geo().hidden,
                                "qkv_proj_v_shuffle_w_kquant")


@operator
def qkv_proj_q_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().qkv_off_k, geo().hidden,
                                "qkv_proj_q_shuffle_w_kquant")


@operator
def qkv_proj_kv_shuffle_w(w: st.Tensor) -> st.Tensor:
    """attn_k and attn_v, dequantized and stacked in that order."""
    _chk(w, "kv w", st.bfloat16, 2 * geo().num_kv_heads * geo().head_size, geo().hidden)
    return _shuffle(w, "qkv_proj_kv_shuffle_w", geo().hidden)


@operator
def attn_out_scale_oproj_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().hidden, geo().num_heads * geo().head_size,
                                "attn_out_scale_oproj_shuffle_w_kquant")


qkv_proj_scratch_bytes = _passthru("qkv_proj_scratch_bytes", _workspace.qkv_proj)
attn_out_scale_oproj_scratch_bytes = _passthru("attn_out_scale_oproj_scratch_bytes", _workspace.attn_oproj)
paged_decode_plan_elems = _passthru("paged_decode_plan_elems")


@operator
def paged_decode_workspace_size(num_slots: int, q_tokens: int = 1, *, reserve=False) -> int:
    return workspace_capacity(('paged_decode', num_slots), q_tokens,
        _workspace.paged_decode, num_slots, reserve=reserve)


def check_qsa_format(fmt: int) -> None:
    geo_id = geometry_id()
    if fmt not in (KV_NVFP4, KV_QSA_INT8) or geo_id not in (GEO_QWEN38_FLASH_NEXT, GEO_QWEN4_35B_A3B):
        raise SnowLLMError("Packed QSA KV requires Qwen3.8-Flash-Next or Qwen4-35B-A3B")
    # The original NVFP4 entry point only accepts Qwen4. Both extensions shipped together.
    if (fmt == KV_NVFP4 and not qsa_nvfp4_available) or (
            (geo_id == GEO_QWEN38_FLASH_NEXT or fmt == KV_QSA_INT8) and not qsa_int8_available):
        raise SnowLLMError("This QSA KV format requires newer SnowLLM-Kernels. Rebuild and set SNOWLLM_LIB.")


@operator
def kv_pool_bytes(num_blocks: int, kv_int8: bool, block_size: int, *, qsa_format: int = 0) -> tuple[int, int]:
    if qsa_format:
        if kv_int8:
            raise SnowLLMError("Cannot combine separate GQA scales with packed QSA KV")
        check_qsa_format(qsa_format)
    k, v = ctypes.c_int64(), ctypes.c_int64()
    lib.snowllm_kv_pool_bytes(num_blocks, block_size, qsa_format or int(kv_int8), ctypes.byref(k),
                              ctypes.byref(v))
    return k.value, v.value


@geometry_cache
def _qsa_page_bytes(block_size, qsa_format):
    return kv_pool_bytes(1, False, block_size, qsa_format=qsa_format)[0]


@operator
def kv_scale_bytes(num_blocks: int, block_size: int) -> tuple[int, int]:
    import ctypes
    k, v = ctypes.c_int64(), ctypes.c_int64()
    lib.snowllm_kv_scale_bytes(num_blocks, block_size, ctypes.byref(k), ctypes.byref(v))
    return k.value, v.value


def prefill_q_host_map(query_lens, tile=None):
    B = len(query_lens)
    if tile is not None and tile <= 0:
        raise ValueError("prefill tile must be positive")
    lens = (ctypes.c_int32 * B)(*query_lens)
    if ABI_VERSION < 100 and any(length < 0 for length in lens):
        raise ValueError("negative prefill query length")
    if tile is None and ABI_VERSION < 100:
        total = lib.snowllm_prefill_q_blocks(lens, B)
        buf = (ctypes.c_int32 * (total * 2))()
        lib.snowllm_prefill_q_block_map(lens, B, buf)
        return total, buf
    tile = 0 if tile is None else tile
    total = lib.snowllm_prefill_q_map_for(lens, B, tile, None)
    if total < 0:
        raise ValueError("invalid prefill query lengths or tile")
    buf = (ctypes.c_int32 * (total * 2))()
    if total:
        lib.snowllm_prefill_q_map_for(lens, B, tile, buf)
    return total, buf


@operator
def prefill_q_plan(query_lens: list[int], tile=None) -> tuple[int, st.Tensor]:
    total, buf = prefill_q_host_map(query_lens, tile)
    if not total:
        return total, empty(0, dtype=st.int32, device="cuda")
    return total, snow.to_device(st.frombuffer(buf, dtype=st.int32))


@operator
def paged_window_view(block_tables: st.Tensor, ends: st.Tensor, sinks: int, window: int,
                      block_size: int, *, end_offset: int = 0, out=None) -> tuple[st.Tensor, st.Tensor]:
    B = ends.numel()
    _chk(block_tables, "block_tables", st.int32)
    _chk(ends, "ends", ends.dtype)
    w = lib.snowllm_paged_window_blocks(sinks, window, block_size)
    if out is None:
        table = empty(B, w, dtype=st.int32, device="cuda")
        lens = empty(B, dtype=st.int32, device="cuda")
    else:
        table, lens = out
        _chk(table, "window table", st.int32, B, w)
        _chk(lens, "window lengths", st.int32, B)
        if (_overlaps(table, lens) or any(_overlaps(dst, src)
                for dst in out for src in (block_tables, ends))):
            raise SnowLLMError("paged_window_view outputs must not alias other arguments")
    check(lib.snowllm_paged_window_view_shifted(_p(block_tables),block_tables.shape[1],_p(ends),
          {st.int32:0,st.int64:1}.get(ends.dtype,-1),end_offset,B,sinks,window,
          _p(table),w,_p(lens),block_size,_stream()), "paged_window_view")
    return table, lens


@operator
def paged_ring_window(states, lengths, cu, rows, ring_pages, window, page):
    batch = lengths.numel()
    _chk(states, "ring state slots", st.int32, batch)
    _chk(lengths, "ring sequence lengths", st.int32, batch)
    if cu is not None:
        _chk(cu, "cumulative query lengths", st.int32, batch + 1)
    elif rows != batch:
        raise SnowLLMError("single-token ring decode requires one row per request")
    width = lib.snowllm_paged_window_blocks(0, window, page)
    table = empty(batch, width, dtype=st.int32, device=lengths.device)
    visible = empty(batch, dtype=st.int32, device=lengths.device)
    slots = empty(rows, dtype=st.int32, device=lengths.device)
    check(lib.snowllm_paged_ring_window_view(_p(states), ring_pages, _p(lengths), _p(cu),
          batch, window, _p(table), width, _p(visible), _p(slots), page, _stream()),
          "paged_ring_window_view")
    return slots, table, visible


PAGED_DECODE_MAX_Q_TOKENS = lib.snowllm_paged_decode_max_q_tokens()


@operator
def paged_prefill_max_tokens() -> int:
    return lib.snowllm_paged_prefill_max_tokens()


@operator
def paged_decode_num_slots(num_seqs: int) -> int:
    return lib.snowllm_paged_decode_num_slots(num_seqs)


def _index(x: st.Tensor, w: st.Tensor | None,
           out: st.Tensor | None) -> tuple[int, int]:
    if w is None:
        return 0, 0
    _chk(out, "index_out", st.bfloat16, x.shape[0], out.shape[1])
    return _p(w), _p(out)


def _qkv_rows(x, w, scale, v, kv, scratch, proj, path, residual, gamma, eps, index_w, index_out):
    from .inference import _weights
    weights = _weights((w, scale), (v, None), (kv, None))
    check(lib.snowllm_inference_qkv(weights, _p(x), *_projection_norm(x, residual, gamma), eps,
          _p(scratch), _p(proj), x.shape[0], int(path) | _QKV_ROW_MAJOR,
          *_index(x, index_w, index_out), _stream()), "inference_qkv")


@operator
def qkv_proj(x: st.Tensor, w_shuffled: st.Tensor, scratch: st.Tensor,
             proj: st.Tensor, path: Path, residual: st.Tensor | None = None,
             gamma: st.Tensor | None = None, eps: float = 0.0,
             index_w: st.Tensor | None = None,
             index_out: st.Tensor | None = None) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    if ABI_VERSION >= 97:
        return _qkv_rows(x, w_shuffled, None, None, None, scratch, proj, path,
                         residual, gamma, eps, index_w, index_out)
    check(lib.snowllm_qkv_proj(_p(x), *_projection_norm(x, residual, gamma), eps, _p(w_shuffled), _p(scratch),
                               _p(proj), M, int(path), *_index(x, index_w, index_out), _stream()),
          "qkv_proj")


@operator
def qkv_proj_fp8(x: st.Tensor, w_shuffled: st.Tensor, scale: st.Tensor,
                 scratch: st.Tensor, proj: st.Tensor, path: Path,
                 residual: st.Tensor | None = None, gamma: st.Tensor | None = None,
                 eps: float = 0.0, index_w: st.Tensor | None = None,
                 index_out: st.Tensor | None = None) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    if ABI_VERSION >= 97:
        return _qkv_rows(x, w_shuffled, scale, None, None, scratch, proj, path,
                         residual, gamma, eps, index_w, index_out)
    check(lib.snowllm_qkv_proj_fp8(_p(x), *_projection_norm(x, residual, gamma), eps, _p(w_shuffled),
                                   _p(scale), _p(scratch), _p(proj), M, int(path),
                                   *_index(x, index_w, index_out), _stream()), "qkv_proj_fp8")


@operator
def qkv_proj_kquant(x: st.Tensor, w: KQuantProjWeight, scratch: st.Tensor,
                    proj: st.Tensor, path: Path, residual: st.Tensor | None = None,
                    gamma: st.Tensor | None = None, eps: float = 0.0,
                    index_w: st.Tensor | None = None,
                    index_out: st.Tensor | None = None) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    if ABI_VERSION >= 97:
        return _qkv_rows(x, w, None, None, None, scratch, proj, path,
                         residual, gamma, eps, index_w, index_out)
    check(lib.snowllm_qkv_proj_kquant(w.fmt, _p(x), *_projection_norm(x, residual, gamma), eps, _p(w.quant),
                                      _p(w.meta), _p(scratch), _p(proj), M, int(path),
                                      *_index(x, index_w, index_out), _stream()),
          "qkv_proj_kquant")


@operator
def qkv_proj_q_kv_kquant(x: st.Tensor, q: KQuantProjWeight, kv: st.Tensor,
                         scratch: st.Tensor, proj: st.Tensor, path: Path,
                         residual: st.Tensor | None = None,
                         gamma: st.Tensor | None = None, eps: float = 0.0,
                         index_w: st.Tensor | None = None,
                         index_out: st.Tensor | None = None) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, geo().hidden)
    _chk(proj, "proj", st.bfloat16, M, geo().qkv_proj_n)
    if ABI_VERSION >= 97:
        return _qkv_rows(x, q, None, None, kv, scratch, proj, path,
                         residual, gamma, eps, index_w, index_out)
    check(lib.snowllm_qkv_proj_q_kv_kquant(q.fmt, _p(x), *_projection_norm(x, residual, gamma), eps,
                                           _p(q.quant), _p(q.meta), _p(kv), _p(scratch), _p(proj),
                                           M, int(path), *_index(x, index_w, index_out),
                                           _stream()), "qkv_proj_q_kv_kquant")


@operator
def qkv_proj_pair_kquant(x: st.Tensor, qk: KQuantProjWeight, v: KQuantProjWeight,
                         scratch: st.Tensor, proj: st.Tensor, path: Path,
                         residual: st.Tensor | None = None,
                         gamma: st.Tensor | None = None, eps: float = 0.0,
                         index_w: st.Tensor | None = None,
                         index_out: st.Tensor | None = None) -> None:
    M = x.shape[0]
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(proj, "proj", st.bfloat16, M, geo().qkv_proj_n)
    if ABI_VERSION >= 97:
        return _qkv_rows(x, qk, None, v, None, scratch, proj, path,
                         residual, gamma, eps, index_w, index_out)
    check(lib.snowllm_qkv_proj_pair_kquant(qk.fmt, v.fmt, _p(x), *_projection_norm(x, residual, gamma), eps,
                                           _p(qk.quant), _p(qk.meta), _p(v.quant), _p(v.meta),
                                           _p(scratch), _p(proj), M, int(path),
                                           *_index(x, index_w, index_out), _stream()),
          "qkv_proj_pair_kquant")


@operator
def qk_norm(proj: st.Tensor, q_gamma: st.Tensor, k_gamma: st.Tensor, q: st.Tensor,
            k: st.Tensor, eps: float) -> None:
    M, N = proj.shape
    D = q_gamma.numel()
    _chk(proj, "proj", st.bfloat16, M, N)
    _chk(q_gamma, "q_gamma", st.bfloat16, D)
    _chk(k_gamma, "k_gamma", st.bfloat16, D)
    _chk(q, "q", st.bfloat16, M, q.shape[1], D)
    _chk(k, "k", st.bfloat16, M, k.shape[1], D)
    check(lib.snowllm_qk_norm(_p(proj), N, _p(q_gamma), _p(k_gamma), _p(q), _p(k), M,
                              eps, _stream()), "qk_norm")


@operator
def qk_norm_rope(proj: st.Tensor, q_gamma: st.Tensor, k_gamma: st.Tensor,
                 cos: st.Tensor, sin: st.Tensor, q: st.Tensor, k: st.Tensor,
                 eps: float) -> None:
    M, N = proj.shape
    D = q_gamma.numel()
    _chk(proj, "proj", st.bfloat16, M, N)
    _chk(q_gamma, "q_gamma", st.bfloat16, D)
    _chk(k_gamma, "k_gamma", st.bfloat16, D)
    _chk(cos, "cos", st.float32)
    _chk(sin, "sin", st.float32)
    _chk(q, "q", st.bfloat16, M, q.shape[1], D)
    _chk(k, "k", st.bfloat16, M, k.shape[1], D)
    check(lib.snowllm_qk_norm_rope(_p(proj), N, _p(q_gamma), _p(k_gamma), _p(cos),
                                   _p(sin), _p(q), _p(k), M, eps, _stream()), "qk_norm_rope")


@geometry_cache
def _latent_norm_store_layout(rows,width,stride,heads,mode,dtype):
    layout=(ctypes.c_int64*6)()
    check(lib.snowllm_latent_norm_store_layout(rows,width,stride,heads,mode,
          {st.bfloat16:0,st.float32:1}.get(dtype,-1),layout),'latent_norm_store_layout')
    return tuple(layout)


@operator
def latent_norm_store(x, gamma, out, slots=None, cos=None, sin=None, *, mode, heads=1, eps=1e-6):
    """GLM KV (0), DeepSeek raw KV (1), or DeepSeek per-head query (2)."""
    if x.ndim == 3:
        x = x.view(x.shape[0]*x.shape[1], x.shape[-1])
    _chk_rows(x, "latent input", x.dtype)
    rows = x.shape[0]
    dense,pool,gamma_n,rope_rows,rope_cols,slot_rows = _latent_norm_store_layout(
        rows,x.shape[1],x.stride(0),heads,mode,x.dtype)
    _chk(out, "latent output/pool", st.bfloat16)
    if pool:
        if out.numel()%pool:raise SnowLLMError('invalid latent pool capacity')
        _chk(slots,'latent slots',st.int32,slot_rows)
    elif out.numel()!=dense:raise SnowLLMError('query norm/store output size mismatch')
    if gamma_n:_chk(gamma,'latent gamma',st.bfloat16,gamma_n)
    elif gamma is not None:raise SnowLLMError('query norm/store has no gamma')
    if rope_cols:
        _chk(cos,'latent cos',st.float32,rope_rows,rope_cols)
        _chk(sin,'latent sin',st.float32,rope_rows,rope_cols)
    check(lib.snowllm_latent_norm_store(_p(x), x.stride(0), _p(gamma), _p(cos), _p(sin),
        _p(out), _p(slots), rows, heads, mode, int(x.dtype is st.float32), eps, _stream()),
        "latent_norm_store")


@operator
def qk_norm_rope_cache(proj, q_gamma, k_gamma, cos, sin, q=None, v=None, k_cache=None, v_cache=None,
                       slots=None, eps=None, block_size=None, *, k_proj=None, k_scale=None, v_scale=None,
                       qsa_format=0, arena=None):
    """Normalize/rotate QK and publish KV, preserving the original BF16 boundary."""
    g = geo()
    m, n = proj.shape
    d, nk, nh = g.head_size, g.num_kv_heads, g.num_heads
    q = result_tensor(q, proj, m, nh, d, arena=arena)
    _chk(proj, "projection", st.bfloat16, m, n)
    _chk(q_gamma, "q gamma", st.bfloat16, d)
    _chk(k_gamma, "k gamma", st.bfloat16, d)
    _chk(q, "q", st.bfloat16, m, nh, d)
    _chk(cos, "cos", st.float32, m, 64)
    _chk(sin, "sin", st.float32, m, 64)
    _chk(slots, "slot mapping", st.int32, m)
    _chk_rows(v, "v projection", st.bfloat16)
    if v.shape != (m, nk*d) or n < (nh-1)*g.qkv_q_head_stride+d:
        raise SnowLLMError("QK/cache projection shape mismatch")
    if k_proj is None:
        if n < g.qkv_off_k+nk*d:
            raise SnowLLMError("projection does not contain K")
        kp, ks = _p(proj)+g.qkv_off_k*2, n
    else:
        _chk_rows(k_proj, "k projection", st.bfloat16)
        if k_proj.shape[0] != m or k_proj.shape[1] < nk*d:
            raise SnowLLMError("K projection shape mismatch")
        kp, ks = _p(k_proj), k_proj.stride(0)
    if (n % 8 or ks % 8 or v.stride(0) % 8
            or kp % 16 or _p(v) % 16):
        raise SnowLLMError("QK/cache source rows must be aligned to 8 BF16 elements")
    if (k_scale is None) != (v_scale is None):
        raise SnowLLMError("KV scales must be paired")
    dtype = k_cache.dtype if k_scale is None else st.int8
    if k_scale is None and dtype not in (st.uint8, st.bfloat16):
        raise SnowLLMError("BF16 KV pools must contain BF16 elements or raw bytes")
    _chk(k_cache, "k cache", dtype)
    _chk(v_cache, "v cache", dtype)
    if qsa_format:
        if k_scale is not None or dtype != st.uint8 or block_size != g.block_size:
            raise SnowLLMError("Invalid packed QSA KV pool format")
        page_bytes = _qsa_page_bytes(block_size, qsa_format)
        if k_cache.numel() != v_cache.numel() or k_cache.numel() % page_bytes:
            raise SnowLLMError("Invalid packed QSA KV pool size")
    else:
        elements = k_cache.numel()//2 if dtype is st.uint8 else k_cache.numel()
        if (block_size != g.block_size or (dtype is st.uint8 and k_cache.numel() % 2)
                or elements % (block_size*nk*d)
                or k_cache.numel() != v_cache.numel()):
            raise SnowLLMError("KV pool size or block size mismatch")
        if k_scale is not None:
            _chk(k_scale, "k scale", st.bfloat16)
            _chk(v_scale, "v scale", st.bfloat16)
            if k_scale.numel() != k_cache.numel()//32 or v_scale.numel() != v_cache.numel()//d:
                raise SnowLLMError("KV scale size mismatch")
    store = lib.snowllm_qk_norm_rope_cache
    scales = (_p(k_scale), _p(v_scale))
    fmt = (qsa_format or int(k_scale is not None),)
    if ABI_VERSION < 101:
        fmt = ()
        if qsa_format:
            store = (lib.snowllm_qk_norm_rope_cache_nvfp4 if qsa_format == KV_NVFP4
                     else lib.snowllm_qk_norm_rope_cache_qsa_int8)
            scales = ()
    check(store(_p(proj), n, kp, ks, _p(v), v.stride(0),
        _p(q_gamma), _p(k_gamma), _p(cos), _p(sin), _p(q), _p(k_cache), _p(v_cache),
        *scales, _p(slots), m, eps, block_size, *fmt, _stream()), "qk_norm_rope_cache")
    return q


@operator
def qk_norm_rope_split_k(proj: st.Tensor, k_proj: st.Tensor, q_gamma: st.Tensor,
                         k_gamma: st.Tensor, cos: st.Tensor, sin: st.Tensor,
                         q: st.Tensor, k: st.Tensor, eps: float) -> None:
    """qk_norm_rope with k read from its own block -- a cut qkv's second dense [M, N] block."""
    M, N = proj.shape
    D = q_gamma.numel()
    _chk(proj, "proj", st.bfloat16, M, N)
    _chk(k_proj, "k_proj", st.bfloat16, M, k_proj.shape[1])
    _chk(q_gamma, "q_gamma", st.bfloat16, D)
    _chk(k_gamma, "k_gamma", st.bfloat16, D)
    _chk(cos, "cos", st.float32)
    _chk(sin, "sin", st.float32)
    _chk(q, "q", st.bfloat16, M, q.shape[1], D)
    _chk(k, "k", st.bfloat16, M, k.shape[1], D)
    check(lib.snowllm_qk_norm_rope_split_k(_p(proj), N, _p(k_proj), k_proj.stride(0), _p(q_gamma),
                                           _p(k_gamma), _p(cos), _p(sin), _p(q), _p(k), M, eps,
                                           _stream()), "qk_norm_rope_split_k")


@operator
def attn_out_scale_oproj(attn_out: st.Tensor, proj: st.Tensor, w_shuffled: st.Tensor,
                         scratch: st.Tensor, out: st.Tensor, decode: bool) -> None:
    M = attn_out.shape[0]
    _chk(attn_out, "attn_out", st.bfloat16)
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _project_output(attn_out, proj, w_shuffled, None, scratch, out, M, not decode, _ATTN_ROWS)


@operator
def attn_out_scale_oproj_fp8(attn_out: st.Tensor, proj: st.Tensor, w_shuffled: st.Tensor,
                             scale: st.Tensor, scratch: st.Tensor, out: st.Tensor,
                             decode: bool) -> None:
    M = attn_out.shape[0]
    _chk(attn_out, "attn_out", st.bfloat16)
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _project_output(attn_out, proj, w_shuffled, scale, scratch, out, M, not decode, _ATTN_ROWS)


@operator
def attn_out_scale_oproj_kquant(attn_out: st.Tensor, proj: st.Tensor, w: KQuantProjWeight,
                                scratch: st.Tensor, out: st.Tensor, decode: bool) -> None:
    M = attn_out.shape[0]
    _chk(attn_out, "attn_out", st.bfloat16)
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _project_output(attn_out, proj, w, None, scratch, out, M, not decode, _ATTN_ROWS)


@operator
def gated_shuffled_out(gate: st.Tensor | None, row0: int = 0) -> tuple:
    if gate is None:
        return (0, 0, 0)
    _chk(gate, "gate", st.bfloat16, gate.shape[0], gate.shape[1])
    return (_p(gate), gate.shape[1], row0)


def _paged_prefill(q, k_cache, v_cache, out, cu, table, lens, blocks, scale, qmap, block_size, shuf, scales):
    for t, name in ((cu, "cu_seqlens_q"), (table, "block_tables"), (lens, "seq_lens"), (qmap, "q_block_map")):
        _chk(t, name, st.int32)
    prefix = (_p(q), _p(k_cache), _p(v_cache))
    args = (_p(out), _p(cu), _p(table), _p(lens), lens.numel(), table.shape[1], blocks, scale, block_size)
    if ABI_VERSION >= 101:
        status = lib.snowllm_paged_attn_prefill(*prefix, *(scales or (0, 0)), *args, _p(qmap), *shuf,
                                                 int(bool(scales)), _stream())
    elif scales:
        status = lib.snowllm_paged_attn_prefill_int8(*prefix, *scales, *args, _stream(), _p(qmap))
    else:
        status = lib.snowllm_paged_attn_prefill(*prefix, *args, _stream(), _p(qmap), *shuf)
    check(status, "paged_attn_prefill")


@operator
def paged_attn_prefill(q: st.Tensor, k_cache: st.Tensor, v_cache: st.Tensor,
                       out: st.Tensor, cu_seqlens_q: st.Tensor, block_tables: st.Tensor,
                       seq_lens: st.Tensor, total_num_q_blocks: int, scale: float,
                       q_block_map: st.Tensor, block_size: int,
                       shuf: tuple = (0, 0, 0)) -> None:
    _paged_prefill(q, k_cache, v_cache, out, cu_seqlens_q, block_tables, seq_lens,
                   total_num_q_blocks, scale, q_block_map, block_size, shuf, ())


@operator
def dsv4_compressor_pool(kv: st.Tensor, score: st.Tensor | None, ape: st.Tensor | None,
                         gamma: st.Tensor, out: st.Tensor | None, cur_row: st.Tensor,
                         prev_row: st.Tensor | None, coff: int, ratio: int, eps: float,
                         block_size: int, n_work_dev: st.Tensor | None = None,
                         cos: st.Tensor | None = None, sin: st.Tensor | None = None,
                         n_rot: int = 0, pool: st.Tensor | None = None,
                         slots: st.Tensor | None = None, pool_paged: bool = False,
                         kv_new: st.Tensor | None = None,
                         score_new: st.Tensor | None = None,
                         src_row: st.Tensor | None = None) -> None:
    n_work, D = (cur_row.numel(), gamma.numel()) if out is None else out.shape
    if ape is None and (coff != 1 or ratio not in (1, 2)):
        raise SnowLLMError("dsv4_compressor_pool: no APE requires coff=1 and ratio=1 or 2")
    if ape is None and n_rot:
        raise SnowLLMError("dsv4_compressor_pool: V4.1 does not use the FP8 tail")
    if score is None and not (ape is None and ratio == 1):
        raise SnowLLMError("dsv4_compressor_pool: pooling requires gate scores")
    for t, n in ((kv, "kv"), (score, "score"), (ape, "ape"), (gamma, "gamma")):
        if t is not None:
            _chk(t, n, st.float32)
    _chk(cur_row, "cur_row", st.int32, n_work)
    if prev_row is not None:
        _chk(prev_row, "prev_row", st.int32, n_work)
    elif coff == 2:
        raise SnowLLMError("dsv4_compressor_pool: overlapping pooling requires prev_row")
    if out is not None:
        _chk(out, "out", st.bfloat16, n_work, D)
    if pool is not None:
        _chk(pool, "pool", st.bfloat16)
        _chk(slots, "slots", st.int32, n_work)
    if n_work_dev is not None:
        _chk(n_work_dev, "n_work_dev", st.int32, 1)
    if cos is not None:
        _chk(cos, "cos", st.float32, n_work, 32)
        _chk(sin, "sin", st.float32, n_work, 32)
    stride = 0
    if src_row is not None:
        _chk(src_row, "src_row", st.int32, src_row.numel())
        for t, n in ((kv_new, "kv_new"), (score_new, "score_new")):
            if t is not None:
                _chk_rows(t, n, st.float32)
        if kv_new is None or (score_new is None and not (ape is None and ratio == 1)):
            raise SnowLLMError("dsv4_compressor_pool: split pooling requires projected rows")
        stride = kv_new.stride(0)
        if score_new is not None and score_new.stride(0) != stride:
            raise SnowLLMError(f"dsv4_compressor_pool: the split source's two halves are strided "
                               f"{stride} and {score_new.stride(0)} apart")
    check(lib.snowllm_dsv4_compressor_pool(_p(kv), _p(score), _p(ape), _p(gamma), _p(out),
                                           _p(cur_row), _p(prev_row), _p(n_work_dev), D, coff,
                                           ratio, n_work, eps, _p(cos), _p(sin), n_rot,
                                           _p(pool), _p(slots), int(pool_paged), block_size,
                                           _p(kv_new), _p(score_new), _p(src_row), stride,
                                           _stream()), "dsv4_compressor_pool")


@operator
def dsv4_carry_slide(kv: st.Tensor, score: st.Tensor, dst: st.Tensor, src: st.Tensor,
                     dummy: int) -> None:
    layers, rows_per_layer, width = kv.shape
    _chk(kv, "kv", st.float32, layers, rows_per_layer, width)
    _chk(score, "score", st.float32, layers, rows_per_layer, width)
    _chk(dst, "dst", st.int64, dst.numel())
    _chk(src, "src", st.int64, dst.numel())
    check(lib.snowllm_dsv4_carry_slide(_p(kv), _p(score), _p(dst), _p(src), layers, dst.numel(),
                                       rows_per_layer, width, dummy, _stream()),
          "dsv4_carry_slide")


@operator
def dsv4_fp8_kv_quantize(x: st.Tensor, n_rot: int) -> None:
    head_size = x.shape[-1]
    rows = x.numel() // head_size
    _chk(x, "x", st.bfloat16)
    check(lib.snowllm_dsv4_fp8_kv_quantize(_p(x), head_size, n_rot, rows, _stream()),
          "dsv4_fp8_kv_quantize")


@operator
def dsv4_indexer_weights(proj: st.Tensor, out: st.Tensor | None = None, scale: float | None = None,
                         *, arena=None) -> st.Tensor:
    if scale is None:
        raise TypeError("dsv4_indexer_weights requires scale")
    out = result_tensor(out, proj, dtype=st.float32, arena=arena)
    T, heads = out.shape
    bf16 = proj.dtype is st.bfloat16
    _chk_rows(proj, "proj", st.bfloat16 if bf16 else st.float32)
    _chk(out, "out", st.float32, T, heads)
    check(lib.snowllm_dsv4_indexer_weights(_p(proj), _p(out), T, heads, proj.stride(0), bf16,
                                           scale, _stream()), "dsv4_indexer_weights")
    return out


@operator
def dsv4_indexer_scores(q: st.Tensor, k_cache: st.Tensor, block_tables: st.Tensor,
                        weights: st.Tensor, out: st.Tensor, comp_lens: st.Tensor,
                        seq_of_row: st.Tensor, positions: st.Tensor, ratio: int,
                        max_n_comp: int, block_size: int) -> None:
    T, heads, head_dim = q.shape
    B, max_blocks = block_tables.shape
    _chk(q, "q", st.bfloat16)
    _chk(k_cache, "k_cache", st.bfloat16)
    _chk(block_tables, "block_tables", st.int32, B, max_blocks)
    _chk(weights, "weights", st.float32, T, heads)
    _chk(comp_lens, "comp_lens", st.int32, B)
    _chk(seq_of_row, "seq_of_row", st.int32, T)
    _chk(positions, "positions", st.int64, T)
    _chk(out, "out", st.float32, T, out.shape[1])
    check(lib.snowllm_dsv4_indexer_scores(_p(q), _p(k_cache), _p(block_tables), _p(weights),
                                          _p(out), _p(comp_lens), _p(seq_of_row), _p(positions),
                                          ratio, B, T, max_n_comp, out.shape[1], max_blocks, heads,
                                          head_dim, block_size, _stream()),
          "dsv4_indexer_scores")


@operator
def dsv4_indexer_topk_mask(scores: st.Tensor, mask: st.Tensor | None,
                           positions: st.Tensor,
                           comp_lens: st.Tensor, seq_of_row: st.Tensor, ratio: int,
                           topk: int, sel: st.Tensor | None = None,
                           sel_cnt: st.Tensor | None = None) -> None:
    T = scores.shape[0]
    _chk(scores, "scores", st.float32, T, scores.shape[1])
    if mask is not None:
        _chk(mask, "mask", st.int8, T, mask.shape[1])
    elif sel is None:
        raise SnowLLMError("dsv4_indexer_topk_mask: neither a mask nor a list was asked for")
    _chk(positions, "positions", st.int64, T)
    _chk(comp_lens, "comp_lens", st.int32, comp_lens.numel())
    _chk(seq_of_row, "seq_of_row", st.int32, T)
    sel_stride = 0
    if sel is not None:
        if sel_cnt is None:
            raise SnowLLMError("dsv4_indexer_topk_mask: sel was given without sel_cnt")
        sel_stride = sel.shape[1]
        _chk(sel, "sel", st.int32, T, sel_stride)
        _chk(sel_cnt, "sel_cnt", st.int32, T)
        if sel_stride % COMP_MASK_QUANTUM or sel_stride < topk:
            raise SnowLLMError(f"sel stride {sel_stride} must be a multiple of "
                               f"{COMP_MASK_QUANTUM} and at least topk {topk}")
    check(lib.snowllm_dsv4_indexer_topk_mask(_p(scores), _p(mask), _p(sel), _p(sel_cnt),
                                             _p(positions), _p(comp_lens), _p(seq_of_row), T,
                                             scores.shape[1],
                                             0 if mask is None else mask.shape[1], sel_stride,
                                             ratio, topk, _stream()), "dsv4_indexer_topk_mask")


@operator
def dsv4_mla_attn_prefill(q: st.Tensor, k_cache: st.Tensor, v_cache: st.Tensor,
                          out: st.Tensor, cu_seqlens_q: st.Tensor,
                          block_tables: st.Tensor, seq_lens: st.Tensor,
                          total_num_q_blocks: int, scale: float, q_block_map: st.Tensor,
                          sinks: st.Tensor, window: int, block_size: int) -> None:
    B = seq_lens.numel()
    for t, n in ((cu_seqlens_q, "cu_seqlens_q"), (block_tables, "block_tables"),
                 (seq_lens, "seq_lens"), (q_block_map, "q_block_map")):
        _chk(t, n, st.int32)
    _chk(sinks, "sinks", st.float32)
    check(lib.snowllm_dsv4_mla_attn_prefill(_p(q), _p(k_cache), _p(v_cache), _p(out),
                                            _p(cu_seqlens_q), _p(block_tables), _p(seq_lens), B,
                                            block_tables.shape[1], total_num_q_blocks, scale,
                                            _p(q_block_map), _p(sinks), window, block_size,
                                            _stream()),
          "dsv4_mla_attn_prefill")


@operator
def dsv4_mla_attn_prefill_block(q: st.Tensor, k_cache: st.Tensor, v_cache: st.Tensor,
                                out: st.Tensor, cu_seqlens_q: st.Tensor,
                                block_tables: st.Tensor, seq_lens: st.Tensor,
                                total_num_q_blocks: int, scale: float, q_block_map: st.Tensor,
                                sinks: st.Tensor, window: int, block_size: int) -> None:
    B = seq_lens.numel()
    for t, n in ((cu_seqlens_q, "cu_seqlens_q"), (block_tables, "block_tables"),
                 (seq_lens, "seq_lens"), (q_block_map, "q_block_map")):
        _chk(t, n, st.int32)
    _chk(sinks, "sinks", st.float32)
    check(lib.snowllm_dsv4_mla_attn_prefill_block(_p(q), _p(k_cache), _p(v_cache), _p(out),
                                                  _p(cu_seqlens_q), _p(block_tables),
                                                  _p(seq_lens), B, block_tables.shape[1],
                                                  total_num_q_blocks, scale, _p(q_block_map),
                                                  _p(sinks), window, block_size, _stream()),
          "dsv4_mla_attn_prefill_block")


def _sel_stride(sel: st.Tensor | None, sel_cnt: st.Tensor | None, q: st.Tensor,
                kc_cache: st.Tensor) -> int:
    if sel is None:
        return 0
    stride = sel.shape[1]
    _chk(sel, "sel", st.int32, q.shape[0], stride)
    _chk(sel_cnt, "sel_cnt", st.int32, q.shape[0])
    if stride % COMP_MASK_QUANTUM:
        raise SnowLLMError(f"sel stride {stride} must be a multiple of {COMP_MASK_QUANTUM}")
    if kc_cache.numel() * kc_cache.element_size() >= 1 << 31:
        raise SnowLLMError("the compressed KV pool must be smaller than 2147483648 bytes")
    return stride


@operator
def dsv4_mla_attn_prefill_compressed(q: st.Tensor, k_cache: st.Tensor,
                                     v_cache: st.Tensor, out: st.Tensor,
                                     cu_seqlens_q: st.Tensor, block_tables: st.Tensor,
                                     seq_lens: st.Tensor, total_num_q_blocks: int, scale: float,
                                     q_block_map: st.Tensor, sinks: st.Tensor, window: int,
                                     kc_cache: st.Tensor, vc_cache: st.Tensor,
                                     block_tables_c: st.Tensor, comp_lens: st.Tensor,
                                     comp_mask: st.Tensor, block_size: int,
                                     sel: st.Tensor | None = None,
                                     sel_cnt: st.Tensor | None = None) -> None:
    B = seq_lens.numel()
    for t, n in ((cu_seqlens_q, "cu_seqlens_q"), (block_tables, "block_tables"),
                 (seq_lens, "seq_lens"), (q_block_map, "q_block_map"),
                 (block_tables_c, "block_tables_c"), (comp_lens, "comp_lens")):
        _chk(t, n, st.int32)
    _chk(sinks, "sinks", st.float32)
    _chk(comp_mask, "comp_mask", st.int8)
    if comp_mask.shape[1] % COMP_MASK_QUANTUM:
        raise SnowLLMError(f"comp_mask stride {comp_mask.shape[1]} must be a multiple of "
                           f"{COMP_MASK_QUANTUM}")
    sel_stride = _sel_stride(sel, sel_cnt, q, kc_cache)
    check(lib.snowllm_dsv4_mla_attn_prefill_compressed(
        _p(q), _p(k_cache), _p(v_cache), _p(out), _p(cu_seqlens_q), _p(block_tables),
        _p(seq_lens), B, block_tables.shape[1], total_num_q_blocks, scale, _p(q_block_map),
        _p(sinks), window, _p(kc_cache), _p(vc_cache), _p(block_tables_c), _p(comp_lens),
        _p(comp_mask), block_tables_c.shape[1], comp_mask.shape[1], _p(sel), _p(sel_cnt),
        sel_stride, block_size, _stream()), "dsv4_mla_attn_prefill_compressed")


@operator
def dsv4_mla_split_worth(total_num_q_blocks: int) -> bool:
    return bool(lib.snowllm_dsv4_mla_split_worth(total_num_q_blocks))


@operator
def dsv4_mla_split_workspace_bytes(total_num_q_blocks: int) -> int:
    return workspace_capacity('dsv4_mla_split_workspace_bytes', total_num_q_blocks,
                              _workspace.dsv4_mla_split)


@operator
def dsv4_mla_raw_ring_blocks(window: int, chunk_tokens: int, block_size: int) -> int:
    return lib.snowllm_dsv4_mla_raw_ring_blocks(window, chunk_tokens, block_size)


@operator
def dsv4_mla_attn_split_compressed(q: st.Tensor, k_cache: st.Tensor,
                                    v_cache: st.Tensor, out: st.Tensor,
                                    cu_seqlens_q: st.Tensor, block_tables: st.Tensor,
                                    seq_lens: st.Tensor, total_num_q_blocks: int, scale: float,
                                    q_block_map: st.Tensor, sinks: st.Tensor, window: int,
                                    kc_cache: st.Tensor, vc_cache: st.Tensor,
                                    block_tables_c: st.Tensor, comp_lens: st.Tensor,
                                    comp_mask: st.Tensor, workspace: st.Tensor,
                                    block_size: int, sel: st.Tensor | None = None,
                                    sel_cnt: st.Tensor | None = None) -> None:
    B = seq_lens.numel()
    for t, n in ((cu_seqlens_q, "cu_seqlens_q"), (block_tables, "block_tables"),
                 (seq_lens, "seq_lens"), (q_block_map, "q_block_map"),
                 (block_tables_c, "block_tables_c"), (comp_lens, "comp_lens")):
        _chk(t, n, st.int32)
    _chk(sinks, "sinks", st.float32)
    _chk(comp_mask, "comp_mask", st.int8)
    if comp_mask.shape[1] % COMP_MASK_QUANTUM:
        raise SnowLLMError(f"comp_mask stride {comp_mask.shape[1]} must be a multiple of "
                           f"{COMP_MASK_QUANTUM}")
    sel_stride = _sel_stride(sel, sel_cnt, q, kc_cache)
    want = dsv4_mla_split_workspace_bytes(total_num_q_blocks)
    if workspace.numel() < want:
        raise SnowLLMError(f"the split entry wants {want} bytes of workspace at "
                           f"{total_num_q_blocks} query tiles, got {workspace.numel()}")
    check(lib.snowllm_dsv4_mla_attn_split_compressed(
        _p(q), _p(k_cache), _p(v_cache), _p(out), _p(cu_seqlens_q), _p(block_tables),
        _p(seq_lens), B, block_tables.shape[1], total_num_q_blocks, scale, _p(q_block_map),
        _p(sinks), window, _p(kc_cache), _p(vc_cache), _p(block_tables_c), _p(comp_lens),
        _p(comp_mask), block_tables_c.shape[1], comp_mask.shape[1], _p(sel), _p(sel_cnt),
        sel_stride, _p(workspace), block_size, _stream()),
          "dsv4_mla_attn_split_compressed")


def _paged_decode(q, lens, k_cache, v_cache, out, table, plan, workspace, batch, slots, scale,
                  block_size, q_tokens, q_pitch, q_row0, scales):
    _chk(table, "block_tables", st.int32)
    _chk(plan, "plan", st.int32)
    _chk(lens, "seq_lens", st.int32)
    prefix = (_p(q), _p(lens), _p(k_cache), _p(v_cache))
    args = (_p(out), _p(table), _p(plan), batch, table.shape[1], slots, _p(workspace),
            scale, q_tokens, block_size, q_pitch, q_row0)
    if ABI_VERSION >= 101:
        status = lib.snowllm_paged_attn_decode(*prefix, *(scales or (0, 0)), *args, int(bool(scales)), _stream())
    else:
        fn = lib.snowllm_paged_attn_decode_int8 if scales else lib.snowllm_paged_attn_decode
        status = fn(*prefix, *scales, *args, _stream())
    check(status, "paged_attn_decode")


@operator
def paged_attn_decode(q: st.Tensor, seq_lens: st.Tensor, k_cache: st.Tensor,
                      v_cache: st.Tensor, out: st.Tensor, block_tables: st.Tensor,
                      plan: st.Tensor, workspace: st.Tensor, num_seqs: int, num_slots: int,
                      scale: float, block_size: int, q_tokens: int = 1, q_pitch: int = 0,
                      q_row0: int = 0) -> None:
    _paged_decode(q, seq_lens, k_cache, v_cache, out, block_tables, plan, workspace, num_seqs,
                  num_slots, scale, block_size, q_tokens, q_pitch, q_row0, ())


@operator
def attn_oproj_shuffled_a(a_shuffled: st.Tensor, w_shuffled: st.Tensor, out: st.Tensor,
                          M: int) -> None:
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _project_output(a_shuffled, None, w_shuffled, None, None, out, M, True, 0)


@operator
def attn_oproj_shuffled_a_fp8(a_shuffled: st.Tensor, w_shuffled: st.Tensor,
                              scale: st.Tensor, out: st.Tensor, M: int) -> None:
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _project_output(a_shuffled, None, w_shuffled, scale, None, out, M, True, 0)


@operator
def attn_oproj_shuffled_a_kquant(a_shuffled: st.Tensor, w: KQuantProjWeight, out: st.Tensor,
                                 M: int) -> None:
    _chk(out, "out", st.bfloat16, M, out.shape[1])
    _project_output(a_shuffled, None, w, None, None, out, M, True, 0)


@operator
def paged_attn_prefill_int8(q: st.Tensor, k_cache: st.Tensor, v_cache: st.Tensor,
                            k_scale: st.Tensor, v_scale: st.Tensor, out: st.Tensor,
                            cu_seqlens_q: st.Tensor, block_tables: st.Tensor,
                            seq_lens: st.Tensor, total_num_q_blocks: int, scale: float,
                            q_block_map: st.Tensor, block_size: int,
                            shuf: tuple = (0, 0, 0)) -> None:
    if shuf[0]:
        raise SnowLLMError("paged_attn_prefill_int8: the int8 KV prefill has no shuffled-A arm")
    _chk(k_cache, "k_cache", st.int8)
    _chk(v_cache, "v_cache", st.int8)
    _paged_prefill(q, k_cache, v_cache, out, cu_seqlens_q, block_tables, seq_lens,
                   total_num_q_blocks, scale, q_block_map, block_size, shuf, (_p(k_scale), _p(v_scale)))


@operator
def paged_attn_decode_int8(q: st.Tensor, seq_lens: st.Tensor, k_cache: st.Tensor,
                           v_cache: st.Tensor, k_scale: st.Tensor, v_scale: st.Tensor,
                           out: st.Tensor, block_tables: st.Tensor, plan: st.Tensor,
                           workspace: st.Tensor, num_seqs: int, num_slots: int, scale: float,
                           block_size: int, q_tokens: int = 1, q_pitch: int = 0,
                           q_row0: int = 0) -> None:
    _chk(k_cache, "k_cache", st.int8)
    _chk(v_cache, "v_cache", st.int8)
    _paged_decode(q, seq_lens, k_cache, v_cache, out, block_tables, plan, workspace, num_seqs,
                  num_slots, scale, block_size, q_tokens, q_pitch, q_row0, (_p(k_scale), _p(v_scale)))


@operator
def paged_attn_decode_plan(seq_lens: st.Tensor, plan: st.Tensor, num_slots: int,
                           block_size: int, uniform: bool = False) -> None:
    _chk(seq_lens, "seq_lens", st.int32)
    _chk(plan, "plan", st.int32)
    check(lib.snowllm_paged_attn_decode_plan(_p(seq_lens), _p(plan), seq_lens.numel(), num_slots,
                                             block_size, int(uniform), _stream()),
          "paged_attn_decode_plan")
