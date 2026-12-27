# SPDX-License-Identifier: Apache-2.0
"""Tensor and logical metadata descriptors; Kernels owns execution and staging."""
from .operation import operator, workspace_capacity
import ctypes
import math
from .allocation import empty
from snowllm import tensor as st
from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import _overlaps, _p,_stream,_chk,_chk_rows

_TYPES={st.int32:0,st.int64:1,st.float32:2,st.bfloat16:3,st.uint8:4,st.int8:5}


class _Range(ctypes.Structure):
    _fields_=[('out',ctypes.c_void_p)]+[(n,ctypes.c_int64) for n in ('first','step','rows')]+[
        ('type',ctypes.c_int),('table',ctypes.c_void_p)]+[
        (n,ctypes.c_int64) for n in ('table_stride','page','sequence')]


@operator
def metadata_ranges(groups,*,table=None,page=0,out=None):
    """Build logical integer vectors from CPU range descriptors in one native entry.

    Each group is (dtype, [(first, step, rows), ...]); outputs concatenate its ranges.
    The descriptors describe scheduler values, never a launch or kernel variant.
    """
    outputs=[];jobs=[]
    for index,(dtype,ranges) in enumerate(groups):
        count=sum(r[2] for r in ranges)
        dst=empty(count,dtype=dtype,device='cuda') if out is None else out[index][:count]
        _chk(dst, 'metadata output', dtype, count)
        outputs.append(dst)
        off=0
        for r in ranges:
            first,step,n=r[:3]
            sequence=r[3] if len(r)>3 else -1
            if sequence>=0:
                _chk(table,'metadata page table',st.int32,table.shape[0],table.shape[1])
                if sequence>=table.shape[0]:raise SnowLLMError('metadata sequence is outside the page table')
            jobs.append(_Range(_p(dst)+off*dst.element_size(),first,step,n,_TYPES.get(dtype,-1),
                               _p(table) if sequence>=0 else 0,0 if table is None else table.shape[1],page,sequence))
            off+=n
    array=(_Range*len(jobs))(*jobs)
    check(lib.snowllm_metadata_ranges(array,len(jobs),_stream()),'metadata_ranges')
    return outputs


@operator
def fill_ranges_(groups):
    jobs=[]
    for out,first,step in groups:
        if out.dtype not in (st.int32,st.int64):
            raise SnowLLMError('metadata fills require int32 or int64 storage')
        _chk(out,'metadata fill',out.dtype)
        jobs.append(_Range(_p(out),first,step,out.numel(),_TYPES[out.dtype],0,0,0,-1))
    array=(_Range*len(jobs))(*jobs)
    check(lib.snowllm_metadata_ranges(array,len(jobs),_stream()),'metadata_ranges')


class _RowCopy(ctypes.Structure):
    _fields_=[('src',ctypes.c_void_p*2),('dst',ctypes.c_void_p*2),
              ('src_index',ctypes.c_void_p),('dst_index',ctypes.c_void_p)]+[
        (n,ctypes.c_int64) for n in ('rows','width','src_width','src_rows','dst_rows','src_stride','dst_stride')]+[
        (n,ctypes.c_int) for n in ('src_type','dst_type','index_type','fields')]


@operator
def index_copy(out, dim, indices, value):
    if not (out.is_meta or indices.is_meta or value.is_meta):
        if dim == 0 and value.dtype != out.dtype:
            job = _copy_descriptor(out, value, dst_index=indices)
            # Multimodal features and the residual stream have disjoint storage.
            check(lib.snowllm_row_copy(ctypes.byref(job), None, 0, _stream()), 'index_copy')
        else:
            out.index_copy_(dim, indices, value)
    return out


def _matrix(t):
    if not t.ndim:raise SnowLLMError('row copy needs a row axis')
    if t.ndim==1:return t.as_strided((t.numel(),1),(t.stride(0),1))
    return t.view(t.shape[0],math.prod(t.shape[1:]))


def _copy_descriptor(dst,src,*,src_index=None,dst_index=None,count=None):
    sources=src if isinstance(src,tuple) else (src,)
    targets=dst if isinstance(dst,tuple) else (dst,)
    if len(sources)!=len(targets):raise SnowLLMError('row copy field counts differ')
    ss,dd=tuple(map(_matrix,sources)),tuple(map(_matrix,targets))
    values = (*ss,*dd,src_index,dst_index)
    address = _p
    if any(t is not None and t.device.type=='meta' for t in values):
        bases,at = {},4096
        # Native layout queries inspect pointer ranges, never tensor contents.
        def address(t):
            nonlocal at
            if t is None:return 0
            storage = t.untyped_storage()
            key = storage._cdata
            if key not in bases:
                bases[key] = at
                at += -(-(storage.nbytes()+4096)//4096)*4096
            return bases[key]+t.storage_offset()*t.element_size()
    a,b=ss[0],dd[0]
    for tensors,name in ((ss,'source'),(dd,'destination')):
        first=tensors[0]
        for t in tensors:
            _chk_rows(t,'row copy '+name,first.dtype)
            if t.shape!=first.shape or t.stride()!=first.stride():
                raise SnowLLMError('row copy fields must have matching row layouts')
    indices=[i for i in (src_index,dst_index) if i is not None]
    index_type=0
    if indices:
        index_type=_TYPES.get(indices[0].dtype,-1)
        for i in indices:_chk(i,'row copy indices',indices[0].dtype,i.numel())
        if any(i.numel()!=indices[0].numel() for i in indices):
            raise SnowLLMError('row copy index counts differ')
    n=(indices[0].numel() if indices else min(a.shape[0],b.shape[0])) if count is None else count
    if any(i.numel()<n for i in indices):raise SnowLLMError('row copy index buffer is too small')
    step=_RowCopy((ctypes.c_void_p*2)(*[address(t) for t in ss]),
                  (ctypes.c_void_p*2)(*[address(t) for t in dd]),address(src_index),address(dst_index),
                  n,b.shape[1],a.shape[1],a.shape[0],b.shape[0],a.stride(0),b.stride(0),
                  _TYPES.get(a.dtype,-1),_TYPES.get(b.dtype,-1),index_type,len(ss))
    return step


def _copy_workspace_size(step):
    need = lib.snowllm_row_copy_workspace_bytes(ctypes.byref(step))
    from .trace import planning
    if need and planning():
        bound = _RowCopy.from_buffer_copy(step)
        # Indexed in-place staging is bounded by the participating row capacities.
        bound.rows = max(step.rows,step.src_rows,step.dst_rows)
        if not step.src_index:bound.rows = min(bound.rows,step.src_rows)
        if not step.dst_index:bound.rows = min(bound.rows,step.dst_rows)

        def query(rows):
            bound.rows = rows
            return lib.snowllm_row_copy_workspace_bytes(ctypes.byref(bound))

        key = ('row_copy', step.width, step.src_width, step.src_stride, step.dst_stride,
               step.src_type, step.dst_type, step.index_type, step.fields,
               bool(step.src_index), bool(step.dst_index))
        need = workspace_capacity(key, bound.rows, query)
    return need


@operator
def copy_rows(dst,src,*,src_index=None,dst_index=None,count=None):
    step=_copy_descriptor(dst,src,src_index=src_index,dst_index=dst_index,count=count)
    b=dst[0] if isinstance(dst,tuple) else dst
    need=_copy_workspace_size(step)
    ws=empty(need,dtype=st.uint8,device=b.device)
    check(lib.snowllm_row_copy(ctypes.byref(step),_p(ws),need,_stream()),'row_copy')
    return dst


@operator
def copy_batch(targets,sources):
    if len(targets)!=len(sources):raise SnowLLMError('copy batch counts differ')
    jobs=(_RowCopy*len(targets))(*[_copy_descriptor(a,b) for a,b in zip(targets,sources)])
    need=max((_copy_workspace_size(job) for job in jobs),default=0)
    ws=empty(need,dtype=st.uint8,device=targets[0].device)
    check(lib.snowllm_row_copies(jobs,len(jobs),_p(ws),need,_stream()),'row_copies')


@operator
def copy_tensor(dst,src):
    if dst.shape!=src.shape or dst.ndim>8:
        raise SnowLLMError('tensor copy requires matching shapes with at most eight axes')
    for t in (dst,src):
        if t.dtype not in _TYPES:
            raise SnowLLMError('unsupported tensor copy dtype')
        if not t.is_cuda and t.device.type!='meta':
            raise SnowLLMError('tensor copy requires device tensors')
    if not dst.numel():return dst
    reach=1
    for stride,size in sorted(zip(dst.stride(),dst.shape)):
        if size>1:
            if stride<reach:raise SnowLLMError('tensor copy destination overlaps itself')
            reach+=(size-1)*stride
    if dst.device.type!='meta' and src.device.type!='meta':
        sp,dp=_p(src),_p(dst)
        if sp==dp and src.dtype==dst.dtype and src.stride()==dst.stride():return dst
        if _overlaps(src,dst):
            raise SnowLLMError('stage aliased tensor copies in the planned arena')
    shape=(ctypes.c_int64*src.ndim)(*src.shape)
    ss=(ctypes.c_int64*src.ndim)(*src.stride())
    ds=(ctypes.c_int64*dst.ndim)(*dst.stride())
    check(lib.snowllm_tensor_copy(_p(src),_p(dst),shape,ss,ds,src.ndim,
          _TYPES[src.dtype],_TYPES[dst.dtype],_stream()),'tensor_copy')
    return dst


@operator
def copy_from_host(dst,data):
    _chk(dst,'host upload destination',dst.dtype)
    payload=memoryview(data)
    if not payload.c_contiguous or payload.nbytes!=dst.nbytes:
        raise SnowLLMError('host upload byte count or layout does not match its destination')
    if not payload.nbytes:return dst
    if st.cuda.is_current_stream_capturing():
        raise SnowLLMError('pageable host uploads cannot be captured')
    source=(ctypes.c_char_p(payload.tobytes()) if payload.readonly else
            (ctypes.c_uint8*payload.nbytes).from_buffer(payload))
    check(lib.snowllm_copy_from_host(_p(dst),source,payload.nbytes,_stream()),'copy_from_host')
    return dst


@operator
def gather_rows(src: st.Tensor, ids: st.Tensor, *, out: st.Tensor | None = None) -> st.Tensor:
    if out is None:
        out = empty((ids.numel(), *src.shape[1:]), dtype=src.dtype, device=src.device)
    copy_rows(out, src, src_index=ids)
    return out


@operator
def causal_compress_mask(positions,lengths,seq,ratio,stride,*,out=None):
    m=positions.numel();_chk(positions,'mask positions',st.int64,m)
    _chk(lengths,'compressed lengths',st.int32,lengths.numel());_chk(seq,'mask sequences',st.int32,m)
    out=(empty(m,stride,dtype=st.int8,device=positions.device) if out is None
         else out[:m*stride].view(m,stride))
    _chk(out, 'compressed mask', st.int8, m, stride)
    check(lib.snowllm_causal_compress_mask(_p(positions),_p(lengths),_p(seq),_p(out),m,
          lengths.numel(),stride,ratio,_stream()),'causal_compress_mask')
    return out


def qsa_prefill_metadata_available():
    return ABI_VERSION >= 101 or hasattr(lib, 'snowllm_qsa_prefill_metadata')


@operator
def qsa_metadata(states,positions,lens,m,ratio,heads,weight,prefill,arena,*,max_prefill_seqs=0,
                 cu=None, job_row=None):
    b=lens.numel();slots=states.view(b,-1);pos=positions[:,:m]
    _chk(slots,'QSA states',st.int32,b,slots.shape[1]);_chk_rows(pos,'QSA positions',st.int64)
    _chk(lens,'QSA lengths',st.int32,b)
    # The same prefill plan serves one request and a packed ragged batch. Token
    # capacity alone does not bound these per-request arrays. Reserve the engine's
    # request capacity while exposing only the live rows to the native operator.
    capacity=min(max_prefill_seqs,m) if prefill and max_prefill_seqs else b
    if capacity < b:
        raise SnowLLMError('QSA batch exceeds its prefill request capacity')
    resume=arena.new(capacity,dtype=st.int32)[:b]
    snaps=arena.new(capacity,min(slots.shape[1],m//b),dtype=st.int32)[:b]
    out_pos=arena.new(pos.shape[0],m,dtype=st.int64)
    comp=arena.new(capacity,dtype=st.int32)[:b];weights=arena.new(m,heads,dtype=st.float32)
    cells=arena.new(m,dtype=st.int64)
    args = (*[_p(t) for t in (slots,pos,lens,resume,snaps,out_pos,comp,weights,cells)],
            b,m,slots.shape[1],pos.shape[0],pos.stride(0),ratio,heads,weight)
    if job_row is not None:
        _chk(cu,'QSA cumulative lengths',st.int32,b+1)
        _chk(job_row,'QSA job-local row map',st.int32,m)
    if ABI_VERSION >= 101:
        segmented = job_row is not None
        check(lib.snowllm_qsa_metadata(*args, int(prefill or segmented), _p(cu) if segmented else 0,
                                       _p(job_row), _stream()), 'qsa_metadata')
    elif job_row is not None:
        check(lib.snowllm_qsa_prefill_metadata(*args,_p(cu),_p(job_row),_stream()),'qsa_prefill_metadata')
    else:
        check(lib.snowllm_qsa_metadata(*args,int(prefill),_stream()),'qsa_metadata')
    return resume,snaps.view(-1),out_pos,comp,weights,cells


@operator
def spec_accept(tokens,drafts,*,out=None):
    b,t=tokens.shape;_chk_rows(tokens,'verified tokens',st.int64);_chk_rows(drafts,'draft tokens',st.int64)
    if drafts.shape!=(b,t-1):raise SnowLLMError('draft and verify token shapes differ')
    if out is None:out=empty(b,dtype=st.int64,device=tokens.device)
    _chk(out,'accepted lengths',st.int64,b)
    check(lib.snowllm_spec_accept(_p(tokens),_p(drafts),_p(out),b,t,tokens.stride(0),drafts.stride(0),_stream()),'spec_accept')
    return out


@operator
def spec_first_metadata(tokens,accepted,cached,table,page,*,out=None):
    b,t=tokens.shape;_chk_rows(tokens,'verified tokens',st.int64)
    _chk(accepted,'accepted lengths',st.int64,b);_chk(cached,'cached lengths',st.int64,b)
    _chk(table,'spec table',st.int32,b,table.shape[1])
    if out is None:
        out=(empty(b*t,dtype=st.int64,device=tokens.device),
             empty(b*t,dtype=st.int32,device=tokens.device),
             empty(b,dtype=st.int64,device=tokens.device))
    ids,slots,rows=out
    for v,name,dtype,n in ((ids,'draft IDs',st.int64,b*t),(slots,'draft slots',st.int32,b*t),
                          (rows,'accepted rows',st.int64,b)):
        _chk(v,name,dtype,n)
    check(lib.snowllm_spec_first_metadata(*[_p(v) for v in (tokens,accepted,cached,table,ids,slots,rows)],
          b,t,tokens.stride(0),table.shape[1],page,_stream()),'spec_first_metadata')
    return ids,slots,rows


@operator
def spec_step_table_width(sinks,window,page):
    return lib.snowllm_spec_step_table_width(sinks,window,page)


@operator
def spec_step_metadata(cached,accepted,delta,table,step,page,sinks,window,*,out=None):
    b=cached.numel()
    for t in (cached,accepted,delta):_chk(t,'spec lengths/deltas',st.int64,b)
    _chk(table,'spec table',st.int32,b,table.shape[1])
    width=spec_step_table_width(sinks,window,page)
    if out is None:
        out=(empty(3,b,dtype=st.int64,device=table.device),
             empty(b,dtype=st.int32,device=table.device),
             empty(b,dtype=st.int32,device=table.device),
             empty(b,dtype=st.int64,device=table.device),
             empty(b,width,dtype=st.int32,device=table.device) if width else table)
    pos,slots,lens,ends,out_table=out
    _chk(pos,'draft positions',st.int64,3,b)
    for v,name,dtype in ((slots,'draft slots',st.int32),(lens,'draft lengths',st.int32),
                         (ends,'draft ends',st.int64)):
        _chk(v,name,dtype,b)
    _chk(out_table,'draft table',st.int32,b,width or table.shape[1])
    check(lib.snowllm_spec_step_metadata(*[_p(v) for v in (cached,accepted,delta,table,pos,slots,lens,ends,out_table)],
          b,step,table.shape[1],out_table.shape[1],page,sinks,window,_stream()),'spec_step_metadata')
    return pos,slots,out_table,lens


@operator
def draft_metadata(requests,i64,i32,lens,block,mask):
    _chk(requests,'draft requests',st.int64,4,lens.numel())
    b=lens.numel();m=b*block
    _chk(i64,'draft i64 metadata',st.int64,3*m);_chk(i32,'draft i32 metadata',st.int32,4*m)
    _chk(lens,'draft lengths',st.int32,b)
    check(lib.snowllm_draft_metadata(*[_p(t) for t in (requests,i64,i32,lens)],b,block,mask,_stream()),'draft_metadata')
