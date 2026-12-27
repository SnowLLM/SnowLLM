# SPDX-License-Identifier: Apache-2.0
from . import _workspace
from .operation import operator, geometry_cache, workspace_capacity
import ctypes
from math import prod
from types import SimpleNamespace

from .allocation import empty, empty_like, result_tensor
from snowllm import tensor as st

from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import _chk, _p, _stream
from .inference import _Weight, _weight
from .trace import planning


def _projection_weight(p):
    # Marshal storage only; no implementation or workspace selection in Python.
    if (dense := p.dense) is not None:
        _chk(dense, 'GLM dense weight', dense.dtype, p.n, p.k)
        kind = {st.bfloat16: 0, st.float32: 4}.get(dense.dtype, -2)
        return _Weight((ctypes.c_void_p*3)(_p(dense), 0, 0), 0, kind, 0)
    # Shuffled weights may live in mapped host memory under device placement.
    packed = p.quant
    for t in (packed.quant, packed.meta):
        if t.dtype is not st.uint8 or not t.is_contiguous():
            raise SnowLLMError('GLM quantized weight buffers must be contiguous bytes')
    return _weight(packed)


@geometry_cache
def _projection_plan(m,n,k,kind,fmt,output_type):
    weight=_Weight(kind=kind,fmt=fmt)
    if ABI_VERSION >= 102:
        jobs = (_ProjectionJob * 1)(_ProjectionJob(weight, 0, n, k, n))
        return _job_plan(jobs, m, k, output_type)
    plan=(ctypes.c_int64*4)()
    check(lib.snowllm_glm_projection_plan(ctypes.byref(weight),m,n,k,output_type,plan),
          'glm_projection_plan')
    return tuple(plan)


def _projection_capacity(m,n,k,kind,fmt,dtype,*,reserve=False):
    output = {st.bfloat16:0,st.float32:1}.get(dtype,-1)
    plan = _projection_plan(m,n,k,kind,fmt,output)
    if not reserve and not planning():
        return plan
    key = ('glm_projection',n,k,kind,fmt,output)
    need = workspace_capacity(key,m,
        lambda rows:_projection_plan.__wrapped__(rows,n,k,kind,fmt,output)[2], reserve=reserve)
    return plan[:2]+(need,plan[3])


@operator
def projection_plan(p,m,dtype):
    w=_projection_weight(p)
    return _projection_capacity(m,p.n,p.k,w.kind,w.fmt,dtype)


@operator
def projection_storage_plan(m,n,k,dtype=st.bfloat16,*,fmt=None,weight_dtype=None):
    """Plan from storage metadata during memory budgeting, without live weight pointers."""
    kind=2 if fmt is not None else {st.bfloat16:0,st.float32:4}.get(weight_dtype,-2)
    return _projection_capacity(m,n,k,kind,0 if fmt is None else fmt,dtype,reserve=True)


@operator
def projection(p, x, out=None, workspace=None, *, dtype=st.bfloat16, arena=None):
    m = x.shape[0]
    n, k, need, _ = projection_plan(p, m, out.dtype if out is not None else dtype)
    out = result_tensor(out, x, m, n, dtype=dtype, arena=arena)
    _chk(x,'GLM projection input',st.bfloat16,m,k)
    _chk(out,'GLM projection output',out.dtype,m,n)
    if workspace is None and need:
        workspace = (arena.workspace(need) if arena is not None else
                     empty(need, dtype=st.uint8, device=x.device))
    if workspace is not None:_chk(workspace,'GLM projection workspace',st.uint8)
    capacity=0 if workspace is None else workspace.nbytes
    if capacity<need:raise SnowLLMError(f'GLM projection needs {need} workspace bytes')
    weight=_projection_weight(p)
    if ABI_VERSION >= 102:
        jobs = (_ProjectionJob * 1)(_ProjectionJob(weight, _p(out), n, k, n))
        _launch_projection(jobs, x, workspace, int(out.dtype == st.float32))
        return out
    check(lib.snowllm_glm_projection(ctypes.byref(weight),_p(x),_p(out),_p(workspace),
          capacity,m,n,k,{st.bfloat16:0,st.float32:1}.get(out.dtype,-1),_stream()),
          'glm_projection')
    return out


@operator
def sparse_geometry(cfg):
    check(lib.snowllm_glm_sparse_geometry(*(cfg[n] for n in ('num_attention_heads',
          'kv_lora_rank','index_n_heads','index_head_dim','index_kpool','index_topk'))),
          'glm_sparse_geometry')


class _ProjectionJob(ctypes.Structure):
    _fields_=[('weight',_Weight),('out',ctypes.c_void_p)]+[
        (n,ctypes.c_int) for n in ('n','k','stride')]


def _job_plan(jobs, rows, k, mode, heads=0):
    plan = (ctypes.c_int64 * 4)()
    check(lib.snowllm_glm_projection_plan(jobs, len(jobs), rows, k, mode, heads, plan),
          'glm_projection_plan')
    return tuple(plan)


def _launch_projection(jobs, x, workspace, mode, heads=0, weights=None, gamma=None, eps=0., hidden=None):
    capacity = 0 if workspace is None else workspace.nbytes
    check(lib.snowllm_glm_projection(jobs, len(jobs), x.shape[0], x.shape[-1], mode, heads,
          _p(x), _p(weights), _p(gamma), eps, _p(hidden), _p(workspace), capacity, _stream()),
          'glm_projection')


def _projection_jobs(m,projections,outputs):
    if not projections or len(projections)!=len(outputs):
        raise SnowLLMError('GLM fanout needs matching nonempty weights and outputs')
    jobs=(_ProjectionJob*len(projections))()
    jobs._snowllm_tensors = [out for out,_ in outputs]
    for i,(p,(out,col)) in enumerate(zip(projections,outputs)):
        _chk(out,'fanout output',st.bfloat16,m,out.shape[1])
        if col<0 or col+p.n>out.shape[1]:raise SnowLLMError('GLM fanout output is too small')
        jobs[i]=_ProjectionJob(_projection_weight(p),_p(out)+col*2,p.n,p.k,out.shape[1])
    return jobs


@operator
def projection_fanout_prepare(x,projections,outputs):
    m,k=x.shape
    _chk(x,'fanout input',st.bfloat16,m,k)
    jobs=_projection_jobs(m,projections,outputs)
    return jobs,_fanout_capacity(jobs,m,k)


def _fanout_capacity(jobs, m, k, heads=None):
    key = ('glm_fanout', k, heads, tuple((j.weight.kind,j.weight.fmt,j.n,j.k,j.stride) for j in jobs))
    if ABI_VERSION >= 102:
        return workspace_capacity(key, m, lambda rows: _job_plan(jobs, rows, k, 2, heads or 0)[2])
    if heads is not None:
        return workspace_capacity(key, m,
            lambda rows: lib.snowllm_glm_hc_projection_workspace_bytes(jobs, len(jobs), rows, heads, k))
    return workspace_capacity(key,m,
        lambda rows:lib.snowllm_glm_projection_fanout_workspace_bytes(jobs,len(jobs),rows,k))


@operator
def projection_fanout(x,jobs,workspace):
    m,k=x.shape
    _chk(x,'fanout input',st.bfloat16,m,k)
    if workspace is not None:_chk(workspace,'fanout workspace',st.uint8)
    if ABI_VERSION >= 102:
        return _launch_projection(jobs, x, workspace, 2)
    capacity=0 if workspace is None else workspace.nbytes
    need=lib.snowllm_glm_projection_fanout_workspace_bytes(jobs,len(jobs),m,k)
    if capacity<need:raise SnowLLMError(f'GLM projection fanout needs {need} workspace bytes')
    check(lib.snowllm_glm_projection_fanout(_p(x),jobs,len(jobs),m,k,_p(workspace),capacity,
          _stream()),'glm_projection_fanout')


@operator
def hc_projection_prepare(streams,projections,outputs):
    m,h,k=streams.shape
    _chk(streams,'HC projection streams',st.bfloat16,m,h,k)
    jobs=_projection_jobs(m,projections,outputs)
    return jobs, _fanout_capacity(jobs, m, k, h)


@operator
def hc_projection(streams,weights,gamma,eps,hidden,jobs,workspace):
    m,h,k=streams.shape
    _chk(streams,'HC projection streams',st.bfloat16,m,h,k)
    _chk(weights,'HC connection weights',st.float32,m,h*h+2*h)
    _chk(gamma,'HC projection gamma',st.bfloat16,k)
    _chk(hidden,'HC projection hidden',st.bfloat16,m,k)
    if workspace is not None:_chk(workspace,'HC projection workspace',st.uint8)
    if ABI_VERSION >= 102:
        return _launch_projection(jobs, streams, workspace, 2, h, weights, gamma, eps, hidden)
    capacity=0 if workspace is None else workspace.nbytes
    need=lib.snowllm_glm_hc_projection_workspace_bytes(jobs,len(jobs),m,h,k)
    if capacity<need:raise SnowLLMError(f'GLM HC projection needs {need} workspace bytes')
    check(lib.snowllm_glm_hc_projection(_p(streams),_p(weights),_p(gamma),eps,_p(hidden),
          jobs,len(jobs),m,h,k,_p(workspace),capacity,_stream()),'glm_hc_projection')


@operator
def prepare_embedding(batch, weight, max_pools, ids=None, arena=None):
    """Gather embeddings and derive sparse metadata in the same launch."""
    ids = batch.input_ids if ids is None else ids
    m,b = batch.input_ids.numel(),batch.batch_size
    _chk(ids,"embedding IDs",st.int64,m)
    _chk(weight,"embedding weight",st.bfloat16,weight.shape[0],4096)
    _chk(batch.seq_lens,"sequence lengths",st.int32,b)
    if batch.cu_seqlens is not None:
        _chk(batch.cu_seqlens,"cumulative lengths",st.int32,b+1)
    elif m != b:
        raise SnowLLMError("GLM variable-length batch requires cu_seqlens")
    def new(*shape, dtype):
        return (arena.new(*shape,dtype=dtype) if arena is not None else
                empty(shape,dtype=dtype,device=weight.device))
    out = new(m,4096,dtype=weight.dtype)
    # Always reserve cu, including implicit single-token decode. The same
    # allocation sequence then covers explicit and implicit sequence boundaries.
    cu = new(b+1,dtype=st.int32)
    pools = new(b,dtype=st.int32)
    rows = new(m,dtype=st.int32)
    pos = new(m,dtype=st.int64)
    qmap = new(m,2,dtype=st.int32)
    check(lib.snowllm_glm_prepare_embedding(*[_p(t) for t in (ids,weight,batch.cu_seqlens,
          batch.seq_lens,out,cu,pools,rows,pos,qmap)],m,b,_stream()),"glm_prepare_embedding")
    return out,SimpleNamespace(cu=cu,pool_lens=pools,row_seq=rows,positions=pos,
                               qmap=qmap,max_pools=max_pools)


@operator
def kda(qkv, forget, beta, conv, a_log, dt, batch, history, state, lower_bound, arena=None, *, ckpt=None):
    m, h = qkv.shape[0], beta.shape[1]
    slots = state.shape[0]
    for t, name, shape in ((qkv, "qkv", (m, 3*h*128)), (forget, "forget", (m,h*128)),
                           (beta, "beta", (m,h)), (history, "history", (slots,3,3,h,128))):
        _chk(t, name, st.bfloat16, *shape)
    for t, name, shape in ((conv, "conv", (3*h*128,4)), (a_log, "a_log", (h,)),
                           (dt, "dt", (h*128,)), (state, "state", (slots,h,128,128))):
        _chk(t, name, st.float32, *shape)
    spec = getattr(batch,"chunk_decode",False)
    _chk(batch.state_indices, "state_indices", st.int32, m if spec else batch.batch_size)
    if batch.cu_seqlens is not None:
        _chk(batch.cu_seqlens, "cu_seqlens", st.int32, batch.batch_size+1)
    if batch.has_state is not None:
        _chk(batch.has_state, "has_state", st.int32, batch.batch_size)
    out = (arena.new(m,h,128) if arena is not None else
           empty(m,h,128,dtype=st.bfloat16,device=qkv.device))
    fn = lib.snowllm_glm_kda_spec if spec else lib.snowllm_glm_kda_checkpoint
    tensors = [qkv, forget, beta, conv, a_log, dt, batch.cu_seqlens, batch.state_indices,
               batch.has_state, history, state, out]
    sizes = [m, batch.batch_size, h]
    n = getattr(batch, "ckpt_n", 0)
    if n and ckpt is not None:
        if spec or not batch.is_prefill or batch.cu_seqlens is None:
            raise SnowLLMError("KDA checkpoints require a prefill batch")
        ch, cs = ckpt
        _chk(batch.ckpt_at, "ckpt_at", st.int32, batch.batch_size, n)
        _chk(batch.ckpt_slots, "ckpt_slots", st.int32, batch.batch_size, n)
        _chk(ch, "ckpt_history", st.bfloat16, cs.shape[0], 3, 3, h, 128)
        _chk(cs, "ckpt_state", st.float32, cs.shape[0], h, 128, 128)
        tensors.extend((batch.ckpt_at, batch.ckpt_slots, ch, cs))
        sizes.append(n)
    elif not spec:
        tensors.extend((None, None, None, None))
        sizes.append(0)
    check(fn(*map(_p, tensors), *sizes, lower_bound,
                 _stream()), "glm_kda")
    return out


@operator
def sparse_produce(key, gate, ape, carry_k, carry_g, cu, lens, states, mapping, latent, index, kv, bs, spec=False, source_offset=0, *, accepted=None):
    """Publish index/carry; latent=None means the fused norm already stored KV."""
    m, b = key.shape[0], lens.numel()
    slots = carry_k.shape[0]
    for t, name, shape in ((key, "key", (m,128)), (gate, "gate", (m,128)),
                           (carry_k, "carry_k", (slots,4,128)),
                           (carry_g, "carry_g", (slots,4,128))):
        _chk(t, name, st.bfloat16, *shape)
    if latent is not None:
        _chk(latent, "latent", st.bfloat16, m, 512)
    _chk(ape, "ape", st.float32, 4, 128)
    for t, name, n in ((cu,"cu",b+1), (lens,"lens",b), (states,"states",m if spec else b), (mapping,"mapping",m)):
        _chk(t, name, st.int32, n)
    _chk(index, "index", st.bfloat16)
    _chk(kv, "kv", st.bfloat16)
    tensors = [key,gate,ape,carry_k,carry_g,cu,lens,states,mapping,latent,index,kv]
    fn = lib.snowllm_glm_sparse_produce_step
    if accepted is not None:
        if spec:
            raise SnowLLMError("accepted lengths apply only to canonical draft carry")
        _chk(accepted,"accepted lengths",st.int64,b)
        if ABI_VERSION < 101:
            fn = lib.snowllm_glm_sparse_produce_accepted
    if ABI_VERSION >= 101 or accepted is not None:
        tensors.append(accepted)
    check(fn(*map(_p,tensors),m,b,bs,spec,source_offset,_stream()), "glm_sparse_produce")


@operator
def sparse_attention(q, kv, index, iq, iw, batch, meta, topk, scale, workspace, sinks, arena=None):
    """Native sparse selection/MLA pipeline with opaque shared scratch."""
    m = q.shape[0]
    b, table_stride = batch.block_tables.shape
    _chk(workspace, "sparse workspace", st.uint8)
    if workspace.numel()<sparse_workspace_bytes(m,meta.max_pools,topk):
        raise SnowLLMError("GLM sparse MLA workspace is too small for these rows")
    _chk(q, "q", st.bfloat16, m, 64, 512)
    _chk(iq, "iq", st.bfloat16, m, 32, 128)
    _chk(iw, "iw", st.float32, m, 32)
    for t,name,dtype,shape in (
        (kv,"kv",st.bfloat16,()), (index,"index",st.bfloat16,()),
        (batch.block_tables,"block tables",st.int32,(b,table_stride)),
        (batch.seq_lens,"sequence lengths",st.int32,(b,)),
        (meta.cu,"cumulative lengths",st.int32,(b+1,)),
        (meta.pool_lens,"pool lengths",st.int32,(b,)),
        (meta.row_seq,"row sequences",st.int32,(m,)),
        (meta.positions,"positions",st.int64,(m,)),
        (meta.qmap,"query map",st.int32,()),
        (sinks,"attention sinks",st.float32,(q.shape[1],)),
    ):
        _chk(t,name,dtype,*shape)
    if meta.qmap.numel() != 2*m:
        raise SnowLLMError("GLM sparse query map needs a sequence/row pair per query")
    out = arena.like(q) if arena is not None else empty_like(q)
    check(lib.snowllm_glm_sparse_attention(*[_p(t) for t in (
          q,kv,index,iq,iw,out,meta.cu,batch.block_tables,batch.seq_lens,meta.qmap,
          meta.pool_lens,meta.row_seq,meta.positions,sinks,workspace)],
          b,table_stride,m,meta.max_pools,topk,scale,workspace.numel(),_stream()),
          "glm_sparse_attention")
    return out


@geometry_cache
@operator
def sparse_workspace_bytes(m, max_pools, topk):
    if _workspace.glm_sparse_attention is None:
        raise SnowLLMError("the kernels library does not support this GLM sparse operation")
    return workspace_capacity('glm_sparse_attention', m, _workspace.glm_sparse_attention,
                              max_pools, topk)


@operator
def sparse_cache_gather(kv, slots, block_size):
    _chk(kv, "GLM latent cache", st.bfloat16, kv.shape[0], 512)
    _chk(slots, "GLM cache slots", st.int32, slots.numel())
    out = empty(slots.numel(), 512, device=kv.device, dtype=kv.dtype)
    check(lib.snowllm_glm_sparse_cache_gather(_p(kv), _p(slots), _p(out), slots.numel(),
          kv.shape[0], block_size, _stream()), "glm_sparse_cache_gather")
    return out


@operator
def pack_qkv(q, k, v, out=None, *, arena=None):
    m, n = q.shape
    out = result_tensor(out, q, m, 3 * n, arena=arena)
    for value, name in ((q, "q"), (k, "k"), (v, "v")):
        _chk(value, name, st.bfloat16, m, n)
    _chk(out, "packed QKV", st.bfloat16, m, 3 * n)
    check(lib.snowllm_glm_pack_qkv(_p(q), _p(k), _p(v), _p(out), m, n, _stream()),
          "glm_pack_qkv")
    return out


@operator
def hc_mean(streams, out=None, ids=None, *, arena=None):
    m = streams.shape[0] if ids is None else ids.numel()
    n = streams.shape[-1]
    out = result_tensor(out, streams, m, n, arena=arena)
    _chk(streams, "HC streams", st.bfloat16, streams.shape[0], 4, n)
    _chk(out, "HC mean", st.bfloat16, m, n)
    if ids is not None:
        _chk(ids, "HC row indices", st.int64, m)
    check(lib.snowllm_glm_hc_mean(_p(streams), _p(ids), _p(out), m, n, _stream()), "glm_hc_mean")
    return out


@operator
def group_major(x, out=None, *, arena=None):
    m, heads, n = x.shape
    out = result_tensor(out, x, heads, m, n, arena=arena)
    _chk(x, "group input", st.bfloat16, m, 64, n)
    _chk(out, "group-major output", st.bfloat16, heads, m, n)
    check(lib.snowllm_glm_group_major(_p(x), _p(out), m, n, _stream()), "glm_group_major")
    return out


@operator
def rms_f32(x, out=None, eps=None, *, arena=None):
    if eps is None:
        raise TypeError("rms_f32 requires eps")
    out = result_tensor(out, x, x.shape[0], prod(x.shape[1:]), dtype=st.float32, arena=arena)
    m, n = out.shape
    _chk(x, "RMS input", st.bfloat16)
    _chk(out, "RMS output", st.float32, x.shape[0], n)
    if x.numel() != m * n or n % 8:
        raise SnowLLMError("RMS input and output must have matching rows with width divisible by 8")
    check(lib.snowllm_glm_rms_f32(_p(x), _p(out), m, n, eps, _stream()), "glm_rms_f32")
    return out


@operator
def hc_weighted_norm(streams, weights, gamma, out=None, eps=None, *, arena=None):
    if eps is None:
        raise TypeError("hc_weighted_norm requires eps")
    m = streams.shape[0]
    out = result_tensor(out, streams, m, streams.shape[-1], arena=arena)
    _chk(streams, "HC streams", st.bfloat16, m, 4, 4096)
    _chk(weights, "HC weights", st.float32, m, 24)
    _chk(gamma, "HC norm gamma", st.bfloat16, 4096)
    _chk(out, "HC norm output", st.bfloat16, m, 4096)
    check(lib.snowllm_glm_hc_weighted_norm(_p(streams), _p(weights), _p(gamma), _p(out),
                                           m, eps, _stream()), "glm_hc_weighted_norm")
    return out


@operator
def hc_norm_proj_workspace_bytes(m):
    return workspace_capacity('glm_hc_norm_proj', m, _workspace.glm_hc_norm_proj)


@operator
def hc_norm_proj(streams, w, out=None, ws=None, eps=None, *, arena=None):
    if eps is None:
        raise TypeError("hc_norm_proj requires eps")
    m = streams.shape[0]
    out = result_tensor(out, streams, m, 24, dtype=st.float32, arena=arena)
    _chk(streams, "mHC streams", st.bfloat16, m,4,4096)
    _chk(w, "mHC weight", st.float32, 24,16384)
    _chk(out, "mHC projection", st.float32, m,24)
    need = hc_norm_proj_workspace_bytes(m)
    if ws is None:
        ws = arena.workspace(need) if arena is not None else empty(need, dtype=st.uint8, device=streams.device)
    _chk(ws, "mHC workspace", st.uint8)
    if ws.numel() < need:
        raise SnowLLMError("GLM mHC workspace is too small")
    check(lib.snowllm_glm_hc_norm_proj(*[_p(t) for t in (streams,w,ws,out)],m,eps,_stream()),
          "glm_hc_norm_proj")
    return out


@operator
def grouped_proj(x, w, kind, arena=None):
    m, heads, k = x.shape
    _chk(x,"grouped input",st.bfloat16,m,heads,k)
    n = lib.snowllm_glm_grouped_projection_cols(heads,k,kind)
    _chk(w,"grouped weight",st.bfloat16,heads,n*k)
    out = (arena.new(m,heads,n,dtype=x.dtype) if arena is not None else
           empty(m,heads,n,dtype=x.dtype,device=x.device))
    check(lib.snowllm_glm_grouped_projection(
          *[_p(t) for t in (x,w,out)],m,heads,k,kind,_stream()),
          "glm_grouped_proj")
    return out
