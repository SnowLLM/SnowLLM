# SPDX-License-Identifier: Apache-2.0
"""Marshal weight storage; execution selection belongs to SnowLLM-Kernels."""
from . import _workspace
from .operation import operator, workspace_capacity
import ctypes
from snowllm import tensor as st
from .._capi import check, lib, SnowLLMError
from ._common import _chk, _p, _projection_norm, _residual_args, _stream, geo
from .allocation import result_tensor, scratch_buffer
from .hyper import HcActivation


class _Weight(ctypes.Structure):
    _fields_=[('data',ctypes.c_void_p*3),('scale',ctypes.c_void_p),
              ('kind',ctypes.c_int),('fmt',ctypes.c_int)]


def _weight(w,scale=None):
    if w is None:
        return _Weight((ctypes.c_void_p*3)(),0,-1,0)
    if hasattr(w,'p0'):
        return _Weight((ctypes.c_void_p*3)(*[_p(t) for t in (w.p0,w.p1,w.p2)]),0,3,w.fmt)
    if hasattr(w,'quant'):
        return _Weight((ctypes.c_void_p*3)(_p(w.quant),_p(w.meta),0),0,2,w.fmt)
    return _Weight((ctypes.c_void_p*3)(_p(w),0,0),_p(scale),int(scale is not None),0)


def _weights(*pairs):
    return (_Weight*len(pairs))(*[_weight(w,s) for w,s in pairs])


def _io(x,out):
    _chk(x,'hidden',st.bfloat16,x.shape[0],x.shape[1])
    _chk(out,'output',st.bfloat16,x.shape[0],out.shape[1])


@operator
def inference_qkv(x, w, scale, v, kv, scratch=None, out=None, path=None, residual=None, gamma=None, eps=0.,
                  *, residual_out=None, index_w=None, index_out=None, arena=None):
    from .attention_full import _index, qkv_proj_scratch_bytes
    if path is None:
        raise TypeError("inference_qkv requires path")
    if out is None:
        out = result_tensor(None, x, x.shape[0], geo().qkv_proj_n, arena=arena)
    _io(x, out)
    norm = _projection_norm(x, residual, gamma, residual_out)
    index_ptr, index_out_ptr = _index(x, index_w, index_out)
    weights = _weights((w, scale), (v, None), (kv, None))
    need = qkv_proj_scratch_bytes(x.shape[0]) if scratch is None else 0
    with scratch_buffer(scratch, need, x.device, arena) as ws:
        check(lib.snowllm_inference_qkv(weights, _p(x), *norm, eps, _p(ws),
              _p(out), x.shape[0], int(path), index_ptr, index_out_ptr, _stream()), 'inference_qkv')
    return out


@operator
def inference_mlp(x, gate, down, out=None, scratch=None, decode=None, gate_scale=None, down_scale=None,
                  up=None, *, arena=None):
    from .mlp import mlp_workspace_bytes
    if decode is None:
        raise TypeError("inference_mlp requires decode")
    out = result_tensor(out, x, arena=arena)
    _io(x, out)
    need = mlp_workspace_bytes(x.shape[0]) if scratch is None else 0
    with scratch_buffer(scratch, need, x.device, arena) as ws:
        _run_mlp(x, gate, down, out, ws, decode, gate_scale, down_scale, up)
    return out


def _run_mlp(x,gate,down,out,scratch,decode,gate_scale=None,down_scale=None,up=None):
    weights=_weights((gate,gate_scale),(up,None),(down,down_scale))
    check(lib.snowllm_inference_mlp(weights,_p(x),_p(out),_p(scratch),x.shape[0],int(decode),
                                    _stream()),'inference_mlp')


@operator
def inference_moe_workspace_bytes(rows: int) -> int:
    return workspace_capacity(('inference_moe',),rows,
        _workspace.inference_moe, 0)


def hc_moe_input(activation, rows, gate, down, shared_gate, shared_down, gate_scale, down_scale):
    storage = activation.storage[:rows]
    if not (hasattr(lib, 'snowllm_hc_moe_activation_plan') and hasattr(lib, 'snowllm_inference_hc_moe')):
        return storage
    weights = _weights((gate, gate_scale), (down, down_scale), (shared_gate, None), (shared_down, None))
    path = lib.snowllm_hc_moe_activation_plan(weights, rows, activation.projection_path)
    return HcActivation(storage, path)


@operator
def inference_moe(x,router,gate,down,shared_gate,shared_down,out=None,scratch=None,gate_scale=None,
                  down_scale=None,*,token_ids=None,tid2eid=None,arena=None):
    activation = x if isinstance(x, HcActivation) else None
    if activation is not None:
        if tid2eid is not None or token_ids is not None:
            raise SnowLLMError('HC MoE does not support hashed routing')
        x = activation.storage
    out = result_tensor(out, x, arena=arena)
    if activation is not None:
        _chk(x, 'prepared MoE input', st.bfloat16, *out.shape)
    _io(x,out)
    if tid2eid is not None:
        _chk(token_ids,'token IDs',st.int64,x.shape[0])
        _chk(tid2eid,'hashed routing table',st.int32,tid2eid.shape[0],tid2eid.shape[1])
    if hasattr(gate,'stride') and hasattr(down,'p0'):
        if gate.stride!=down.stride and gate.p0.shape==down.p0.shape:
            raise SnowLLMError('gate/up and down were shuffled at different expert counts')
    weights=_weights((gate,gate_scale),(down,down_scale),(shared_gate,None),(shared_down,None))
    need=inference_moe_workspace_bytes(x.shape[0])
    if scratch is not None and scratch.nbytes < need:
        raise SnowLLMError(f'MoE needs {need} scratch bytes')
    with scratch_buffer(scratch, need, x.device, arena) as ws:
        if activation is not None:
            check(lib.snowllm_inference_hc_moe(weights, _p(x), _p(router), _p(out), _p(ws),
                  ws.nbytes, x.shape[0], activation.projection_path, _stream()), 'inference_hc_moe')
        else:
            check(lib.snowllm_inference_moe(weights, _p(x), _p(router), _p(token_ids), _p(tid2eid),
                  _p(out), _p(ws), ws.nbytes, x.shape[0], 0, _stream()), 'inference_moe')
    return out


inference_moe_norm_available = hasattr(lib,'snowllm_inference_moe_norm')


@operator
def inference_moe_norm(x,residual,gamma,eps,hidden_row,router,gate,down,shared_gate,shared_down,
                       out=None,scratch=None,gate_scale=None,down_scale=None,*,residual_out=None,arena=None):
    out = result_tensor(out, x, arena=arena)
    _io(x,out)
    M,H=x.shape
    rows = _residual_args(x, residual, residual_out)
    _chk(gamma,'gamma',st.bfloat16,H)
    _chk(hidden_row,'hidden scratch',st.bfloat16,M,H)
    weights=_weights((gate,gate_scale),(down,down_scale),(shared_gate,None),(shared_down,None))
    need = inference_moe_workspace_bytes(M)
    if scratch is not None and scratch.nbytes < need:
        raise SnowLLMError('MoE scratch is too small')
    with scratch_buffer(scratch, need, x.device, arena) as ws:
        check(lib.snowllm_inference_moe_norm(weights, _p(x), *rows, _p(gamma), eps, _p(hidden_row),
              _p(router), _p(out), _p(ws), ws.nbytes, M, _stream()), 'inference_moe_norm')
    return out


@operator
def inference_head(x, w, out=None, scratch=None, *, arena=None):
    from .embedding import lm_head_scratch_bytes
    if out is None:
        out = result_tensor(None, x, x.shape[0], geo().vocab_size, dtype=st.float32, arena=arena)
    _chk(x,'hidden',st.bfloat16,x.shape[0],x.shape[1])
    _chk(out,'logits',st.float32,x.shape[0],out.shape[1])
    need = lm_head_scratch_bytes(x.shape[0]) if scratch is None else 0
    with scratch_buffer(scratch, need, x.device, arena) as ws:
        _run_head(x, w, out, ws)
    return out


def _run_head(x,w,out,scratch):
    weight=_weight(w)
    check(lib.snowllm_inference_head(ctypes.byref(weight),_p(x),_p(out),_p(scratch),x.shape[0],
                                     _stream()),'inference_head')


@operator
def inference_hc(x,gamma,down,up,lo,out,lr,eps,scratch,xn=None,inject=None):
    if inject is not None:
        if inject.dtype not in (st.bfloat16,st.float32):
            raise SnowLLMError('HC injection must be BF16 or FP32')
        _chk(inject,'HC injection',inject.dtype,x.shape[1],x.shape[1]*x.shape[2])
        if lo.shape[1] < lr + x.shape[1]:
            raise SnowLLMError('HC down buffer does not include injection columns')
    weights=_weights((getattr(down,'weight',down),None),(up,None))
    check(lib.snowllm_inference_hc(weights,_p(x),_p(gamma),_p(lo),_p(out),x.shape[0],
        x.shape[1],x.shape[2],lo.shape[1],lr,eps,_p(scratch),_p(xn),_p(inject),
        inject is not None and inject.dtype is st.bfloat16,_stream()),'inference_hc')


@operator
def qkv_projection_blocks(w,v,kv,p):
    weights=_weights((w,None),(v,None),(kv,None))
    layout=(ctypes.c_int64*6)()
    m=p.shape[0]
    lib.snowllm_inference_qkv_layout(weights,m,layout)
    po,pc,ko,kc,vo,vs=layout
    flat=p.view(-1)
    proj=flat[po:po+m*pc].view(m,pc)
    k=None if ko<0 else flat[ko:ko+m*kc].view(m,kc)
    from ._common import geo
    dim=geo().num_kv_heads*geo().head_size
    value=flat[vo:].as_strided((m,dim),(vs,1))
    return proj,k,value,vs


class _IndexerSelectStep(ctypes.Structure):
    _fields_=[('inputs',ctypes.c_void_p*7),('outputs',ctypes.c_void_p*3)]+[
        (n,ctypes.c_int64) for n in ('B','T','heads','dim','n_comp','score_stride',
        'mask_stride','sel_stride','ratio','topk','pages','page')]


@operator
def indexer_select_scratch_bytes(rows,stride):
    return workspace_capacity('indexer_select_scratch_bytes', rows,
                              _workspace.indexer_select, stride)


@operator
def indexer_select(q,key,table,weights,comp,seq,pos,ratio,n_comp,topk,mask,selection,count,
                   scratch,score_stride,page):
    t,heads,dim=q.shape
    _chk(q,'index Q',st.bfloat16)
    _chk(key,'index K',st.bfloat16)
    _chk(table,'index table',st.int32,table.shape[0],table.shape[1])
    _chk(weights,'index weights',st.float32,t,heads)
    _chk(comp,'compressed lengths',st.int32,table.shape[0])
    _chk(seq,'request of row',st.int32,t)
    _chk(pos,'positions',st.int64,t)
    for value,dtype,name in ((mask,st.int8,'mask'),(selection,st.int32,'selection'),
                             (count,st.int32,'counts')):
        if value is not None:_chk(value,name,dtype)
    need=indexer_select_scratch_bytes(t,score_stride)
    if scratch.nbytes<need:raise SnowLLMError(f'indexer needs {need} scratch bytes')
    step=_IndexerSelectStep((ctypes.c_void_p*7)(*[_p(v) for v in (q,key,table,weights,comp,seq,pos)]),
        (ctypes.c_void_p*3)(*[_p(v) for v in (mask,selection,count)]),table.shape[0],t,heads,dim,
        n_comp,score_stride,0 if mask is None else mask.shape[1],
        0 if selection is None else selection.shape[1],ratio,topk,table.shape[1],page)
    check(lib.snowllm_indexer_select(ctypes.byref(step),_p(scratch),scratch.nbytes,_stream()),'indexer_select')
