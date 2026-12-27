# SPDX-License-Identifier: Apache-2.0
"""DSpark arithmetic. Native owns weight layout, row dispatch and Markov scheduling."""

from . import _workspace
from .operation import operator, geometry_cache, workspace_capacity
from .allocation import empty, result_tensor, scratch_buffer
from snowllm import tensor as st
from .._capi import lib,check,SnowLLMError
from ._common import _pack_matrix,_chk,_chk_rows,_p,_stream


@operator
def dspark_pack_weight(raw):
    n,k=raw.shape;_chk(raw,'DSpark raw weight',st.bfloat16,n,k)
    need=lib.snowllm_dspark_weight_bytes(n,k)
    packed=empty(need,dtype=st.uint8,device=raw.device).view(st.bfloat16).view(n,k)
    _pack_matrix("dspark_pack_weight", raw, packed, n, k)
    return packed


@operator
def dspark_tap_mean(streams,out=None):
    m,hc,h=streams.shape
    out = result_tensor(out, streams, m, h)
    if streams.stride(1)!=h or streams.stride(2)!=1:raise SnowLLMError('DSpark streams need dense inner dimensions')
    _chk_rows(streams.view(m,hc*h),'DSpark tap streams',st.bfloat16)
    _chk_rows(out,'DSpark tap output',st.bfloat16)
    if out.shape!=(m,h):raise SnowLLMError('DSpark tap output shape differs')
    check(lib.snowllm_dspark_tap_mean(_p(streams),_p(out),m,hc,h,streams.stride(0),out.stride(0),_stream()),'dspark_tap_mean')
    return out


@geometry_cache
@operator
def dspark_context_workspace_bytes(m,n,k):
    return workspace_capacity('dspark_context', m, _workspace.dspark_context, n, k)


@operator
def dspark_context(x,weight,out=None,workspace=None,*,arena=None):
    m,k=x.shape;n,wk=weight.shape
    out = result_tensor(out, x, m, n, arena=arena)
    if wk!=k:raise SnowLLMError('DSpark context input/weight widths differ')
    _chk(x,'DSpark context',st.bfloat16,m,k);_chk(weight,'DSpark packed fc',st.bfloat16,n,k)
    _chk(out,'DSpark context output',st.bfloat16,m,n)
    need=dspark_context_workspace_bytes(m,n,k)
    with scratch_buffer(workspace, need, x.device, arena) as workspace:
        _chk(workspace,'DSpark context workspace',st.uint8)
        if workspace.numel()<need:raise SnowLLMError('DSpark context workspace too small')
        check(lib.snowllm_dspark_context(*[_p(t) for t in (x,weight,out,workspace)],m,n,k,workspace.numel(),_stream()),'dspark_context')
    return out


@geometry_cache
@operator
def dspark_markov_workspace_bytes(b,v,rank,block):
    return workspace_capacity('dspark_markov', b, _workspace.dspark_markov, v, rank, block)


@operator
def dspark_markov(base,w1,w2,anchor,block,*,pre_head=None,conf_weight=None,conf_bias=None,confidence=None,workspace=None,out=None,fp32_bias=False,arena=None):
    b=anchor.numel();v,rank=w1.shape
    _chk_rows(base,'DSpark base logits',st.float32)
    if base.shape!=(b*block,v):raise SnowLLMError('DSpark logits and block shapes differ')
    _chk(w1,'DSpark Markov W1',st.bfloat16,v,rank);_chk(w2,'DSpark packed W2',st.bfloat16,v,rank)
    _chk(anchor,'DSpark anchors',st.int64,b)
    h=ps=0
    if confidence is not None:
        if pre_head is None or conf_weight is None:raise SnowLLMError('DSpark confidence needs pre_head and weights')
        _chk_rows(pre_head,'DSpark pre-head',st.bfloat16);h=pre_head.shape[1];ps=pre_head.stride(0)
        if pre_head.shape[0]!=b*block:raise SnowLLMError('DSpark pre-head row count differs')
        _chk(conf_weight,'DSpark confidence weights',st.float32,h+rank)
        if conf_bias is not None:_chk(conf_bias,'DSpark confidence bias',st.float32,conf_bias.numel())
        if conf_bias is not None and conf_bias.numel()!=1:raise SnowLLMError('DSpark confidence bias must be scalar')
        _chk(confidence,'DSpark confidence output',st.float32,b,block)
    need=dspark_markov_workspace_bytes(b,v,rank,block)
    out = result_tensor(out, base, b, block, dtype=st.int64, arena=arena)
    with scratch_buffer(workspace, need, base.device, arena) as workspace:
        _chk(workspace,'DSpark Markov workspace',st.uint8)
        if workspace.numel()<need:raise SnowLLMError('DSpark Markov workspace too small')
        _chk(out,'DSpark output',st.int64,b,block)
        check(lib.snowllm_dspark_markov(*[_p(t) for t in (base,w1,w2,anchor,pre_head,conf_weight,conf_bias,out,confidence,workspace)],
              b,v,rank,block,base.stride(0),h,ps,workspace.numel(),int(fp32_bias),_stream()),'dspark_markov')
    return out
