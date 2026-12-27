# SPDX-License-Identifier: Apache-2.0
from . import _workspace
from .allocation import active_arena, result_tensor
from .operation import operator, workspace_capacity
from ._common import _p, _stream, _chk
from .._capi import ABI_VERSION, SnowLLMError, check, lib
from .gemm import _PackedProjection as _Projection
from snowllm import tensor as st


@operator
def project_qkv(x, weights, outputs=None, arena=None):
    arena = active_arena() if arena is None else arena
    if arena is None:
        raise SnowLLMError("LFM QKV projection requires a workspace arena")
    rows, width = x.shape
    _chk(x, "LFM QKV input", st.bfloat16, rows, 2048)
    if outputs is None:
        outputs = tuple(arena.new(rows, p.n) for p in weights)
    if len(weights) != 3 or len(outputs) != 3:
        raise SnowLLMError("LFM attention requires Q, K and V")
    jobs = (_Projection * 3)()
    for i, (p, out) in enumerate(zip(weights, outputs, strict=True)):
        n = 512 if i else 2048
        _chk(out, "LFM QKV output", st.bfloat16, rows, n)
        if p.k != width or p.n != n:
            raise SnowLLMError("invalid LFM QKV projection shape")
        if p.quant is None:
            if p.dense.dtype != st.bfloat16 or p.dense.numel() != n*width or not p.dense.is_contiguous():
                raise SnowLLMError("invalid LFM packed BF16 weight")
            jobs[i] = _Projection(_p(p.dense), 0, _p(out), 0, n, n)
        else:
            jobs[i] = _Projection(_p(p.quant.quant), _p(p.quant.meta), _p(out), p.quant.fmt, n, n)
    need = workspace_capacity('lfm2_qkv_workspace_bytes', rows,
                              _workspace.lfm2_qkv, any(p.quant is None for p in weights))
    with arena.frame():
        ws = arena.workspace(need, "workspace:lfm_qkv")
        check(lib.snowllm_lfm2_qkv_project(_p(x), jobs, rows, _p(ws), need, _stream()), "lfm2_qkv_project")
    return outputs


@operator
def short_conv(x, weight, state, out=None, batch=None, checkpoint=None, retain=None, *, arena=None):
    if batch is None:
        raise TypeError("short_conv requires batch")
    out = result_tensor(out, x, x.shape[0], weight.shape[0], arena=arena)
    M, H = out.shape
    _chk(x, "BCx", st.bfloat16, M, 3*H)
    _chk(weight, "conv weight", st.bfloat16, H, 3)
    _chk(state, "conv history", st.bfloat16, state.shape[0], 2, H)
    _chk(batch.state_indices, "state indices", st.int32, batch.batch_size)
    args = (_p(x), _p(weight), _p(state), _p(batch.cu_seqlens),
            _p(batch.has_state), _p(batch.state_indices), _p(out))
    if batch.roll_forward and not batch.is_prefill:
        if retain is None:
            raise RuntimeError("LFM speculative verification needs retained convolution inputs")
        if ABI_VERSION < 101:
            check(lib.snowllm_lfm2_short_conv_spec(*args, _p(retain), M, batch.batch_size, H,
                  retain.shape[1], _stream()), "lfm2_short_conv_spec")
            return out
        extra = (0, 0, 0, M, batch.batch_size, H, 0, 0, _p(retain), retain.shape[1])
    else:
        extra = (_p(batch.ckpt_at), _p(batch.ckpt_slots), _p(checkpoint), M, batch.batch_size,
                 H, batch.ckpt_n, int(batch.is_prefill and batch.has_state is None))
        if ABI_VERSION >= 101:
            extra += (0, 0)
    check(lib.snowllm_lfm2_short_conv(*args, *extra, _stream()), "lfm2_short_conv")
    return out


@operator
def rope(x, cos, sin):
    check(lib.snowllm_lfm2_rope(_p(x), _p(cos), _p(sin), x.shape[0], x.shape[1],
                               _stream()), "lfm2_rope")
    return x


@operator
def conv_advance(retain, state, indices, accepted):
    check(lib.snowllm_lfm2_conv_advance(_p(retain), _p(state), _p(indices), _p(accepted),
        indices.numel(), state.shape[-1], retain.shape[1], _stream()), "lfm2_conv_advance")
