# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .allocation import result_tensor, scratch_buffer
from .operation import geometry_cache, operator, workspace_capacity
import ctypes
from snowllm import tensor as st

from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import (_kquant_sizes, KQuantProjWeight, _chk, _p, _stream, _pack_matrix, _FP8_SCALE,
                      empty_bytes, empty_shaped, empty_shaped_like)


@operator
def gemm_bf16_shuffle_b(b: st.Tensor, N: int, K: int) -> st.Tensor:
    _chk(b, "b", st.bfloat16, N, K)
    out = empty_shaped((N * K,), st.bfloat16)
    _pack_matrix("gemm_bf16_shuffle_b", b, out, N, K)
    return out


@operator
def proj_scale_shuffle_fp8(scale_nk: st.Tensor, n: int, k: int) -> st.Tensor:
    out = empty_shaped_like(scale_nk)
    _pack_matrix("proj_scale_shuffle_fp8", scale_nk, out, n, k, _FP8_SCALE)
    return out


@operator
def gemm_bf16_a_ws_bytes(M: int, K: int) -> int:
    return workspace_capacity('gemm_bf16_a_ws_bytes', int(M), _workspace.gemm_bf16_a, int(K))


class _DenseProjection(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("weight", "meta", "out")] + [
        ("n", ctypes.c_int64), ("fmt", ctypes.c_int), ("up_fmt", ctypes.c_int),
        ("physical", ctypes.c_int)]


def _physical(weight, out, n, fmt=-1, meta=None):
    return _DenseProjection(_p(weight), _p(meta), _p(out), n, fmt, -1, 1)


def _launch_project(a, jobs, rows, k, mode, ws):
    check(lib.snowllm_dense_project(_p(a), jobs, len(jobs), rows, k, mode,
                                    _p(ws), ws.nbytes if ws is not None else 0, _stream()), "dense_project")


def _project(a, jobs, rows, k, bf16, ws):
    _launch_project(a, jobs, rows, k, int(not bf16), ws)


def _inkling_project(x, weight, meta, out, ws, prefill=None):
    # A missing phase denotes FP32 logits. The native head chooses its own decode path.
    mode = 4 if prefill is None else (3 if prefill else 2)
    job = _physical(weight, out, out.shape[1], -1 if meta is None else 8, meta)
    _launch_project(x, (_DenseProjection * 1)(job), *x.shape, mode, ws)


@operator
def gemm_bf16_a(a: st.Tensor, b_shuffled: st.Tensor, c: st.Tensor, M: int, N: int, K: int,
                ws: st.Tensor) -> None:
    _chk(a, "a", st.bfloat16, M, K)
    _chk(ws, "ws", st.uint8, gemm_bf16_a_ws_bytes(M, K))
    bf16 = c.dtype is st.bfloat16
    _chk(c, "c", st.bfloat16 if bf16 else st.float32, M, N)
    if ABI_VERSION >= 97:
        jobs = (_DenseProjection * 1)(_physical(b_shuffled, c, N))
        return _project(a, jobs, M, K, bf16, ws)
    check(lib.snowllm_gemm_bf16_a(_p(a), _p(b_shuffled), _p(c), M, N, K, bf16, _p(ws), _stream()),
          "gemm_bf16_a")


@operator
def gemm_bf16_a2(a: st.Tensor, b0_shuffled: st.Tensor, b1_shuffled: st.Tensor,
                 c0: st.Tensor, c1: st.Tensor, M: int, N0: int, N1: int, K: int,
                 ws: st.Tensor) -> None:
    _chk(a, "a", st.bfloat16, M, K)
    _chk(ws, "ws", st.uint8, gemm_bf16_a_ws_bytes(M, K))
    bf16 = c0.dtype is st.bfloat16
    dt = st.bfloat16 if bf16 else st.float32
    _chk(c0, "c0", dt, M, N0)
    _chk(c1, "c1", dt, M, N1)
    if ABI_VERSION >= 97:
        jobs = (_DenseProjection * 2)(_physical(b0_shuffled, c0, N0),
                                      _physical(b1_shuffled, c1, N1))
        return _project(a, jobs, M, K, bf16, ws)
    check(lib.snowllm_gemm_bf16_a2(_p(a), _p(b0_shuffled), _p(b1_shuffled), _p(c0), _p(c1), M, N0,
                                   N1, K, bf16, _p(ws), _stream()), "gemm_bf16_a2")


mtp_norm_project_available = _workspace.mtp_norm_project is not None and hasattr(lib, 'snowllm_mtp_norm_project_step')


@operator
def mtp_norm_project_workspace_bytes(rows,n_hc,hidden,*,prefill=False):
    # Older kernels keep a separate normalized input only for partial tiles.
    return workspace_capacity('mtp_norm_project', rows, _workspace.mtp_norm_project,
                              n_hc, hidden, int(prefill))


@operator
def mtp_norm_project(x, gamma, weight, out=None, workspace=None, n_hc=1, eps=None, *, prefill=False, arena=None):
    if eps is None:
        raise TypeError("mtp_norm_project requires eps")
    _chk(x,'MTP norm input',st.bfloat16)
    if x.ndim<2:
        raise SnowLLMError('MTP norm input needs row and feature dimensions')
    M,E = x.shape[0],x.shape[-1]
    if x.numel()!=M*n_hc*E:
        raise SnowLLMError('MTP norm input does not match its stream count')
    _chk(gamma,'MTP norm gamma',st.bfloat16,n_hc*E)
    _chk(weight,'MTP EH weight',st.bfloat16)
    if weight.numel()!=E*E:
        raise SnowLLMError('MTP EH weight does not match its input width')
    out = result_tensor(out, x, M * n_hc, E, arena=arena)
    _chk(out, 'MTP EH output', st.bfloat16, M * n_hc, E)
    need = mtp_norm_project_workspace_bytes(M, n_hc, E, prefill=prefill)
    with scratch_buffer(workspace, need, x.device, arena) as ws:
        _chk(ws, 'MTP norm workspace', st.uint8, need)
        check(lib.snowllm_mtp_norm_project_step(_p(x), _p(gamma), _p(weight), _p(out), _p(ws),
              ws.nbytes, M, n_hc, E, eps, int(prefill), _stream()), 'mtp_norm_project')
    return out


def _ple_plan(rows, gather_rows, prefill, speculative, draft_checkpoint):
    plan = (ctypes.c_int64 * 3)()
    check(lib.snowllm_ple_plan(rows, gather_rows, int(prefill), int(speculative),
                               int(draft_checkpoint), plan), 'ple_plan')
    return bool(plan[0]), plan[1], plan[2]


@geometry_cache
def ple_plan(rows, gather_rows=0, *, prefill=False, speculative=False, draft_checkpoint=False,
             reserve=False):
    if _workspace.ple_project is None or not all(hasattr(lib,n) for n in (
        'snowllm_ple_plan','snowllm_ple_prepared_bytes',
        'snowllm_ple_pack_fp32','snowllm_ple_project')):
        return False,0,0
    args = gather_rows, prefill, speculative, draft_checkpoint
    plan = _ple_plan(rows, *args)
    if not reserve:
        return plan
    prepared = workspace_capacity(('ple_prepared', *args), rows, lambda m: _ple_plan(m, *args)[1], reserve=True)
    gather = workspace_capacity(('ple_gather', *args), rows, lambda m: _ple_plan(m, *args)[2], reserve=True)
    return plan[0], prepared, gather


@operator
def ple_prepared_bytes(rows):
    return lib.snowllm_ple_prepared_bytes(rows)


@operator
def ple_project_workspace_bytes(rows):
    return workspace_capacity('ple_project_workspace_bytes', rows, _workspace.ple_project)


@operator
def ple_pack_fp32(source,out,row_offset,total_rows):
    rows=source.shape[0]
    _chk(source,'PLE source',st.float32,rows,2560)
    _chk(out,'PLE prepared activation',st.uint8,ple_prepared_bytes(total_rows))
    check(lib.snowllm_ple_pack_fp32(_p(source),_p(out),out.nbytes,rows,row_offset,total_rows,
                                  _stream()),'ple_pack_fp32')


@operator
def ple_project(x,key,value,out_key,out_value,workspace,rows,prepared):
    if prepared:_chk(x,'PLE prepared activation',st.uint8,ple_prepared_bytes(rows))
    else:_chk(x,'PLE activation',st.bfloat16,rows,2560)
    _chk(key,'PLE key weight',st.bfloat16)
    _chk(value,'PLE value weight',st.bfloat16)
    _chk(out_key,'PLE key output',st.bfloat16,rows,10240)
    _chk(out_value,'PLE value output',st.bfloat16,rows,2560)
    _chk(workspace,'PLE workspace',st.uint8,ple_project_workspace_bytes(rows))
    check(lib.snowllm_ple_project(_p(x),x.nbytes,_p(key),_p(value),_p(out_key),_p(out_value),
        _p(workspace),workspace.nbytes,rows,int(prepared),_stream()),'ple_project')


@operator
def kquant_bytes(fmt: int, N: int, K: int) -> tuple[int, int, int]:
    return _kquant_sizes(fmt, N, K)


@operator
def gemm_kquant_shuffle_b(fmt: int, b_gguf: st.Tensor, N: int,
                          K: int) -> tuple[st.Tensor, st.Tensor]:
    quant_bytes, meta_bytes, gguf_bytes = kquant_bytes(fmt, N, K)
    _chk(b_gguf, "b_gguf", st.uint8)
    if b_gguf.numel() != gguf_bytes:
        raise SnowLLMError(f"gemm_kquant_shuffle_b: expected {gguf_bytes} bytes of GGUF blocks for "
                           f"a [{N}, {K}] weight at format {fmt}, got {b_gguf.numel()}")
    quant, meta = empty_bytes(quant_bytes), empty_bytes(meta_bytes)
    _pack_matrix("gemm_kquant_shuffle_b", b_gguf, quant, N, K, fmt, meta)
    return quant, meta


@operator
def gemm_kquant_a_ws_bytes(M: int, K: int) -> int:
    return workspace_capacity('gemm_kquant_a_ws_bytes', int(M), _workspace.gemm_kquant_a, int(K))


@operator
def gemm_kquant_a(fmt: int, a: st.Tensor, quant: st.Tensor, meta: st.Tensor,
                  c: st.Tensor, M: int, N: int, K: int, ws: st.Tensor) -> None:
    _chk(a, "a", st.bfloat16, M, K)
    _chk(ws, "ws", st.uint8, gemm_kquant_a_ws_bytes(M, K))
    bf16 = c.dtype is st.bfloat16
    _chk(c, "c", st.bfloat16 if bf16 else st.float32, M, N)
    if ABI_VERSION >= 97:
        jobs = (_DenseProjection * 1)(_physical(quant, c, N, fmt, meta))
        return _project(a, jobs, M, K, bf16, ws)
    check(lib.snowllm_gemm_kquant_a(fmt, _p(a), _p(quant), _p(meta), _p(c), M, N, K, bf16, _p(ws),
                                    _stream()), "gemm_kquant_a")


class _PackedProjection(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("weight", "meta", "out")] + [
        (n, ctypes.c_int) for n in ("fmt", "n", "stride")]


@operator
def project_kquant_fanout(x, weights, outputs, workspace):
    rows, k = x.shape
    _chk(x, "fanout input", st.bfloat16, rows, k)
    _chk(workspace, "fanout workspace", st.uint8, gemm_kquant_a_ws_bytes(rows, k))
    job_type = _DenseProjection if ABI_VERSION >= 97 else _PackedProjection
    jobs = (job_type * len(weights))()
    for i, (weight, out) in enumerate(zip(weights, outputs, strict=True)):
        n = out.shape[1]
        _chk(out, "fanout output", st.bfloat16, rows, n)
        if ABI_VERSION >= 97:
            jobs[i] = _physical(weight.quant, out, n, weight.fmt, weight.meta)
        else:
            jobs[i] = _PackedProjection(_p(weight.quant), _p(weight.meta), _p(out), weight.fmt, n, n)
    if ABI_VERSION >= 97:
        return _project(x, jobs, rows, k, True, workspace)
    check(lib.snowllm_gemm_kquant_fanout(_p(x), jobs, len(jobs), rows, k, _p(workspace),
                                        workspace.nbytes, _stream()), "gemm_kquant_fanout")


def projection_workspace_bytes(weight, rows, k):
    if isinstance(weight, KQuantProjWeight):
        return gemm_kquant_a_ws_bytes(rows, k)
    return gemm_bf16_a_ws_bytes(rows, k)


@operator
def project_packed(x, weight, out=None, n=None, k=None, workspace=None, *,
                   dtype=st.bfloat16, arena=None) -> st.Tensor:
    rows = x.shape[0]
    if n is None:
        if out is None:
            raise TypeError("packed projection requires the output width n")
        n = out.shape[1]
    if k is None:
        k = x.shape[1]
    out = result_tensor(out, x, rows, n, dtype=dtype, arena=arena)
    need = projection_workspace_bytes(weight, rows, k) if workspace is None else 0
    with scratch_buffer(workspace, need, x.device, arena) as ws:
        if x.is_meta:
            return out
        if isinstance(weight, KQuantProjWeight):
            gemm_kquant_a(weight.fmt, x, weight.quant, weight.meta, out, rows, n, k, ws)
        else:
            gemm_bf16_a(x, weight, out, rows, n, k, ws)
    return out


@operator
def shuffle_bytes(weight_bytes: int) -> int:
    return lib.snowllm_shuffle_bytes(weight_bytes)
