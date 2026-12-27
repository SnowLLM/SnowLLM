# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .allocation import result_tensor
from .operation import operator, workspace_capacity
import ctypes
import os
from typing import NamedTuple
from snowllm import tensor as st

from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import Path, WeightArgs, _chk, _chk_rows, _p, _stream, empty_bytes, empty_shaped
from .gemm import kquant_bytes
from .trace import planning


@operator
def dsv4_hc_split_sinkhorn(mixes: st.Tensor, scale: st.Tensor, base: st.Tensor,
                           out: st.Tensor | None = None, n_hc: int | None = None,
                           iters: int | None = None, eps: float | None = None, *, arena=None) -> st.Tensor:
    if n_hc is None or iters is None or eps is None:
        raise TypeError("dsv4_hc_split_sinkhorn requires n_hc, iters and eps")
    T = mixes.shape[0]
    out = result_tensor(out, mixes, T, (2 + n_hc) * n_hc, dtype=st.float32, arena=arena)
    bf16 = mixes.dtype is st.bfloat16
    _chk_rows(mixes, "mixes", st.bfloat16 if bf16 else st.float32)
    for t, n in ((scale, "scale"), (base, "base"), (out, "out")):
        _chk(t, n, st.float32)
    check(lib.snowllm_dsv4_hc_split_sinkhorn(_p(mixes), _p(scale), _p(base), _p(out), T, n_hc,
                                             mixes.stride(0), bf16, iters, eps, _stream()),
          "dsv4_hc_split_sinkhorn")
    return out


@operator
def dsv4_hc_gate(mixes: st.Tensor, scale: st.Tensor, base: st.Tensor,
                 out: st.Tensor | None = None, eps: float | None = None, *, arena=None) -> st.Tensor:
    if eps is None:
        raise TypeError("dsv4_hc_gate requires eps")
    out = result_tensor(out, mixes, dtype=st.float32, arena=arena)
    T, n_hc = out.shape
    bf16 = mixes.dtype is st.bfloat16
    _chk_rows(mixes, "mixes", st.bfloat16 if bf16 else st.float32)
    for t, n in ((scale, "scale"), (base, "base"), (out, "out")):
        _chk(t, n, st.float32)
    check(lib.snowllm_dsv4_hc_gate(_p(mixes), _p(scale), _p(base), _p(out), T, n_hc,
                                   mixes.stride(0), bf16, eps, _stream()), "dsv4_hc_gate")
    return out


@operator
def dsv4_hc_broadcast(x: st.Tensor, out: st.Tensor | None = None, *,
                      hc: int | None = None, arena=None) -> st.Tensor:
    if out is None:
        if hc is None:
            raise TypeError("dsv4_hc_broadcast requires hc or out")
        out = result_tensor(None, x, x.shape[0], hc, x.shape[1], arena=arena)
    T, n_hc, E = out.shape
    _chk_rows(x, "x", st.bfloat16)
    _chk(out, "out", st.bfloat16, T, n_hc, E)
    check(lib.snowllm_dsv4_hc_broadcast(_p(x), _p(out), T, n_hc, E, x.stride(0), _stream()),
          "dsv4_hc_broadcast")
    return out


@operator
def dsv4_hc_weighted_sum(x: st.Tensor, weights: st.Tensor,
                         out: st.Tensor | None = None, *, arena=None) -> st.Tensor:
    T, n_hc, E = x.shape
    out = result_tensor(out, x, T, E, arena=arena)
    _chk(x, "x", st.bfloat16)
    _chk_rows(weights, "weights", st.float32)
    _chk(out, "out", st.bfloat16, T, E)
    check(lib.snowllm_dsv4_hc_weighted_sum(_p(x), _p(weights), _p(out), T, n_hc, E,
                                           weights.stride(0), _stream()), "dsv4_hc_weighted_sum")
    return out


@operator
def dsv4_hc_expand(block: st.Tensor, residual: st.Tensor, post: st.Tensor,
                   comb: st.Tensor, out: st.Tensor | None = None, *, arena=None) -> st.Tensor:
    T, n_hc, E = residual.shape
    out = result_tensor(out, residual, arena=arena)
    _chk(block, "block", st.bfloat16, T, E)
    _chk(residual, "residual", st.bfloat16, T, n_hc, E)
    _chk_rows(post, "post", st.float32)
    _chk_rows(comb, "comb", st.float32)
    _chk(out, "out", st.bfloat16, T, n_hc, E)
    check(lib.snowllm_dsv4_hc_expand(_p(block), _p(residual), _p(post), _p(comb), _p(out), T, n_hc,
                                     E, post.stride(0), comb.stride(0), _stream()),
          "dsv4_hc_expand")
    return out


@operator
def qwen4exp_hc_up_prepare(weight: st.Tensor, hc: int, hidden: int, lr: int,
                          fmt: int | None = None) -> tuple[st.Tensor, st.Tensor | None]:
    n = hc * hidden
    if fmt is None:
        _chk(weight, "HC up weight", st.bfloat16, n, lr)
        out, meta = empty_shaped((n * lr,), st.bfloat16), None
    else:
        quant_bytes, meta_bytes, gguf_bytes = kquant_bytes(fmt, n, lr)
        _chk(weight, "HC up weight", st.uint8, gguf_bytes)
        out, meta = empty_bytes(quant_bytes), empty_bytes(meta_bytes)
    check(lib.snowllm_qwen4exp_hc_up_prepare(_p(weight), _p(out), _p(meta),
          0 if fmt is None else 2, 0 if fmt is None else fmt, hc, hidden, lr, _stream()),
          "qwen4exp_hc_up_prepare")
    return out, meta


@operator
def qwen4exp_hc_norm(x: st.Tensor, gamma: st.Tensor, out: st.Tensor | None = None,
                     eps: float | None = None, *, arena=None) -> st.Tensor:
    if eps is None:
        raise TypeError("qwen4exp_hc_norm requires eps")
    out = result_tensor(out, x, arena=arena)
    T, n_hc, E = x.shape
    _chk(x, "x", st.bfloat16, T, n_hc, E)
    _chk(gamma, "gamma", st.bfloat16, n_hc * E)
    _chk(out, "out", st.bfloat16, T, n_hc, E)
    check(lib.snowllm_qwen4exp_hc_norm(_p(x), _p(gamma), _p(out), T, n_hc, E, eps, _stream()),
          "qwen4exp_hc_norm")
    return out


@operator
def qwen4exp_hc_lowrank_act(lo: st.Tensor, out: st.Tensor | None = None,
                            n_hc: int | None = None, *, lr: int | None = None,
                            arena=None) -> st.Tensor:
    if n_hc is None or (out is None and lr is None):
        raise TypeError("qwen4exp_hc_lowrank_act requires n_hc and either lr or out")
    if out is None:
        out = result_tensor(None, lo, lo.shape[0], lr, arena=arena)
    T, lr = out.shape
    bf16 = lo.dtype is st.bfloat16
    _chk_rows(lo, "lo", st.bfloat16 if bf16 else st.float32)
    _chk(out, "out", st.bfloat16, T, lr)
    check(lib.snowllm_qwen4exp_hc_lowrank_act(_p(lo), _p(out), T, lr, lo.stride(0), bf16, n_hc,
                                              _stream()), "qwen4exp_hc_lowrank_act")
    return out


@operator
def qwen4exp_hc_mix_ws_bytes(T: int, n_hc: int, E: int, lr: int) -> int:
    return workspace_capacity('qwen4exp_hc_mix_ws_bytes', int(T),
                              _workspace.qwen4exp_hc_mix, int(n_hc), int(E), int(lr))


@operator
def qwen4exp_hc_mix(x: st.Tensor, gamma: st.Tensor, down_shuffled: st.Tensor,
                    up_shuffled: st.Tensor, lo: st.Tensor, mixed: st.Tensor, lr: int,
                    eps: float, ws: st.Tensor, xn: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
    T, n_hc, E = x.shape
    down_n = lo.shape[1]
    _chk(x, "x", st.bfloat16, T, n_hc, E)
    _chk(gamma, "gamma", st.bfloat16, n_hc * E)
    _chk(lo, "lo", st.bfloat16, T, down_n)
    _chk(mixed, "mixed", st.bfloat16, T, E)
    _chk(ws, "ws", st.uint8, qwen4exp_hc_mix_ws_bytes(T, n_hc, E, lr))
    check(lib.snowllm_qwen4exp_hc_mix(_p(x), _p(gamma), _p(down_shuffled), _p(up_shuffled), _p(lo),
                                      _p(mixed), T, n_hc, E, down_n, lr, eps, _p(ws), _p(xn),
                                      _stream()), "qwen4exp_hc_mix")
    return mixed, lo


@operator
def qwen4exp_hc_mix_kquant(fmt: int, x: st.Tensor, gamma: st.Tensor,
                           down_quant: st.Tensor, down_meta: st.Tensor,
                           up_quant: st.Tensor, up_meta: st.Tensor, lo: st.Tensor,
                           mixed: st.Tensor, lr: int, eps: float,
                           ws: st.Tensor, xn: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
    T, n_hc, E = x.shape
    down_n = lo.shape[1]
    _chk(x, "x", st.bfloat16, T, n_hc, E)
    _chk(gamma, "gamma", st.bfloat16, n_hc * E)
    _chk(lo, "lo", st.bfloat16, T, down_n)
    _chk(mixed, "mixed", st.bfloat16, T, E)
    _chk(ws, "ws", st.uint8, qwen4exp_hc_mix_ws_bytes(T, n_hc, E, lr))
    check(lib.snowllm_qwen4exp_hc_mix_kquant(int(fmt), _p(x), _p(gamma), _p(down_quant),
                                             _p(down_meta), _p(up_quant), _p(up_meta), _p(lo),
                                             _p(mixed), T, n_hc, E, down_n, lr, eps, _p(ws),
                                             _p(xn), _stream()), "qwen4exp_hc_mix_kquant")
    return mixed, lo


@operator
def qwen4exp_hc_fold(xn: st.Tensor, up: st.Tensor, out: st.Tensor | None = None,
                     *, arena=None) -> st.Tensor:
    T, n_hc, E = xn.shape
    out = result_tensor(out, xn, T, E, arena=arena)
    bf16 = up.dtype is st.bfloat16
    _chk(xn, "xn", st.bfloat16, T, n_hc, E)
    _chk_rows(up, "up", st.bfloat16 if bf16 else st.float32)
    _chk(out, "out", st.bfloat16, T, E)
    check(lib.snowllm_qwen4exp_hc_fold(_p(xn), _p(up), _p(out), T, n_hc, E, up.stride(0), bf16,
                                       _stream()), "qwen4exp_hc_fold")
    return out


@operator
def qwen4exp_hc_combine(residual: st.Tensor, block: st.Tensor, inject: st.Tensor,
                        out: st.Tensor | None = None, *, arena=None) -> st.Tensor:
    out = result_tensor(out, residual, arena=arena)
    T, n_hc, E = residual.shape
    bf16 = inject.dtype is st.bfloat16
    _chk(residual, "residual", st.bfloat16, T, n_hc, E)
    _chk(block, "block", st.bfloat16, T, E)
    _chk_rows(inject, "inject", st.bfloat16 if bf16 else st.float32)
    _chk(out, "out", st.bfloat16, T, n_hc, E)
    check(lib.snowllm_qwen4exp_hc_combine(_p(residual), _p(block), _p(inject), _p(out), T, n_hc, E,
                                          inject.stride(0), bf16, _stream()),
          "qwen4exp_hc_combine")
    return out


@operator
def qwen4exp_hc_combine_norm(residual: st.Tensor, block: st.Tensor, inject: st.Tensor,
                             out: st.Tensor | None = None, gamma: st.Tensor | None = None,
                             xn: st.Tensor | None = None, eps: float | None = None,
                             *, arena=None) -> tuple[st.Tensor, st.Tensor]:
    if gamma is None or eps is None:
        raise TypeError("qwen4exp_hc_combine_norm requires gamma and eps")
    out = result_tensor(out, residual, arena=arena)
    xn = result_tensor(xn, residual, arena=arena)
    T, n_hc, E = residual.shape
    bf16 = inject.dtype is st.bfloat16
    _chk(residual, "residual", st.bfloat16, T, n_hc, E)
    _chk(block, "block", st.bfloat16, T, E)
    _chk_rows(inject, "inject", st.bfloat16 if bf16 else st.float32)
    _chk(out, "out", st.bfloat16, T, n_hc, E)
    _chk(gamma, "gamma", st.bfloat16, n_hc * E)
    _chk(xn, "xn", st.bfloat16, T, n_hc, E)
    check(lib.snowllm_qwen4exp_hc_combine_norm(_p(residual), _p(block), _p(inject), _p(out),
                                               _p(gamma), _p(xn), T, n_hc, E, inject.stride(0),
                                               bf16, eps, _stream()), "qwen4exp_hc_combine_norm")
    return out, xn


class HcMixWeights(WeightArgs):
    def __init__(self, gamma: st.Tensor, down_a: st.Tensor,
                 down_meta: st.Tensor | None, up_a: st.Tensor,
                 up_meta: st.Tensor | None, fmt: int, down_n: int, lr: int,
                 eps: float, up_fmt: int | None = None,
                 inject: st.Tensor | None = None) -> None:
        _chk(gamma, "gamma", st.bfloat16)
        if inject is not None:
            if inject.dtype not in (st.bfloat16, st.float32):
                raise ValueError("HC injection must be BF16 or FP32")
            _chk(inject, "HC injection", inject.dtype, 4, gamma.numel())
            if down_n < lr + 4:
                raise ValueError("HC down buffer must include four injection columns")
        self.down_n, self.lr = int(down_n), int(lr)
        super().__init__(gamma, down_a, down_meta, up_a, up_meta,
                         int(fmt), int(fmt if up_fmt is None else up_fmt), inject,
                         int(inject is not None and inject.dtype is st.bfloat16),
                         self.down_n, self.lr, float(eps))


class HcActivation(NamedTuple):
    storage: st.Tensor
    projection_path: int

    @classmethod
    def allocate(cls, arena, rows, hidden, phase):
        storage_rows = ctypes.c_int64()
        path = lib.snowllm_hc_activation_plan(rows, hidden, int(phase), ctypes.byref(storage_rows))
        size = exact = storage_rows.value
        if planning():
            def query(m):
                lib.snowllm_hc_activation_plan(m, hidden, int(phase), ctypes.byref(storage_rows))
                return storage_rows.value

            key = ('hc_activation', hidden, int(phase), os.getenv('SNOWLLM_HC_PREPARED'))
            size = workspace_capacity(key, rows, query)
        storage = arena.new(size, hidden, dtype=st.bfloat16)
        return cls(storage if size == exact else storage[:exact], path)


class _HcStep(ctypes.Structure):
    _fields_ = [('weights',ctypes.c_void_p*6)]+[(n,ctypes.c_void_p) for n in (
        'residual','inject','xn','lo','mixed')]+[(n,ctypes.c_int64) for n in (
        'rows','count','hidden','stride','down_n','lr')]+[('eps',ctypes.c_float)]+[
        (n,ctypes.c_int) for n in ('fmt','up_fmt','inject_bf16','weight_inject_bf16')]+[
        ('output_path',ctypes.c_int),('output_bytes',ctypes.c_int64)]


def _hc_step(hc, rows, count, hidden, residual=None, inject=None, xn=None, lo=None, mixed=None):
    output_path = Path.PREFILL
    if isinstance(mixed, HcActivation):
        mixed, output_path = mixed
    if mixed is not None:
        _chk(mixed, 'mixed HC output', st.bfloat16)
    v=hc.args
    return _HcStep((ctypes.c_void_p*6)(*v[:5],v[7]),_p(residual),_p(inject),_p(xn),_p(lo),
        _p(mixed),rows,count,hidden,inject.stride(0) if inject is not None else count,
        hc.down_n,hc.lr,v[11],v[5],v[6],inject is None or inject.dtype is st.bfloat16,v[8],
        int(output_path), mixed.nbytes if mixed is not None else 0)


@operator
def hc_mixed_qkv(activation, w, scale, v, kv, workspace, out, index_w=None, index_out=None):
    from .inference import _weights
    mixed, path = activation
    _chk(mixed, 'HC activation', st.bfloat16)
    _chk(out, 'projection', st.bfloat16)
    weights = _weights((w,scale),(v,None),(kv,None))
    check(lib.snowllm_hc_mixed_qkv(weights,_p(mixed),mixed.nbytes,_p(workspace),
        _p(out),out.shape[0],path,_p(index_w),_p(index_out),_stream()),'hc_mixed_qkv')


def _hc_workspace(name, hc, rows, count, hidden, fn, *args):
    post = _hc_step(hc, rows, count, hidden)
    if not planning():
        return fn(ctypes.byref(post), *args)

    # Native queries test down_meta, up_meta and weight injection for presence even on meta tensors.
    for slot in (2, 4, 5):
        weight = hc.t[slot]
        if weight is not None and weight.is_meta and weight.numel():
            post.weights[slot] = 1

    def query(rows, *params):
        post.rows = rows
        return fn(ctypes.byref(post), *params)

    key = (name, post.count, post.hidden, post.down_n, post.lr, post.fmt, post.up_fmt,
           post.weight_inject_bf16, tuple(map(bool, post.weights)), os.getenv('SNOWLLM_HC_PREFILL'))
    return workspace_capacity(key, post.rows, query, *args)


@operator
def hc_combine_mix_workspace_bytes(rows, hc, count, hidden):
    if not hasattr(lib,'snowllm_hc_combine_mix'):
        return qwen4exp_hc_mix_ws_bytes(rows,count,hidden,hc.lr)
    return _hc_workspace('hc_combine_mix', hc, rows, count, hidden,
                         lib.snowllm_hc_combine_mix_workspace_bytes)


@operator
def hc_combine_mix(streams, block, inject, hc, lo, mixed, workspace, xn=None):
    post = _hc_step(hc,*streams.shape,streams,inject,xn,lo,mixed)
    check(lib.snowllm_hc_combine_mix(ctypes.byref(post),_p(block),_p(workspace),
        workspace.nbytes,_stream()),'hc_combine_mix')


@operator
def hc_output_project_workspace_bytes(rows, hc, count, hidden, prefill, kv_int8):
    if not hasattr(lib,'snowllm_hc_output_project'):
        from .attention_full import attn_output_plan
        return max(attn_output_plan(rows,prefill,kv_int8)[1],
                   hc_combine_mix_workspace_bytes(rows,hc,count,hidden))
    return _hc_workspace('hc_output', hc, rows, count, hidden,
                         lib.snowllm_hc_output_project_workspace_bytes, prefill, kv_int8)


@operator
def hc_output_project(a, proj, w, scale, streams, inject, hc, lo, mixed, block, workspace,
                      prefill, kv_int8, xn=None):
    if not hasattr(lib,'snowllm_hc_output_project'):
        from .attention_full import attn_output_project
        attn_output_project(a,proj,w,scale,workspace,block,prefill,kv_int8)
        hc_combine_mix(streams,block,inject,hc,lo,mixed,workspace,xn)
        return
    post=_hc_step(hc,*streams.shape,streams,inject,xn,lo,mixed)
    dense,q,meta,fmt=(None,w.quant,w.meta,w.fmt) if hasattr(w,'quant') else (w,None,None,0)
    check(lib.snowllm_hc_output_project(ctypes.byref(post),_p(a),_p(proj),proj.stride(0),
        _p(dense),_p(q),_p(meta),_p(scale),fmt,_p(block),_p(workspace),workspace.nbytes,
        prefill,kv_int8,_stream()),'hc_output_project')


@operator
def hc_linear_step_workspace_bytes(rows, hc, post_hc, count, hidden, mixed, path):
    if not hasattr(lib,'snowllm_hc_linear_step'):
        return max(qwen4exp_hc_linear_ws_bytes(rows,hc.lr),
                   hc_combine_mix_workspace_bytes(rows,post_hc,count,hidden))
    if isinstance(mixed, HcActivation):
        path, mixed = mixed.projection_path, True
    return _hc_workspace('hc_linear_step', post_hc, rows, count, hidden,
                         lib.snowllm_hc_linear_step_workspace_bytes, hc.lr, bool(mixed), int(path))


@operator
def hc_linear_step(streams, hc, lo, mixed, post_hc, post_lo, post_mixed, xn, w,
                   cu_seqlens, has_state, state_indices, conv_state, recurrent_state,
                   workspace, block, B, path, num_accepted=None, ckpt=None, retain=None,
                   input_xn=None):
    if isinstance(mixed, HcActivation):
        mixed, path = mixed
    if mixed is not None:
        _chk(mixed, 'HC attention input', st.bfloat16)
    post=_hc_step(post_hc,*streams.shape,streams,lo[:,hc.lr:hc.lr+streams.shape[1]],xn,post_lo,post_mixed)
    at,slots,n,ck_conv,ck_rec=ckpt or (None,None,0,None,None)
    rq,rc,rb=retain or (None,None,None)
    check(lib.snowllm_hc_linear_step(ctypes.byref(post),_p(mixed),
        mixed.nbytes if mixed is not None else 0,workspace.nbytes,
        _p(streams),*hc.args,_p(lo),_p(input_xn),*w.args,_p(cu_seqlens),_p(has_state),
        _p(state_indices),_p(num_accepted),_p(conv_state),_p(recurrent_state),_p(at),_p(slots),
        n,_p(ck_conv),_p(ck_rec),_p(workspace),_p(block),B,streams.shape[0],int(path),_stream(),
        _p(rq),_p(rc),_p(rb)),'hc_linear_step')


@operator
def qwen4exp_hc_qkv_ws_bytes(M: int, lr: int) -> int:
    return workspace_capacity('qwen4exp_hc_qkv_ws_bytes', int(M),
                              _workspace.qwen4exp_hc_qkv, int(lr))


@operator
def qwen4exp_hc_linear_ws_bytes(M: int, lr: int) -> int:
    return workspace_capacity('hc_linear', int(M), _workspace.qwen4exp_hc_linear, int(lr))


@operator
def qwen4exp_hc_qkv_proj_kquant(streams: st.Tensor, hc: HcMixWeights, lo: st.Tensor,
                                w: object, ws: st.Tensor, proj: st.Tensor, path: Path,
                                index_w: st.Tensor | None = None,
                                index_out: st.Tensor | None = None,
                                xn: st.Tensor | None = None, *,
                                query_rows: int | None = None) -> st.Tensor:
    M, n_hc, E = streams.shape
    _chk(streams, "streams", st.bfloat16, M, n_hc, E)
    _chk(lo, "lo", st.bfloat16, M, hc.down_n)
    _chk(proj, "proj", st.bfloat16, M, proj.shape[1])
    args = (_p(streams), *hc.args, _p(lo), _p(xn), w.fmt, _p(w.quant), _p(w.meta),
            _p(index_w), _p(index_out), _p(ws), _p(proj), M, int(path))
    if query_rows is not None and not 0 <= query_rows <= M:
        raise SnowLLMError("invalid MTP query row count")
    if ABI_VERSION >= 101:
        check(lib.snowllm_qwen4exp_hc_qkv_proj_kquant(*args, -1 if query_rows is None else query_rows, _stream()),
              "qwen4exp_hc_qkv_proj_kquant")
    elif query_rows is not None and hasattr(lib, "snowllm_mtp_hc_qkv_proj_kquant"):
        check(lib.snowllm_mtp_hc_qkv_proj_kquant(*args, query_rows, _stream()),
              "mtp_hc_qkv_proj_kquant")
    else:
        check(lib.snowllm_qwen4exp_hc_qkv_proj_kquant(*args, _stream()),
              "qwen4exp_hc_qkv_proj_kquant")
    return proj


@operator
def qwen4exp_hc_linear_attn(streams: st.Tensor, hc: HcMixWeights, lo: st.Tensor,
                            w: object, cu_seqlens: st.Tensor | None,
                            has_state: st.Tensor | None,
                            state_indices: st.Tensor | None, conv_state: st.Tensor,
                            recurrent_state: st.Tensor, ws: st.Tensor,
                            out: st.Tensor | None = None, B: int | None = None, path: Path | None = None,
                            num_accepted: st.Tensor | None = None,
                            ckpt: tuple | None = None, retain: tuple | None = None,
                            xn: st.Tensor | None = None, *, arena=None) -> st.Tensor:
    if B is None or path is None:
        raise TypeError("qwen4exp_hc_linear_attn requires B and path")
    M, n_hc, E = streams.shape
    out = result_tensor(out, streams, M, E, arena=arena)
    _chk(streams, "streams", st.bfloat16, M, n_hc, E)
    _chk(lo, "lo", st.bfloat16, M, hc.down_n)
    _chk(out, "out", st.bfloat16, M, E)
    at, slots, n, ck_conv, ck_rec = ckpt or (None, None, 0, None, None)
    rq, rc, rb = retain or (None, None, None)
    check(lib.snowllm_qwen4exp_hc_linear_attn(_p(streams), *hc.args, _p(lo), _p(xn), *w.args,
                                              _p(cu_seqlens), _p(has_state), _p(state_indices),
                                              _p(num_accepted), _p(conv_state),
                                              _p(recurrent_state), _p(at), _p(slots), n,
                                              _p(ck_conv), _p(ck_rec), _p(ws), _p(out), B, M,
                                              int(path), _stream(), _p(rq), _p(rc), _p(rb)),
          "qwen4exp_hc_linear_attn")
    return out
