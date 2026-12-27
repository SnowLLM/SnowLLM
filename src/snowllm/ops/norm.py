# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from .allocation import empty, result_tensor
from .operation import operator
from snowllm import tensor as st

from .._capi import SnowLLMError, check, lib
from ._common import (_chk, _chk_norm_x, _check_residual_rows, _p, _residual_args, _stream,
                      residual_io_available)


@operator
def rmsnorm_f32_rows(x, weight, eps):
    rows, width = x.shape
    _chk(x, "FP32 RMSNorm input", st.float32)
    _chk(weight, "FP32 RMSNorm weight", st.float32, width)
    out = empty(rows, width, dtype=x.dtype, device=x.device)
    if not x.is_meta:
        if weight.device != x.device:
            raise SnowLLMError("RMSNorm weight must share the input device")
        check(lib.snowllm_rmsnorm_f32_rows(_p(x), _p(weight), _p(out), rows, width, eps,
                                           _stream()), "rmsnorm_f32_rows")
    return out


def _norm_output(x, out, eps, arena):
    if eps is None:
        if out is None or isinstance(out, st.Tensor):
            raise TypeError("normalization requires eps")
        eps, out = out, None
    return result_tensor(out, x, arena=arena), eps


@operator
def rmsnorm_rows(x, gamma, out=None, eps=None, *, round_before_weight=False, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    if x.ndim < 2 or x.shape[-1] == 0:
        raise SnowLLMError("RMSNorm needs rows with a positive final dimension")
    if tuple(out.shape) != tuple(x.shape):
        raise SnowLLMError("RMSNorm output must match the input shape")
    width = x.shape[-1]
    if gamma is not None:
        _chk(gamma, "gamma", st.bfloat16, width)
    if (round_before_weight and gamma is not None and x.dtype == st.bfloat16
            and lib.snowllm_rmsnorm_rows_rounded_supported(width, False)):
        _chk_norm_x(x, st.bfloat16)
        _chk(out, "out", st.bfloat16)
        check(lib.snowllm_rmsnorm_rows_rounded(_p(x), _p(gamma), _p(out), width,
                                               x.numel() // width, x.stride(-2), eps, _stream()),
              "rmsnorm_rows_rounded")
        return out
    dsv4_rmsnorm(x, None if round_before_weight else gamma, out, eps)
    # Planning can combine a meta output with resident weights; scaling needs no new storage.
    if round_before_weight and gamma is not None and out.device.type != "meta":
        st.mul(out, gamma, out=out)
    return out


@operator
def layernorm_rows(x, gamma, bias, out=None, eps=None, *, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    if x.ndim < 2:
        raise SnowLLMError("LayerNorm needs rows")
    shape = x.shape
    width = shape[-1]
    from .vision import SUPPORTED_LN_HIDDEN
    if width not in (128, *SUPPORTED_LN_HIDDEN):
        raise SnowLLMError(f"LayerNorm has no compiled width {width}")
    _layernorm(x, gamma, bias, out, shape, x.numel() // width, width, eps)
    return out


def _layernorm(x, gamma, bias, out, shape, rows, width, eps):
    _chk(x, "LayerNorm input", st.bfloat16)
    _chk(gamma, "LayerNorm gamma", st.bfloat16, width)
    _chk(bias, "LayerNorm bias", st.bfloat16, width)
    _chk(out, "LayerNorm output", st.bfloat16)
    if out.shape != shape:
        raise SnowLLMError("LayerNorm output must match the input shape")
    check(lib.snowllm_layernorm_rows(_p(x), _p(gamma), _p(bias), _p(out),
                                   rows, width, eps, _stream()), "layernorm_rows")


@operator
def rmsnorm_gated_rows(x, gate, gamma, out=None, eps=None, *, sigmoid=False, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    if x.ndim < 2:
        raise SnowLLMError("gated RMSNorm needs rows")
    width = x.shape[-1]
    if width != 128:
        raise SnowLLMError(f"gated RMSNorm has no compiled width {width}")
    for value, name in ((x, "gated RMSNorm input"), (gate, "gate"), (out, "gated RMSNorm output")):
        _chk(value, name, st.bfloat16, *x.shape)
    _chk(gamma, "gated RMSNorm gamma", st.bfloat16, width)
    # Use SiLU by default; sigmoid=True selects sigmoid(gate).
    check(lib.snowllm_rmsnorm_gated_rows(_p(x), _p(gate), _p(gamma), _p(out),
                                       x.numel() // width, width, eps, sigmoid, _stream()),
          "rmsnorm_gated_rows")
    return out


@operator
def rmsnorm(x: st.Tensor, gamma: st.Tensor, out: st.Tensor | None = None,
            eps: float | None = None, *, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    M, H = x.shape
    _chk(x, "x", st.bfloat16, M, H)
    _chk(gamma, "gamma", st.bfloat16, H)
    _chk(out, "out", st.bfloat16, M, H)
    check(lib.snowllm_rmsnorm(_p(x), _p(gamma), _p(out), M, eps, _stream()), "rmsnorm")
    return out


@operator
def dsv4_rmsnorm(x: st.Tensor, gamma: st.Tensor | None, out: st.Tensor | None = None,
                 eps: float | None = None, *, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    H = x.shape[-1]
    rows = x.numel() // H
    f32 = x.dtype is st.float32
    _chk_norm_x(x, st.float32 if f32 else st.bfloat16)
    _chk(out, "out", st.bfloat16)
    if gamma is not None:
        _chk(gamma, "gamma", st.bfloat16, H)
    check(lib.snowllm_dsv4_rmsnorm(_p(x), _p(gamma), _p(out), H, rows, eps, x.stride(-2), f32,
                                   _stream()), "dsv4_rmsnorm")
    return out


@operator
def rmsnorm_residual(x: st.Tensor, residual: st.Tensor, gamma: st.Tensor,
                     out: st.Tensor | None = None, eps: float | None = None, *,
                     residual_out: st.Tensor | None = None, round_before_weight=False, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    M, H = x.shape
    _chk(x, "x", st.bfloat16, M, H)
    _chk(gamma, "gamma", st.bfloat16, H)
    _chk(out, "out", st.bfloat16, M, H)
    dst = residual if residual_out is None else residual_out
    if round_before_weight and (not lib.snowllm_rmsnorm_rows_rounded_supported(H, True)
                                or (not residual_io_available and dst is not residual)):
        _check_residual_rows(x, residual, dst)
        if not dst.is_meta:
            st.add(residual, x, out=dst)
        return rmsnorm_rows(dst, gamma, out, eps, round_before_weight=True)
    args = _residual_args(x, residual, dst)
    if round_before_weight:
        check(lib.snowllm_rmsnorm_residual_rounded(_p(x), *args, _p(gamma), _p(out),
                                                  H, M, eps, _stream()), "rmsnorm_residual_rounded")
    else:
        check(lib.snowllm_rmsnorm_residual(_p(x), *args, _p(gamma), _p(out), M, eps, _stream()),
              "rmsnorm_residual")
    return out
