# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import math

from snowllm import tensor as st
from . import _workspace
from .allocation import empty, active_arena
from .operation import operator, workspace_capacity
from .._capi import check, lib
from ._common import _p, _stream, drying
from .vision import _project as _vision_project


def dense(value):
    if value.is_contiguous():
        return value
    out = empty(value.shape, dtype=value.dtype, device=value.device)
    if value.device.type in ("cuda", "meta") and value.dtype == st.float32:
        dims = ctypes.c_int64 * value.ndim
        if lib.snowllm_auxiliary_transpose_preferred(dims(*value.shape), dims(*value.stride()), value.ndim):
            return transpose_f32(out, value)
    return copy(out, value)


@operator
def transpose_f32(out, value):
    if drying() is None and out.device.type != "meta":
        check(lib.snowllm_auxiliary_transpose_f32(
            _p(value), _p(out), value.shape[0], value.shape[2], value.shape[1],
            value.stride(0), _stream(),
        ), "auxiliary transpose")
    return out


@operator
def copy(out, value):
    if drying() is None and out.device.type != "meta" and value.device.type != "meta":
        out.copy_(value)
    return out


_ACTIVATIONS = {
    None: 0,
    "relu": 4,
    "silu": 5,
    "sigmoid": 9,
    "hardsigmoid": 11,
    "paddle_hsigmoid": 7,
    "paddle_hswish": 12,
    "hardswish": 6,
    "gelu": 2,
    "tanh": 10,
}


@operator
def activation(x, kind, scale=None, shift=None):
    if kind is None and scale is None and shift is None:
        return x
    out = empty(x.shape, dtype=x.dtype, device=x.device)
    if drying() is not None or out.is_meta:
        return out
    x = dense(x)
    batch, channels, inner = (
        (x.shape[0], x.shape[1], math.prod(x.shape[2:]))
        if scale is not None or shift is not None
        else (1, 1, x.numel())
    )
    scale = dense(scale) if scale is not None else None
    shift = dense(shift) if shift is not None else None
    check(
        lib.snowllm_auxiliary_affine_activation(
            _p(x),
            _p(scale),
            _p(shift),
            _p(out),
            batch,
            channels,
            inner,
            {st.float32: 0, st.float16: 1, st.bfloat16: 2}[x.dtype],
            (kind if isinstance(kind, int) else _ACTIVATIONS[kind]),
            _stream(),
        ),
        "image_activation",
    )
    return out


def prefer_packed_linear_half(rows, weight):
    return bool(lib.snowllm_auxiliary_gemm_half_preferred(rows, *weight.shape))


@operator
def linear_half(x, weight, bias=None):
    x = dense(x)
    rows = x.numel() // x.shape[-1]
    columns, contraction = weight.shape
    out = empty((*x.shape[:-1], columns), dtype=x.dtype, device=x.device)
    arena = active_arena()
    with arena.frame() if arena is not None else contextlib.nullcontext():
        size = workspace_capacity('auxiliary_gemm_half', rows, _workspace.auxiliary_gemm_half,
                                  columns, contraction)
        workspace = empty((size,), dtype=st.uint8, device=x.device)
        _vision_project(x, weight, bias, None, out, workspace, rows, columns, contraction, 2)
    return out


@operator
def pointwise_64_8_f32(x, weight, bias=None):
    if not x.permute(0, 2, 3, 1).is_contiguous():
        raise ValueError("64 to 8 projection requires channels-last input")
    out = empty((x.shape[0], 8, *x.shape[2:]), dtype=x.dtype, device=x.device)
    if drying() is None and out.device.type != "meta":
        check(lib.snowllm_auxiliary_pointwise_64_8_f32(
            _p(x), _p(weight), _p(bias), _p(out), x.shape[0], math.prod(x.shape[2:]),
            _stream(),
        ), "image_pointwise_64_8")
    return out


@operator
def depthwise_conv(x, weight, bias=None, scale=None, shift=None, stride=1, act=0):
    x = dense(x)
    height, width = ((n - 1) // stride + 1 for n in x.shape[2:])
    out = empty((x.shape[0], x.shape[1], height, width), dtype=x.dtype, device=x.device)
    check(
        lib.snowllm_auxiliary_depthwise(
            _p(x),
            _p(weight),
            _p(bias),
            _p(scale),
            _p(shift),
            _p(out),
            x.shape[0],
            x.shape[1],
            x.shape[2],
            x.shape[3],
            weight.shape[-1],
            stride,
            act,
            {st.float32: 0, st.float16: 1, st.bfloat16: 2}[x.dtype],
            _stream(),
        ),
        "image_depthwise",
    )
    return out
