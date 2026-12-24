# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import math

import torch

from torch.utils._pytree import tree_leaves

from .allocation import add_into, empty, active_arena
from .miopen import convolution as plan_convolution
from .operation import operator, workspace_capacity
from .metadata import index_copy as index_copy
from .._capi import check, lib
from ._common import _p, _stream, drying
from .arena import Arena


def pair(value):
    return (value, value) if isinstance(value, int) else tuple(value)


@operator
def evaluate(function, shape, args, kwargs=None, *, dtype=None):
    first = next(
        value for value in tree_leaves(args) if isinstance(value, torch.Tensor)
    )
    out = empty(shape, dtype=dtype or first.dtype, device=first.device)
    if out.device.type != "meta":
        function(*args, **(kwargs or {}), out=out)
    return out


def dense(value):
    if value.is_contiguous():
        return value
    out = empty(value.shape, dtype=value.dtype, device=value.device)
    if value.device.type in ("cuda", "meta") and value.dtype == torch.float32:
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


def add(x, y):
    shape = torch.broadcast_shapes(x.shape, y.shape) if isinstance(y, torch.Tensor) else x.shape
    return add_into(empty(shape, dtype=x.dtype, device=x.device), x, y)


def multiply(x, y):
    return evaluate(
        torch.mul,
        torch.broadcast_shapes(x.shape, y.shape)
        if isinstance(y, torch.Tensor)
        else x.shape,
        (x, y),
    )


def concatenate(values, dim=1):
    shape = list(values[0].shape)
    shape[dim] = sum(value.shape[dim] for value in values)
    return evaluate(torch.cat, shape, (values,), {"dim": dim}, dtype=values[0].dtype)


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
    if (
        x.dtype == torch.float16
        and kind in ("relu", "silu", "gelu", "sigmoid", "hardsigmoid")
        and scale is None and shift is None
    ):
        if out.device.type != "meta":
            getattr(
                torch.ops.aten,
                {
                    "relu": "relu",
                    "silu": "silu",
                    "gelu": "gelu",
                    "sigmoid": "sigmoid",
                    "hardsigmoid": "hardsigmoid",
                }[kind],
            ).out(x, out=out)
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
            {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[x.dtype],
            (kind if isinstance(kind, int) else _ACTIVATIONS[kind]),
            _stream(),
        ),
        "image_activation",
    )
    return out


@operator
def convolution(
    x,
    weight,
    bias=None,
    *,
    stride=1,
    padding=0,
    groups=1,
    transpose=False,
    dilation=1,
    output_padding=0,
    scale=None,
    shift=None,
    act=None,
    _config=0,
    _allow_pointwise=True,
    _allow_depthwise=True,
):
    stride, padding, dilation, output_padding = (
        pair(stride),
        pair(padding),
        pair(dilation),
        pair(output_padding),
    )
    if x.ndim != 4 or weight.ndim != 4 or groups <= 0:
        raise ValueError("expected 4D input and weight and positive groups")
    if x.device.type not in ("cuda", "meta") or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("convolution requires FP16 or FP32 input on GPU or meta")
    if drying() is None and any(v.device != x.device for v in (weight, bias, scale, shift) if v is not None):
        raise ValueError("convolution tensors must share a device")
    if (len(stride) != 2 or len(padding) != 2 or len(dilation) != 2 or len(output_padding) != 2
            or min(*stride, *dilation) < 1 or min(*padding, *output_padding) < 0):
        raise ValueError("invalid 2D convolution geometry")
    kernel = weight.shape[2:]
    spatial = tuple(
        (size - 1) * step - 2 * pad + k
        if transpose
        else (size + 2 * pad - k) // step + 1
        for size, step, pad, k in zip(
            x.shape[2:],
            stride,
            padding,
            tuple((k - 1) * d + 1 for k, d in zip(kernel, dilation)),
        )
    )
    if transpose:
        spatial = tuple(n + p for n, p in zip(spatial, output_padding))
    channels = weight.shape[1] * groups if transpose else weight.shape[0]

    if (x.shape[1] % groups or channels % groups or min(*x.shape, *weight.shape, *spatial) < 1
            or x.shape[1] != (weight.shape[0] if transpose else weight.shape[1] * groups)):
        raise ValueError("incompatible input, weight or groups for 2D convolution")
    if weight.dtype != x.dtype or bias is not None and bias.numel() != channels:
        raise ValueError("convolution weight dtype or number of bias channels does not match")
    for vector in (scale, shift):
        if vector is not None and (vector.dtype != torch.float32 or vector.numel() != channels):
            raise ValueError("convolution affine parameters must be FP32 vectors of output channels")

    def address(tensor):
        if tensor.is_meta:
            return tensor.storage_offset() * tensor.element_size()
        return tensor.data_ptr()

    fp32_bias = bias is not None and bias.dtype != x.dtype
    shape = (x.shape[0], channels, *spatial)
    device = x.device.index if x.is_cuda else torch.cuda.current_device()
    plan = plan_convolution(device, tuple(x.shape), tuple(weight.shape), shape, stride, padding, dilation,
                            groups, {torch.float32: 0, torch.float16: 1}[x.dtype], transpose,
                            act if isinstance(act, int) else _ACTIVATIONS[act],
                            x.is_contiguous(memory_format=torch.channels_last),
                            weight.is_contiguous() and (bias is None or bias.is_contiguous()), fp32_bias,
                            scale is not None or shift is not None, _config, _allow_pointwise, _allow_depthwise,
                            math.gcd(address(x), address(weight), Arena.ALIGN))
    out = empty(shape, dtype=x.dtype, device=x.device)
    arena = active_arena()
    with arena.frame() if arena is not None else contextlib.nullcontext():
        x = dense(x) if plan.dense_input else x
        weight = dense(weight)
        if fp32_bias and bias.dtype != torch.float32:
            bias = cast(bias, torch.float32)
        bias, scale, shift = (dense(v) if v is not None else None for v in (bias, scale, shift))
        workspace = empty(plan.workspace, dtype=torch.uint8, device=x.device) if plan.workspace else None
        _execute_convolution(plan, x, weight, bias, scale, shift, out, workspace)
    return out


# Keep the dense copies live through the convolution's workspace allocation.
@operator
def _execute_convolution(plan, x, weight, bias, scale, shift, out, workspace):
    if out.device.type != "meta" and drying() is None:
        plan(x, weight, bias, scale, shift, out, workspace)


def batch_norm_affine(weight, bias, mean, variance, eps):
    scale = weight * torch.rsqrt(variance + eps)
    return scale, bias - mean * scale


@operator
def batch_norm(x, weight, bias, mean, variance, eps=1e-5):
    out = empty(x.shape, dtype=x.dtype, device=x.device)
    arena = active_arena()
    with arena.frame() if arena is not None else contextlib.nullcontext():
        scratch = [
            empty((x.shape[1],), dtype=torch.float32, device=x.device) for _ in range(2)
        ]
        if out.device.type != "meta":
            torch.ops.aten._native_batch_norm_legit_no_training.out(
                x,
                weight,
                bias,
                mean,
                variance,
                0.1,
                eps,
                out0=out,
                out1=scratch[0],
                out2=scratch[1],
            )
    return out


@operator
def layer_norm(x, weight, bias, eps=1e-6):
    out = empty(x.shape, dtype=x.dtype, device=x.device)
    shape = (*x.shape[:-1], 1)
    arena = active_arena()
    with arena.frame() if arena is not None else contextlib.nullcontext():
        stats = [empty(shape, dtype=torch.float32, device=x.device) for _ in range(2)]
        if out.device.type != "meta":
            torch.ops.aten.native_layer_norm.out(
                x,
                (x.shape[-1],),
                weight,
                bias,
                eps,
                out0=out,
                out1=stats[0],
                out2=stats[1],
            )
    return out


@operator
def linear(x, weight, bias=None):
    x = dense(x)
    out = empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)
    if out.device.type != "meta":
        if bias is None:
            torch.mm(
                x.view(-1, x.shape[-1]), weight.T, out=out.view(-1, weight.shape[0])
            )
        else:
            torch.addmm(
                bias,
                x.view(-1, x.shape[-1]),
                weight.T,
                out=out.view(-1, weight.shape[0]),
            )
    return out


def pad(x, pads, value=0):
    shape = list(x.shape)
    for i in range(len(pads) // 2):
        shape[-1 - i] += pads[2 * i] + pads[2 * i + 1]
    return evaluate(torch.ops.aten.constant_pad_nd.out, shape, (x, pads, value))


def interpolate(x, *, scale=None, size=None):
    size = (
        tuple(size)
        if size is not None
        else tuple(int(value * scale) for value in x.shape[2:])
    )
    return evaluate(
        torch.ops.aten.upsample_nearest2d.out, (*x.shape[:2], *size), (x, size)
    )


@operator
def pool(x, kernel, stride=None, *, padding=0, ceil=False, average=False):
    kernel, stride, padding = pair(kernel), pair(stride or kernel), pair(padding)
    sizes = []
    for size, k, s, p in zip(x.shape[2:], kernel, stride, padding):
        n = (size + 2 * p - k + (s - 1 if ceil else 0)) // s + 1
        if ceil and (n - 1) * s >= size + p:
            n -= 1
        sizes.append(n)
    out = empty((*x.shape[:2], *sizes), dtype=x.dtype, device=x.device)
    if average:
        if out.device.type != "meta":
            torch.ops.aten.avg_pool2d.out(
                x, kernel, stride, padding, ceil, True, None, out=out
            )
    else:
        indices = empty(out.shape, dtype=torch.int64, device=x.device)
        if out.device.type != "meta":
            torch.ops.aten.max_pool2d_with_indices.out(
                x, kernel, stride, padding, (1, 1), ceil, out=out, indices=indices
            )
    return out


def adaptive_pool(x, size=(1, 1)):
    if pair(size) == (1, 1):
        return evaluate(
            torch.mean, (*x.shape[:2], 1, 1), (x,), {"dim": (-2, -1), "keepdim": True}
        )
    return evaluate(
        torch.ops.aten._adaptive_avg_pool2d.out,
        (*x.shape[:2], *pair(size)),
        (x, pair(size)),
    )


@operator
def matmul(x, y):
    batch, other = x.shape[:-2], y.shape[:-2]
    if batch != other:
        batch = torch.broadcast_shapes(batch, other)
    shape = (*batch, x.shape[-2], y.shape[-1])
    out = empty(shape, dtype=x.dtype, device=x.device)
    if not batch:
        if out.device.type != "meta":
            torch.mm(x, y, out=out)
    elif y.ndim == 2:
        value = dense(x)
        if out.device.type != "meta":
            torch.mm(value.view(-1, x.shape[-1]), y, out=out.view(-1, y.shape[-1]))
    else:

        def flatten(value):
            value = value.expand(*batch, *value.shape[-2:])
            target = (math.prod(batch), *value.shape[-2:])
            try:
                return value.view(target)
            except RuntimeError:
                return dense(value).view(target)

        first, second = flatten(x), flatten(y)
        if out.device.type != "meta":
            torch.bmm(first, second, out=out.view(math.prod(batch), *shape[-2:]))
    return out


def softmax(x, dim=-1):
    return evaluate(torch.ops.aten._softmax.out, x.shape, (x, dim, False))


def subtract(x, y):
    return evaluate(
        torch.sub,
        torch.broadcast_shapes(x.shape, y.shape)
        if isinstance(y, torch.Tensor)
        else x.shape,
        (x, y),
    )


def divide(x, y):
    return evaluate(
        torch.div,
        torch.broadcast_shapes(x.shape, y.shape)
        if isinstance(y, torch.Tensor)
        else x.shape,
        (x, y),
    )


def unary(function, x, **kwargs):
    return evaluate(function, x.shape, (x,), kwargs)


def clamp(x, minimum=None, maximum=None):
    return unary(torch.clamp, x, min=minimum, max=maximum)


def stack(values, dim=0):
    return concatenate([x.unsqueeze(dim) for x in values], dim)


def arange(size, *, device, dtype=torch.int64):
    out = empty((size,), dtype=dtype, device=device)
    if out.device.type != "meta":
        torch.arange(size, out=out)
    return out


def cast(x, dtype):
    return copy(empty(x.shape, dtype=dtype, device=x.device), x)


def full(shape, value, *, device, dtype=torch.float32):
    out = empty(shape, dtype=dtype, device=device)
    if out.device.type != "meta":
        out.fill_(value)
    return out


def embedding(weight, indices):
    indices = dense(indices)
    out = evaluate(
        torch.index_select,
        (indices.numel(), weight.shape[1]),
        (weight, 0, indices.view(-1)),
    )
    return out.view(*indices.shape, weight.shape[1])


def gather(x, indices, dim=1):
    return evaluate(torch.gather, indices.shape, (x, dim, indices), dtype=x.dtype)


def where(condition, first, second):
    shape = torch.broadcast_shapes(
        condition.shape,
        first.shape if isinstance(first, torch.Tensor) else (),
        second.shape if isinstance(second, torch.Tensor) else (),
    )
    dtype = first.dtype if isinstance(first, torch.Tensor) else second.dtype
    return evaluate(torch.where, shape, (condition, first, second), dtype=dtype)


def compare(function, x, y):
    shape = (
        torch.broadcast_shapes(x.shape, y.shape)
        if isinstance(y, torch.Tensor)
        else x.shape
    )
    return evaluate(function, shape, (x, y), dtype=torch.bool)


def reduce(function, x, dim, *, keepdim=False, dtype=None):
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    dims = tuple(d % x.ndim for d in dims)
    shape = (
        tuple(1 if i in dims else n for i, n in enumerate(x.shape))
        if keepdim
        else tuple(n for i, n in enumerate(x.shape) if i not in dims)
    )
    return evaluate(
        function, shape, (x,), {"dim": dim, "keepdim": keepdim}, dtype=dtype
    )


@operator
def topk(x, count):
    shape = (*x.shape[:-1], count)
    values = empty(shape, dtype=x.dtype, device=x.device)
    indices = empty(shape, dtype=torch.int64, device=x.device)
    if values.device.type != "meta":
        torch.topk(x, count, dim=-1, out=(values, indices))
    return values, indices


@operator
def sort(x, *, descending=False):
    values = empty(x.shape, dtype=x.dtype, device=x.device)
    indices = empty(x.shape, dtype=torch.int64, device=x.device)
    if values.device.type != "meta":
        torch.sort(x, dim=-1, descending=descending, out=(values, indices))
    return values, indices


def grid_sample(x, grid):
    return evaluate(
        torch.ops.aten.grid_sampler_2d.out,
        (x.shape[0], x.shape[1], grid.shape[1], grid.shape[2]),
        (x, grid, 0, 0, False),
    )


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
        size = workspace_capacity('auxiliary_gemm_half', rows, lib.snowllm_auxiliary_gemm_half_workspace_bytes,
                                  columns, contraction)
        workspace = empty((size,), dtype=torch.uint8, device=x.device)
        check(
            lib.snowllm_auxiliary_gemm_half(
                _p(x),
                _p(weight),
                _p(bias),
                _p(out),
                _p(workspace),
                rows,
                columns,
                contraction,
                _stream(),
            ),
            "image_linear_half",
        )
    return out


def scaled_attention(q, k, v):
    scores = multiply(matmul(q, k.transpose(-1, -2)), q.shape[-1] ** -0.5)
    return matmul(softmax(scores), v)


def attention_half(q, k, v, mask=None):
    q, k, v = [cast(value, torch.float32) for value in (q, k, v)]
    scores = matmul(q, k.transpose(-1, -2))
    if mask is not None:
        scores = add(scores, cast(mask, torch.float32))
    return cast(matmul(softmax(scores), v), torch.float16)


def bilinear(x, size):
    return evaluate(
        torch.ops.aten.upsample_bilinear2d.out,
        (*x.shape[:2], *size),
        (x, tuple(size), False),
    )


def prepare_input(x, dtype, admit=None):
    if not x.is_cuda or x.dtype != dtype:
        size = x.numel() * torch.empty((), dtype=dtype, device="meta").element_size()
        if admit:
            admit((size + 511) // 512 * 512)
        x = x.to(device="cuda", dtype=dtype)
    return x


@operator
def pointwise_f32(x, weight, bias=None, scale=None, shift=None, act=0, config=0):
    return convolution(x, weight, bias, scale=scale, shift=shift, act=act, _config=config)


@operator
def pointwise_64_8_f32(x, weight, bias=None):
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
            {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[x.dtype],
            _stream(),
        ),
        "image_depthwise",
    )
    return out


def allocate(shape, *, dtype=torch.float32, device="cuda", admit=None, fill=None):
    size = math.prod(shape) * torch.empty((), dtype=dtype, device="meta").element_size()
    if admit:
        admit((size + 511) // 512 * 512)
    out = torch.empty(shape, dtype=dtype, device=device)
    if fill is not None:
        out.fill_(fill)
    return out
