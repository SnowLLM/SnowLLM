# SPDX-License-Identifier: Apache-2.0
import ctypes

import numpy as np

from .. import snow
from .. import tensor as st
from .._capi import check, lib
from ..tensor.native import _descriptors
from ._common import _stream


def launch(name, out, *inputs, params=()):
    values = (out, *(value.contiguous() for value in inputs))
    if not out.is_meta and out.numel():
        if not out.is_contiguous() or any(v.device != out.device for v in values):
            raise ValueError(f'invalid {name} buffers')
        options = (ctypes.c_int * len(params))(*params)
        check(
            lib.snowllm_onnx_op(
                name.encode(), _descriptors(*values), len(values), options, len(params), _stream()
            ),
            name,
        )
    return out


def empty(shape, dtype=st.float32):
    return snow.empty(shape, dtype=dtype, device='cuda')


def matmul(a, b):
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError(f'invalid MatMul {a.shape} @ {b.shape}')
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = a.expand(*batch, *a.shape[-2:])
    b = b.expand(*batch, *b.shape[-2:])
    out = empty((*batch, a.shape[-2], b.shape[-1]))
    return launch('MatMul', out, a, b) if a.shape[-1] else out.zero_()


def spatial(name, inputs, attrs):
    if (
        attrs.get('auto_pad', b'NOTSET') not in (b'NOTSET', b'SAME_UPPER')
        or attrs.get('count_include_pad')
        or 'output_shape' in attrs
    ):
        raise ValueError(f'unsupported MinerU {name} attributes {attrs}')
    x = inputs[0]
    batch, channels, h, w = x.shape
    transpose = name == 'ConvTranspose'
    groups = attrs.get('group', 1)
    stride = attrs.get('strides', (1, 1))
    dilation = attrs.get('dilations', (1, 1))
    pads = list(attrs.get('pads', (0, 0, 0, 0)))
    extra = attrs.get('output_padding', (0, 0))
    kernel = attrs.get('kernel_shape')
    if name in ('Conv', 'ConvTranspose'):
        weight = inputs[1]
        kernel = weight.shape[2:]
        channels = weight.shape[1] * groups if transpose else weight.shape[0]
    shape = [batch, channels]
    for axis, length in enumerate((h, w)):
        step = stride[axis]
        extent = (kernel[axis] - 1) * dilation[axis] + 1
        if attrs.get('auto_pad') == b'SAME_UPPER':
            total = max(0, ((length - 1) // step) * step + extent - length)
            pads[axis], pads[axis + 2] = total // 2, total - total // 2
        pad = pads[axis] + pads[axis + 2]
        if transpose:
            result = (length - 1) * step + extent + extra[axis] - pad
        else:
            result = (length + pad - extent + (step - 1 if attrs.get('ceil_mode') else 0)) // step + 1
            if attrs.get('ceil_mode') and (result - 1) * step >= length + pads[axis]:
                result -= 1
        shape.append(result)
    return launch(name, empty(shape), *inputs, params=(*kernel, *stride, *pads[:2], *dilation, groups))


def indexed(name, data, indices, updates=None, *, axis=-1):
    indices = indices.to(dtype=st.int64)
    if name == 'GatherND':
        target = empty(indices.shape[:-1] + data.shape[indices.shape[-1] :], data.dtype)
        return launch(name, target, data, indices, params=(-1,))
    target = data.clone()
    if indices.numel():
        launch(name, target, updates, indices, params=(axis,))
    return target
