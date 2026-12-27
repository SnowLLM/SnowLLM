# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from numbers import Integral, Real

from .. import _capi
from . import cuda
from .core import Tensor, _span


_TYPES = {name: i for i, name in enumerate((
    'int32', 'int64', 'float32', 'bfloat16', 'uint8', 'int8',
    'int16', 'float16', 'float64', 'float8_e4m3fn', 'bool',
))}
_RANK = 8
_ROWS = frozenset(('rms_norm', 'softmax', 'cumsum', 'topk'))


class _Scalar(ct.Union):
    _fields_ = [('integer', ct.c_int64), ('real', ct.c_double)]


class _Arg(ct.Structure):
    _fields_ = [('data', ct.c_void_p), ('type', ct.c_int), ('rank', ct.c_int),
                ('size', ct.c_int64 * _RANK), ('stride', ct.c_int64 * _RANK), ('scalar', _Scalar)]


def _bind(dst, x):
    if isinstance(x, Tensor):
        if x.ndim > _RANK:
            raise ValueError(f'GPU tensor operations support at most {_RANK} dimensions, got {x.ndim}')
        dst.data, dst.type, dst.rank = x.data_ptr(), _TYPES[x.dtype.name], x.ndim
        dst.size[:x.ndim] = x.shape
        dst.stride[:x.ndim] = x.stride()
    elif isinstance(x, Integral):
        if not -(1 << 63) <= x < (1 << 63):
            raise OverflowError('integer scalar exceeds int64')
        dst.type, dst.rank, dst.scalar.integer = _TYPES['int64'], -1, int(x)
    elif isinstance(x, Real):
        dst.type, dst.rank, dst.scalar.real = _TYPES['float64'], -1, float(x)
    else:
        raise TypeError(f'unsupported tensor operand {type(x)}')


def _descriptors(*values):
    descriptors = (_Arg * len(values))()
    for dst, value in zip(descriptors, values):
        _bind(dst, value)
    return descriptors


def _overlap(a, b):
    def end(t):
        elements = _span(t.shape, t.stride())
        return t.data_ptr() + elements * t.element_size()
    return a.data_ptr() < end(b) and b.data_ptr() < end(a)


def _rows(op, out, args, kw):
    flags = 0
    if op == 'topk':
        values, ids = out
        flags = (1 if kw['largest'] else 0) | (2 if kw['sorted'] else 0)
        desc = _descriptors(values, args[0], ids)
    else:
        desc = _descriptors(out, *args)
    status = _capi.lib.snowllm_tensor_rows(op.encode(), desc, len(desc), kw['dim'], flags,
                                           kw.get('eps', 1e-6), cuda.current_stream().cuda_stream)
    _capi.check(status, op)
    return out


def run(op, out, *args, **kw):
    if op == 'arange':
        args = (kw.get('start', 0), kw.get('step', 1))
    elif op == 'masked_fill' and len(args) == 2:
        args = (out, *args)
    elif op == 'clamp':
        lower = args[1] if len(args) > 1 else kw.get('min')
        upper = args[2] if len(args) > 2 else kw.get('max')
        if lower is None:
            op, args = 'clamp_max', (args[0], upper)
        elif upper is None:
            op, args = 'clamp_min', (args[0], lower)
        else:
            args = (args[0], lower, upper)
    elif op == 'gelu' and kw.get('approximate') == 'tanh':
        op = 'gelu_tanh'
    outputs = out if op == 'topk' else (out,)
    if not outputs[0].numel():
        return out
    if any(t.untyped_storage().readonly for t in outputs):
        raise ValueError('cannot write to read-only storage')
    if op == 'rand':
        if cuda.is_current_stream_capturing():
            raise RuntimeError("draw random values before graph capture and refresh them before each replay")
        if not 0 <= kw['offset'] <= 2**64 - out.numel():
            raise ValueError("invalid random stream offset")
        status = _capi.lib.snowllm_tensor_rand(_descriptors(out), kw['seed'], kw['offset'],
                                               cuda.current_stream().cuda_stream)
        _capi.check(status, op)
        return out
    if op == 'topk':
        values, ids = out
        x = args[0]
        if x.shape[kw['dim']] >= 2**31:
            raise ValueError("invalid topk bounds")
        if _overlap(values, x) or _overlap(ids, x) or _overlap(values, ids):
            raise ValueError("topk input and outputs must have disjoint storage ranges")
        if x.dtype.name not in ('float16', 'bfloat16', 'float32'):
            raise TypeError("topk expects float16, bfloat16 or float32 scores")
    if op in _ROWS:
        return _rows(op, out, args, kw)
    axes = 0
    if op in ('amax', 'amin', 'sum', 'mean', 'vector_norm'):
        if not args[0].numel():
            if op in ('amax', 'amin'):
                raise ValueError('empty extrema reduction')
            return out.fill_(float('nan')) if op == 'mean' else out.zero_()
        axes = sum(1 << axis for axis in kw['dim'])
    elif op in ('index_select', 'gather'):
        axes = kw['dim']
        if out.dtype != args[0].dtype:
            raise TypeError(f'{op} output must match input dtype')
        if not args[0].shape[axes]:
            return out.zero_()
    elif op in ('index_copy', 'index_fill'):
        if not args[0].numel():
            return out
        axes = kw['dim']
    descriptors = _descriptors(out, *args)
    status = _capi.lib.snowllm_tensor_op(op.encode(), descriptors, len(args),
                                         kw.get('alpha', kw.get('value', 1)), axes,
                                         cuda.current_stream().cuda_stream)
    _capi.check(status, op)
    return out
