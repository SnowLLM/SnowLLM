# SPDX-License-Identifier: Apache-2.0
import math
from functools import partial

import numpy as np

from .. import _platform, host_alloc
from . import cuda, random
from .core import (Tensor, CPU, _axis, _floats, boolean, bfloat16, empty,
                   float16, float32, float64, from_numpy, int32, int64,
                   observer, output, uint8)


def promote_types(a, b):
    if a == b:
        return a
    if a in _floats or b in _floats:
        if a not in _floats:
            return b
        if b not in _floats:
            return a
        if {a, b} == {float16, bfloat16}:
            return float32
        return _floats[max(_floats.index(a), _floats.index(b))]
    return np.promote_types(a, b)


def _notify(name, out, *args):
    listener = observer()
    if listener is not None:
        listener.operation(name, args, out)
    return out


def _cuda(op, out, *args, **kwargs):
    if observer() is not None:
        return _notify(op, out, *args)
    from .native import run
    outputs = out if isinstance(out, tuple) else (out,)
    first = outputs[0]
    if not first.is_cuda or any(t.device != first.device for t in (*outputs, *args) if isinstance(t, Tensor)):
        raise ValueError(f'{op} requires all operands on the same device')
    if first.device.index != cuda.current_device():
        with cuda.device(first.device.index):
            return run(op, out, *args, **kwargs)
    return run(op, out, *args, **kwargs)


def copy(dst, src, non_blocking=False):
    if not isinstance(src, Tensor):
        raise TypeError(f'expected a Snow tensor, got {type(src)}')
    if src.shape != dst.shape:
        if np.broadcast_shapes(src.shape, dst.shape) != dst.shape:
            raise ValueError(f'cannot copy {src.shape} to {dst.shape}')
        src = src.expand(dst.shape)
    dry = observer() is not None
    if not dst.numel() or (dst.is_meta and not dry):
        return _notify('copy_', dst, src)
    if src.is_meta and not dry:
        raise ValueError('cannot copy data out of a meta tensor')
    if dst.untyped_storage().readonly:
        raise ValueError('cannot write to read-only storage')
    # Cross-device copies need a dense GPU endpoint, including during the allocation walk.
    if src.is_cpu and not dst.is_cpu and not dst.is_contiguous():
        return copy(dst, src.to(dst.device, dtype=dst.dtype))
    if dst.is_cpu and not src.is_cpu and not src.is_contiguous():
        return copy(dst, src.contiguous())
    if dry and (dst.is_meta or src.is_meta or dst.is_cuda or src.is_cuda):
        return _notify('copy_', dst, src)
    if not dst.is_cuda and not src.is_cuda:
        np.copyto(dst.numpy(), src.numpy(), casting='unsafe')
    elif dst.dtype == src.dtype and dst.is_contiguous() and src.is_contiguous():
        if dst.data_ptr() != src.data_ptr():
            async_copy = ((dst.is_cuda and src.is_cuda)
                          or (non_blocking and (dst.is_pinned() or src.is_pinned())))
            if (_platform.WINDOWS and not dst.is_cuda
                    and (src.untyped_storage().mapped_host or host_alloc.enabled())):
                # Windows HIP may copy a mapped alias on the CPU before queued GPU writes complete.
                cuda.current_stream().synchronize()
            cuda.memcpy(dst.data_ptr(), src.data_ptr(), dst.nbytes, non_blocking=async_copy)
    elif src.is_cuda and dst.is_cuda:
        _cuda('copy', dst, src)
    elif dst.is_cuda:
        packed = src.to(dtype=dst.dtype).contiguous()
        copy(dst, packed, non_blocking and packed is src)
    else:
        copy(dst, src.to(CPU))
    return dst


def fill(dst, value):
    if dst.is_meta or not dst.numel() or (dst.is_cuda and observer() is not None):
        return _notify('fill_', dst)
    if not dst.is_cuda:
        if dst.untyped_storage().readonly:
            raise ValueError('cannot write to read-only storage')
        dst.numpy().fill(value)
    elif value == 0 and dst.is_contiguous():
        cuda.memset(dst.data_ptr(), 0, dst.nbytes)
    else:
        _cuda('fill', dst, value)
    return dst


def empty_like(input, *, dtype=None, device=None, **options):
    return empty(input.shape, dtype=dtype or input.dtype, device=device or input.device, **options)


def zeros(*size, **options):
    return empty(*size, **options).zero_()


def ones(*size, **options):
    return empty(*size, **options).fill_(1)


def zeros_like(t, **options):
    return empty_like(t, **options).zero_()


def ones_like(t, **options):
    return empty_like(t, **options).fill_(1)


def _scalar_dtype(x):
    return boolean if isinstance(x, bool) else float32 if isinstance(x, float) else int64


def full(size, fill_value, *, dtype=None, **options):
    return empty(size, dtype=dtype or _scalar_dtype(fill_value), **options).fill_(fill_value)


def tensor(data, *, dtype=None, device=None, pin_memory=False):
    if isinstance(data, Tensor):
        return data.to(device=device, dtype=dtype, copy=True)
    a = np.array(data, dtype=dtype)
    if dtype is None and a.dtype == float64 and not isinstance(data, np.ndarray):
        a = a.astype(float32)
    x = from_numpy(a)
    if pin_memory:
        return empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x)
    return x.to(device=device)


def arange(*args, dtype=None, device=None, out=None):
    if not 1 <= len(args) <= 3:
        raise TypeError('arange requires end or start, end[, step]')
    start, end, step = ((0, args[0], 1) if len(args) == 1 else
                        (args[0], args[1], args[2] if len(args) > 2 else 1))
    n = max(0, math.ceil((end-start)/step))
    if out is None:
        dtype = dtype or (float32 if any(isinstance(v, float) for v in args) else int64)
        out = empty(n, dtype=dtype, device=device)
    if out.shape != (n,):
        raise ValueError('arange output length mismatch')
    if out.is_cuda:
        _cuda('arange', out, start=start, step=step)
    elif not out.is_meta:
        out.numpy()[:] = np.arange(start, end, step, dtype=out.dtype)
    return _notify('arange', out)


def linspace(start, end, steps, *, dtype=float32, device=None):
    return from_numpy(np.linspace(start, end, steps, dtype=dtype)).to(device=device)


def meshgrid(*inputs, indexing='ij'):
    if indexing != 'ij':
        raise ValueError('only ij indexing is supported')
    shape = tuple(x.numel() for x in inputs)
    return tuple(x.view((1,)*i + (-1,) + (1,)*(len(shape)-1-i)).expand(shape)
                 for i, x in enumerate(inputs))


def rand(*size, generator=None, dtype=None, device=None, out=None):
    if out is None:
        out = empty(*size, dtype=dtype or float32, device=device)
    if out.is_meta or (out.is_cuda and observer() is not None):
        return _notify('rand', out)
    rng = generator or random.generator(out.device.type)
    seed, offset = rng.get_state()
    if out.is_cuda:
        _cuda('rand', out, seed=seed, offset=offset)
    else:
        out.numpy()[:] = np.random.default_rng((seed, offset)).random(out.shape)
    rng.set_offset(offset + out.numel())
    return out


def cat(tensors, dim=0, *, out=None):
    dim = _axis(dim, tensors[0].ndim)
    dtype = tensors[0].dtype
    size = list(tensors[0].shape)
    size[dim] = 0
    for x in tensors:
        if x.shape[:dim] + x.shape[dim+1:] != tensors[0].shape[:dim] + tensors[0].shape[dim+1:]:
            raise ValueError('incompatible tensors for cat')
        size[dim] += x.shape[dim]
        dtype = promote_types(dtype, x.dtype)
    if out is None:
        out = output(tuple(size), dtype, tensors[0].device)
    if out.shape != tuple(size):
        raise ValueError('wrong cat output size')
    start = 0
    for x in tensors:
        out.narrow(dim, start, x.shape[dim]).copy_(x)
        start += x.shape[dim]
    return out


def stack(tensors, dim=0, *, out=None):
    return cat(tuple(x.unsqueeze(dim) for x in tensors), dim, out=out)


_numpy_names = {
    'sub': 'subtract', 'mul': 'multiply', 'div': 'divide', 'pow': 'power', 'neg': 'negative',
    'eq': 'equal', 'ne': 'not_equal', 'lt': 'less', 'le': 'less_equal', 'gt': 'greater',
    'ge': 'greater_equal', 'bitwise_left_shift': 'left_shift', 'bitwise_right_shift': 'right_shift',
    'clamp_min': 'maximum', 'clamp_max': 'minimum', 'clamp': 'clip',
}


def _point(op, *args, out=None, **kw):
    tensors = [x for x in args if isinstance(x, Tensor)]
    shape = np.broadcast_shapes(*(x.shape for x in tensors))
    if out is None:
        t = tensors[0]
        dtype = t.dtype
        for x in tensors[1:]:
            dtype = promote_types(dtype, x.dtype)
        if op in ('eq', 'ne', 'lt', 'le', 'gt', 'ge'):
            dtype = boolean
        elif dtype not in _floats and (op == 'div' or any(isinstance(x, float) for x in args)):
            dtype = float32
        out = output(shape, dtype, t.device)
    elif out.shape != shape:
        raise ValueError(f'{op} output {out.shape} does not match {shape}')
    if out.is_meta:
        return _notify(op, out, *args)
    if out.is_cuda:
        return _cuda(op, out, *args, **kw)
    a = [x.numpy() if isinstance(x, Tensor) else x for x in args]
    if op == 'masked_fill':
        np.copyto(out.numpy(), a[2], where=a[1], casting='unsafe')
        return out
    if op == 'rsqrt':
        r = np.reciprocal(np.sqrt(a[0]))
    elif op == 'addcmul':
        r = a[0] + kw.get('value', 1)*a[1]*a[2]
    elif op == 'gelu':
        x = a[0].astype(float32)
        r = 0.5*x*(1 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    else:
        if kw.get('alpha', 1) != 1:
            a[1] = a[1] * kw['alpha']
        if op == 'clamp' and len(a) == 1:
            a.extend((kw.get('min'), kw.get('max')))
        r = getattr(np, _numpy_names.get(op, op))(*a)
    out.numpy()[...] = r
    return out


def _register_points():
    names = ('add sub mul div pow floor_divide remainder bitwise_and bitwise_or bitwise_xor '
             'bitwise_left_shift bitwise_right_shift bitwise_not eq ne gt ge lt le abs neg floor '
             'square reciprocal rsqrt sqrt log exp tanh sin cos round clamp clamp_min clamp_max '
             'copysign ldexp addcmul gelu masked_fill').split()
    def method(name, inplace=False):
        def apply(t, *args, **kw):
            return _point(name, t, *args, out=t if inplace else None, **kw)
        return apply
    for name in names:
        globals()[name] = partial(_point, name)
        setattr(Tensor, name, method(name))
        setattr(Tensor, name+'_', method(name, True))
    for special, op in dict(truediv='div', floordiv='floor_divide', mod='remainder',
                            lshift='bitwise_left_shift', rshift='bitwise_right_shift',
                            **{'and': 'bitwise_and', 'or': 'bitwise_or', 'xor': 'bitwise_xor'},
                            add='add', sub='sub', pow='pow', mul='mul').items():
        setattr(Tensor, '__'+special+'__', method(op))
        setattr(Tensor, '__i'+special+'__', method(op, True))
        setattr(Tensor, '__r'+special+'__', lambda x, y, op=op: _point(op, y, x))
    for name in ('eq', 'ne', 'gt', 'ge', 'lt', 'le', 'neg', 'abs'):
        setattr(Tensor, '__'+name+'__', method(name))
    Tensor.__invert__ = Tensor.bitwise_not
    for name, dtype in dict(float=float32, int=int32, byte=uint8, half=float16,
                            double=float64, bfloat16=bfloat16, long=int64, bool=boolean).items():
        setattr(Tensor, name, lambda x, dtype=dtype: x.to(dtype=dtype))


_register_points()


def _reduce(op, x, dim=None, keepdim=False, *, out=None, dtype=None):
    if dim is None:
        axes = tuple(range(x.ndim))
    else:
        dims = dim if isinstance(dim, (tuple, list)) else (dim,)
        axes = tuple(_axis(d, x.ndim) for d in dims)
        if len(set(axes)) != len(axes):
            raise ValueError("cannot reduce the same dimension twice")
    shape = tuple(1 if i in axes else n for i, n in enumerate(x.shape) if keepdim or i not in axes)
    if out is None:
        if op == 'sum' and x.dtype not in _floats:
            dtype = dtype or int64
        out = output(shape, dtype or x.dtype, x.device)
    if out.shape != shape:
        raise ValueError(f'wrong {op} output shape {out.shape}, expected {shape}')
    if x.is_meta:
        return _notify(op, out, x)
    if x.is_cuda:
        return _cuda(op, out, x, dim=axes, keepdim=keepdim)
    if op == 'vector_norm':
        out.numpy()[...] = np.sqrt(np.sum(np.square(x.numpy()), axis=axes, keepdims=keepdim))
        return out
    function = getattr(np, op)
    kwargs = {'dtype': out.dtype} if op in ('sum', 'mean') else {}
    out.numpy()[...] = function(x.numpy(), axis=axes, keepdims=keepdim, **kwargs)
    return out


for _name in ('amax', 'amin', 'sum', 'mean', 'vector_norm'):
    globals()[_name] = partial(_reduce, _name)
    setattr(Tensor, _name, lambda self, *a, _op=_name, **kw: _reduce(_op, self, *a, **kw))


def _scan(name, x, dim, *, out=None):
    dim = _axis(dim, x.ndim)
    if out is None:
        out = output(x.shape, x.dtype, x.device)
    if out.shape != x.shape:
        raise ValueError(f'wrong {name} output shape {out.shape}, expected {x.shape}')
    if x.is_meta:
        return _notify(name, out, x)
    if x.is_cuda:
        return _cuda(name, out, x, dim=dim)
    a = x.numpy()
    if name == 'softmax':
        exp = np.exp(a - a.max(axis=dim, keepdims=True))
        out.numpy()[...] = exp / exp.sum(axis=dim, keepdims=True)
    else:
        np.cumsum(a, axis=dim, out=out.numpy())
    return out


softmax = partial(_scan, 'softmax')
cumsum = partial(_scan, 'cumsum')


def topk(x, k, dim=-1, largest=True, sorted=True, *, out=None):
    dim = _axis(dim, x.ndim)
    if not 0 <= k <= x.shape[dim]:
        raise ValueError('topk out of range')
    shape = x.shape[:dim]+(k,)+x.shape[dim+1:]
    if out is None:
        out = output(shape, x.dtype, x.device), output(shape, int64, x.device)
    if (len(out) != 2 or any(t.shape != shape for t in out)
            or out[0].dtype != x.dtype or out[1].dtype != int64):
        raise ValueError('invalid topk output shape or dtype')
    if x.is_meta:
        return _notify('topk', out, x)
    if x.is_cuda:
        return _cuda('topk', out, x, k=k, dim=dim, largest=largest, sorted=sorted)
    a = x.numpy()
    idx = np.argsort(-a if largest else a, axis=dim, kind='stable').take(range(k), axis=dim)
    out[0].numpy()[...] = np.take_along_axis(a, idx, dim)
    out[1].numpy()[...] = idx
    return out


def _indexed(op, x, dim, index, *, out=None):
    dim = _axis(dim, x.ndim)
    if op == 'gather':
        if index.ndim != x.ndim or any(n > x.shape[i] for i, n in enumerate(index.shape) if i != dim):
            raise ValueError("incompatible gather index shape")
    elif index.ndim > 1:
        raise ValueError("index_select requires scalar or one-dimensional indices")
    shape = index.shape if op == 'gather' else x.shape[:dim]+(index.numel(),)+x.shape[dim+1:]
    if out is None:
        out = output(shape, x.dtype, x.device)
    if out.shape != shape or index.dtype not in (int32, int64):
        raise ValueError(f'invalid {op} output shape or index type')
    if x.is_meta:
        return _notify(op, out, x, index)
    if x.is_cuda:
        return _cuda(op, out, x, index, dim=dim)
    if op == 'gather':
        out.numpy()[...] = np.take_along_axis(x.numpy(), index.numpy(), axis=dim)
    else:
        np.take(x.numpy(), index.numpy(), axis=dim, out=out.numpy())
    return out


def _scatter(op, dst, dim, index, src):
    dim = _axis(dim, dst.ndim)
    if index.ndim > 1 or index.dtype not in (int32, int64):
        raise ValueError(f'{op} requires scalar or one-dimensional integer indices')
    if op == 'index_copy':
        shape = dst.shape[:dim] + (index.numel(),) + dst.shape[dim+1:]
        if not isinstance(src, Tensor) or src.shape != shape or src.dtype != dst.dtype:
            raise ValueError('index_copy source has incompatible shape or dtype')
    elif not np.isscalar(src):
        raise TypeError('index_fill requires a scalar value')
    if dst.is_meta:
        return _notify(op, dst, index, src)
    if dst.is_cuda:
        return _cuda(op, dst, index, src, dim=dim)
    dst.numpy()[(slice(None),)*dim+(index.numpy().reshape(-1),)] = src.numpy() if isinstance(src, Tensor) else src
    return dst


gather = partial(_indexed, 'gather')
index_select = partial(_indexed, 'index_select')
Tensor.index_select = lambda self, dim, index: index_select(self, dim, index)
Tensor.gather = lambda self, dim, index: gather(self, dim, index)
Tensor.index_copy_ = lambda self, dim, index, src: _scatter('index_copy', self, dim, index, src)
Tensor.index_fill_ = lambda self, dim, index, value: _scatter('index_fill', self, dim, index, value)
