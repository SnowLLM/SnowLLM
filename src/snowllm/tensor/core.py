# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import ctypes
import math
import operator
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

import ml_dtypes
import numpy as np

from . import cuda


dtype = np.dtype
float16 = dtype('float16')
float32 = dtype('float32')
float64 = dtype('float64')
bfloat16 = dtype(ml_dtypes.bfloat16)
float8_e4m3fn = dtype(ml_dtypes.float8_e4m3fn)
uint8 = dtype('uint8')
int8 = dtype('int8')
int16 = dtype('int16')
int32 = dtype('int32')
int64 = dtype('int64')
boolean = dtype('bool')
_floats = (float8_e4m3fn, float16, bfloat16, float32, float64)
_observer = ContextVar('snow_tensor_observer', default=None)
observer = _observer.get
_storage_provider = ContextVar('snow_storage_provider', default=None)


@contextlib.contextmanager
def device_storage(provider):
    token = _storage_provider.set(provider)
    try:
        yield
    finally:
        _storage_provider.reset(token)


@contextlib.contextmanager
def observe(listener):
    token = _observer.set(listener)
    try:
        yield
    finally:
        _observer.reset(token)


@dataclass(frozen=True, init=False)
class device:
    type: str
    index: int | None

    def __init__(self, value: str | int | device = 'cpu', index: int | None = None) -> None:
        if isinstance(value, device):
            name, index = value.type, value.index
        elif isinstance(value, int):
            name, index = 'cuda', value
        else:
            name, sep, tail = value.partition(':')
            if sep:
                index = int(tail)
        if name not in ('cpu', 'meta', 'meta_cpu', 'cuda') or (index is not None and index < 0):
            raise ValueError(f'invalid device {value!r}')
        object.__setattr__(self, 'type', name)
        object.__setattr__(self, 'index', index)

    def __str__(self):
        return self.type if self.index is None else f'{self.type}:{self.index}'


CPU = device()
META = device('meta')
META_CPU = device('meta_cpu')


def _device(value, *, simulate=True):
    if value is None:
        return CPU
    dev = value if isinstance(value, device) else device(value)
    if dev.type == 'cuda':
        if simulate and observer() is not None:
            return META
        if dev.index is None:
            return device('cuda', cuda.current_device())
    return dev


def _sizes(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        args = args[0]
    return tuple(map(operator.index, args))


def _dense(shape):
    stride, rev = 1, []
    for n in reversed(shape):
        rev.append(stride)
        stride *= max(1, n)
    return tuple(reversed(rev))


def _span(shape, strides):
    if len(shape) != len(strides) or any(n < 0 for n in shape + strides):
        raise ValueError(f'invalid tensor geometry {shape} {strides}')
    return 0 if 0 in shape else 1 + sum((n-1) * s for n, s in zip(shape, strides))


def _axis(dim, rank):
    if not -rank <= dim < rank:
        raise IndexError(f'axis {dim} invalid for rank {rank}')
    return dim % rank


def _reshape_strides(shape, stride, new):
    if not shape or 0 in shape:
        return _dense(new)
    # Preserve each contiguous run of old dimensions, including broadcast runs.
    result = [0] * len(new)
    j = len(new) - 1
    base, before, after = stride[-1], 1, 1
    for i in reversed(range(len(shape))):
        before *= shape[i]
        if i and (shape[i-1] == 1 or stride[i-1] == base * before):
            continue
        while j >= 0 and (after < before or new[j] == 1):
            result[j] = after * base
            after *= new[j]
            j -= 1
        if before != after:
            return None
        if i:
            base, before, after = stride[i-1], 1, 1
    return tuple(result) if j == -1 else None


class Storage:
    def __init__(self, ptr, n, dev, owner=None, pinned=False, *, mapped_host=False):
        self.ptr, self.size, self.device = ptr, n, dev
        self.owner, self.pinned = owner, pinned
        self.mapped_host = mapped_host
        self.readonly = isinstance(owner, np.ndarray) and not owner.flags.writeable
        self._cdata = id(self)

    def data_ptr(self):
        return self.ptr

    def nbytes(self):
        return self.size


def _allocate(n, dev, pinned):
    if not 0 <= n <= sys.maxsize:
        raise ValueError(f'invalid storage size {n}')
    if pinned and dev.type not in ('cpu', 'meta', 'meta_cpu'):
        raise ValueError('pinned allocations must be host resident')
    if not n or dev.type in ('meta', 'meta_cpu'):
        return Storage(0, n, dev, pinned=pinned)
    if dev.type == 'cpu' and not pinned:
        data = np.empty(n, dtype=uint8)
        return Storage(data.ctypes.data, n, dev, data)
    if not pinned and (provider := _storage_provider.get()) is not None:
        block = provider(n, dev)
        if block is not None:
            return block
    ptr = cuda.malloc(n, dev.index, pinned=pinned)
    block = Storage(ptr, n, dev, pinned=pinned)
    cuda._cleanup(block, cuda.free, ptr, n, dev.index, pinned=pinned)
    return block


class Tensor:
    if TYPE_CHECKING:
        def __mul__(self, other: Tensor | float | int) -> Tensor: ...
        def __add__(self, other: Tensor | float | int) -> Tensor: ...
        def __sub__(self, other: Tensor | float | int) -> Tensor: ...
        def __truediv__(self, other: Tensor | float | int) -> Tensor: ...
        def __rsub__(self, other: Tensor | float | int) -> Tensor: ...
        def clamp(self, min: float | None = None, max: float | None = None) -> Tensor: ...
        def __rmul__(self, other: Tensor | float | int) -> Tensor: ...
        def add_(self, other: Tensor | float | int, *, alpha: float = 1) -> Tensor: ...
        def mul_(self, other: Tensor | float | int) -> Tensor: ...
        def float(self) -> Tensor: ...
        def bfloat16(self) -> Tensor: ...
        def int(self) -> Tensor: ...
        def neg_(self) -> Tensor: ...
        def log_(self) -> Tensor: ...
        def pow(self, exponent: Tensor | float | int) -> Tensor: ...
        def div_(self, other: Tensor | float | int) -> Tensor: ...
        def sub_(self, other: Tensor | float | int) -> Tensor: ...
        def index_fill_(self, dim: int, index: Tensor, value: float | int) -> Tensor: ...
        def index_copy_(self, dim: int, index: Tensor, src: Tensor) -> Tensor: ...

    __slots__ = ('_block', 'shape', '_stride', '_offset', 'dtype', '__weakref__')
    __hash__ = object.__hash__

    def __init__(self, block, shape, strides, dtype, offset=0):
        span = _span(shape, strides)
        if offset < 0 or (span and (offset + span) * dtype.itemsize > block.size):
            raise ValueError(f'view {shape} stride {strides} offset {offset} exceeds {block.size} bytes')
        self._block, self.shape, self._stride = block, shape, strides
        self._offset, self.dtype = offset, dtype
        if (hook := observer()) is not None:
            if block.device.type == 'meta':
                hook.note(self)
            elif block.device.type == 'meta_cpu' and block.pinned:
                hook.note(self, host=True, host_padding=False)

    @property
    def device(self):
        return self._block.device

    @property
    def is_meta(self):
        return self.device.type in ('meta', 'meta_cpu')

    @property
    def is_cuda(self):
        return self.device.type == 'cuda'

    @property
    def is_cpu(self):
        return self.device.type in ('cpu', 'meta_cpu')

    def is_pinned(self):
        return self._block.pinned

    def untyped_storage(self):
        return self._block

    def data_ptr(self):
        return self._block.ptr + self._offset * self.dtype.itemsize if self.numel() and not self.is_meta else 0

    def storage_offset(self):
        return self._offset

    def element_size(self):
        return self.dtype.itemsize

    def numel(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.numel() * self.dtype.itemsize

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return len(self.shape)

    def __len__(self):
        return self.shape[0]

    @overload
    def size(self, dim: None = None) -> tuple[int, ...]: ...

    @overload
    def size(self, dim: int) -> int: ...

    def size(self, dim: int | None = None) -> tuple[int, ...] | int:
        return self.shape if dim is None else self.shape[dim]

    def stride(self, dim=None):
        return self._stride if dim is None else self._stride[dim]

    def is_contiguous(self):
        step = 1
        for n, s in zip(reversed(self.shape), reversed(self._stride)):
            if n > 1 and s != step:
                return 0 in self.shape
            step *= n
        return True

    def as_strided(self, size, stride, storage_offset=None):
        return Tensor(self._block, tuple(size), tuple(stride), self.dtype,
                      self._offset if storage_offset is None else storage_offset)

    def view(self, *size, dtype=None):
        if dtype is None and len(size) == 1 and isinstance(size[0], np.dtype):
            dtype = size[0]
        if dtype is not None:
            old, new = self.dtype.itemsize, dtype.itemsize
            if old == new:
                return Tensor(self._block, self.shape, self._stride, dtype, self._offset)
            if not self.ndim or self._stride[-1] != 1 or any(
                    s * old % new for s in (*self._stride[:-1], self._offset, self.shape[-1])):
                raise ValueError(f'cannot reinterpret {self.shape} {self._stride} as {dtype}')
            shape = self.shape[:-1] + (self.shape[-1] * old // new,)
            strides = tuple(s * old // new for s in self._stride[:-1]) + (1,)
            return Tensor(self._block, shape, strides, dtype, self._offset * old // new)
        shape = _sizes(size)
        n = self.numel()
        if -1 in shape and shape.count(-1) == 1 and 0 not in shape:
            shape = tuple(n // -math.prod(shape) if x == -1 else x for x in shape)
        if math.prod(shape) != n or any(x < 0 for x in shape):
            raise ValueError(f'cannot view {self.shape} as {shape}')
        strides = _reshape_strides(self.shape, self._stride, shape)
        if strides is None:
            raise _NotViewable(f'non-contiguous {self.shape} {self._stride} cannot be viewed as {shape}')
        return self.as_strided(shape, strides)

    def view_as(self, other):
        return self.view(other.shape)

    def reshape(self, *size):
        try:
            return self.view(*size)
        except _NotViewable:
            return self.contiguous().view(*size)

    def reshape_as(self, other):
        return self.reshape(other.shape)

    def unflatten(self, dim, sizes):
        dim = _axis(dim, self.ndim)
        if -1 not in sizes and math.prod(sizes) != self.shape[dim]:
            raise ValueError('invalid unflatten shape')
        return self.view(*self.shape[:dim], *sizes, *self.shape[dim+1:])

    def flatten(self, start_dim=0, end_dim=-1):
        if not self.ndim:
            return self.view(1)
        a, b = _axis(start_dim, self.ndim), _axis(end_dim, self.ndim) + 1
        if a >= b:
            raise ValueError('invalid flatten range')
        return self.reshape(*self.shape[:a], math.prod(self.shape[a:b]), *self.shape[b:])

    def __getitem__(self, key):
        if isinstance(key, slice) and key.step is None and self.shape:
            start, stop, _ = key.indices(self.shape[0])
            shape = (max(0, stop - start),) + self.shape[1:]
            return Tensor(self._block, shape, self._stride, self.dtype,
                          self._offset + start * self._stride[0])
        items = key if isinstance(key, tuple) else (key,)
        extra = self.ndim - sum(v is not None and v is not Ellipsis for v in items)
        if extra < 0 or sum(v is Ellipsis for v in items) > 1:
            raise IndexError('too many indices')
        shape, strides, offset, i = [], [], self._offset, 0
        for pos, part in enumerate(items):
            if part is None:
                shape.append(1)
                strides.append(self.shape[i] * self._stride[i] if i < self.ndim else 1)
                continue
            if part is Ellipsis:
                shape.extend(self.shape[i:i+extra])
                strides.extend(self._stride[i:i+extra])
                i += extra
                continue
            n, s = self.shape[i], self._stride[i]
            if isinstance(part, slice):
                start, stop, step = part.indices(n)
                if step < 0:
                    raise ValueError('negative strides are unsupported')
                shape.append(len(range(start, stop, step)))
                strides.append(s * step)
                offset += start * s
            elif isinstance(part, Tensor):
                from .ops import index_select
                if part.ndim != 1 or any(isinstance(p, Tensor) for p in items[pos+1:]):
                    raise IndexError('expected a single one-dimensional index tensor')
                out = index_select(self, i, part)
                return out[items[:pos] + (slice(None),) + items[pos+1:]]
            else:
                idx = operator.index(part)
                if not -n <= idx < n:
                    raise IndexError(f'index {idx} exceeds dimension {i} of {n}')
                offset += (idx % n) * s
            i += 1
        return self.as_strided(shape + list(self.shape[i:]), strides + list(self._stride[i:]), offset)

    def __setitem__(self, key, value):
        if isinstance(key, Tensor):
            if key.ndim != 1:
                raise IndexError('expected one-dimensional row indices')
            if isinstance(value, Tensor):
                self.index_copy_(0, key, value)
            else:
                self.index_fill_(0, key, value)
            return
        if isinstance(key, tuple) and any(isinstance(k, Tensor) for k in key):
            raise IndexError('use index_copy_ or index_fill_ for indexed writes along an axis')
        target = self[key]
        if isinstance(value, Tensor):
            target.copy_(value)
        else:
            target.fill_(value)

    def narrow(self, dim, start, length):
        dim = _axis(dim, self.ndim)
        if start < 0:
            start += self.shape[dim]
        if length < 0 or start < 0 or start + length > self.shape[dim]:
            raise IndexError('invalid narrow range')
        return self[(slice(None),) * dim + (slice(start, start + length),)]

    def select(self, dim, index):
        return self[(slice(None),) * _axis(dim, self.ndim) + (index,)]

    def unbind(self, dim=0):
        return tuple(self.select(dim, i) for i in range(self.shape[dim]))

    def split(self, split_size: int | list[int] | tuple[int, ...], dim: int = 0) -> tuple[Tensor, ...]:
        n = self.shape[dim]
        if isinstance(split_size, int):
            if split_size <= 0:
                raise ValueError('split size must be positive')
            split_size = [min(split_size, n-i) for i in range(0, n, split_size)] or [0]
        if sum(split_size) != n:
            raise ValueError('split sizes do not match dimension')
        out, start = [], 0
        for size in split_size:
            out.append(self.narrow(dim, start, size))
            start += size
        return tuple(out)

    def chunk(self, chunks, dim=0):
        if not self.shape[dim]:
            return (self,) * chunks
        return self.split((self.shape[dim]+chunks-1)//chunks, dim)

    def squeeze(self, dim=None):
        axes = range(self.ndim) if dim is None else [_axis(dim, self.ndim)]
        keep = [i for i, n in enumerate(self.shape) if n != 1 or i not in axes]
        return self.as_strided([self.shape[i] for i in keep], [self._stride[i] for i in keep])

    def unsqueeze(self, dim):
        return self[(slice(None),) * _axis(dim, self.ndim + 1) + (None,)]

    def permute(self, *dims):
        dims = tuple(_axis(d, self.ndim) for d in _sizes(dims))
        if len(set(dims)) != self.ndim or len(dims) != self.ndim:
            raise ValueError('invalid permutation')
        return self.as_strided([self.shape[i] for i in dims], [self._stride[i] for i in dims])

    def transpose(self, dim0, dim1):
        dims = list(range(self.ndim))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        return self.permute(dims)

    @property
    def T(self):
        return self.permute(*reversed(range(self.ndim)))

    def expand(self, *sizes):
        sizes = _sizes(sizes)
        prefix = len(sizes) - self.ndim
        if prefix < 0:
            raise ValueError('cannot expand to fewer dimensions')
        shape, strides = [], []
        for d, n, s in zip(sizes, (1,)*prefix+self.shape, (0,)*prefix+self._stride):
            if d != -1 and d != n and n != 1:
                raise ValueError(f'cannot expand {self.shape} to {sizes}')
            shape.append(n if d == -1 else d)
            strides.append(s if d in (-1, n) else 0)
        return self.as_strided(shape, strides)

    def expand_as(self, other):
        return self.expand(other.shape)

    def repeat(self, *repeats):
        repeats = _sizes(repeats)
        x = self.reshape((1,) * (len(repeats)-self.ndim) + self.shape)
        shape = tuple(y for n in x.shape for y in (1, n))
        tiled = tuple(y for r, n in zip(repeats, x.shape, strict=True) for y in (r, n))
        return x.view(shape).expand(tiled).clone().view(tuple(r*n for r, n in zip(repeats, x.shape)))

    def detach(self):
        return self

    def contiguous(self):
        return self if self.is_contiguous() else self.clone()

    def clone(self):
        return output(self.shape, self.dtype, self.device).copy_(self)

    def copy_(self, src, non_blocking=False):
        from .ops import copy
        return copy(self, src, non_blocking)

    def fill_(self, value):
        from .ops import fill
        return fill(self, value)

    def zero_(self):
        return self.fill_(0)

    def to(self, device=None, dtype=None, non_blocking=False, copy=False):
        if isinstance(device, np.dtype):
            dtype, device = device, None
        if isinstance(device, Tensor):
            dtype, device = device.dtype, device.device
        # Compare resident GPU inputs on their real device before simulating any new allocation.
        target = _device(device, simulate=not self.is_cuda) if device is not None else self.device
        if target.type == 'cpu' and (self.device == META_CPU or
                                     (observer() is not None and not self.is_cpu)):
            target = META_CPU
        elif target == META and self.is_cuda and observer() is not None:
            target = _device('cuda', simulate=False)
        dtype = dtype or self.dtype
        if target == self.device and self.dtype == dtype and not copy:
            return self
        return output(self.shape, dtype, target).copy_(self, non_blocking=non_blocking)

    def cuda(self, device=None, non_blocking=False):
        return self.to('cuda' if device is None else device, non_blocking=non_blocking)

    def cpu(self):
        return self.to('cpu')

    def numpy(self):
        if self.device.type != 'cpu':
            raise TypeError('numpy() requires a CPU tensor')
        buf = (ctypes.c_ubyte * self._block.size).from_address(self._block.ptr)
        buf.owner = self._block
        if self._block.readonly:
            buf = np.frombuffer(memoryview(buf).toreadonly(), dtype=uint8)
        width = self.dtype.itemsize
        return np.ndarray(self.shape, self.dtype, buffer=buf,
                          offset=min(self._offset * width, self._block.size),
                          strides=tuple(s*width for s in self._stride))

    def item(self):
        return self.cpu().numpy().item()

    def __bool__(self):
        return bool(self.item())

    def __int__(self):
        return int(self.item())

    def __float__(self):
        return float(self.item())

    def tolist(self):
        return self.cpu().numpy().tolist()

    def __dlpack__(self, stream=None, **kwargs):
        from .dlpack import __dlpack__
        return __dlpack__(self, stream=stream, **kwargs)

    def __dlpack_device__(self):
        from .dlpack import __dlpack_device__
        return __dlpack_device__(self)

    def __repr__(self):
        return f'Tensor(shape={self.shape}, dtype={self.dtype}, device={self.device})'


class _NotViewable(ValueError):
    pass


def from_pointer(ptr, shape, dtype, device, *, strides=None, owner=None, mapped_host=False):
    shape = _sizes(shape)
    steps = _dense(shape) if strides is None else _sizes(strides)
    n = _span(shape, steps) * dtype.itemsize
    dev = _device(device)
    if n and not ptr and dev.type != 'meta':
        raise ValueError('null pointer for nonempty tensor')
    return Tensor(Storage(ptr, n, dev, owner, mapped_host=mapped_host), shape, steps, dtype)


def from_numpy(data):
    if (not isinstance(data, np.ndarray) or not data.dtype.isnative
            or (data.dtype.kind not in 'biuf' and data.dtype not in _floats)):
        raise TypeError('expected a native numeric NumPy array')
    if any(s % data.itemsize for s in data.strides):
        raise ValueError('unaligned array strides')
    return from_pointer(data.ctypes.data, data.shape, np.dtype(data.dtype.name), CPU,
                        strides=tuple(s//data.itemsize for s in data.strides), owner=data)


def frombuffer(buffer, dtype, count=-1, offset=0):
    return from_numpy(np.frombuffer(buffer, dtype=dtype, count=count, offset=offset))


def empty(*shape, dtype: np.dtype | None = float32, device=None, pin_memory=False) -> Tensor:
    shape = _sizes(shape)
    if any(n < 0 for n in shape):
        raise ValueError(f'negative shape {shape}')
    dev, dtype = _device(device), dtype or float32
    if pin_memory and dev.type == 'cpu' and observer() is not None:
        dev = META_CPU
    block = _allocate(math.prod(shape)*dtype.itemsize, dev, pin_memory)
    return Tensor(block, shape, _dense(shape), dtype)


def output(shape, dtype, device):
    if device.type in ('meta', 'cuda'):
        storage = sys.modules.get('snowllm.snow.storage')
        if storage is not None and storage.active_arena() is not None:
            return storage.empty(shape, dtype=dtype, device=device)
    return empty(shape, dtype=dtype, device=device)
