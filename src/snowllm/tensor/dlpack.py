# SPDX-License-Identifier: Apache-2.0
import ctypes as c
import math
import sys

_CPU, _CUDA_HOST, _ROCM, _ROCM_HOST = 1, 3, 10, 11
_READONLY, _COPIED = 1, 2
_VERSION = (1, 0)
_TYPES = {
    'int8': (0, 8), 'int16': (0, 16), 'int32': (0, 32), 'int64': (0, 64),
    'uint8': (1, 8), 'uint16': (1, 16), 'uint32': (1, 32), 'uint64': (1, 64),
    'float16': (2, 16), 'float32': (2, 32), 'float64': (2, 64),
    'bfloat16': (4, 16), 'bool': (6, 8), 'float8_e4m3fn': (10, 8),
}
_NAMES = {code: name for name, code in _TYPES.items()}


class _Device(c.Structure):
    _fields_ = [('kind', c.c_int32), ('index', c.c_int32)]


class _Dtype(c.Structure):
    _fields_ = [('code', c.c_uint8), ('bits', c.c_uint8), ('lanes', c.c_uint16)]


class _Tensor(c.Structure):
    _fields_ = [('data', c.c_void_p), ('device', _Device), ('ndim', c.c_int32),
                ('dtype', _Dtype), ('shape', c.POINTER(c.c_int64)),
                ('strides', c.POINTER(c.c_int64)), ('byte_offset', c.c_uint64)]


class _Legacy(c.Structure):
    _fields_ = [('tensor', _Tensor), ('ctx', c.c_void_p), ('deleter', c.c_void_p)]


class _Versioned(c.Structure):
    _fields_ = [('major', c.c_uint32), ('minor', c.c_uint32),
                ('ctx', c.c_void_p), ('deleter', c.c_void_p),
                ('flags', c.c_uint64), ('tensor', _Tensor)]


def _api(name, result, *args):
    return c.PYFUNCTYPE(result, *args)((name, c.pythonapi))


_new = _api('PyCapsule_New', c.py_object, c.c_void_p, c.c_char_p, c.c_void_p)
_valid = _api('PyCapsule_IsValid', c.c_int, c.c_void_p, c.c_char_p)
_pointer = _api('PyCapsule_GetPointer', c.c_void_p, c.c_void_p, c.c_char_p)
_rename = _api('PyCapsule_SetName', c.c_int, c.c_void_p, c.c_char_p)
_retain = _api('Py_IncRef', None, c.c_void_p)
_release = _api('Py_DecRef', None, c.c_void_p)
_CALLBACK = c.CFUNCTYPE(None, c.c_void_p)


def _callbacks(name, layout):
    @_CALLBACK
    def deleter(ptr, release=_release):
        release(layout.from_address(ptr).ctx)

    # Never convert a capsule being destroyed to py_object, as that would resurrect it.
    @_CALLBACK
    def destroy(capsule, valid=_valid, pointer=_pointer):
        if valid(capsule, name):
            deleter(pointer(capsule, name))

    return name, b'used_' + name, layout, deleter, destroy


_FORMATS = (_callbacks(b'dltensor', _Legacy),
            _callbacks(b'dltensor_versioned', _Versioned))


def __dlpack_device__(self):
    if self.device.type == 'cpu':
        return _CPU, 0
    if self.is_cuda:
        return _ROCM, self.device.index
    raise BufferError(f'cannot export DLPack for device {self.device}')


def _device(kind, index):
    if kind in (_CPU, _CUDA_HOST, _ROCM_HOST):
        return 'cpu'
    if kind == _ROCM and index >= 0:
        return f'cuda:{index}'
    raise BufferError(f'unsupported DLPack device {(kind, index)}')


def _wait(t, stream):
    if stream is not None and type(stream) is not int:
        raise TypeError('expected an integer stream handle or None')
    if stream == -1:
        return
    if not t.is_cuda:
        if stream is not None:
            raise BufferError('CPU DLPack tensors do not have a stream')
        return
    from . import cuda
    handle = 0 if stream is None else stream
    if handle < 0 or handle in (1, 2):
        raise BufferError(f'invalid ROCm stream {handle}')
    index = t.device.index
    source = cuda.current_stream(index)
    if source.cuda_stream != handle:
        target = cuda.ExternalStream(handle, device=index) if handle else cuda.default_stream(index)
        target.wait_stream(source)


def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
    source = __dlpack_device__(self)
    moved = dl_device is not None and tuple(dl_device) != source
    if moved and copy is False:
        raise BufferError('DLPack device transfer requires copying')
    if moved:
        self = self.to(device=_device(*dl_device))
        if __dlpack_device__(self) != tuple(dl_device):
            raise BufferError(f'unsupported DLPack target {dl_device}')
    elif copy:
        self = self.clone()
    _wait(self, stream)
    code = _TYPES.get(self.dtype.name)
    if code is None:
        raise BufferError(f'unsupported DLPack dtype {self.dtype}')
    versioned = max_version is not None and tuple(max_version) >= _VERSION
    readonly = self.untyped_storage().readonly
    if readonly and not versioned:
        raise BufferError('read-only storage requires DLPack 1.0 or copy=True')
    fmt = _FORMATS[versioned]
    name, _, layout, deleter, destroy = fmt
    dims = c.c_int64 * len(self.shape)
    managed = layout()
    if versioned:
        managed.major, managed.minor = _VERSION
        managed.flags = (_COPIED if moved or copy else 0) | (_READONLY if readonly else 0)
    managed.tensor = _Tensor(self.data_ptr(), _Device(*__dlpack_device__(self)), len(self.shape),
                             _Dtype(*code, 1), dims(*self.shape), dims(*self.stride()), 0)
    # Ownership of this reference passes from capsule to consumer upon renaming.
    managed.owner = (self, fmt)
    managed.ctx = id(managed)
    managed.deleter = c.cast(deleter, c.c_void_p)
    _retain(id(managed))
    try:
        return _new(c.addressof(managed), name, destroy)
    except BaseException:
        _release(id(managed))
        raise


def to_dlpack(t):
    return __dlpack__(t, stream=-1)


class _Lease:
    deleter = None

    def __init__(self, capsule):
        for name, used, layout, _, _ in _FORMATS:
            if _valid(id(capsule), name):
                self.ptr = _pointer(id(capsule), name)
                self.managed = layout.from_address(self.ptr)
                deleter = _CALLBACK(self.managed.deleter) if self.managed.deleter else None
                _rename(id(capsule), used)
                self.deleter = deleter
                return
        raise ValueError('expected an unconsumed DLPack capsule')

    def __del__(self, finalizing=sys.is_finalizing):
        if self.deleter is not None and not finalizing():
            self.deleter(self.ptr)


def _obtain(x):
    if not hasattr(x, '__dlpack__'):
        return x
    kind, index = x.__dlpack_device__()
    _device(kind, index)
    kwargs = {}
    if kind == _ROCM:
        from . import cuda
        kwargs['stream'] = cuda.current_stream(index).cuda_stream
    try:
        return x.__dlpack__(max_version=_VERSION, **kwargs)
    except TypeError:
        return x.__dlpack__(**kwargs)


def from_dlpack(x, *, device=None, copy=None):
    from snowllm import tensor as st
    lease = _Lease(_obtain(x))
    m = lease.managed
    if isinstance(m, _Versioned) and m.major != _VERSION[0]:
        raise BufferError(f'incompatible DLPack version {m.major}.{m.minor}')
    flags = getattr(m, 'flags', 0)
    t = m.tensor
    source = _device(t.device.kind, t.device.index)
    name = _NAMES.get((t.dtype.code, t.dtype.bits))
    if t.dtype.lanes != 1 or name is None or not hasattr(st, name):
        raise BufferError(f'unsupported DLPack dtype {(t.dtype.code, t.dtype.bits, t.dtype.lanes)}')
    if not 0 <= t.ndim <= 64 or (t.ndim and not t.shape):
        raise BufferError('invalid DLPack rank or missing shape')
    shape = tuple(t.shape[:t.ndim]) if t.ndim else ()
    strides = tuple(t.strides[:t.ndim]) if t.strides else None
    if any(d < 0 for d in shape) or (strides and any(s < 0 for s in strides)):
        raise BufferError('negative DLPack dimensions or strides are unsupported')
    if not t.data and math.prod(shape):
        raise BufferError('missing DLPack data')
    ptr = (t.data or 0) + t.byte_offset
    result = st.from_pointer(ptr, shape, getattr(st, name), source, strides=strides, owner=lease)
    moved = False
    if device is not None:
        target = st.device(device)
        moved = (target.type != result.device.type
                 or (target.type == 'cuda' and target.index is not None and target.index != result.device.index))
    if copy is False and (moved or flags & (_READONLY | _COPIED)):
        raise BufferError('cannot share DLPack data without a copy')
    if moved:
        return result.to(device=target)
    return result.clone() if copy or flags & _READONLY else result
