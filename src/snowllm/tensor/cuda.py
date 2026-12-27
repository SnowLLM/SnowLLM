# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes as ct
from dataclasses import dataclass
from functools import cache
import sys
import threading
import weakref

from .. import _hip_memory, _platform, device_alloc, host_alloc


class AcceleratorError(RuntimeError):
    pass


class OutOfMemoryError(AcceleratorError, MemoryError):
    placement_shortfall: int


P, I, U, N = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t
PP, PI, PN = ct.POINTER(P), ct.POINTER(I), ct.POINTER(N)
_NOT_READY = 600
_local = threading.local()
_initialized = False
_warmup_lock = threading.Lock()
_warmed_devices = set()
_graph_bytes = {}


@cache
def _hip():
    from .. import _capi
    _capi.assert_single_hip_runtime()
    lib = _hip_memory.runtime_library()
    signatures = {
        'hipGetDevice': [PI], 'hipSetDevice': [I], 'hipGetDeviceCount': [PI],
        'hipGetDevicePropertiesR0600': [P, I], 'hipDeviceSynchronize': [],
        'hipMemGetInfo': [PN, PN], 'hipMalloc': [PP, N], 'hipFree': [P],
        'hipHostMalloc': [PP, N, U], 'hipHostFree': [P],
        'hipMemcpyAsync': [P, P, N, I, P], 'hipMemsetAsync': [P, I, N, P],
        'hipStreamCreateWithPriority': [PP, U, I], 'hipStreamDestroy': [P],
        'hipStreamSynchronize': [P], 'hipStreamQuery': [P], 'hipStreamWaitEvent': [P, P, U],
        'hipEventCreateWithFlags': [PP, U], 'hipEventDestroy': [P], 'hipEventQuery': [P],
        'hipEventSynchronize': [P], 'hipEventRecord': [P, P],
        'hipEventElapsedTime': [ct.POINTER(ct.c_float), P, P],
        'hipStreamBeginCapture': [P, I], 'hipStreamEndCapture': [P, PP],
        'hipStreamIsCapturing': [P, PI], 'hipThreadExchangeStreamCaptureMode': [PI],
        'hipGraphInstantiate': [PP, P, PP, P, N], 'hipGraphLaunch': [P, P],
        'hipGraphDestroy': [P], 'hipGraphExecDestroy': [P],
    }
    for name, params in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = params, I
    lib.hipGetErrorName.argtypes, lib.hipGetErrorName.restype = [I], ct.c_char_p
    global _initialized
    _initialized = True
    return lib


def _check(status, operation):
    if not status:
        return
    name = (_hip().hipGetErrorName(status) or b'unknown').decode()
    message = f'{operation}: {name} (HIP status {status})'
    if status == 2:
        raise OutOfMemoryError(f'out of memory, {message}')
    raise AcceleratorError(message)


def is_initialized():
    return _initialized


def device_count():
    count = I()
    status = _hip().hipGetDeviceCount(count)
    if status == 100:  # hipErrorNoDevice
        return 0
    _check(status, 'hipGetDeviceCount')
    return count.value


def is_available():
    return device_count() > 0


def current_device():
    index = I()
    _check(_hip().hipGetDevice(index), 'hipGetDevice')
    return index.value


def _index(device):
    if isinstance(device, str):
        if device == 'cuda':
            device = None
        elif device.startswith('cuda:'):
            device = int(device[5:])
        else:
            raise ValueError(f'bad GPU device {device!r}')
    elif device is not None and not isinstance(device, int):
        if device.type != 'cuda':
            raise ValueError(f'expected a GPU, got {device!r}')
        device = device.index
    return current_device() if device is None else device


def set_device(device):
    _check(_hip().hipSetDevice(_index(device)), 'hipSetDevice')


@contextlib.contextmanager
def _on(device):
    prior = current_device()
    index = prior if device is None else _index(device)
    if index != prior:
        set_device(index)
    try:
        yield index
    finally:
        if index != prior:
            set_device(prior)


device = _on


@dataclass(frozen=True)
class DeviceProperties:
    name: str
    gcnArchName: str
    total_memory: int
    multi_processor_count: int
    max_threads_per_multi_processor: int
    warp_size: int
    major: int
    minor: int


@cache
def _properties(index):
    # Byte offsets in the 64-bit hipDeviceProp_tR0600 ABI used by the versioned entry point.
    buf = ct.create_string_buffer(4096)
    _check(_hip().hipGetDevicePropertiesR0600(buf, index), 'hipGetDevicePropertiesR0600')
    def string(offset):
        return buf[offset:offset + 256].split(b'\0', 1)[0].decode(errors='replace')
    return DeviceProperties(string(0), string(1160), N.from_buffer(buf, 288).value,
                            *(I.from_buffer(buf, offset).value for offset in (388, 624, 308, 360, 364)))


def get_device_properties(device=None):
    return _properties(_index(device))


def get_device_name(device=None):
    return get_device_properties(device).name


def get_device_capability(device=None):
    props = get_device_properties(device)
    return props.major, props.minor


def mem_get_info(device=None):
    with _on(device):
        free, total = N(), N()
        _check(_hip().hipMemGetInfo(free, total), 'hipMemGetInfo')
        return free.value, total.value


def warmup_device(*, graphs=False):
    from .core import observer
    if observer() is not None or getattr(_local, 'capture', None) is not None:
        return 0
    index = current_device()
    with _warmup_lock:
        if index in _warmed_devices and (not graphs or index in _graph_bytes):
            return _graph_bytes[index] if graphs else 0
        # Pay HIP's lazy dispatch cost before measuring free memory for the model.
        size = 4096
        ptr = malloc(size, index)
        try:
            memset(ptr, 0, size, non_blocking=False)
            if _platform.WINDOWS:
                from .core import from_pointer, uint8
                device_alloc.ensure_resident(from_pointer(ptr, (size,), uint8, 'cuda'),
                                             stage='during driver warmup')
            if graphs:
                probe = CUDAGraph()
                try:
                    with graph(probe):
                        memset(ptr, 0, size, non_blocking=True)
                    held = _platform.device_memory_snapshot().resident
                finally:
                    probe.reset()
                # Count only the memory returned by destroying the executable.
                _graph_bytes[index] = max(0, held - _platform.device_memory_snapshot().resident)
        finally:
            free(ptr, size, index)
        _warmed_devices.add(index)
        return _graph_bytes[index] if graphs else 0


def synchronize(device=None):
    with _on(device):
        _check(_hip().hipDeviceSynchronize(), 'hipDeviceSynchronize')


def _ready(status, operation):
    if status == _NOT_READY:
        return False
    _check(status, operation)
    return True


def _cleanup(obj, function, *args, **kwargs):
    cleanup = weakref.finalize(obj, device_alloc.finalize, function, *args, **kwargs)
    cleanup.atexit = False
    return cleanup


def _destroy(function, handle, operation):
    _check(function(handle), operation)


class Stream:
    def __init__(self, device=None, priority=0):
        with _on(device) as self.device_index:
            handle = P()
            _check(_hip().hipStreamCreateWithPriority(handle, 1, priority), 'hipStreamCreateWithPriority')
            self._handle = handle.value
            self._release = _cleanup(self, _destroy, _hip().hipStreamDestroy, self._handle, 'hipStreamDestroy')

    @property
    def cuda_stream(self):
        if self._release is not None and not self._release.alive:
            raise RuntimeError('HIP stream already destroyed')
        return self._handle

    @property
    def device(self):
        from . import device
        return device('cuda', self.device_index)

    def synchronize(self):
        if self._release is None or self._release.alive:
            _check(_hip().hipStreamSynchronize(self._handle), 'hipStreamSynchronize')

    def query(self):
        return _ready(_hip().hipStreamQuery(self.cuda_stream), 'hipStreamQuery')

    def wait_event(self, event):
        event.wait(self)

    def record_event(self, event=None):
        event = event or Event()
        event.record(self)
        return event

    def wait_stream(self, other):
        if (self.device_index, self.cuda_stream) != (other.device_index, other.cuda_stream):
            self.wait_event(other.record_event())


class ExternalStream(Stream):
    def __init__(self, stream_ptr, device=None):
        self.device_index = _index(device)
        self._handle = int(stream_ptr or 0)
        self._release = None


@cache
def _default_stream(index):
    return ExternalStream(0, device=index)


def default_stream(device=None):
    return _default_stream(_index(device))


def current_stream(device=None):
    index = _index(device)
    return getattr(_local, 'streams', {}).get(index) or _default_stream(index)


def set_stream(stream):
    if stream.device_index != current_device():
        set_device(stream.device_index)
    if not hasattr(_local, 'streams'):
        _local.streams = {}
    _local.streams[stream.device_index] = stream


@contextlib.contextmanager
def stream(stream):
    if stream is None:
        yield
        return
    with _on(stream.device_index):
        prior = current_stream()
        set_stream(stream)
        try:
            yield stream
        finally:
            set_stream(prior)


class Event:
    def __init__(self, enable_timing=False, blocking=False):
        self._event = 0
        self._release = None
        self._flags = int(blocking) | (0 if enable_timing else 2)

    @property
    def cuda_event(self):
        # Cyclic GC can finalize a weak reference before an owner's __del__ waits on us.
        return self._event if self._release is not None and self._release.alive else 0

    def record(self, stream=None):
        stream = stream or current_stream()
        if not self.cuda_event:
            with _on(stream.device_index):
                event = P()
                _check(_hip().hipEventCreateWithFlags(event, self._flags), 'hipEventCreateWithFlags')
                self._event = event.value
                self._release = _cleanup(self, _destroy, _hip().hipEventDestroy, self._event, 'hipEventDestroy')
        _check(_hip().hipEventRecord(self.cuda_event, stream.cuda_stream), 'hipEventRecord')

    def wait(self, stream=None):
        if self.cuda_event:
            handle = (stream or current_stream()).cuda_stream
            _check(_hip().hipStreamWaitEvent(handle, self.cuda_event, 0), 'hipStreamWaitEvent')

    def query(self):
        return not self.cuda_event or _ready(_hip().hipEventQuery(self.cuda_event), 'hipEventQuery')

    def synchronize(self):
        if self.cuda_event:
            _check(_hip().hipEventSynchronize(self.cuda_event), 'hipEventSynchronize')

    def elapsed_time(self, end_event):
        ms = ct.c_float()
        _check(_hip().hipEventElapsedTime(ms, self.cuda_event, end_event.cuda_event), 'hipEventElapsedTime')
        return ms.value


def is_current_stream_capturing():
    handle = current_stream().cuda_stream
    if not handle:
        return False
    status = I()
    _check(_hip().hipStreamIsCapturing(handle, status), 'hipStreamIsCapturing')
    return bool(status.value)


def memcpy(dst_ptr, src_ptr, nbytes, non_blocking=False):
    if not nbytes:
        return
    if nbytes < 0 or not dst_ptr or not src_ptr:
        raise ValueError('invalid copy range')
    active = current_stream()
    _check(_hip().hipMemcpyAsync(dst_ptr, src_ptr, nbytes, 4, active.cuda_stream), 'hipMemcpyAsync')
    if not non_blocking:
        active.synchronize()


def memset(ptr, value, nbytes, non_blocking=True):
    if not nbytes:
        return
    if nbytes < 0 or not ptr:
        raise ValueError('invalid memset range')
    active = current_stream()
    _check(_hip().hipMemsetAsync(ptr, value, nbytes, active.cuda_stream), 'hipMemsetAsync')
    if not non_blocking:
        active.synchronize()


def get_rng_state(device=None):
    from . import random
    with _on(device):
        return random.generator('cuda').get_state()


def set_rng_state(state, device=None):
    from . import random
    with _on(device):
        random.generator('cuda').set_state(state)


@dataclass
class _Block:
    size: int
    device: int
    kind: str
    owned: bool = True
    retained: bool = False


# Allocating bookkeeping objects can trigger cyclic GC and nested storage finalizers.
_lock = threading.RLock()
_blocks = {}
_live = {}
_counts = {}


def allocation_count(device=None):
    index = _index(device)
    with _lock:
        return _counts.get(index, 0)


def memory_allocated(device=None):
    index = _index(device)
    with _lock:
        return _live.get(index, 0)


def memory_reserved(device=None):
    return memory_allocated(device)


def memory_snapshot(*, include_traces=False):
    with _lock:
        return [dict(device=b.device, address=ptr, total_size=b.size, active_size=b.size,
                     allocated_size=b.size, segment_pool_id=(0, 0), blocks=[])
                for ptr, b in _blocks.items() if b.kind in ('device', 'guarded')]


def empty_cache():
    # Snow releases every allocation when its final tensor and graph references disappear.
    return None


def _allocate(nbytes, index, pinned):
    if pinned:
        _platform.prepare_host_commit(nbytes)
        ptr = P()
        _check(_hip().hipHostMalloc(ptr, nbytes, 3), f'hipHostMalloc({nbytes})')
        return ptr.value, 'pinned'
    if host_alloc.enabled() or device_alloc.native_enabled():
        from .._capi import lib
        if host_alloc.enabled():
            alloc, kind = lib.snowllm_host_alloc, 'mapped'
        else:
            alloc, kind = lib.snowllm_device_alloc, 'guarded'
        ptr = alloc(nbytes, index, current_stream().cuda_stream)
        if not ptr:
            raise device_alloc.take_rejection() or OutOfMemoryError(
                f'out of memory allocating {nbytes} {kind} bytes')
        return ptr, kind
    _platform.prepare_gpu_commit(nbytes)
    ptr = P()
    _check(_hip().hipMalloc(ptr, nbytes), f'hipMalloc({nbytes})')
    return ptr.value, 'device'


def malloc(nbytes, device=None, *, pinned=False):
    nbytes = int(nbytes)
    if nbytes < 0 or nbytes > sys.maxsize:
        raise ValueError(f'invalid allocation size {nbytes}')
    if not nbytes:
        return 0
    capture = getattr(_local, 'capture', None)
    with _on(device) as index:
        if capture is not None:
            mode = I(2)  # Permit a fixed-address hipMalloc outside the recorded command list.
            _check(_hip().hipThreadExchangeStreamCaptureMode(mode), 'hipThreadExchangeStreamCaptureMode')
        try:
            ptr, kind = _allocate(nbytes, index, pinned)
        except OutOfMemoryError as exc:
            if not pinned and not host_alloc.enabled():
                exc.requested_device_bytes = nbytes
            raise
        finally:
            if capture is not None:
                _check(_hip().hipThreadExchangeStreamCaptureMode(mode), 'hipThreadExchangeStreamCaptureMode')
    with _lock:
        _blocks[ptr] = _Block(nbytes, index, kind, retained=capture is not None)
        if kind in ('device', 'guarded'):
            _live[index] = _live.get(index, 0) + nbytes
            _counts[index] = _counts.get(index, 0) + 1
        if capture is not None:
            capture._blocks.append(ptr)
    return ptr


def _release(ptr, block):
    with _on(block.device):
        if block.kind == 'pinned':
            _check(_hip().hipHostFree(ptr), 'hipHostFree')
        elif block.kind == 'device':
            _check(_hip().hipFree(ptr), 'hipFree')
        else:
            from .._capi import lib
            release = lib.snowllm_host_free if block.kind == 'mapped' else lib.snowllm_device_free
            release(ptr, block.size, block.device, current_stream().cuda_stream)
            device_alloc.clear_rejection()
    if block.kind in ('device', 'guarded'):
        with _lock:
            _live[block.device] -= block.size


def free(ptr, nbytes, device=None, *, pinned=False):
    if not ptr or sys.is_finalizing():
        return
    with _lock:
        block = _blocks[ptr]
        if not block.owned or block.size != nbytes or (block.kind == 'pinned') != pinned:
            raise ValueError('mismatched Snow allocation')
        block.owned = False
        if block.retained:
            return
        capture = getattr(_local, 'capture', None)
        if capture is not None:
            block.retained = True
            capture._blocks.append(ptr)
            return
        del _blocks[ptr]
    _release(ptr, block)


def _drop_graph(handle, blocks):
    if handle:
        _check(_hip().hipGraphExecDestroy(handle), 'hipGraphExecDestroy')
    for ptr in blocks:
        with _lock:
            block = _blocks[ptr]
            block.retained = False
            if block.owned:
                continue
            del _blocks[ptr]
        _release(ptr, block)
    blocks.clear()


def graph_pool_handle():
    return object()


class CUDAGraph:
    def __init__(self):
        self._blocks = []
        self._exec = None
        self._stream = None

    def capture_begin(self, pool=None, capture_error_mode='global'):
        if self._exec or self._stream or getattr(_local, 'capture', None):
            raise RuntimeError('graph already captured or nested capture')
        active = current_stream()
        if not active.cuda_stream:
            raise RuntimeError('HIP graph capture requires a non-default stream')
        mode = {'global': 0, 'thread_local': 1, 'relaxed': 2}[capture_error_mode]
        _check(_hip().hipStreamBeginCapture(active.cuda_stream, mode), 'hipStreamBeginCapture')
        self._stream = active
        _local.capture = self

    def capture_end(self):
        if getattr(_local, 'capture', None) is not self:
            raise RuntimeError('no matching graph capture on this thread')
        graph, executable = P(), P()
        try:
            _check(_hip().hipStreamEndCapture(self._stream.cuda_stream, graph), 'hipStreamEndCapture')
            _check(_hip().hipGraphInstantiate(executable, graph, None, None, 0), 'hipGraphInstantiate')
            self._exec = executable.value
            self._cleanup = _cleanup(self, _drop_graph, self._exec, self._blocks)
        finally:
            _local.capture = self._stream = None
            if graph.value:
                _check(_hip().hipGraphDestroy(graph), 'hipGraphDestroy')
            if not self._exec:
                _drop_graph(None, self._blocks)

    def replay(self):
        if not self._exec or not self._cleanup.alive:
            raise RuntimeError('graph has not been captured')
        _check(_hip().hipGraphLaunch(self._exec, current_stream().cuda_stream), 'hipGraphLaunch')

    def reset(self):
        if self._exec:
            handle, self._exec = self._exec, None
            if self._cleanup.detach() is not None:
                _drop_graph(handle, self._blocks)


@contextlib.contextmanager
def graph(graph, pool=None, stream=None, capture_error_mode='global'):
    synchronize()
    with _on_stream(stream or Stream()):
        graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
        try:
            yield graph
        finally:
            graph.capture_end()


_on_stream = stream
