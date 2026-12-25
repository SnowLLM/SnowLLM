# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import threading
import warnings
import weakref
from typing import NamedTuple

from . import _platform
from .errors import CapacityError, SnowLLMError, is_fatal_gpu_error


class SegmentError(CapacityError):
    pass


class _Config(ctypes.Structure):
    _fields_ = [('device', ctypes.c_int), ('uma', ctypes.c_int)] + [
        (name, ctypes.c_uint64) for name in ('luid', 'dedicated', 'shared', 'device_limit')
    ] + [(name, ctypes.c_void_p) for name in ('adapter', 'query_dxgi', 'query_stats')]


class _Failure(ctypes.Structure):
    _fields_ = [('reason', ctypes.c_int), ('hip_status', ctypes.c_int),
                ('requested', ctypes.c_uint64), ('room', ctypes.c_uint64), ('host', ctypes.c_int)]


class _Guard(NamedTuple):
    adapter: object
    host: bool
    query: object
    stats: object
    lib: object


_guard = None
_allocator = None
_idle = []
_retired = []
_in_use = 0
_local = threading.local()
_lock = threading.Lock()


def check_mode(host):
    if _guard is not None and host != _guard.host:
        raise SnowLLMError('changing allocation mode requires a new worker')


def configure(limits, *, host=False):
    global _guard, _allocator
    if not _platform.WINDOWS:
        return
    import torch
    if not torch.version.hip:
        return
    from ._capi import lib
    if not all(hasattr(lib, 'snowllm_' + symbol) for symbol in (
            'configure_memory_guard', 'take_memory_failure', 'device_workspace_bytes',
            'prepare_device_workspace', 'device_alloc', 'device_free')):
        warnings.warn('Installed SnowLLM-Kernels lacks the Windows allocation guard. '
                      'Using the existing allocator with Python memory checks.', RuntimeWarning)
        return
    if not host and torch.cuda.memory.get_allocator_backend() != 'native':
        raise SnowLLMError('Windows GPU memory checks require the native PyTorch caching allocator')
    device = torch.cuda.current_device()
    adapter = _platform._windows_adapter(device)
    check_mode(host)
    if _guard is not None and _guard.adapter is not adapter:
        raise SnowLLMError('changing GPU requires a new worker')
    query = _platform._com(adapter.pointer, 14, ctypes.c_long, ctypes.c_uint32,
                           ctypes.c_int, ctypes.POINTER(_platform._VideoMemoryInfo))
    stats = _platform._segment_query()
    config = _Config(device, adapter.uma, int.from_bytes(bytes(adapter.desc.luid), 'little'),
                     adapter.dedicated, adapter.shared, limits.gpu_limit(adapter.dedicated),
                     adapter.pointer, ctypes.cast(query, ctypes.c_void_p),
                     ctypes.cast(stats, ctypes.c_void_p))
    if not lib.snowllm_configure_memory_guard(ctypes.byref(config)):
        raise SnowLLMError('failed to configure Windows GPU memory checks')
    first = _guard is None
    _guard = _Guard(adapter, host, query, stats, lib)
    if first:
        from . import capacity
        reserved = 0
        try:
            if host:
                size = lib.snowllm_device_workspace_bytes()
                capacity.reserve_host(size, mapped=True)
                reserved = size
            if not lib.snowllm_prepare_device_workspace(host):
                raise take_rejection() or SnowLLMError('failed to allocate the device workspace')
        except BaseException:
            _guard = None
            if reserved:
                capacity.release_host(reserved, mapped=True)
            raise
    if not host and _allocator is None:
        _allocator = torch.cuda.memory.CUDAPluggableAllocator(
            lib._name, 'snowllm_device_alloc', 'snowllm_device_free')


def take_rejection():
    if _guard is None:
        return None
    failure = _Failure()
    if not _guard.lib.snowllm_take_memory_failure(ctypes.byref(failure)):
        return None
    reason, size, room = failure.reason, failure.requested, failure.room
    kind = 'mapped host' if failure.host else 'device'
    calls = {6: 'hipHostMalloc' if failure.host else 'hipMalloc',
             8: 'hipHostFree' if failure.host else 'hipFree',
             9: 'hipHostGetDevicePointer', 10: 'hipMemset', 11: 'hipEventCreateWithFlags'}
    if reason in calls:
        message = f'{calls[reason]} for {size} bytes failed with HIP error {failure.hip_status}'
        if reason != 6 or failure.hip_status != 2:
            raise SnowLLMError(message)
        return SegmentError(message + ' (out of memory)')
    limits = {1: 'GPU segment budget', 2: 'DXGI budget',
              3: 'WDDM shared residency' if failure.host else 'WDDM residency',
              4: 'available RAM', 5: 'Windows commit'}
    if reason not in limits:
        raise SnowLLMError(f'Windows {kind} memory query failed for {size} bytes')
    message = (f'Windows {kind} memory budget cannot fit a {size} byte segment '
               f'({limits[reason]} has {room} bytes remaining)')
    if reason == 5:
        message += '\n' + _platform.WINDOWS_PAGEFILE_HINT
    return SegmentError(message, gpu_shortfall=max(0, size - room) if reason == 1 and not failure.host else 0)


def clear_rejection():
    take_rejection()


def routing():
    return getattr(_local, 'route', None) is not None


def slab_pool_id():
    route = getattr(_local, 'route', None)
    if route is None or route.active is None:
        return None
    import torch
    # Slab matching models the native allocator's default rounding and splitting rules.
    settings = getattr(torch._C, '_accelerator_getAllocatorSettings', None)
    if settings is None:
        return None
    config = settings()
    custom = ('max_split_size_mb', 'roundup_power2_divisions', 'large_segment_size_mb', 'expandable_segments')
    if not isinstance(config, str) or any(key in config for key in custom):
        return None
    return route.pool.id


def slab_segment_size(size):
    # PyTorch native get_allocation_size with the default AllocatorConfig.
    if size <= 1 << 20:
        return 2 << 20
    if size < 10 << 20:
        return 20 << 20
    align = 2 << 20
    return (size + align - 1) // align * align


def pool_segments(pool_id):
    import torch
    # Passing a pool ID to PyTorch 2.12's snapshot can crash after many pool rotations.
    return (s for s in torch.cuda.memory_snapshot(include_traces=False) if s['segment_pool_id'] == pool_id)


def allocate(factory, *args, **kwargs):
    if _allocator is None or not routing():
        return factory(*args, **kwargs)
    import torch
    try:
        return factory(*args, **kwargs)
    except torch.OutOfMemoryError as exc:
        if is_fatal_gpu_error(str(exc)) or torch.cuda.is_current_stream_capturing():
            raise
        unused = reclaimable(torch.cuda.current_device())
        if not unused:
            raise
        error = take_rejection()
        if error is None:
            raise
        if not 0 < error.gpu_shortfall <= unused:
            raise error from exc
    # Only repeat a tensor factory rejected before hipMalloc, never a kernel or graph.
    trim()
    return factory(*args, **kwargs)


def check_optional_failure(exc):
    if is_fatal_gpu_error(str(exc)):
        raise exc
    clear_rejection()


def _new_pool():
    import torch
    return torch.cuda.MemPool(_allocator.allocator())


class _GraphPool:
    def __init__(self):
        pool = _new_pool()
        self.id = pool.id
        # Torch 2.12 can abort in ~MemPool during another pool's recording.
        weakref.finalize(self, _retired.append, pool).atexit = False


def graph_pool():
    return _GraphPool() if _allocator is not None else None


class _Route:
    def __init__(self):
        global _in_use
        with _lock:
            self.pool = _idle.pop() if _idle else _new_pool()
            self.start()
            _in_use += 1

    def start(self):
        import torch
        self.active = torch.cuda.use_mem_pool(self.pool)
        self.active.__enter__()

    def stop(self):
        self.active.__exit__(None, None, None)
        self.active = None


@contextlib.contextmanager
def scope():
    global _in_use
    if _allocator is None or routing():
        yield
        return
    # Torch permits one active recording per pool, even on different worker threads.
    route = _local.route = _Route()
    fatal = False
    try:
        yield
    except BaseException as exc:
        fatal = is_fatal_gpu_error(str(exc))
        raise
    finally:
        _local.route = None
        route.stop()
        with _lock:
            _idle.append(route.pool)
            route.pool = None
            _in_use -= 1
            if not _in_use and not fatal:
                _retired.clear()


def run(function, *args, **kwargs):
    if _guard is None:
        return function(*args, **kwargs)
    import torch
    clear_rejection()
    try:
        with scope():
            return function(*args, **kwargs)
    except torch.OutOfMemoryError as exc:
        if is_fatal_gpu_error(str(exc)):
            raise
        error = take_rejection()
        if error is not None:
            raise error from exc
        raise


@contextlib.contextmanager
def suspend():
    route = getattr(_local, 'route', None)
    if route is None:
        yield
        return
    route.stop()
    try:
        yield
    finally:
        route.start()


def release_graph_pools():
    if not _retired:
        return
    with suspend(), _lock:
        if _in_use == int(routing()):
            _retired.clear()


def trim():
    if _allocator is None:
        _platform.release_device_cache()
        return
    import torch
    if torch.cuda.is_current_stream_capturing():
        return
    torch.cuda.synchronize()
    # A live MemPool pins even entirely inactive segments across empty_cache().
    with suspend(), _lock:
        route = getattr(_local, 'route', None)
        if _in_use > int(route is not None):
            return
        _retired.clear()
        _idle.clear()
        if route is not None:
            route.pool = _new_pool()
        torch.cuda.empty_cache()
        clear_rejection()


def reclaimable(device):
    if _allocator is None:
        return None
    route = getattr(_local, 'route', None)
    with _lock:
        pools = [pool.id for pool in _idle]
    if route is not None:
        pools.append(route.pool.id)
    # A split segment or graph-private block cannot back an arbitrary new allocation.
    import torch
    return sum(segment['total_size'] for segment in torch.cuda.memory_snapshot(include_traces=False)
               if segment['device'] == device and not segment['active_size']
               and segment['segment_pool_id'] in pools)
