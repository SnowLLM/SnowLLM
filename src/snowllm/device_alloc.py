# SPDX-License-Identifier: Apache-2.0
import ctypes
import mmap
import warnings
from typing import NamedTuple

from . import _platform
from .errors import CapacityError, SnowLLMError, exception_chain, fatal_gpu_message, is_launch_failure


class SegmentError(CapacityError):
    pass


class WindowsExecutionError(SnowLLMError):
    pass


class ResidencyError(WindowsExecutionError):
    pass


def windows_execution_error(summary, error, *, buffers=0, size=0):
    details = [f'buffers={buffers} ({size} B)'] if buffers else []
    try:
        used, limit, available, total = _platform.windows_memory_info()
        details.extend((f'commit={used / 2**30:.2f}/{limit / 2**30:.2f} GiB',
                        f'RAM available={available / 2**30:.2f}/{total / 2**30:.2f} GiB'))
    except (OSError, AttributeError):
        details.extend(('commit=unavailable', 'RAM available=unavailable'))
    message = ' '.join(str(error).splitlines())
    lines = [f'{summary}. {message}', ' | '.join(details)]
    lines.extend((f'Docs: {_platform.WINDOWS_PAGEFILE_GUIDE}',
                  'Suspect a bug? Open an issue: https://github.com/SnowLLM/SnowLLM/issues/new?template=01-bug.yml'))
    return '\n'.join(lines)


def launch_diagnostic(exc, stage):
    original = None
    for cause in exception_chain(exc):
        if isinstance(cause, WindowsExecutionError):
            return cause if cause is exc else type(cause)(str(cause))
        if is_launch_failure(str(cause)):
            # A later hipFree can report the same status as the failed operation.
            original = cause
    if original is not None:
        message = f'{type(original).__name__}: {original}'
        return WindowsExecutionError(windows_execution_error(f'GPU launch failed during {stage}', message))


def ensure_resident(*buffers, stage):
    if not _platform.WINDOWS:
        return
    from . import tensor as st
    if st.core.observer() is not None:
        return
    blocks = [b for b in buffers if b is not None and b.nbytes and not b.is_meta]
    if not blocks:
        return
    if any(not b.is_cuda or not b.is_contiguous() or b.device != blocks[0].device for b in blocks):
        raise ValueError('residency checks require contiguous buffers on one GPU')
    try:
        with st.cuda.device(blocks[0].device):
            for block in blocks:
                # Touch one byte per page in place without changing shared workspace contents.
                data = block.view(-1).view(st.uint8)
                offset = -data.data_ptr() % mmap.PAGESIZE
                if offset:
                    data[:1].bitwise_or_(0)
                if offset < data.nbytes:
                    data[offset::mmap.PAGESIZE].bitwise_or_(0)
            st.cuda.current_stream().synchronize()
    except RuntimeError as exc:
        raise ResidencyError(windows_execution_error(
            f'GPU residency check failed {stage}', exc, buffers=len(blocks), size=sum(b.nbytes for b in blocks)
        )) from exc


class _Config(ctypes.Structure):
    _fields_ = [('device', ctypes.c_int), ('uma', ctypes.c_int)] + [
        (name, ctypes.c_uint64) for name in ('luid', 'dedicated', 'shared', 'device_limit')
    ] + [(name, ctypes.c_void_p) for name in ('adapter', 'query_dxgi', 'query_stats')]


class _Failure(ctypes.Structure):
    _fields_ = [('reason', ctypes.c_int), ('hip_status', ctypes.c_int),
                ('requested', ctypes.c_uint64), ('room', ctypes.c_uint64), ('host', ctypes.c_int)]


class _JobLimits(ctypes.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Win64.
    _fields_ = [('time_limits', ctypes.c_int64 * 2), ('flags', ctypes.c_uint32),
                ('working_sets', ctypes.c_size_t * 2), ('active_processes', ctypes.c_uint32),
                ('affinity', ctypes.c_size_t), ('priority', ctypes.c_uint32), ('scheduling', ctypes.c_uint32),
                ('io_counters', ctypes.c_uint64 * 6), ('process_memory', ctypes.c_size_t),
                ('job_memory', ctypes.c_size_t), ('peak_memory', ctypes.c_size_t * 2)]


class _Guard(NamedTuple):
    adapter: object
    host: bool
    query: object
    stats: object
    lib: object


_guard = None
_cleanup_failure = None


def finalize(function, *args, **kwargs):
    global _cleanup_failure
    try:
        function(*args, **kwargs)
    except Exception as exc:
        message = fatal_gpu_message(exc)
        if not message:
            raise
        # GC can run on another thread and cannot propagate an exception to the worker.
        _cleanup_failure = _cleanup_failure or message


def check_cleanup():
    if _cleanup_failure:
        raise SnowLLMError(f'{_cleanup_failure}. Restart the GPU worker.')


def check_mode(host):
    if _guard is not None and host != _guard.host:
        raise SnowLLMError('changing allocation mode requires a new worker')


def configure(limits, *, host=False):
    global _guard
    if not _platform.WINDOWS:
        return
    from .tensor import cuda
    from ._capi import lib
    if not all(hasattr(lib, 'snowllm_' + symbol) for symbol in (
            'configure_memory_guard', 'take_memory_failure', 'device_workspace_bytes',
            'prepare_device_workspace', 'device_alloc', 'device_free')):
        warnings.warn('Installed SnowLLM-Kernels lacks the Windows allocation guard. '
                      'Using the existing allocator with Python memory checks.', RuntimeWarning)
        return
    device = cuda.current_device()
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
    first = _guard is None
    if first and not host:
        # Sample before this worker allocates memory that is already covered by its limit.
        from .memory_report import warn_windows_gpu_budget
        warn_windows_gpu_budget(device, config.dedicated, config.device_limit)
    if not lib.snowllm_configure_memory_guard(ctypes.byref(config)):
        raise SnowLLMError('failed to configure Windows GPU memory checks')
    _guard = _Guard(adapter, host, query, stats, lib)
    if not first:
        return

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


def _job_limit_hint():
    if not _platform.WINDOWS or _platform.K32 is None:
        return ''
    limits = _JobLimits()
    try:
        if not _platform.K32.QueryInformationJobObject(None, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
            return ''
    except (AttributeError, OSError):
        return ''
    active = []
    if limits.flags & 0x100:
        active.append(f'process={limits.process_memory} bytes')
    if limits.flags & 0x200:
        active.append(f'job={limits.job_memory} bytes')
    if not active:
        return ''
    return (f'\nCheck Windows Job Object memory limits ({", ".join(active)}). '
            'Large HIP allocations can count toward these commit limits.')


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
        hint = '' if failure.host else _job_limit_hint()
        return SegmentError(message + ' (out of memory)' + hint)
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
    check_cleanup()
    take_rejection()


def native_enabled():
    return _guard is not None and not _guard.host


def routing():
    return native_enabled()


def check_optional_failure(exc):
    if fatal_gpu_message(exc):
        raise exc
    clear_rejection()


def run(function, *args, **kwargs):
    clear_rejection()
    try:
        result = function(*args, **kwargs)
    except BaseException as exc:
        # A finalizer can report hipFree failure while the original launch failure unwinds.
        if fatal_gpu_message(exc):
            raise
        check_cleanup()
        if _guard is None or not isinstance(exc, MemoryError):
            raise
        from .tensor import cuda
        if not isinstance(exc, cuda.OutOfMemoryError):
            raise
        error = take_rejection()
        if error is not None:
            raise error from exc
        raise
    check_cleanup()
    return result


def trim():
    check_cleanup()
    if _guard is None:
        _platform.release_device_cache()
        return
    from .tensor import cuda
    if not cuda.is_current_stream_capturing():
        cuda.synchronize()
        clear_rejection()


# MinerU creates its own graph pools when no external pool is supplied.
def graph_pool():
    return None


def release_graph_pools():
    pass
