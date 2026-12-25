# SPDX-License-Identifier: Apache-2.0
import threading

from .errors import CapacityError, SnowLLMError
from .limits import MemoryBudget, fraction, gibibytes, memory_bytes, placement_options

budget = MemoryBudget()
_host_reserved = 0
_host_pageable = 0
_host_lock = threading.RLock()


def configure(value):
    global budget
    from . import host_alloc
    previous, budget = budget, value
    try:
        host_alloc.refresh_limit()
    except BaseException:
        budget = previous
        raise


def _host_ram_room(used):
    from ._platform import host_available, host_total
    limit = budget.host_limit(host_total())
    room = host_available()
    if limit is not None:
        room = min(room, limit - used - _host_reserved)
    return max(0, room)


def host_room(used=0, *, minimum=0, pageable=0):
    from ._platform import host_mapping_room
    room = _host_ram_room(used)
    mapped_room = host_mapping_room(minimum=minimum - pageable)
    return room if mapped_room is None else min(room, mapped_room + pageable)


def check_host(nbytes, used=0, *, mapped=True, minimum=None, pageable=0):
    if minimum is None:
        minimum = nbytes
    room = host_room(used, minimum=minimum, pageable=pageable) if mapped else _host_ram_room(used)
    if nbytes > room:
        from ._platform import WINDOWS
        if WINDOWS and mapped and pageable <= room < _host_ram_room(used):
            raise CapacityError(f'host mapping needs {nbytes - pageable} bytes, '
                                f'but only {room - pageable} bytes remain '
                                'within the Windows shared GPU memory budget. Reduce host offload '
                                'or close other GPU applications.')
        if not budget.host_offload_enabled:
            target = 'available host memory and mapping space' if mapped else 'available host memory'
            raise SnowLLMError(f'host allocation needs {nbytes} bytes, but only {room} bytes remain '
                               f'in {target}. Reduce host allocations or free system RAM.')
        raise SnowLLMError(f'host allocation needs {nbytes} bytes, but only {room} bytes remain '
                           'within the host memory budget; lower context/concurrency or offload, '
                           'or raise --max-host-mem')


def reserve_host(nbytes, *, mapped=False):
    global _host_reserved, _host_pageable
    from . import ops
    with _host_lock:
        check_host(nbytes, ops.host_pinned_bytes(), mapped=mapped)
        _host_reserved += nbytes
        if not mapped:
            _host_pageable += nbytes
        try:
            from .host_alloc import refresh_limit
            refresh_limit()
        except BaseException:
            _host_reserved -= nbytes
            if not mapped:
                _host_pageable -= nbytes
            raise


def release_host(nbytes, *, mapped=False):
    global _host_reserved, _host_pageable
    with _host_lock:
        _host_reserved -= nbytes
        if not mapped:
            _host_pageable -= nbytes
        from .host_alloc import refresh_limit
        refresh_limit()


def largest_fitting(fits, maximum, *, unit=1):
    lo, hi = 0, maximum // unit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * unit):
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        raise SnowLLMError('the memory budget cannot fit one allocation unit')
    return lo * unit


def memory_shortage(nbytes, *, host_help=False, disk_help=False, target='GPU'):
    size = max(0, nbytes)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if size < 1024 or unit == 'TiB':
            break
        size /= 1024
    missing = f'{size:.2f} {unit}' if unit != 'B' else f'{size:g} B'
    if target == 'host':
        return SnowLLMError(
            f'host memory budget is short by {missing} for the configured context/chunk/concurrency; '
            'increase --max-host-mem if system RAM/mapping space is available, '
            'or reduce --max-model-len, --max-num-seqs or --max-num-batched-tokens')
    offload = ('set or increase --max-host-mem if more host RAM/mapping space is available, '
               if host_help else '')
    if disk_help:
        offload += 'increase --max-disk-offload if disk offload capacity is available, '
    constraint = 'GPU-bound with the current placement'
    if host_help:
        constraint = 'GPU shortfall; host offload is limited by available host budget/space'
    return CapacityError(
        f'GPU memory budget is short by {missing} for the configured context/chunk/concurrency; '
        f'{constraint}; '
        'increase --max-gpu-mem if GPU memory is available, '
        f'{offload}or reduce --max-model-len, --max-num-seqs or --max-num-batched-tokens', gpu_shortfall=nbytes)
