# SPDX-License-Identifier: Apache-2.0
from .errors import SnowLLMError


_enabled = False


def enabled():
    return _enabled


def enable():
    global _enabled
    if not _enabled:
        from ._capi import lib
        if not all(hasattr(lib, 'snowllm_host_' + name)
                   for name in ('alloc', 'free', 'allocated_bytes', 'contains', 'set_limit')) or not hasattr(lib, 'snowllm_use_host_alloc'):
            raise SnowLLMError('--host-alloc needs SnowLLM-Kernels with host allocator entry points')
        lib.snowllm_use_host_alloc(1)
        _enabled = True
    refresh_limit()


def refresh_limit():
    if _enabled:
        import sys
        from . import capacity
        from ._platform import host_total
        from ._capi import lib
        common = sys.modules.get('snowllm.ops._common')
        used = getattr(common, '_host_pinned', 0) + capacity._host_reserved
        total = host_total()
        limit = capacity.budget.host_limit(total)
        limit = max(0, (total if limit is None else limit) - used)
        if not lib.snowllm_host_set_limit(limit):
            raise SnowLLMError('existing host tensor pools exceed the host memory budget')


def contains(ptr):
    if not _enabled:
        return False
    from ._capi import lib
    return bool(lib.snowllm_host_contains(ptr))


def allocated_bytes():
    if not _enabled:
        return 0
    from ._capi import lib
    return int(lib.snowllm_host_allocated_bytes())


def memory_info():
    from ._platform import host_total
    from . import capacity, ops
    total = host_total()
    limit = capacity.budget.host_limit(total)
    if limit is not None:
        total = limit
    return min(total, capacity.host_room(ops.host_pinned_bytes())), total
