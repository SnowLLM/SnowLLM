# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
import math
import re
from fractions import Fraction

from .defaults import DEFAULT_GPU_UTIL
from .errors import SnowLLMError


def memory_bytes(value, *, option='memory size', allow_zero=False):
    if isinstance(value, str):
        match = re.fullmatch(r'\s*([0-9]+(?:\.[0-9]+)?)\s*(B|[KMGT]i?B)?\s*', value, re.I)
        if match:
            unit = (match[2] or 'B').upper()
            power = 0 if unit == 'B' else 'KMGT'.index(unit[0]) + 1
            value = Fraction(match[1]) * (1024 if 'I' in unit else 1000)**power
            if value == int(value):
                value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        sign = 'nonnegative' if allow_zero else 'positive'
        raise SnowLLMError(f'{option} must be a {sign} whole number of bytes '
                           '(for example 80GiB, 80GB, or 85899345920)')
    return value


@dataclass(frozen=True)
class MemoryBudget:
    max_gpu_mem_util: float | None = None
    max_host_mem_util: float | None = None
    max_host_mem_gib: float | None = None
    max_gpu_mem_gib: float | None = None
    max_disk_mem_gib: float | None = None

    def __post_init__(self):
        if self.max_gpu_mem_util is not None and self.max_gpu_mem_gib is not None:
            raise SnowLLMError('--max-gpu-mem accepts either a fraction or a capacity')
        if self.max_gpu_mem_util is not None:
            fraction(self.max_gpu_mem_util, '--max-gpu-mem')
        if self.max_gpu_mem_gib is not None:
            gibibytes(self.max_gpu_mem_gib, '--max-gpu-mem')
        if self.max_host_mem_util is not None and self.max_host_mem_gib is not None:
            raise SnowLLMError('--max-host-mem accepts either a fraction or a capacity')
        if self.max_host_mem_util is not None:
            fraction(self.max_host_mem_util, '--max-host-mem')
        if self.max_host_mem_gib is not None:
            gibibytes(self.max_host_mem_gib)
        if self.max_disk_mem_gib is not None and (isinstance(self.max_disk_mem_gib, bool) or self.max_disk_mem_gib != 0):
            gibibytes(self.max_disk_mem_gib, '--max-disk-offload')

    @property
    def host_offload_enabled(self):
        return self.max_host_mem_util is not None or self.max_host_mem_gib is not None

    def disk_limit(self):
        return (self.max_disk_mem_gib if self.max_disk_mem_gib in (None, 0) else
                gibibytes(self.max_disk_mem_gib, '--max-disk-offload'))

    def gpu_limit(self, total):
        limit = (gibibytes(self.max_gpu_mem_gib, '--max-gpu-mem') if self.max_gpu_mem_gib is not None else
                 int(total * (DEFAULT_GPU_UTIL if self.max_gpu_mem_util is None else self.max_gpu_mem_util)))
        if total <= 0 or limit > total:
            raise SnowLLMError('GPU memory budget exceeds physical device memory')
        return limit

    def gpu_utilization(self, total):
        limit = self.gpu_limit(total)
        if self.max_gpu_mem_gib is None:
            return DEFAULT_GPU_UTIL if self.max_gpu_mem_util is None else self.max_gpu_mem_util
        util = limit / total
        # Existing planners multiply utilization by total; keep the byte ceiling exact.
        while int(total * util) > limit:
            util = math.nextafter(util, 0.)
        return util

    def host_limit(self, total):
        if not self.host_offload_enabled:
            return None
        limit = (gibibytes(self.max_host_mem_gib) if self.max_host_mem_gib is not None else
                 int(total * self.max_host_mem_util))
        if total <= 0 or limit > total:
            raise SnowLLMError('host memory budget exceeds physical system RAM')
        return limit


def fraction(value, option):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
        raise SnowLLMError(f'{option} must be in (0, 1]')
    return value


def gibibytes(value, option='--max-host-mem'):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise SnowLLMError(f'{option} must be a positive finite number of GiB')
    size = Fraction(value) * (1 << 30)
    if size < 1:
        raise SnowLLMError(f'{option} must be at least one byte')
    return int(size)


def cache_options(capacity, mode, offload):
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
        raise SnowLLMError('--disk-offload-gpu-cache-experts must be a nonnegative integer')
    if offload is not None:
        offload = memory_bytes(offload, option='disk cache target', allow_zero=True)
        if capacity:
            raise SnowLLMError('a disk cache target and --disk-offload-gpu-cache-experts are alternatives')
    if mode not in ('all', 'down', 'auto') or (mode != 'all' and not capacity and offload is None):
        raise SnowLLMError('moe_cache_mode must be all, or down/auto with an MoE cache size')
    return offload


def placement_options(*, host_alloc=False, device_map='', host_offload=None, disk_offload=None,
                      offload_ratio=None, moe_cache_experts=0, moe_cache_mode='all',
                      max_disk_bytes=None, complete=True):
    from .weight_map import WeightMap
    if not isinstance(host_alloc, bool):
        raise SnowLLMError('host_alloc must be a boolean')
    if host_alloc and (device_map not in ('', 'off', 'none', 'device') or host_offload is not None
            or disk_offload is not None or max_disk_bytes is not None or offload_ratio is not None
            or moe_cache_experts or moe_cache_mode != 'all'):
        raise SnowLLMError('--host-alloc is mutually exclusive with host/disk offload, '
                           '--device-map placement and --moe-cache-*')
    explicit = WeightMap.parse(device_map)
    if explicit and not explicit.disk_experts and (moe_cache_experts or disk_offload):
        raise SnowLLMError('disk expert placement requires an experts selector assigned to disk in --device-map')
    if explicit and offload_ratio is not None:
        raise SnowLLMError('--offload-ratio conflicts with explicit --device-map rules')
    if host_offload is not None:
        host_offload = memory_bytes(host_offload, option='--host-offload', allow_zero=True)
    if max_disk_bytes is not None and ((explicit is None and device_map not in ('', 'auto'))
            or host_offload or offload_ratio is not None):
        raise SnowLLMError('--max-disk-offload requires automatic placement; fixed offload/cache settings conflict')
    if host_offload is not None:
        if offload_ratio is not None or device_map not in ('', 'auto'):
            raise SnowLLMError('--host-offload is an alternative to --offload-ratio and fixed --device-map')
    if offload_ratio is not None and (
            isinstance(offload_ratio, bool) or not isinstance(offload_ratio, (int, float))
            or not 0 <= offload_ratio <= 1
            or (complete and device_map in ('', 'off', 'none', 'device'))):
        raise SnowLLMError('--offload-ratio must be in [0, 1] and requires --device-map')
    if complete:
        if not moe_cache_experts and disk_offload is None and (max_disk_bytes is not None or explicit and explicit.disk_experts):
            disk_offload = 0
        disk_offload = cache_options(moe_cache_experts, moe_cache_mode, disk_offload)
    return host_offload, disk_offload
