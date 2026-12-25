# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import ctypes
import functools
import mmap
import os
import pathlib
import sys
import uuid
import weakref
from dataclasses import dataclass

from .host_memory import WINDOWS, _meminfo, _status_ex, host_total

__all__ = ["WINDOWS", "HIP_RUNTIME_GLOBS", "host_available", "host_total", "hip_runtimes",
           "gpu_mem_info", "prepare_gpu_commit", "windows_pagefile_info", "WINDOWS_PAGEFILE_HINT"]

WINDOWS_PAGEFILE_GUIDE = "https://snowllm.dev/docs/guides/windows-pagefile#page-file"
WINDOWS_PAGEFILE_HINT = (
    "On Windows, SnowLLM recommends setting the page file's Initial size and Maximum size "
    "to the physical RAM capacity. Restart Windows after changing it. "
    f"See {WINDOWS_PAGEFILE_GUIDE}"
)

HIP_RUNTIME_GLOBS = ((("_rocm_sdk_core", "bin/amdhip64*.dll"), ("torch", "lib/amdhip64*.dll"))
                     if WINDOWS else
                     (("_rocm_sdk_core", "lib/libamdhip64.so.7"), ("torch", "lib/libamdhip64.so")))

MAPS = pathlib.Path("/proc/self/maps")


def host_available() -> int:
    return int(_status_ex().ullAvailPhys) if WINDOWS else _meminfo("MemAvailable:")


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in (
        "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
        "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
    )] + [(n, ctypes.c_ulong) for n in ("HandleCount", "ProcessCount", "ThreadCount")]


class _PageFileInfo(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_uint32), ('Reserved', ctypes.c_uint32),
                ('TotalSize', ctypes.c_size_t), ('TotalInUse', ctypes.c_size_t), ('PeakUsage', ctypes.c_size_t)]


_PageFileCallback = getattr(ctypes, 'WINFUNCTYPE', ctypes.CFUNCTYPE)(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_PageFileInfo), ctypes.c_wchar_p)


def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.K32GetPerformanceInfo.argtypes = [ctypes.POINTER(_PerformanceInfo), ctypes.c_ulong]
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    k32.K32EnumProcessModules.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                                          ctypes.POINTER(ctypes.c_ulong)]
    k32.K32GetModuleFileNameExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p,
                                            ctypes.c_ulong]
    return k32


K32 = _kernel32() if WINDOWS else None
CURRENT_PROCESS = ctypes.c_void_p(-1)


def windows_pagefile_info() -> tuple[int, int] | None:
    if not WINDOWS or K32 is None:
        return None
    pages = 0

    def count(_, entry, _filename):
        nonlocal pages
        pages += entry.contents.TotalSize
        return 1

    try:
        # Windows can reserve part of installed RAM for UMA before reporting host_total().
        kib = ctypes.c_ulonglong()
        if not K32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)) or not kib.value:
            return None
        # ullTotalPageFile includes RAM, so count the current files across all drives.
        enumerate_files = K32.K32EnumPageFilesW
        enumerate_files.argtypes = [_PageFileCallback, ctypes.c_void_p]
        if enumerate_files(_PageFileCallback(count), None):
            return pages * mmap.PAGESIZE, kib.value << 10
    except (AttributeError, OSError, MemoryError):
        return None


def worker_startupinfo():
    if WINDOWS and os.getenv('SNOWLLM_SANDBOX_CHILD') == '1':
        import subprocess
        handles = list(map(int, os.environ['SNOWLLM_DESKTOP_HANDLES'].split(',')))
        return subprocess.STARTUPINFO(lpAttributeList={'handle_list': handles})
    return None


def prepare_gpu_commit(nbytes: int) -> None:
    if not WINDOWS or nbytes <= 0:
        return
    from . import device_alloc
    from .host_alloc import enabled
    if enabled() or device_alloc.routing():
        return
    _prepare_commit(nbytes, 'GPU')


def prepare_host_commit(nbytes: int) -> None:
    if WINDOWS and nbytes > 0:
        # Preflight both CPU mapping and WDDM registration before mmap can exhaust commit.
        _prepare_commit(nbytes, 'mapped host', charges=2)


def _prepare_commit(nbytes: int, kind: str, charges: int = 1) -> None:
    info = _PerformanceInfo()
    info.cb = ctypes.sizeof(info)
    if not K32.K32GetPerformanceInfo(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    # Windows HIP can return success after VidMm runs out of system commit.
    # Encourage pagefile growth before GPU allocation, retaining some headroom.
    # This is a heuristic: releasing the charge cannot reserve it for hipMalloc.
    # https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/slow-page-file-growth-memory-allocation-errors
    needed = int(nbytes) * charges + (256 << 20)
    if (info.CommitLimit - info.CommitTotal) * info.PageSize >= needed:
        return
    guard = K32.VirtualAlloc(None, needed, 0x3000, 0x04)  # RESERVE | COMMIT, READWRITE
    if not guard:
        raise MemoryError(f"Windows commit preflight failed for {nbytes} {kind} bytes: "
                          f"{ctypes.WinError(ctypes.get_last_error())}\n{WINDOWS_PAGEFILE_HINT}")
    if not K32.VirtualFree(guard, 0, 0x8000):  # RELEASE; no physical pages were touched
        raise ctypes.WinError(ctypes.get_last_error())


def _win_modules() -> list[str]:
    handles = (ctypes.c_void_p * 1024)()
    need = ctypes.c_ulong()
    if not K32.K32EnumProcessModules(CURRENT_PROCESS, handles, ctypes.sizeof(handles),
                                     ctypes.byref(need)):
        return []
    n = min(need.value // ctypes.sizeof(ctypes.c_void_p), len(handles))
    buf = ctypes.create_unicode_buffer(32768)
    out = []
    for h in handles[:n]:
        if K32.K32GetModuleFileNameExW(CURRENT_PROCESS, ctypes.c_void_p(h), buf, len(buf)):
            out.append(buf.value)
    return out


def hip_runtimes() -> set[str]:
    if WINDOWS:
        return {os.path.normcase(os.path.realpath(p)) for p in _win_modules()
                if os.path.basename(p).lower().startswith("amdhip64")}
    try:
        lines = MAPS.read_text().splitlines()
    except OSError:
        return set()
    return {os.path.realpath(line.rsplit(" ", 1)[-1].strip())
            for line in lines if "libamdhip64.so" in line}


class _AdapterDesc(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar * 128)] + [
        (n, ctypes.c_uint32) for n in ("vendor", "device", "subsystem", "revision")
    ] + [(n, ctypes.c_size_t) for n in ("dedicated", "system", "shared")] + [
        ("luid", ctypes.c_uint32 * 2), ("flags", ctypes.c_uint32)]


class _Luid(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_int32)]


class _Architecture(ctypes.Structure):
    _fields_ = [("node", ctypes.c_uint32)] + [
        (n, ctypes.c_int32) for n in ("tile_based", "uma", "coherent", "isolated_mmu")]


class _VideoMemoryInfo(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in
                ("budget", "usage", "available_reservation", "reservation")]


class _WindowsAdapter:
    def __init__(self, pointer, desc, uma):
        self.pointer, self.desc, self.uma = pointer, desc, uma
        self.dedicated, self.shared = int(desc.dedicated), int(desc.shared)
        self._release = weakref.finalize(self, _com(pointer, 2, ctypes.c_ulong), pointer)

    def memory_info(self):
        info = _VideoMemoryInfo()
        # UMA's DXGI LOCAL segment includes both GPU allocations and mapped host memory.
        _check(_com(self.pointer, 14, ctypes.c_long, ctypes.c_uint32, ctypes.c_int,
                    ctypes.POINTER(_VideoMemoryInfo))(
                        self.pointer, 0, 0, ctypes.byref(info)))
        return int(info.budget), int(info.usage)


def _guid(value):
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def _com(ptr, slot, result, *args):
    table = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *args)(table[slot])


def _check(hr):
    if hr:
        raise RuntimeError(f"GPU memory query failed: {hr:#x}")


@functools.cache
def _windows_adapter(device: int):
    runtimes = hip_runtimes()
    if len(runtimes) != 1:
        raise RuntimeError("GPU memory query requires one loaded HIP runtime")
    hip = ctypes.CDLL(runtimes.pop())
    hip.hipGetDevicePropertiesR0600.argtypes = [ctypes.c_void_p, ctypes.c_int]
    # R0600 ABI begins with name[256], uuid[16], luid[8]; buffer holds the full struct.
    props = ctypes.create_string_buffer(4096)
    _check(hip.hipGetDevicePropertiesR0600(props, device))
    luid = _Luid.from_buffer_copy(props.raw[272:280])
    if not (luid.low or luid.high):
        raise RuntimeError("HIP returned no adapter LUID")
    dxgi = ctypes.WinDLL("dxgi")
    dxgi.CreateDXGIFactory1.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    factory = ctypes.c_void_p()
    _check(dxgi.CreateDXGIFactory1(_guid("1bc6ea02-ef36-464f-bf0c-21ca39e5168a"),
                                  ctypes.byref(factory)))
    try:
        adapter = ctypes.c_void_p()
        # IDXGIFactory4::EnumAdapterByLuid: identity comes from the visible HIP device.
        _check(_com(factory, 26, ctypes.c_long, _Luid, ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p))(
            factory, luid, _guid("645967a4-1392-4310-a798-8053ce3e93fd"), ctypes.byref(adapter)))
        try:
            desc = _AdapterDesc()
            _check(_com(adapter, 10, ctypes.c_long, ctypes.POINTER(_AdapterDesc))(
                adapter, ctypes.byref(desc)))
            if bytes(desc.luid) != bytes(luid) or not desc.dedicated:
                raise RuntimeError("DXGI adapter has no matching dedicated memory")
            # DedicatedVideoMemory is adapter-wide; reject ambiguous linked nodes.
            d3d = ctypes.WinDLL("d3d12")
            d3d.D3D12CreateDevice.argtypes = [ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            native = ctypes.c_void_p()
            _check(d3d.D3D12CreateDevice(adapter, 0xb000,
                _guid("189819f1-1db6-4b57-be54-1821339b85f7"), ctypes.byref(native)))
            try:
                if _com(native, 7, ctypes.c_uint32)(native) != 1:
                    raise RuntimeError("GPU memory query does not support linked GPU nodes")
                architecture = _Architecture()
                # ID3D12Device::CheckFeatureSupport, D3D12_FEATURE_ARCHITECTURE1.
                _check(_com(native, 13, ctypes.c_long, ctypes.c_int, ctypes.c_void_p,
                            ctypes.c_uint32)(native, 16, ctypes.byref(architecture),
                                             ctypes.sizeof(architecture)))
            finally:
                _com(native, 2, ctypes.c_ulong)(native)
            return _WindowsAdapter(adapter, desc, bool(architecture.uma))
        except BaseException:
            _com(adapter, 2, ctypes.c_ulong)(adapter)
            raise
    finally:
        _com(factory, 2, ctypes.c_ulong)(factory)


def _dedicated_vram(device: int) -> int:
    return _windows_adapter(device).dedicated


def _mapped_host_bytes() -> int:
    # Avoid importing ops while its HIP runtime bindings are being initialized.
    common = sys.modules.get('snowllm.ops._common')
    allocation = sys.modules.get('snowllm.host_alloc')
    capacity = sys.modules.get('snowllm.capacity')
    return (getattr(common, '_host_pinned', 0)
            + (allocation.allocated_bytes() if allocation is not None else 0)
            + getattr(capacity, '_host_reserved', 0) - getattr(capacity, '_host_pageable', 0))


@dataclass(frozen=True)
class DeviceMemory:
    total: int
    resident: int
    reusable: int
    os_budget: int
    os_usage: int
    mapped: int | None = None

    @classmethod
    def from_info(cls, free, total):
        return cls(total, total - free, 0, total, total - free)

    @property
    def in_use(self):
        return max(0, self.resident - self.reusable)

    def allowance(self, limit, *, host_change=0):
        # Cache reuse needs no new OS backing; host mappings still count against os_usage.
        if self.resident > self.total or self.os_usage > self.os_budget:
            return -max(self.resident - self.total, self.os_usage - self.os_budget)
        room = self.os_budget - self.os_usage
        if self.mapped is not None:
            room -= max(-self.mapped, host_change)
            if room < 0:
                return room
        return min(limit - self.in_use, room + self.reusable)

    def host_allowance(self, limit, minimum):
        # Only new device backing competes with host mappings for the remaining budget.
        growth = max(0, self.allowance(limit, host_change=minimum) - self.reusable)
        return max(0, self.os_budget - self.os_usage - growth)

    def legacy_info(self, limit, *, host_change=0):
        # Preserve limit-(total-free) without charging the unused GPU fraction to the OS budget.
        allowance = self.allowance(limit, host_change=host_change)
        return max(0, min(self.total, self.total - limit + allowance)), self.total


def _windows_memory(device, reserved, reusable=0):
    adapter = _windows_adapter(device)
    budget, usage = adapter.memory_info()
    mapped = _mapped_host_bytes() if adapter.uma else 0
    resident = max(0, usage - mapped, reserved)
    return DeviceMemory(adapter.dedicated, resident,
                        max(0, min(reusable, reserved)), budget, max(usage, resident + mapped),
                        mapped if adapter.uma else None)


def _windows_device_mem_info(device, reserved, reusable=0, *, host_change=0):
    from .capacity import budget
    memory = _windows_memory(device, reserved, reusable)
    return memory.legacy_info(budget.gpu_limit(memory.total), host_change=host_change)


def host_mapping_room(*, minimum=0):
    if not WINDOWS:
        return None
    import torch
    if not torch.version.hip:
        return None
    from . import host_alloc
    from .capacity import budget
    device = torch.cuda.current_device()
    adapter = _windows_adapter(device)
    if not adapter.uma:
        return None
    host = host_alloc.enabled()
    memory = _windows_memory(device, 0 if host else torch.cuda.memory_reserved(device))
    limit = 0 if host else budget.gpu_limit(memory.total)
    room = min(adapter.shared - memory.mapped, memory.host_allowance(limit, minimum))
    segments = windows_segment_room(device)
    # Adapter-wide residency already includes this process's existing mappings.
    return max(0, room if segments is None else min(room, segments[1]))


def pinned_tensor_bytes(nbytes):
    if not WINDOWS or not nbytes:
        return nbytes
    # Torch's CachingHostAllocator requests a power of two on a cache miss.
    return max(mmap.PAGESIZE, 1 << (int(nbytes) - 1).bit_length())


def retain_device_cache():
    import torch
    from . import host_alloc
    return WINDOWS and bool(torch.version.hip) and not host_alloc.enabled()


def trim_host_heap():
    if sys.platform == 'linux':
        trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
        if trim is not None:
            trim(ctypes.c_size_t(0))


def release_device_cache():
    import torch
    # Keep reusable blocks tracked by Torch while PAL's release accounting can lag.
    if retain_device_cache():
        return
    torch.cuda.empty_cache()


def _torch_memory(device):
    import torch
    from . import device_alloc, host_alloc
    if host_alloc.enabled():
        return 0, 0
    reserved = torch.cuda.memory_reserved(device)
    reusable = device_alloc.reclaimable(device)
    if reusable is None:
        reusable = max(0, reserved - torch.cuda.memory_allocated(device))
    return reserved, reusable


def device_memory_snapshot():
    import torch
    if not WINDOWS or not torch.version.hip:
        return DeviceMemory.from_info(*torch.cuda.mem_get_info())
    device = torch.cuda.current_device()
    return _windows_memory(device, *_torch_memory(device))


def gpu_memory_snapshot():
    from . import host_alloc
    if host_alloc.enabled():
        return DeviceMemory.from_info(*host_alloc.memory_info())
    return device_memory_snapshot()


def gpu_mem_info(*, host_change=0) -> tuple[int, int]:
    from . import host_alloc
    if host_alloc.enabled():
        return host_alloc.memory_info()
    return device_mem_info(host_change=host_change)


def device_mem_info(*, host_change=0) -> tuple[int, int]:
    import torch
    if WINDOWS and torch.version.hip:
        device = torch.cuda.current_device()
        return _windows_device_mem_info(device, *_torch_memory(device), host_change=host_change)
    return torch.cuda.mem_get_info()


class _SegmentInfo(ctypes.Structure):
    _fields_ = [('commit_limit', ctypes.c_uint64), ('committed', ctypes.c_uint64),
                ('resident', ctypes.c_uint64), ('evicted', ctypes.c_uint64),
                ('allocs_committed', ctypes.c_uint32), ('allocs_resident', ctypes.c_uint32),
                ('aperture', ctypes.c_uint32)]


class _StatisticsResult(ctypes.Union):
    # D3DKMT_QUERYSTATISTICS_RESULT has a fixed 776-byte ABI on x64.
    _fields_ = [('segment_count', ctypes.c_uint32), ('segment', _SegmentInfo),
                ('storage', ctypes.c_uint64 * 97)]


class _SegmentStats(ctypes.Structure):
    _fields_ = [('kind', ctypes.c_uint32), ('luid', _Luid), ('process', ctypes.c_void_p),
                ('result', _StatisticsResult), ('segment', ctypes.c_uint32)]


def _adapter_memory(desc, query):
    luid = _Luid.from_buffer_copy(desc.luid)
    stats = _SegmentStats(luid=luid)
    if ctypes.sizeof(stats) != 0x328 or query(ctypes.byref(stats)):
        return None
    count = stats.result.segment_count
    if not count:
        return None
    dedicated = shared = 0
    for segment in range(count):
        stats = _SegmentStats(kind=3, luid=luid, segment=segment)
        if query(ctypes.byref(stats)):
            return None
        # SEGMENT_INFORMATION.Aperture distinguishes system-backed resident bytes.
        if stats.result.segment.aperture:
            shared += stats.result.segment.resident
        else:
            dedicated += stats.result.segment.resident
    memory = {'shared_memory_used_bytes': shared, 'shared_memory_total_bytes': desc.shared}
    if desc.dedicated and dedicated <= desc.dedicated:
        memory.update(memory_used_bytes=dedicated, memory_total_bytes=desc.dedicated)
    return memory


@functools.cache
def _segment_query():
    try:
        return ctypes.WinDLL("gdi32").D3DKMTQueryStatistics
    except (AttributeError, OSError):
        return None


def windows_segment_room(device):
    if not WINDOWS:
        return None
    adapter = _windows_adapter(device)
    query = _segment_query()
    if query is None or not hasattr(adapter, 'desc'):
        return None
    try:
        memory = _adapter_memory(adapter.desc, query)
    except OSError:
        return None
    if memory is None:
        return None
    dedicated = (adapter.dedicated - memory['memory_used_bytes']
                 if 'memory_used_bytes' in memory else None)
    return dedicated, max(0, adapter.shared - memory['shared_memory_used_bytes'])


class _OpenAdapter(ctypes.Structure):
    _fields_ = [('luid', _Luid), ('handle', ctypes.c_uint32)]


class _QueryAdapter(ctypes.Structure):
    _fields_ = [('handle', ctypes.c_uint32), ('kind', ctypes.c_uint32),
                ('data', ctypes.c_void_p), ('size', ctypes.c_uint32)]


def _adapter_address(gdi, luid):
    adapter = _OpenAdapter(luid=luid)
    if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(adapter)):
        return None
    try:
        address = (ctypes.c_uint32 * 3)()
        # KMTQAITYPE_ADAPTERADDRESS returns PCI bus, device and function.
        info = _QueryAdapter(adapter.handle, 6, ctypes.addressof(address), ctypes.sizeof(address))
        if not gdi.D3DKMTQueryAdapterInfo(ctypes.byref(info)):
            return tuple(address)
    finally:
        gdi.D3DKMTCloseAdapter(ctypes.byref(ctypes.c_uint32(adapter.handle)))


def windows_gpu_memory(addresses=None):
    if addresses is not None and not addresses:
        return []
    dxgi = ctypes.WinDLL("dxgi")
    gdi = ctypes.WinDLL("gdi32")
    factory = ctypes.c_void_p()
    _check(dxgi.CreateDXGIFactory1(_guid("770aae78-f26f-4dba-a829-253c83d1b387"),
                                  ctypes.byref(factory)))
    rows = []
    try:
        enum = _com(factory, 12, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
        for index in range(256):
            adapter = ctypes.c_void_p()
            if enum(factory, index, ctypes.byref(adapter)):
                break
            try:
                desc = _AdapterDesc()
                if _com(adapter, 10, ctypes.c_long, ctypes.POINTER(_AdapterDesc))(
                        adapter, ctypes.byref(desc)) or desc.flags & 2:
                    continue
                if (desc.vendor, desc.device) == (0x1414, 0x8c):
                    continue
                luid = _Luid.from_buffer_copy(desc.luid)
                address = _adapter_address(gdi, luid) if desc.vendor == 0x1002 else None
                if addresses is not None and address not in addresses:
                    continue
                memory = _adapter_memory(desc, gdi.D3DKMTQueryStatistics)
                if memory is not None:
                    rows.append((address, {'card': f'{desc.name} ({index})', 'device': bytes(luid).hex(), **memory}))
            finally:
                _com(adapter, 2, ctypes.c_ulong)(adapter)
    finally:
        _com(factory, 2, ctypes.c_ulong)(factory)
    return rows
