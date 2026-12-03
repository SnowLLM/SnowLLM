# SPDX-License-Identifier: Apache-2.0
import atexit
import ctypes as ct
from functools import lru_cache
from threading import Lock

try:
    import psutil
except (ImportError, OSError):
    psutil = None

from ..metrics import sensor_read
from .._platform import _status_ex, windows_shared_memory


class _MemoryInfo(ct.Structure):
    _fields_ = [('size', ct.c_int64), ('kind', ct.c_char * 256), ('bandwidth', ct.c_int64)]


class _PMLog(ct.Structure):
    _fields_ = [('size', ct.c_int), ('sensors', (ct.c_int * 2) * 256)]


_adl_lock = Lock()


@lru_cache(maxsize=1)
def _driver():
    try:
        dll = ct.CDLL('atiadlxx.dll', winmode=0x800)
        for name in ('ADL2_Main_Control_Destroy', 'ADL2_Adapter_NumberOfAdapters_Get', 'ADL2_Adapter_ID_Get'):
            getattr(dll, name)
        context = ct.c_void_p()
        malloc = ct.CDLL('msvcrt.dll', winmode=0x800).malloc
        if dll.ADL2_Main_Control_Create(malloc, 1, ct.byref(context)) != 0:
            return None
        atexit.register(dll.ADL2_Main_Control_Destroy, context)
        return dll, context
    except (OSError, AttributeError):
        return None


def amd_sensors(*, integrated_only=False):
    rows = []
    with _adl_lock:
        driver = _driver()
        if not driver:
            return rows
        dll, context = driver
        count = ct.c_int()
        if dll.ADL2_Adapter_NumberOfAdapters_Get(context, ct.byref(count)) != 0:
            return rows
        seen = set()
        usage = getattr(dll, 'ADL2_Adapter_VRAMUsage_Get', None)
        capacity = getattr(dll, 'ADL2_Adapter_MemoryInfo_Get', None)
        query = getattr(dll, 'ADL2_New_QueryPMLogData_Get', None)
        for index in range(count.value):
            identity = ct.c_int()
            if sensor_read(dll.ADL2_Adapter_ID_Get, context, index, ct.byref(identity)) != 0 or identity.value in seen:
                continue
            row = {'card': f'GPU {index}', 'device': str(identity.value)}
            if integrated_only:
                family = getattr(dll, 'ADL2_Adapter_ASICFamilyType_Get', None)
                flags, valid = ct.c_int(), ct.c_int()
                if not family or sensor_read(family, context, index, ct.byref(flags), ct.byref(valid)) != 0:
                    continue
                if not (flags.value & valid.value & 0x22):  # ADL_ASIC_INTEGRATED or ADL_ASIC_FUSION
                    continue
            memory = ct.c_int()
            if usage and sensor_read(usage, context, index, ct.byref(memory)) == 0 and memory.value >= 0:
                row['memory_used_bytes'] = memory.value * 2**20
                info = _MemoryInfo()
                if capacity and sensor_read(capacity, context, index, ct.byref(info)) == 0 and info.size > 0:
                    row['memory_total_bytes'] = info.size
            log = _PMLog(size=ct.sizeof(_PMLog))
            if query and sensor_read(query, context, index, ct.byref(log)) == 0:
                for key, ids in [('temperature_celsius', (8, 28, 27)), ('cpu_temperature_celsius', (32,)),
                                 ('utilization_percent', (19,)), ('power_watts', (73, 23))]:
                    for sensor in ids:
                        supported, value = log.sensors[sensor]
                        if supported and value >= 0:
                            row[key] = value
                            break
            if len(row) > 2:
                rows.append(row)
                seen.add(identity.value)
    return rows


def _physical_disk(name):
    if not name.startswith('PhysicalDrive') or not name[13:].isdigit():
        return False
    kernel = ct.windll.kernel32
    kernel.CreateFileW.restype = ct.c_void_p
    handle = ct.c_void_p(kernel.CreateFileW('\\\\.\\' + name, 0, 3, None, 3, 0, None))
    if handle.value == ct.c_void_p(-1).value:
        return False
    try:
        # STORAGE_DEVICE_DESCRIPTOR.BusType is a DWORD at offset 28.
        query, descriptor, size = bytes(12), ct.create_string_buffer(1024), ct.c_ulong()
        if not kernel.DeviceIoControl(handle, 0x2D1400, query, len(query), descriptor,
                                      len(descriptor), ct.byref(size), None) or size.value < 32:
            return False
        bus = int.from_bytes(descriptor.raw[28:32], 'little')
        return bus not in {0, 14, 15, 16}
    finally:
        kernel.CloseHandle(handle)


def sample_windows(sample, include_gpu, *, integrated_only=False, include_disks=True):
    times = sensor_read(psutil.cpu_times) if psutil else None
    if times is not None:
        sample['cpu'] = {'total': times.user + times.system + times.idle, 'idle': times.idle}
    memory = sensor_read(_status_ex)
    if memory is not None and memory.ullTotalPhys:
        sample['ram_total_gib'] = memory.ullTotalPhys / 2**30
        sample['ram_used_gib'] = (memory.ullTotalPhys - memory.ullAvailPhys) / 2**30
    disks = sensor_read(psutil.disk_io_counters, perdisk=True, nowrap=False) if psutil and include_disks else None
    for name, counters in (disks or {}).items():
        if sensor_read(_physical_disk, name):
            sample['disks'][name] = {'read': counters.read_bytes, 'write': counters.write_bytes}
    if include_gpu:
        sample['gpus'] = sensor_read(amd_sensors, integrated_only=integrated_only) or []
        if not integrated_only:
            sample['gpus'].extend(sensor_read(windows_shared_memory) or [])
    return sample
