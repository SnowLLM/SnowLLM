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
from .._platform import _status_ex, windows_gpu_memory


class _AdapterInfo(ct.Structure):
    _fields_ = [('size', ct.c_int), ('index', ct.c_int), ('udid', ct.c_char * 256),
                ('bus', ct.c_int), ('device', ct.c_int), ('function', ct.c_int), ('vendor', ct.c_int),
                ('name', ct.c_char * 256), ('display', ct.c_char * 256), ('present', ct.c_int),
                ('exists', ct.c_int), ('driver', ct.c_char * 256), ('driver_ext', ct.c_char * 256),
                ('pnp', ct.c_char * 256), ('os_index', ct.c_int)]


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
        addresses = {}
        info = (_AdapterInfo * count.value)()
        adapters = getattr(dll, 'ADL2_Adapter_AdapterInfo_Get', None)
        if adapters and sensor_read(adapters, context, info, ct.sizeof(info)) == 0:
            addresses = {a.index: (a.bus, a.device, a.function) for a in info}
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
            log = _PMLog(size=ct.sizeof(_PMLog))
            if query and sensor_read(query, context, index, ct.byref(log)) == 0:
                for key, ids in [('temperature_celsius', (8, 28, 27)), ('cpu_temperature_celsius', (32,)),
                                 ('utilization_percent', (19,)), ('power_watts', (73, 23))]:
                    for sensor in ids:
                        supported, value = log.sensors[sensor]
                        if supported and value >= 0 and (sensor != 32 or value > 0):
                            row[key] = value
                            break
            if len(row) > 2 or index in addresses:
                rows.append((addresses.get(index), row))
                seen.add(identity.value)
    return rows


def _gpu_rows(integrated_only):
    sensors = sensor_read(amd_sensors, integrated_only=integrated_only) or []
    # ADL can expose multiple display indices per GPU, in a different order from DXGI.
    by_address = {address: row for address, row in sensors if address is not None}
    unmatched = []
    for address, memory in sensor_read(windows_gpu_memory, by_address.keys() if integrated_only else None) or []:
        row = by_address.get(address)
        if row is None:
            if not integrated_only:
                unmatched.append(memory)
            continue
        if 'memory_used_bytes' in memory:
            row.update(memory_used_bytes=memory['memory_used_bytes'], memory_total_bytes=memory['memory_total_bytes'])
        if not integrated_only:
            row.update(shared_memory_used_bytes=memory['shared_memory_used_bytes'],
                       shared_memory_total_bytes=memory['shared_memory_total_bytes'])
    return [row for _, row in sensors if len(row) > 2] + unmatched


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
        sample['gpus'] = _gpu_rows(integrated_only)
    return sample
