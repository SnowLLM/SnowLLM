# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
from time import monotonic

from ..metrics import gpu_sensors, sensor_paths, sensor_read


def host_sample(include_gpu=False, proc=Path('/proc'), blocks=Path('/sys/block'), *, integrated_only=False):
    sample = {'time': monotonic(), 'disks': {}}
    if sys.platform == 'win32':
        from .windows_metrics import sample_windows
        return sample_windows(sample, include_gpu, integrated_only=integrated_only)
    temperatures = []
    for sensor in sensor_paths(Path('/sys/class/hwmon'), 'hwmon*'):
        try:
            if (sensor / 'name').read_text().strip() in {'k10temp', 'zenpower', 'coretemp'}:
                temperatures.append(int((sensor / 'temp1_input').read_text()) / 1000)
        except (OSError, ValueError):
            continue
    if temperatures:
        sample['cpu_temperature_celsius'] = max(temperatures)
    try:
        with (proc / 'stat').open() as stream:
            ticks = list(map(int, stream.readline().split()[1:9]))
        sample['cpu'] = {'total': sum(ticks), 'idle': ticks[3], 'wait': ticks[4]}
    except (OSError, ValueError, IndexError):
        pass
    try:
        memory = {key.rstrip(':'): int(value) for key, value, *_ in
                  (line.split() for line in (proc / 'meminfo').read_text().splitlines())}
        sample['ram_total_gib'] = memory['MemTotal'] / 2**20
        sample['ram_used_gib'] = (memory['MemTotal'] - memory['MemAvailable']) / 2**20
    except (OSError, ValueError, KeyError):
        pass
    for disk in sensor_paths(blocks, '*'):
        try:
            if not (disk / 'device').exists():
                continue
            device_type = disk / 'device/type'
            if device_type.exists() and device_type.read_text().strip() not in {'0', '14'}:
                continue
            if int((disk / 'size').read_text()) <= 0 or '/virtual/' in str(disk.resolve()):
                continue
            stats = list(map(int, (disk / 'stat').read_text().split()))
            sample['disks'][disk.name] = {'read': stats[2] * 512, 'write': stats[6] * 512}
        except (OSError, ValueError, IndexError, RuntimeError):
            continue
    if include_gpu:
        sample['gpus'] = sensor_read(gpu_sensors, integrated_only=integrated_only) or []
    return sample
