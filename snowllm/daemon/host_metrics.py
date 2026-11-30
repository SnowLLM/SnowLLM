# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from time import monotonic

from ..metrics import gpu_sensors


def host_sample(include_gpu=False, proc=Path('/proc'), blocks=Path('/sys/block')):
    sample = {'time': monotonic(), 'disks': {}}
    try:
        with (proc / 'stat').open() as stream:
            ticks = list(map(int, stream.readline().split()[1:9]))
        sample['cpu'] = {'total': sum(ticks), 'idle': ticks[3], 'wait': ticks[4]}
    except (OSError, ValueError, IndexError):
        pass
    try:
        memory = {key.rstrip(':'): int(value) for key, value, *_ in
                  (line.split() for line in (proc / 'meminfo').read_text().splitlines())}
        sample['ram_used_gib'] = (memory['MemTotal'] - memory['MemAvailable']) / 2**20
    except (OSError, ValueError, KeyError):
        pass
    for disk in blocks.glob('*'):
        if not (disk / 'device').exists():
            continue
        try:
            stats = list(map(int, (disk / 'stat').read_text().split()))
            sample['disks'][disk.name] = {'read': stats[2] * 512, 'write': stats[6] * 512}
        except (OSError, ValueError, IndexError):
            continue
    if include_gpu:
        sample['gpus'] = gpu_sensors()
    return sample
