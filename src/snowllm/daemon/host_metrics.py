# SPDX-License-Identifier: Apache-2.0
import asyncio
from collections import deque
from contextlib import suppress
import logging
from math import isfinite
import sys
from pathlib import Path
from time import monotonic, time

from ..config import read_config, write_config
from ..metrics import gpu_sensors, sensor_paths, sensor_read

HISTORY_SECONDS = 600
SAMPLE_INTERVAL = 2
SAVE_INTERVAL = 30
logger = logging.getLogger(__name__)


class ResourceHistory:
    def __init__(self, enabled=False, *, path=None):
        self.enabled = enabled
        self.path = path
        self.samples = deque(maxlen=HISTORY_SECONDS // SAMPLE_INTERVAL + 1)
        self.changed = asyncio.Event()
        self.generation = 0
        self.task = None
        self.stopping = False
        self.dirty = False
        self.next_save = 0.0
        if path is not None:
            self._load()

    def _load(self):
        try:
            saved = read_config(self.path)
            if not saved:
                return
            now = monotonic()
            offset = now - (time() - saved['wall_time']) - saved['time']
            for sample in saved['samples']:
                timestamp = sample['time'] + offset
                if isfinite(timestamp) and now - HISTORY_SECONDS <= timestamp <= now:
                    if sys.platform == 'win32':
                        # Old ADL samples can keep the chart scale unusable after an upgrade.
                        for gpu in sample.get('gpus', ()):
                            if gpu.get('memory_used_bytes', 0) > gpu.get('memory_total_bytes', float('inf')):
                                gpu.pop('memory_used_bytes', None)
                            if gpu.get('cpu_temperature_celsius') == 0:
                                gpu.pop('cpu_temperature_celsius')
                    self.samples.append({**sample, 'time': timestamp})
                    self.generation = max(self.generation, sample['segment'] + 1)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.samples.clear()
            self.generation = 0
            logger.warning('Could not restore resource history from %s (%s)', self.path, exc)

    def start(self):
        if self.task is None:
            self.stopping = False
            self.task = asyncio.create_task(self._run())

    def set_enabled(self, enabled):
        if enabled != self.enabled:
            self.enabled = enabled
            self.generation += 1
            self.changed.set()

    def _trim(self, now):
        while self.samples and self.samples[0]['time'] < now - HISTORY_SECONDS:
            self.samples.popleft()

    def snapshot(self, after=None):
        now = monotonic()
        self._trim(now)
        samples = list(self.samples) if after is None else [s for s in self.samples if s['time'] > after]
        return dict(enabled=self.enabled, time=now, samples=samples)

    async def _save(self):
        if self.path is None or not self.dirty:
            return
        now = monotonic()
        self._trim(now)
        self.next_save = now + SAVE_INTERVAL
        data = dict(time=now, wall_time=time(), samples=list(self.samples))
        try:
            await asyncio.to_thread(write_config, self.path, data)
        except OSError as exc:
            logger.warning('Could not save resource history to %s (%s)', self.path, exc)
        else:
            self.dirty = False

    async def _run(self):
        while not self.stopping:
            self.changed.clear()
            if not self.enabled:
                await self._save()
                await self.changed.wait()
                continue
            generation = self.generation
            sample = await asyncio.to_thread(sensor_read, host_sample, True, integrated_only=True, include_disks=False)
            if generation != self.generation:
                continue
            if sample is not None:
                sample['segment'] = generation
                self.samples.append(sample)
                self._trim(sample['time'])
                self.dirty = True
                if sample['time'] >= self.next_save:
                    await self._save()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.changed.wait(), SAMPLE_INTERVAL)
        await self._save()

    async def close(self):
        if self.task:
            self.stopping = True
            self.changed.set()
            await self.task
            self.task = None


def host_sample(include_gpu=False, proc=Path('/proc'), blocks=Path('/sys/block'), *,
                integrated_only=False, include_disks=True):
    sample = {'time': monotonic(), 'disks': {}}
    if sys.platform == 'win32':
        from .windows_metrics import sample_windows
        return sample_windows(sample, include_gpu, integrated_only=integrated_only, include_disks=include_disks)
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
    disks = sensor_paths(blocks, '*') if include_disks else ()
    for disk in disks:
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
