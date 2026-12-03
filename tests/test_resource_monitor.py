# SPDX-License-Identifier: Apache-2.0
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from snowllm import metrics
from snowllm.daemon import windows_metrics as win
from snowllm.daemon.host_metrics import ResourceHistory


class SensorFailures(TestCase):
    def test_invalid_linux_sensor_preserves_device(self):
        with TemporaryDirectory() as tmp:
            device = Path(tmp) / 'card0' / 'device'
            device.mkdir(parents=True)
            (device / 'gpu_busy_percent').write_text('inf')
            (device / 'mem_info_vram_used').write_text('1024')
            row, = metrics.gpu_sensors(Path(tmp))
            self.assertEqual(row['memory_used_bytes'], 1024)
            self.assertNotIn('utilization_percent', row)

    def test_windows_probes_fail_independently(self):
        psutil = Mock()
        psutil.cpu_times.side_effect = PermissionError()
        disk = SimpleNamespace(read_bytes=1, write_bytes=2)
        psutil.disk_io_counters.return_value = {'bad': disk, 'good': disk}
        shared = [{'shared_memory_used_bytes': 123}]
        with patch.object(win, 'psutil', psutil), patch.object(win, '_status_ex', side_effect=OSError()), \
                patch.object(win, '_physical_disk', side_effect=[OSError(), True]), \
                patch.object(win, 'amd_sensors', side_effect=RuntimeError()), \
                patch.object(win, 'windows_shared_memory', return_value=shared):
            sample = win.sample_windows({'disks': {}}, True)
        self.assertEqual(sample, {'disks': {'good': {'read': 1, 'write': 2}}, 'gpus': shared})

    def test_windows_history_skips_disk_probes(self):
        psutil = Mock()
        psutil.cpu_times.return_value = SimpleNamespace(user=1, system=2, idle=3)
        with patch.object(win, 'psutil', psutil), patch.object(win, '_status_ex', return_value=None):
            sample = win.sample_windows({'disks': {}}, False, include_disks=False)
        self.assertEqual(sample['cpu']['total'], 6)
        psutil.disk_io_counters.assert_not_called()


class ResourceHistoryTests(IsolatedAsyncioTestCase):
    async def test_restart_restores_recent_samples_including_the_final_batch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'resource-history.json'
            history = ResourceHistory(True, path=path)

            async def collect():
                while len(history.samples) < 2:
                    await asyncio.sleep(.005)

            with patch('snowllm.daemon.host_metrics.SAMPLE_INTERVAL', .02), \
                 patch('snowllm.daemon.host_metrics.host_sample', side_effect=lambda *args, **kwargs: {'time': monotonic()}):
                history.start()
                try:
                    await asyncio.wait_for(collect(), 1)
                finally:
                    await history.close()
            paused = ResourceHistory(False, path=path)
            restored = paused.snapshot()
            self.assertFalse(restored['enabled'])
            saved = history.snapshot()['samples']
            self.assertEqual(len(restored['samples']), len(saved))
            for current, previous in zip(restored['samples'], saved):
                self.assertAlmostEqual(current['time'], previous['time'], places=2)
            self.assertGreater(paused.generation, restored['samples'][-1]['segment'])

    def test_restore_handles_a_new_monotonic_clock_and_expired_samples(self):
        from snowllm.config import write_config

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'resource-history.json'
            write_config(path, {'time': 900, 'wall_time': 1000, 'samples': [
                {'time': 310, 'segment': 0},
                {'time': 890, 'segment': 1},
            ]})
            with patch('snowllm.daemon.host_metrics.monotonic', return_value=30), \
                 patch('snowllm.daemon.host_metrics.time', return_value=1020):
                restored = ResourceHistory(False, path=path).snapshot()
            self.assertEqual(restored['samples'], [{'time': 0, 'segment': 1}])

    async def test_pause_preserves_samples_and_resume_starts_a_new_segment(self):
        history = ResourceHistory()
        self.addAsyncCleanup(history.close)

        async def collect(count):
            while len(history.samples) < count:
                await asyncio.sleep(.005)

        with patch('snowllm.daemon.host_metrics.SAMPLE_INTERVAL', .02), \
             patch('snowllm.daemon.host_metrics.host_sample', side_effect=lambda *args, **kwargs: {'time': monotonic()}) as sample:
            history.start()
            await asyncio.sleep(.03)
            sample.assert_not_called()
            history.set_enabled(True)
            await asyncio.wait_for(collect(2), 1)
            history.set_enabled(False)
            paused = history.snapshot()
            self.assertFalse(paused['enabled'])
            self.assertGreaterEqual(len(paused['samples']), 2)
            await asyncio.sleep(.04)
            self.assertEqual(history.snapshot()['samples'], paused['samples'])
            history.set_enabled(True)
            await asyncio.wait_for(collect(len(paused['samples']) + 1), 1)
            new = history.snapshot(after=paused['samples'][-1]['time'])['samples'][0]
            self.assertNotEqual(new['segment'], paused['samples'][-1]['segment'])
            sample.assert_called_with(True, integrated_only=True, include_disks=False)

    def test_elapsed_samples_expire_while_paused(self):
        history = ResourceHistory()
        history.samples.extend([{'time': 49}, {'time': 50}, {'time': 51}])
        with patch('snowllm.daemon.host_metrics.monotonic', return_value=650):
            state = history.snapshot()
        self.assertFalse(state['enabled'])
        self.assertEqual(state['samples'], [{'time': 50}, {'time': 51}])
