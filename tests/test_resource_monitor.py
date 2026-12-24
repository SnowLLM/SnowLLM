# SPDX-License-Identifier: Apache-2.0
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from snowllm import _platform, metrics
from snowllm.daemon import windows_metrics as win
from snowllm.daemon.host_metrics import ResourceHistory

TEST_TAGS = ('cpu', 'unit')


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
                patch.object(win, 'windows_gpu_memory', return_value=[(None, shared[0])]):
            sample = win.sample_windows({'disks': {}}, True)
        self.assertEqual(sample, {'disks': {'good': {'read': 1, 'write': 2}}, 'gpus': shared})

    def test_windows_history_skips_disk_probes(self):
        psutil = Mock()
        psutil.cpu_times.return_value = SimpleNamespace(user=1, system=2, idle=3)
        with patch.object(win, 'psutil', psutil), patch.object(win, '_status_ex', return_value=None):
            sample = win.sample_windows({'disks': {}}, False, include_disks=False)
        self.assertEqual(sample['cpu']['total'], 6)
        psutil.disk_io_counters.assert_not_called()


class WindowsGpuTests(TestCase):
    def test_resident_bytes_by_segment_and_invalid_readings(self):
        desc = _platform._AdapterDesc(dedicated=100, shared=200)
        segments = [(0, 30), (1, 16), (0, 15), (1, 8)]

        def query(ptr):
            stats = ptr._obj
            if stats.kind == 0:
                stats.result.segment_count = len(segments)
            else:
                self.assertEqual(stats.kind, 3)
                if segments[stats.segment] is None:
                    return -1
                segment = stats.result.segment
                segment.aperture, segment.resident = segments[stats.segment]
                segment.committed = 999
            return 0

        shared = {'shared_memory_used_bytes': 24, 'shared_memory_total_bytes': 200}
        self.assertEqual(_platform._adapter_memory(desc, query),
                         dict(shared, memory_used_bytes=45, memory_total_bytes=100))
        segments[0] = (0, 7632661 << 20)
        self.assertEqual(_platform._adapter_memory(desc, query), shared)
        segments[-1] = None
        self.assertIsNone(_platform._adapter_memory(desc, query))
        segments.clear()
        self.assertIsNone(_platform._adapter_memory(desc, query))

    def test_history_matches_integrated_gpu_and_ignores_missing_cpu_temperature(self):
        dll = Mock()

        def count(ctx, out):
            out._obj.value = 3
            return 0

        def adapters(ctx, info, size):
            for i, bus in enumerate([7, 196, 196]):
                info[i].index, info[i].bus = i, bus
            return 0

        def identity(ctx, index, out):
            out._obj.value = 7 if index == 0 else 196
            return 0

        def family(ctx, index, flags, valid):
            flags._obj.value = valid._obj.value = 2 if index else 1
            return 0

        def log(ctx, index, out):
            out._obj.sensors[32][:] = (1, 0)
            out._obj.sensors[19][:] = (1, 0)
            return 0

        dll.ADL2_Adapter_NumberOfAdapters_Get.side_effect = count
        dll.ADL2_Adapter_AdapterInfo_Get.side_effect = adapters
        dll.ADL2_Adapter_ID_Get.side_effect = identity
        dll.ADL2_Adapter_ASICFamilyType_Get.side_effect = family
        dll.ADL2_New_QueryPMLogData_Get.side_effect = log
        memory = [((196, 0, 0), dict(memory_used_bytes=123, memory_total_bytes=456,
                                    shared_memory_used_bytes=78, shared_memory_total_bytes=90)),
                  ((7, 0, 0), dict(memory_used_bytes=12, memory_total_bytes=45))]
        with patch.object(win, '_driver', return_value=(dll, None)), \
                patch.object(win, 'windows_gpu_memory', return_value=memory) as probe:
            row, = win._gpu_rows(True)
        probe.assert_called_once_with({(196, 0, 0)})
        self.assertEqual(row, dict(card='GPU 1', device='196', utilization_percent=0,
                                   memory_used_bytes=123, memory_total_bytes=456))
        dll.ADL2_Adapter_VRAMUsage_Get.assert_not_called()
        dll.ADL2_Adapter_DedicatedVRAMUsage_Get.assert_not_called()

    def test_memory_query_failure_preserves_sensors(self):
        row = dict(card='GPU 0', device='123', cpu_temperature_celsius=32)
        with patch.object(win, 'amd_sensors', return_value=[((1, 0, 0), row)]), \
                patch.object(win, 'windows_gpu_memory', side_effect=OSError()):
            self.assertEqual(win._gpu_rows(False), [row])


class ResourceHistoryTests(IsolatedAsyncioTestCase):
    def test_restore_discards_invalid_windows_readings_only(self):
        from snowllm.config import write_config

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'resource-history.json'
            gpu = dict(memory_used_bytes=60229 << 20, memory_total_bytes=16 << 30,
                       cpu_temperature_celsius=0, utilization_percent=0)
            write_config(path, {'time': 20, 'wall_time': 1000, 'samples': [
                {'time': 19, 'segment': 0, 'gpus': [gpu]},
            ]})
            with patch('snowllm.daemon.host_metrics.sys.platform', 'win32'), \
                    patch('snowllm.daemon.host_metrics.time', return_value=1000):
                sample, = ResourceHistory(path=path).snapshot()['samples']
            self.assertEqual(sample['gpus'], [dict(memory_total_bytes=16 << 30, utilization_percent=0)])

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
