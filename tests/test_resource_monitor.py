# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from snowllm import metrics
from snowllm.daemon import windows_metrics as win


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
