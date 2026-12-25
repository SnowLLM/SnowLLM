# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import io
import mmap
import unittest
from unittest.mock import Mock, patch

from snowllm import _platform, memory_report
from snowllm.capacity import memory_shortage

TEST_TAGS = ('cpu', 'unit', 'planner')


class MemoryReportTests(unittest.TestCase):
    def test_success_failure_and_early_failure_print_with_planner_prefix(self):
        @memory_report.startup_report
        def start(fail=False):
            self.assertIsNotNone(memory_report.current())
            if fail:
                raise MemoryError('host memory budget exhausted')
            return 42

        for fail in (False, True):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                if fail:
                    with self.assertRaisesRegex(MemoryError, 'host memory budget'):
                        start(True)
                else:
                    self.assertEqual(start(), 42)
            lines = output.getvalue().splitlines()
            self.assertTrue(all(line.startswith('[planner] ') for line in lines))
            self.assertIn('failed' if fail else 'ready', lines[0])
            self.assertIn('memory=n/a', lines[0])
            self.assertEqual(len(lines), 1)
            self.assertIsNone(memory_report.current())

    def test_ready_reconciles_weights_workspace_and_optional_snapshots(self):
        report = memory_report.MemoryReport(values=dict(
            context=211968, requests=1, chunk=8192, slots=3, weights=100,
            host_weights=10, cache=20, cache_100k=10, linear=9, other=4,
            snapshots=6, snapshot_count=2, snapshot_each=3, fixed_workspace=3,
            workspace=11, total=150, load_peak=110, room=200))
        report.ready(weights=90, host_weights=20, workspace=10, snapshot_count=4, device_used=170)
        self.assertEqual(report.values['total'], 148)
        self.assertEqual(report.values['snapshots'], 12)
        self.assertEqual(report.values['snapshot_count'], 4)
        self.assertEqual(report.values['workspace'], 13)
        text = '\n'.join(report.lines('ready'))
        self.assertIn('reqs=1, state snapshots=21.000 B, 3.000 B per snapshot, '
                      '3 live + 4 cached per req', text)
        self.assertNotIn('shared', text)
        self.assertIn('ctx=211968, KV=20.000 B, 10.000 B per 100K tok', text)
        report.values['per_request'] = 131072
        self.assertIn('ctx=211968, max/request=131072, KV=20.000 B', '\n'.join(report.lines('ready')))
        self.assertNotIn('layer', text)
        self.assertNotIn('|', text)
        self.assertIn('extra/request~4.000 B', text)
        self.assertIn('device=170.000 B', text)
        self.assertEqual(len(text.splitlines()), 6)
        report.max_host_offload = 15 << 30
        self.assertEqual(list(report.lines('ready'))[:2],
                         ['weights 110.000 B, max host offload=15.000 GiB',
                          'weights GPU=90.000 B, host=20.000 B'])
        self.assertEqual(len(list(report.lines('ready'))), 6)
        self.assertIn('weights 110.000 B, max host offload=15.000 GiB', list(report.lines('failed')))
        report.values['allocation'] = 'host'
        text = '\n'.join(report.lines('ready'))
        self.assertIn('weights GPU=0.000 B, host=110.000 B', text)
        self.assertIn('host tensors=', text)
        self.assertNotIn('GPU tensors=', text)
        self.assertNotIn('max host offload', text)
        report.shortfall(61 << 20)
        text = '\n'.join(report.lines('failed'))
        self.assertIn('short=61.000 MiB', text)
        report.suggestion = 211968
        self.assertIn('--max-model-len 211968 (est)', '\n'.join(report.lines('failed')))
        report.values.update(requests=2, snapshot_count=5)
        self.assertIn('reqs=2, state snapshots=21.000 B, 3.000 B per snapshot, 3 live + ~2.5 cached per req',
                      '\n'.join(report.lines('ready')))

    def test_draft_prefix_pages_are_counted_as_kv(self):
        report = memory_report.MemoryReport(values=dict(weights=100, host_weights=0,
            workspace=10, snapshot_each=3, cache_snapshot_each=5, snapshot_count=2,
            snapshots=6, cache=30, total=146))
        report.ready(weights=100, host_weights=0, workspace=10, snapshot_count=4, device_used=200)
        self.assertEqual(report.values['snapshots'], 12)
        self.assertEqual(report.values['cache'], 40)
        self.assertEqual(report.values['total'], 162)

    def test_available_memory_is_printed_before_planning(self):
        @memory_report.startup_report
        def start():
            memory_report.current().available(90 << 30, 20 << 30)
            print('planning')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            start()
        self.assertEqual(output.getvalue().splitlines()[:2],
                         ['[planner] available GPU=90.000 GiB, host=20.000 GiB', 'planning'])

    def test_windows_pagefile_counts_all_drives_and_uses_installed_ram(self):
        def installed(kib):
            kib._obj.value = 128 << 20
            return True

        def enumerate_files(callback, context):
            for pages in (100, 200):
                entry = _platform._PageFileInfo(TotalSize=pages, TotalInUse=5, PeakUsage=19)
                self.assertTrue(callback(context, ctypes.pointer(entry), None))
            return True

        kernel = Mock()
        kernel.GetPhysicallyInstalledSystemMemory.side_effect = installed
        kernel.K32EnumPageFilesW.side_effect = enumerate_files
        with patch.multiple(_platform, WINDOWS=True, K32=kernel, host_total=lambda: 64 << 30):
            self.assertEqual(_platform.windows_pagefile_info(), (300*mmap.PAGESIZE, 128 << 30))
            kernel.K32EnumPageFilesW.side_effect = None
            kernel.K32EnumPageFilesW.return_value = True
            self.assertEqual(_platform.windows_pagefile_info(), (0, 128 << 30))
            kernel.K32EnumPageFilesW.return_value = False
            self.assertIsNone(_platform.windows_pagefile_info())
            kernel.K32EnumPageFilesW.side_effect = AttributeError
            self.assertIsNone(_platform.windows_pagefile_info())
            kernel.GetPhysicallyInstalledSystemMemory.side_effect = OSError
            self.assertIsNone(_platform.windows_pagefile_info())
        kernel.reset_mock()
        with patch.multiple(_platform, WINDOWS=False, K32=kernel):
            self.assertIsNone(_platform.windows_pagefile_info())
        self.assertFalse(kernel.mock_calls)

    def test_partial_pagefile_query_does_not_report_a_shortfall(self):
        def installed(kib):
            kib._obj.value = 128 << 20
            return True

        def partial(callback, context):
            callback(context, ctypes.pointer(_platform._PageFileInfo(TotalSize=100)), None)
            return False

        kernel = Mock()
        kernel.GetPhysicallyInstalledSystemMemory.side_effect = installed
        kernel.K32EnumPageFilesW.side_effect = partial
        with patch.multiple(_platform, WINDOWS=True, K32=kernel):
            self.assertIsNone(_platform.windows_pagefile_info())
            with patch.object(_platform, '_PageFileCallback', side_effect=MemoryError):
                self.assertIsNone(_platform.windows_pagefile_info())
            kernel.GetPhysicallyInstalledSystemMemory.side_effect = None
            for result in (True, False):
                kernel.GetPhysicallyInstalledSystemMemory.return_value = result
                self.assertIsNone(_platform.windows_pagefile_info())
            kernel.K32EnumPageFilesW.assert_called_once()

    def test_only_small_or_disabled_pagefile_prints_the_setup_link(self):
        guide = 'https://snowllm.dev/docs/guides/windows-pagefile#page-file'
        for gib in (0, 33, 96, 128, 160, None):
            pagefile = None if gib is None else (gib << 30, 128 << 30)
            output = io.StringIO()
            with self.subTest(gib=gib), contextlib.redirect_stdout(output):
                memory_report.MemoryReport().available(64 << 30, 20 << 30, pagefile=pagefile)
                text = output.getvalue()
                if gib is not None and gib < 128:
                    self.assertIn(f'Windows page file is {memory_report.size(gib << 30)}', text)
                    self.assertIn('128.000 GiB', text)
                    self.assertEqual(text.count(guide), 1)
                    self.assertEqual(len(text.splitlines()), 2)
                    self.assertTrue(text.splitlines()[1].endswith(guide))
                else:
                    self.assertEqual(text.splitlines(), ['[planner] available GPU=64.000 GiB, host=20.000 GiB'])

    def test_one_page_short_has_distinct_sizes_in_the_warning(self):
        installed = 128 << 30
        current = installed - 4096
        with contextlib.redirect_stdout(io.StringIO()) as output:
            memory_report.MemoryReport().available(0, 0, pagefile=(current, installed))
        warning = output.getvalue().splitlines()[1]
        self.assertIn(f'{current >> 10} KiB', warning)
        self.assertIn(f'{installed >> 10} KiB', warning)

    def test_constraint_hints_only_offer_applicable_offload(self):
        gpu = str(memory_shortage(61500000))
        self.assertIn('GPU-bound', gpu)
        self.assertNotIn('--max-host-mem', gpu)
        self.assertNotIn('--max-disk-offload', gpu)
        host = str(memory_shortage(61500000, host_help=True))
        self.assertIn('--max-host-mem', host)
        self.assertIn('host offload is limited', host)
        self.assertNotIn('--max-disk-offload', host)
        self.assertIn('--max-disk-offload', str(memory_shortage(1, disk_help=True)))
        host = str(memory_shortage(1, target='host'))
        self.assertIn('host memory budget is short', host)
        self.assertNotIn('--max-gpu-mem', host)

    def test_suppressed_search_preserves_report(self):
        @memory_report.startup_report
        def start():
            report = memory_report.current()
            with memory_report.suspended():
                self.assertIsNone(memory_report.current())
            self.assertIs(memory_report.current(), report)
        with contextlib.redirect_stdout(io.StringIO()):
            start()


if __name__ == '__main__':
    unittest.main()
