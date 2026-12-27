# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

from snowllm.memory_report import MemoryReport

TEST_TAGS = ('cpu', 'unit', 'planner')


class StartupMemoryReportTests(unittest.TestCase):
    def test_smaller_reservation_and_driver_growth_are_separate(self):
        report = MemoryReport(values=dict(snapshot_each=6, cache_snapshot_each=4, snapshots=6,
            cache=24, snapshot_count=1, weights=20, workspace=30, room=200))
        for size, count in ((110, 3), (90, 1)):
            report.startup_layout(SimpleNamespace(size=size-30, total=size, load_peak=size+5,
                                                 workspace=30, growth=30, runtime_peak=size, draft_extra=0,
                                                 snapshots=count, padding=0), external=7)
        runner = SimpleNamespace(model=SimpleNamespace(), budget=SimpleNamespace(driver_bytes=15))
        report.ready(runner=runner, weights=20, host_weights=0, workspace=30, snapshot_count=1, device_used=116)
        self.assertEqual(report.values['cache'], 24)
        self.assertEqual(report.values['snapshots'], 6)
        self.assertEqual(report.values['startup_bytes'], 60)
        self.assertEqual(report.values['load_peak'], 95)
        self.assertEqual(report.values['runtime_peak'], 90)
        self.assertEqual(report.values['runtime_room'], 193)
        self.assertEqual(report.values['total'], 97)
        self.assertEqual(report.values['graph_driver_bytes'], 15)

    def test_draft_loading_can_exceed_budget_even_when_resident_model_fits(self):
        report = MemoryReport(values=dict(
            context=32, requests=1, weights=40, host_weights=0, cache=20, cache_100k=10, other=0,
            snapshots=0, snapshot_count=0, snapshot_each=0, cache_snapshot_each=0,
            workspace=30, room=117, load_room=80))
        layout = SimpleNamespace(size=60, workspace=30, total=90, snapshots=0, padding=0,
                                 load_peak=60, growth=0, draft_extra=48, runtime_peak=108)
        report.startup_layout(layout, external=7)
        self.assertEqual(report.values['runtime_room'], 80)
        self.assertEqual(report.values['vision_external_bytes'], 7)
        self.assertEqual(report.values['total'], 97)
        text = '\n'.join(report.lines('failed'))
        self.assertIn('runtime setup=108.000 B', text)
        self.assertIn('new workspace=0.000 B, extra draft scratch=48.000 B', text)
        self.assertIn('short=28.000 B', text)
        report.shortfall(6)
        self.assertIn('short=6.000 B', '\n'.join(report.lines('failed')))
        report.values.update(room=117)
        report.startup_layout(layout, external=7)
        self.assertIn('short=28.000 B', '\n'.join(report.lines('failed')))

    def test_minicpm5_mixed_offload_and_seven_prefix_graphs(self):
        report = MemoryReport(values=dict(
            context=409600, requests=4, weights=7_371_653_632, host_weights=962_531_412,
            cache=13_841_285_120, cache_100k=3_379_118_080, other=35_921_508,
            snapshots=0, snapshot_count=0, snapshot_each=0, static_outputs=201_981_952,
            workspace=1_128_345_476, total=22_377_205_736))
        runner = SimpleNamespace(model=SimpleNamespace(), arena_bytes=926_363_524,
                                 graph_tensor_bytes=sum(36 * rows + 28 for rows in range(1, 8)))
        report.ready(runner=runner, weights=6_975_226_368, host_weights=1_011_228_792,
                     workspace=runner.arena_bytes, snapshot_count=2048, device_used=22_527_475_712)
        self.assertEqual(report.values['workspace'], 1_128_345_476)
        self.assertEqual(report.values['graph_tensor_bytes'], 1204)
        self.assertEqual(report.values['total'], 21_980_779_676)
        text = '\n'.join(report.lines('ready'))
        self.assertIn('graph tensors=1.176 KiB', text)
        self.assertNotIn('allocation padding=', text)

    def test_slab_padding_and_outputs_already_in_workspace_count_once(self):
        report = MemoryReport(values=dict(
            context=32, requests=1, weights=100, host_weights=0, cache=20, cache_100k=10, other=4,
            snapshots=0, snapshot_count=0, snapshot_each=0, fixed_workspace=2, static_outputs=5,
            workspace=17, startup_padding=3, total=144))
        runner = SimpleNamespace(model=SimpleNamespace(_startup_padding=7), arena_bytes=12)
        for _ in range(2):
            report.ready(runner=runner, weights=100, host_weights=0, workspace=17,
                         snapshot_count=0, device_used=200)
            self.assertEqual(report.values['workspace'], 19)
            self.assertEqual(report.values['total'], 150)
        text = '\n'.join(report.lines('ready'))
        self.assertIn('allocation padding=7.000 B', text)
        self.assertNotIn('graph tensors=', text)

    def test_runner_without_arena_uses_actual_workspace(self):
        report = MemoryReport(values=dict(
            weights=100, cache=20, workspace=11, static_outputs=5, fixed_workspace=2,
            snapshots=0, snapshot_count=0, snapshot_each=0, total=131))
        runner = SimpleNamespace(model=SimpleNamespace())
        report.ready(runner=runner, weights=100, host_weights=0, workspace=13,
                     snapshot_count=0, device_used=180)
        self.assertEqual(report.values['workspace'], 15)
        self.assertEqual(report.values['total'], 135)


if __name__ == '__main__':
    unittest.main()
