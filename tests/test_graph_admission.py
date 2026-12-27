# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm._platform import DeviceMemory
from snowllm.engine.graphs import GraphBudget
from snowllm.engine.runner import Runner
from snowllm.engine.speculative.dflash import DFlashDecoder

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class GraphAdmissionTests(unittest.TestCase):
    def test_draft_estimate_and_actual_capture_are_checked_separately(self):
        budget = GraphBudget()
        budget.measured = 28
        runner = SimpleNamespace(budget=budget, graphs={}, gpu_util=1., last_hidden='original')

        def capture(label, walk):
            runner.last_hidden = 'temporary'
            return object(), object()

        runner._capture = Mock(side_effect=capture)
        snapshots = [DeviceMemory.from_info(free, 1000) for free in (180, 180, -11)]
        with patch('snowllm.engine.graphs.gpu_memory_snapshot', side_effect=snapshots), \
             patch('snowllm.tensor.cuda.memory_reserved', return_value=0), \
             patch('snowllm.host_alloc.enabled', return_value=False), \
             patch('snowllm.engine.runner.release_device_cache'):
            self.assertIsNone(Runner._try_capture(runner, 'draft', None, 191))
            runner._capture.assert_not_called()
            self.assertIsNone(Runner._try_capture(runner, 'draft', None, 100))
        runner._capture.assert_called_once()
        self.assertEqual(runner.last_hidden, 'original')
        self.assertEqual(budget.retained_bytes, 0)

    def test_dxgi_budget_changes_are_not_driver_allocations(self):
        budget = GraphBudget()
        snapshots = [DeviceMemory(1000, resident, 0, limit, resident + 90, mapped=90)
                     for resident, limit in ((600, 800), (625, 742), (625, 742), (625, 714))]
        with (patch('snowllm.engine.graphs.gpu_memory_snapshot', side_effect=snapshots),
              patch('snowllm.engine.graphs.device_memory_snapshot', side_effect=AssertionError('double query')),
              patch('snowllm.tensor.cuda.memory_reserved', side_effect=[500, 505, 505]),
              patch('snowllm.host_alloc.enabled', return_value=False)):
            self.assertTrue(budget.room(1., 0))
            self.assertTrue(budget.charge(1.))
            self.assertTrue(budget.room(1., 1))
            self.assertFalse(budget.charge(1.))
        self.assertEqual(budget.retained_bytes, 25)
        self.assertEqual(budget.driver_bytes, 20)

    def test_full_target_budget_skips_draft_staging(self):
        runner, draft = Mock(), Mock()
        runner.max_num_seqs = 4
        runner.budget.full = True
        draft.graphs = {}
        self.assertEqual(DFlashDecoder.capture(draft, runner), [])
        draft._stage_values.assert_not_called()
        runner._try_capture.assert_not_called()

    def test_fixed_placement_without_prefix_cache_probes_only_at_final_capture(self):
        runner, draft = Mock(), Mock()
        runner.prefix_memory_ratio = 0
        runner.model._automatic_placement = False
        self.assertEqual(DFlashDecoder.probe_graph_bytes(draft, runner, [1, 2]), 0)
        runner.capture.assert_not_called()
        draft.capture.assert_not_called()

    def test_draft_probe_measures_coexisting_graphs_and_releases_them(self):
        from contextlib import nullcontext
        runner = Mock()
        runner.prefix_memory_ratio = .08
        runner.resources.graph_probe.return_value = nullcontext()
        runner.budget._in_use.side_effect = [100, 400]
        draft = SimpleNamespace(graphs={})
        def capture(r):
            r.capture.assert_called_once_with([1, 2])
            draft.graphs[1] = object()
        draft.capture = capture
        self.assertEqual(DFlashDecoder.probe_graph_bytes(draft, runner, [1, 2]), 300)
        self.assertFalse(draft.graphs)
        runner._init_graphs.assert_called_once()


if __name__ == '__main__':
    unittest.main()
