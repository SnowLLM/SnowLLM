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
    def test_wddm_graph_reserve_survives_zero_warmup_measurement(self):
        from snowllm.engine.capacity import graph_reserve
        with patch('snowllm._platform.WINDOWS', True), patch('snowllm.host_alloc.enabled', return_value=False):
            self.assertEqual(graph_reserve(0, 0), 0)
            self.assertEqual(graph_reserve(8, 0), 224 << 20)
            self.assertGreaterEqual(graph_reserve(8, 48 << 20), 8 * (48 << 20))
        with patch('snowllm._platform.WINDOWS', False):
            self.assertEqual(graph_reserve(8, 100), 800)

    def test_linux_flash_next_graph_budget_includes_last_admission(self):
        from snowllm.engine.capacity import graph_reserve
        with patch('snowllm._platform.WINDOWS', False), patch('snowllm.host_alloc.enabled', return_value=False):
            for count, mib in ((0, 0), (1, 56), (2, 112), (8, 136)):
                self.assertEqual(graph_reserve(count, 2 << 20, qwen4exp=True), mib << 20)
            self.assertEqual(graph_reserve(8, 64 << 20, qwen4exp=True), 512 << 20)

    def test_graph_reserve_affects_minimum_placement_once_without_prefix_cache(self):
        from snowllm import engine, ops
        model = SimpleNamespace(config={'max_position_embeddings': 1024})
        runner = SimpleNamespace(max_prefill_tokens=128, minimum_bytes=lambda rows: 50,
                                 arena_bytes=300, act_bytes_for=lambda rows: 400)
        startup = SimpleNamespace(workspace=300, load_peak=700, runtime_peak=950)
        plan = SimpleNamespace(unified=True)
        memory = SimpleNamespace(total=1000, allowance=lambda *args, **kwargs: 1000)
        with (ops.dry_load(), patch.object(engine, 'gpu_memory_snapshot', return_value=memory),
              patch.object(engine, 'Runner', return_value=runner),
              patch('snowllm.engine.startup.preload_operators'),
              patch('snowllm.engine.startup.plan_startup', return_value=startup) as layout,
              patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0),
              patch('snowllm.engine.capacity.record_memory')):
            for reserve, need in ((0, 0), (50, 0), (80, 30)):
                kv = dict(ctx=512, slots=1, chunk=128, util=1., graph_estimate=reserve)
                got = engine.carve_out_need(model, {}, kv, 100, 500, load_plan=plan)
                self.assertEqual(got, need)
                self.assertEqual(layout.call_args.args[6:8], (1000, 1000 - reserve))

    def test_target_capture_precedes_optional_drafts(self):
        from snowllm.engine.forward_context import DecodeShape
        from snowllm.engine.graphs import GraphCase
        from snowllm.errors import SnowLLMError

        for limit in (0, 1, 2):
            runner = object.__new__(Runner)
            runner._init_graphs()
            runner._arm = runner._report = lambda: None
            runner.n_eager_forwards = runner.n_draft_eager = 0

            def cases(shape):
                yield GraphCase((shape.B, 1), 'target', None, None)
                yield GraphCase(('draft', shape.B), 'draft', None, None, draft=True)

            def capture(label, walk):
                if len(runner.graphs) == limit:
                    runner.budget.full = True
                    return None
                return object(), object()

            runner._graph_cases = cases
            runner._try_capture = capture
            shapes = [DecodeShape(1, 1), DecodeShape(2, 1)]
            if limit < 2:
                with self.assertRaisesRegex(SnowLLMError, 'incomplete'):
                    runner.capture(shapes, require_targets=True)
            else:
                self.assertEqual(runner.capture(shapes, require_targets=True), [1, 2])
                self.assertEqual(set(runner.graphs), {(1, 1), (2, 1)})
                self.assertTrue(runner.budget.full)

    def test_unplanned_verification_and_context_tail_run_eager(self):
        from snowllm.engine.paged import PagedRuntime
        from snowllm.engine.speculative.mtp import MtpDecoder
        from snowllm.engine.graphs import GraphCase

        for count, depth, width in ((1, 3, 1), (2, 8, 9)):
            runner = object.__new__(Runner)
            runner._init_graphs()
            runner.runtime = object.__new__(PagedRuntime)
            runner.inputs = runner.history_inputs = runner.linear_heads = None
            runner.max_num_seqs = count
            runner._arm = runner._report = lambda: None
            runner.n_eager_forwards = runner.n_draft_eager = 0
            runner._try_capture = Mock(return_value=(object(), object()))
            runner._forward_eager = Mock(return_value='eager')

            def cases(shape):
                yield GraphCase((shape.B, shape.T), 'target', None, None)

            runner._graph_cases = cases
            decoder = object.__new__(MtpDecoder)
            decoder.num_spec, decoder.adaptive = depth, False
            runner.capture(runner.capture_shapes(decoder, reserve=False), require_targets=True)
            batch = SimpleNamespace(batch_size=count, input_ids=SimpleNamespace(numel=lambda: count * width),
                                    is_prefill=False, roll_forward=False)
            self.assertEqual(runner.forward(batch), 'eager')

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
