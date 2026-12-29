# SPDX-License-Identifier: Apache-2.0
from contextlib import ExitStack, nullcontext
import gc
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import ops, tensor as st
from snowllm.engine.runner import Runner
from snowllm._platform import DeviceMemory
from snowllm.checkpoint import loader
from snowllm.checkpoint.weight_pool import WEIGHT_ALIGN
from snowllm.cli import _start_with_placement_retry
from snowllm.engine import Engine
from snowllm.engine.resources import ActivationProbe, plan_activations
from snowllm.engine.startup import StartupLayout, StartupStorage, reserve_startup
from snowllm.errors import CapacityError
from snowllm.memory_report import MemoryReport
from snowllm.models import placement
from snowllm.ops.trace import ALIGN, PlanMismatch
from snowllm.workspace import SharedWorkspace
from test_context_runtime import TinyRunner, model

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class PlannedRunner(TinyRunner):
    act_bytes_for = Runner.act_bytes_for

    def _setup_resources(self):
        super()._setup_resources()
        self.arena = ops.Arena()
        self.decode_rows = self.max_num_seqs
        self.resources.outputs = self.resources.add(lambda slabs, rows: slabs.take(3*rows).span())
        self.resources.prepare = self.resources.outputs.allocate
        self.resources.output_bytes = self.resources.outputs.bytes_for

    def _plan_activations(self, rows, allocation):
        self.model.traces.append((rows, ops.drying() is not None))
        plan_activations(self.arena, allocation.groups)

    def _activation_cases(self, chunk, decode):
        yield ActivationProbe(('test',), chunk, lambda: self.arena.new(chunk), lifetimes='uses')


class UnifiedStartupTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch('snowllm.engine.Runner', PlannedRunner))
        stack.enter_context(patch.object(st.cuda, 'memset'))
        self.shared = SharedWorkspace('gpu')
        stack.enter_context(self.shared.scope())
        self.kv = loader._with_activation_layouts(dict(
            ctx=128, chunk=16, slots=2, memory_auto=True, host_offload_allowed=True,
            util=1.))
        self.scratch = 128
        self.builds, self.traces = [], []
        self.dmap = placement.DeviceMap(frozenset(), {})

    def build(self, dmap):
        dry = ops.drying() is not None
        self.builds.append(dry)
        target = model(64)
        target.traces = self.traces
        with placement.place(dmap, 'dense', 0):
            target.weight = ops.empty_bytes(63)
            target.view = target.weight[7:]
        target.bias = ops.empty_bytes(19)
        scratch = ops.empty_bytes(self.scratch)
        if not dry:
            target.scratch_ptr = scratch.data_ptr()
        return target

    def start(self, target):
        return Engine(target, max_model_len=128, max_num_seqs=2, prefill_chunk=16, enforce_eager=True)

    def load(self):
        return loader._place_model(self.build, {}, self.kv, 'auto', None, 0, 'all', None)

    def test_one_model_allocation_and_one_shared_workspace(self):
        before, count = st.cuda.memory_allocated(), st.cuda.allocation_count()
        layouts = []

        def load():
            target = self.load()
            layouts.append(target._startup_storage.layout)
            return target

        report = MemoryReport()
        with patch('snowllm.memory_report.current', return_value=report):
            target, engine = _start_with_placement_retry(load, self.start, self.kv)
        runner = engine.runner
        layout, = layouts
        self.assertEqual(self.builds, [True, False])
        self.assertEqual(self.traces, [(16, True)])
        self.assertFalse(hasattr(target, '_startup_storage'))
        self.assertFalse(hasattr(target, '_activation_layout'))
        self.assertEqual(st.cuda.allocation_count() - count, 2)
        self.assertEqual(st.cuda.memory_allocated() - before, layout.total)
        self.assertEqual(target._startup_padding, layout.padding)
        self.assertEqual(layout.weights, ALIGN + 19)
        self.assertEqual(report.values['startup_bytes'], layout.size)
        self.assertEqual(report.values['total'], layout.total)
        self.assertEqual(report.values['static_outputs'], runner.resources.outputs.value.nbytes)
        report.ready(runner=runner, weights=target.device_map.device_bytes + sum(target._weight_padding.values()),
                     host_weights=0, workspace=runner.act_bytes, snapshot_count=runner.prefix_slots,
                     device_used=st.cuda.memory_allocated())
        self.assertEqual(report.values['total'], layout.total)
        self.assertEqual(layout.scratch, self.scratch)
        self.assertTrue(layout.borrow_tail)
        base = target.weight.data_ptr()
        self.assertEqual(target.view.data_ptr(), base + 7)
        self.assertEqual(target.bias.data_ptr(), base + ALIGN)
        self.assertEqual(target.scratch_ptr, base + layout.scratch_offset)
        self.assertIs(runner.arena.buf, self.shared.buffer)
        self.assertFalse(base <= self.shared.buffer.data_ptr() < base + layout.size)
        self.assertTrue(runner.arena.planner.begin(('test',)))
        self.assertEqual(runner.arena.new(8).data_ptr(), self.shared.buffer.data_ptr())
        runner.arena.end_plan()
        cache = runner.resources.cache.value
        self.assertCountEqual(layout.sizes, (runner.resources.outputs.value.nbytes,
                                            cache.nbytes, engine.sampler.uniforms.nbytes))
        self.assertEqual(engine.blocks.total, layout.units)
        self.assertEqual(cache.nbytes, 128)
        spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in
                       (target.weight, target.bias, runner.resources.outputs.value,
                        cache, engine.sampler.uniforms))
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end, start)
        self.assertLessEqual(spans[-1][1], base + layout.size)
        runner.resources.close()
        del cache, target, engine, runner
        gc.collect()
        self.assertEqual(st.cuda.memory_allocated(), before)

    def test_host_retry_reuses_both_traces_and_rebinds_storage(self):
        from snowllm.ops._common import capture_host_mappings, release_unused_host_mappings, _host_buffer_size
        from snowllm.checkpoint import weight_pool
        sizes = []

        def reserve(layout):
            sizes.append(layout.weights)
            if len(sizes) == 1:
                raise CapacityError('simulated pressure before weight reads', gpu_shortfall=1)
            return StartupStorage(layout)

        report = MemoryReport()
        with (capture_host_mappings() as owned,
              patch.object(weight_pool, 'plan_weights', wraps=weight_pool.plan_weights) as trace,
              patch.object(placement, 'auto_budget', return_value=1 << 24),
              patch('snowllm.memory_report.current', return_value=report),
              patch('snowllm.engine.startup.StartupStorage', side_effect=reserve)):
            target, engine = _start_with_placement_retry(self.load, self.start, self.kv)
            self.assertEqual(trace.call_count, 1)
        self.assertEqual(self.builds, [True, False])
        self.assertEqual(self.traces, [(16, True)])
        self.assertEqual(sizes, [ALIGN + 19, 19])
        self.assertEqual(report.values['weights'], 19)
        self.assertEqual(report.values['host_weights'], 63)
        self.assertEqual(target.device_map.host_bytes, 63)
        self.assertTrue(ops.host_mapped(target.weight))
        self.assertIs(target.view.untyped_storage(), target.weight.untyped_storage())
        self.assertFalse(ops.host_mapped(target.bias))
        self.assertEqual(sum(item[3] for item in owned), _host_buffer_size(63))
        engine.runner.resources.close()
        del engine, target, trace
        gc.collect()
        release_unused_host_mappings(owned)
        self.assertFalse(owned)

    def test_host_candidate_reuses_trace_even_with_unused_disk_limit(self):
        from snowllm.checkpoint import weight_pool
        from snowllm.ops._common import _host_buffer_size
        kv = dict(self.kv, minimum_host_savings=1, max_disk_bytes=1 << 20)
        cfg = dict(num_experts_per_tok=2)
        with (patch.object(placement, 'auto_budget', return_value=1 << 24),
              patch.object(weight_pool, 'plan_weights', wraps=weight_pool.plan_weights) as trace,
              patch.object(loader, '_load_placed') as final):
            loader._place_model(self.build, cfg, kv, 'auto', None, 0, 'all', None)
        self.assertEqual(trace.call_count, 1)
        self.assertEqual(self.builds, [True])
        self.assertEqual(self.traces, [(16, True)])
        self.assertIsNone(final.call_args.kwargs['disk_target'])
        plan = final.call_args.kwargs['planned']
        self.assertEqual((plan.device, plan.host, plan.mapped), (19, _host_buffer_size(63), _host_buffer_size(63)))
        self.assertEqual(plan.startup.weights, 19)

    def test_repacking_shortfall_increases_host_target_without_reading_weights(self):
        sizes = {'dense': 2048}
        by = {'dense': {0: 1024, 1: 1024}}
        targets = []

        def project(dmap):
            targets.append(dmap.host_bytes)
            return int(dmap.host_bytes == 1024), 0

        with patch.object(placement, 'auto_budget', return_value=1 << 22):
            dmap, disk, _ = loader._memory_device_map(
                {}, self.kv, self.fail, sizes, by, 2048,
                initial=Mock(need=1024), project=project)
        self.assertIsNone(disk)
        self.assertEqual(targets, [1024, 2048])
        self.assertEqual(dmap.host_bytes, 2048)

    def test_host_retry_does_not_reaccept_a_layout_below_the_floor(self):
        with (patch.object(placement, 'auto_budget', return_value=1024),
              self.assertRaises(CapacityError)):
            loader._memory_device_map({}, dict(self.kv, minimum_host_savings=2048), self.fail,
                                      {'dense': 2048}, {'dense': {0: 1024, 1: 1024}}, 2048,
                                      initial=Mock(need=0), project=lambda dm: (0, 0))

    def test_projected_budget_and_report_are_independent_of_previous_selection(self):
        from snowllm.ops._common import _host_buffer_size
        report = MemoryReport()
        host = placement.DeviceMap(frozenset({'dense'}), {'dense': 63})
        with (patch('snowllm.memory_report.current', return_value=report),
              patch.object(placement, 'auto_budget', return_value=1 << 24)):
            plan = loader._plan_load(lambda: self.build(self.dmap), {}, self.kv, True)
            first = report.values.copy()
            with patch.object(ops, 'dry_load', side_effect=AssertionError('weight plan re-traced')):
                on_host = plan.project(host, self.kv, True)
                self.assertEqual(on_host.host, _host_buffer_size(63))
                self.assertEqual(report.values['host_weights'], 63)
                empty = on_host.project(self.dmap, self.kv, True)
                self.assertEqual(report.values['weights'], first['weights'])
                self.assertEqual(report.values['host_weights'], 0)
                self.assertEqual(empty.startup.load_peak, plan.startup.load_peak)
                self.assertEqual(empty.startup.runtime_peak, plan.startup.runtime_peak)
                capacity = on_host.startup.runtime_peak
                memory = DeviceMemory.from_info(capacity - 17, capacity * 2)
                with patch('snowllm.engine.gpu_memory_snapshot', return_value=memory):
                    pressured = plan.project(host, self.kv, True)
                self.assertEqual(pressured.need, 17)
                self.assertEqual(report.values['runtime_room'], capacity - 17)
        self.assertEqual(self.builds, [True])
        self.assertEqual(self.traces, [(16, True)])

    def test_cached_activation_layout_rebinds_to_independent_runners(self):
        count = st.cuda.allocation_count()
        first, left = _start_with_placement_retry(self.load, self.start, self.kv)
        self.addCleanup(left.runner.resources.close)
        second, right = _start_with_placement_retry(self.load, self.start, self.kv)
        self.addCleanup(right.runner.resources.close)
        self.assertEqual(st.cuda.allocation_count() - count, 3)
        self.assertIs(left.runner.arena.buf, right.runner.arena.buf)
        self.assertEqual(self.traces, [(16, True)])
        self.assertIsNone(self.kv['_activation_layouts'][False].buffer)
        self.assertIs(left.runner.arena.planner.plans[('test',)], right.runner.arena.planner.plans[('test',)])
        self.assertNotEqual(first.scratch_ptr, second.scratch_ptr)
        self.assertNotEqual(left.runner.resources.cache.value.data_ptr(), right.runner.resources.cache.value.data_ptr())
        for engine, target in ((right, second), (left, first)):
            arena = engine.runner.arena
            self.assertTrue(arena.planner.begin(('test',)))
            self.assertEqual(arena.new(16).data_ptr(), self.shared.buffer.data_ptr())
            arena.end_plan()
        left.runner.resources.close()
        self.assertIs(right.runner.arena.buf, self.shared.buffer)
        right.runner.resources.close()
        self.assertIsNone(self.shared.buffer)

    def test_large_load_scratch_is_released_before_inference(self):
        self.scratch = 8192
        before = st.cuda.memory_allocated()
        report = MemoryReport()
        with patch('snowllm.memory_report.current', return_value=report):
            target, engine = _start_with_placement_retry(self.load, self.start, self.kv)
        self.addCleanup(engine.runner.resources.close)
        self.assertLess(self.shared.nbytes, self.scratch)
        self.assertEqual(report.values['load_peak'], report.values['startup_bytes'] + self.scratch + self.shared.nbytes)
        self.assertEqual(report.values['runtime_peak'], report.values['total'])
        self.assertEqual(report.values['workspace_alloc_bytes'], self.shared.nbytes)
        self.assertEqual(st.cuda.memory_allocated() - before, report.values['total'])
        self.assertEqual(report.values['total'], report.values['startup_bytes'] + self.shared.nbytes)

    def test_residency_failure_stops_before_reading_weights(self):
        from snowllm import device_alloc
        self.scratch = 8192
        failure = device_alloc.ResidencyError('hip status 719')
        with (patch.object(device_alloc, 'ensure_resident', side_effect=failure) as probe,
              self.assertRaisesRegex(device_alloc.ResidencyError, '719')):
            _start_with_placement_retry(self.load, self.start, self.kv)
        self.assertEqual(self.builds, [True])
        probe.assert_called_once()
        self.assertEqual(probe.call_args.args[1].nbytes, self.scratch)

    def test_activations_and_model_are_resident_before_any_weight_read(self):
        original = self.build
        with patch('snowllm.device_alloc.ensure_resident') as probe:
            def build(dmap):
                if ops.drying() is None:
                    probe.assert_called_once()
                    self.assertIsNotNone(self.shared.buffer)
                    self.assertIs(probe.call_args.args[-1], self.shared.buffer)
                return original(dmap)
            self.build = build
            target, engine = _start_with_placement_retry(self.load, self.start, self.kv)
        self.addCleanup(engine.runner.resources.close)
        probe.assert_called_once()
        self.assertEqual(probe.call_args.args[0].data_ptr(), target.weight.data_ptr())
        self.assertIsNone(probe.call_args.args[1])
        self.assertEqual(probe.call_args.kwargs['stage'], 'before weight loading')
        self.assertIs(engine.runner.arena.buf, self.shared.buffer)

    def test_shared_growth_retry_reads_once_and_keeps_the_selected_plan(self):
        from snowllm.ops._common import capture_host_mappings, release_unused_host_mappings
        reserve = self.shared.reserve
        attempts = []

        def fail_once(size, allocate, *, validate):
            if self.shared.buffer is None:
                attempts.append(size)
                if len(attempts) == 1:
                    raise CapacityError('shared arena denied', gpu_shortfall=1)
            return reserve(size, allocate, validate=validate)

        with (capture_host_mappings() as owned, patch.object(self.shared, 'reserve', fail_once),
              patch.object(placement, 'auto_budget', return_value=1 << 24)):
            target, engine = _start_with_placement_retry(self.load, self.start, self.kv)
        self.assertEqual(attempts, [self.shared.nbytes] * 2)
        self.assertEqual(self.builds, [True, False])
        self.assertEqual(self.traces, [(16, True)])
        self.assertEqual(target.device_map.host_bytes, 63)
        self.assertTrue(ops.host_mapped(target.weight))
        self.assertIs(engine.runner.arena.buf, self.shared.buffer)
        engine.runner.resources.close()
        del engine, target
        gc.collect()
        release_unused_host_mappings(owned)
        self.assertFalse(owned)

    def test_startup_workspace_cannot_silently_grow_after_reading_weights(self):
        target = self.load()
        runner = object.__new__(Runner)
        runner.model, runner.arena, runner.shared_workspace = target, ops.Arena(), self.shared
        original = self.shared.buffer
        with self.assertRaisesRegex(PlanMismatch, 'activation workspace needs'):
            runner._freeze_arena(self.shared.nbytes + 1)
        self.assertIs(self.shared.buffer, original)
        self.shared.release_unused()

    def test_shared_workspace_failure_precedes_checkpoint_reads(self):
        with (patch.object(self.shared, 'reserve', side_effect=CapacityError('no workspace')),
              self.assertRaisesRegex(CapacityError, 'no workspace')):
            _start_with_placement_retry(self.load, self.start, self.kv)
        self.assertEqual(self.builds, [True])
        self.assertIsNone(self.shared.buffer)

    def test_capacity_failure_after_weight_loading_starts_never_reopens_checkpoint(self):
        original = self.build
        for during in (True, False):
            self.builds.clear()
            def build(dmap):
                target = original(dmap)
                if during and ops.drying() is None:
                    raise CapacityError('during load', gpu_shortfall=1)
                return target
            self.build = build
            start = Mock(side_effect=CapacityError('after load', gpu_shortfall=1))
            with (self.subTest(during=during), patch.object(placement, 'auto_budget', return_value=1 << 24),
                  patch.object(placement.LoadPlacement, 'next_target', side_effect=AssertionError('reloaded')),
                  self.assertRaisesRegex(CapacityError, 'during load' if during else 'after load')):
                _start_with_placement_retry(self.load, start, self.kv)
            self.assertEqual(self.builds, [True, False])
            self.assertEqual(start.call_count, int(not during))
            self.assertNotIn('minimum_host_savings', self.kv)
            self.shared.release_unused()

    def test_failed_residency_never_rebinds_an_existing_model_to_a_larger_buffer(self):
        from snowllm import device_alloc

        _, engine = _start_with_placement_retry(self.load, self.start, self.kv)
        self.addCleanup(engine.runner.resources.close)
        arena = engine.runner.arena
        original, generation = arena.buf, self.shared.generation
        size = original.nbytes + 4096
        layout = StartupLayout(256, 0, size, 1, 0, (), size, shared_bytes=original.nbytes)
        storage = StartupStorage(layout)
        for stage, grow in (
            ('before weight loading', lambda: storage.weight_scratch(self.shared)),
            ('during activation workspace setup', lambda: engine.runner._freeze_arena(size)),
        ):
            with (self.subTest(stage=stage),
                  patch.object(device_alloc, 'ensure_resident',
                               side_effect=device_alloc.ResidencyError('HIP status 719')) as probe,
                  self.assertRaises(device_alloc.ResidencyError)):
                grow()
            probe.assert_called_once()
            self.assertEqual(probe.call_args.kwargs['stage'], stage)
            self.assertGreater(probe.call_args.args[-1].nbytes, original.nbytes)
            self.assertIs(self.shared.buffer, original)
            self.assertEqual(self.shared.generation, generation)
            self.assertIs(arena.buf, original)
            self.assertIs(arena.planner.buf, original)

    def test_draft_scratch_reserved_before_target_and_reuses_packing_storage(self):
        engine = object.__new__(Engine)
        for size in (512, 2048, 8192):
            with self.subTest(size=size):
                layout = StartupLayout(256, 256, 1024, 1, 0, (), 0, draft_scratch=size)
                storage = StartupStorage(layout)
                with patch('snowllm.device_alloc.ensure_resident') as probe:
                    storage.weight_scratch(self.shared)
                probe.assert_called_once()
                arena = SimpleNamespace(buf=self.shared.buffer)
                engine.runner = SimpleNamespace(model=SimpleNamespace(_startup_storage=storage),
                                                arena=arena, arena_zero=True)
                weights = SimpleNamespace(scratch_bytes=size, materialize=Mock(return_value=nullcontext()))
                count = st.cuda.allocation_count()
                with (st.core.device_storage(storage.provide),
                      patch.object(st.Tensor, 'zero_') as clear, engine._draft_weights(weights)):
                    workspace = weights.materialize.call_args.kwargs['workspace']
                    reserved = probe.call_args.args[1] if layout.draft_extra else arena.buf
                    self.assertEqual(workspace.data_ptr(), reserved.data_ptr())
                    self.assertEqual(workspace.nbytes, size)
                self.assertEqual(st.cuda.allocation_count(), count)
                self.assertEqual(clear.call_count, int(not layout.draft_extra))
                self.assertIsNone(storage.draft_workspace)

    def test_oversize_packing_region_serves_target_and_draft_in_sequence(self):
        layout = StartupLayout(256, 0, 1024, 1, 0, (), 4096, draft_scratch=2048)
        storage = StartupStorage(layout)
        target = storage.weight_scratch(self.shared)
        self.assertEqual(target.data_ptr(), storage.draft_workspace.data_ptr())
        self.assertEqual(layout.load_peak, layout.size + 1024 + 4096)
        self.assertEqual(layout.runtime_peak, layout.load_peak)

    def test_load_scratch_can_reserve_or_reuse_the_shared_workspace(self):
        for workspace, growth in ((8192, 8192), (2048, 0)):
            with self.subTest(workspace=workspace):
                layout = StartupLayout(64, 0, workspace, 1, 0, (32,), 4096,
                                       shared_bytes=self.shared.nbytes)
                block = StartupStorage(layout)
                count = st.cuda.allocation_count()
                scratch = block.weight_scratch(self.shared)
                self.assertEqual(st.cuda.allocation_count() - count, int(bool(growth)))
                self.assertEqual(scratch.data_ptr(), self.shared.buffer.data_ptr())
                self.assertEqual(scratch.nbytes, layout.scratch)
                self.assertEqual(layout.load_peak, layout.size + growth)
                self.assertEqual(layout.runtime_peak, layout.size + growth)

    def test_tight_load_room_rejects_plan_instead_of_deferring_workspace(self):
        layout = StartupLayout(4096, 0, 8192, 1, 0, (), 2048)
        self.assertEqual((layout.load_peak, layout.runtime_peak), (12288, 12288))
        with self.assertRaises(CapacityError) as err:
            reserve_startup(layout, 6144, host_change=0, util=1.)
        self.assertEqual(err.exception.gpu_shortfall, 6144)
        with (patch('snowllm._platform.gpu_memory_snapshot', return_value=DeviceMemory.from_info(2048, 12288)),
              self.assertRaises(CapacityError) as err):
            reserve_startup(layout, 12288, host_change=0, util=1.)
        self.assertEqual(err.exception.gpu_shortfall, 6144)

    def test_second_model_needs_only_its_private_storage_when_the_arena_fits(self):
        first, engine = _start_with_placement_retry(self.load, self.start, self.kv)
        self.addCleanup(engine.runner.resources.close)
        build = lambda: self.build(self.dmap)
        size = loader._plan_load(build, {}, self.kv, True).startup.size
        for delta in (0, -1):
            memory = DeviceMemory.from_info(size + delta, 4 * size)
            report = MemoryReport()
            with (self.subTest(delta=delta), patch('snowllm.engine.gpu_memory_snapshot', return_value=memory),
                  patch('snowllm.memory_report.current', return_value=report)):
                plan = loader._plan_load(build, {}, self.kv, True)
                self.assertEqual(plan.need, -delta)
                self.assertEqual(plan.startup.growth, 0)
                self.assertEqual(plan.startup.runtime_peak, size)
                self.assertEqual(report.values['runtime_peak'], size)
                self.assertEqual(report.values['runtime_room'], size + delta)
                self.assertEqual(report.values['workspace_alloc_bytes'], 0)
                self.assertIs(engine.runner.arena.buf, self.shared.buffer)

    def test_denied_model_buffer_advances_one_disk_slot_before_loading(self):
        self.kv['max_disk_bytes'] = 132
        cfg = {'num_experts_per_tok': 2}
        reservations = []

        def allocate(layout):
            reservations.append(layout.size)
            if len(reservations) == 1:
                error = st.OutOfMemoryError('hipMalloc failed')
                error.requested_device_bytes = layout.size
                raise error
            return StartupStorage(layout)

        def load():
            plan = loader._plan_load(lambda: self.build(self.dmap), cfg, self.kv, True)
            plan.disk = self.kv.get('minimum_disk_savings', 128)
            return loader._load_placed(self.build, cfg, self.kv, self.dmap, 'auto', planned=plan)

        with patch('snowllm.engine.startup.StartupStorage', side_effect=allocate):
            _, engine = _start_with_placement_retry(load, self.start, self.kv)
        self.addCleanup(engine.runner.resources.close)
        self.assertEqual(self.kv['minimum_disk_savings'], 129)
        self.assertEqual(self.builds, [True, True, False])
        self.assertEqual(self.traces, [(16, True)])
        self.assertEqual(len(reservations), 2)

    def test_driver_growth_reduces_room_without_changing_tensor_size(self):
        self.kv['driver_costs'] = (50, 30)

        def build():
            target = self.build(self.dmap)
            target.moe_offload_plan = SimpleNamespace(active=disk, host_staging_bytes=int(disk),
                                                     disk_saved_bytes=int(disk))
            return target

        def auxiliary(r, kv, **kwargs):
            kv['aux_mapped_peak'] = 1
            return 0

        with patch('snowllm.engine.capacity.auxiliary_bytes', side_effect=auxiliary):
            disk = False
            size = loader._plan_load(build, {}, self.kv, True).startup.total
            memory = DeviceMemory.from_info(size + 40, 2 * size)
            for disk, cost in ((False, 50), (True, 80)):
                report = MemoryReport()
                with (self.subTest(disk=disk), patch('snowllm.memory_report.current', return_value=report),
                      patch('snowllm.engine.gpu_memory_snapshot', return_value=memory)):
                    plan = loader._plan_load(build, {}, self.kv, True)
                    self.assertEqual(plan.need, cost - 40)
                    self.assertEqual(report.values['startup_driver_bytes'], cost)
                    self.assertEqual(report.values['total'], size)
                    self.assertEqual(report.values['load_room'], size + 40 - (cost if disk else 0))
        self.assertEqual(self.traces, [(16, True), (16, True)])

    def test_optional_device_ple_budget_and_fallback(self):
        from snowllm.memory_report import reconcile_device_ple
        size = 160003584 * 72

        class TableRunner(PlannedRunner):
            def _setup_resources(self):
                super()._setup_resources()
                if getattr(self.model, '_device_ple_enabled', True):
                    self.device_ple = SimpleNamespace(table_bytes=size, resident_bytes=0)

        def build():
            target = self.build(self.dmap)
            target.ple_table = object()
            return target

        report = MemoryReport()
        with (patch('snowllm.engine.Runner', TableRunner),
              patch('snowllm.memory_report.current', return_value=report),
              patch('snowllm.engine.gpu_memory_snapshot', return_value=DeviceMemory.from_info(2 * size, 2 * size))):
            plan = loader._plan_load(build, {}, self.kv, True)
            self.assertTrue(plan.device_ple)
            self.assertEqual(plan.runtime_spec.external, size)
            self.assertEqual(report.values['total'], plan.startup.total + size)
            self.assertEqual(report.values['vision_external_bytes'], 0)
            runner = SimpleNamespace(device_ple=SimpleNamespace(resident_bytes=0))
            reconcile_device_ple(report.values, runner)
            self.assertEqual(report.values['total'], plan.startup.total)
            runner.device_ple.resident_bytes = size
            reconcile_device_ple(report.values, runner)
            self.assertEqual(report.values['total'], plan.startup.total + size)
            free = max(plan.startup.runtime_peak, plan.startup.load_peak)
            pressure = DeviceMemory.from_info(free, 2 * size)
            with patch('snowllm.engine.gpu_memory_snapshot', return_value=pressure):
                reduced = loader._plan_load(build, {}, self.kv, True)
            self.assertFalse(reduced.device_ple)
            self.assertEqual(reduced.need, 0)
            self.assertEqual(reduced.runtime_spec.external, 0)
            self.assertNotIn('device_ple_bytes', report.values)
            self.assertEqual(report.values['total'], plan.startup.total)
            self.assertEqual(reduced.startup.size, plan.startup.size)
            model = loader._load_placed(lambda dmap: build(), {}, self.kv, self.dmap, 'auto', planned=reduced)
            self.assertFalse(model._device_ple_enabled)

    def test_inner_graph_plan_does_not_own_outer_block_table_views(self):
        with ops.dry_load() as parent:
            table = ops.empty_bytes(409600)
            with ops.dry_load() as child:
                rows = table[:64]
                extra = ops.empty_bytes(48)
                self.assertEqual(rows.untyped_storage().nbytes(), table.nbytes)
                self.assertEqual(child.device_sizes(parent=parent), (extra.nbytes,))

    def test_optional_checkpoints_yield_to_measured_pressure(self):
        base = StartupLayout(63, 0, 0, 1, 1, (64,), 128)
        large = StartupLayout(63, 0, 0, 1, 2, (64, 4096), 128, minimum=base)
        self.assertEqual(base.scratch_offset, ALIGN)
        count = st.cuda.allocation_count()
        total = 4 * large.size
        with patch('snowllm._platform.gpu_memory_snapshot', side_effect=[
                DeviceMemory.from_info(free, total) for free in (total // 2 - 1, total, total - base.size)]):
            storage = reserve_startup(large, total // 2, host_change=0, util=.5)
        self.assertIs(storage.layout, base)
        self.assertEqual(st.cuda.allocation_count() - count, 2)

    def test_unplanned_weight_cannot_escape_reserved_buffer(self):
        plan = loader._plan_load(lambda: self.build(self.dmap), {}, self.kv, True)
        block = StartupStorage(plan.startup)
        buffer = block.region(0, plan.startup.weights)
        with self.assertRaisesRegex(PlanMismatch, 'unplanned GPU weight'):
            with plan.weights.materialize(buffer=buffer):
                ops.empty_bytes(321)

    def test_budget_rejected_before_materialization_releases_storage(self):
        self.kv['util'] = .5
        before, count = st.cuda.memory_allocated(), st.cuda.allocation_count()
        plan = loader._plan_load(lambda: self.build(self.dmap), {}, self.kv, True)
        self.assertEqual(plan.need, 0)
        peak = plan.startup.load_peak
        total = 4 * peak
        # Before the model allocation all regions are pending. Afterwards
        # only growth of the shared workspace and packing buffer is pending.
        after = 2 * peak + plan.startup.load_extra - 1
        for allocations, info in ((0, [(3*peak-1, total)]), (1, [(total, total), (after, total)])):
            with (self.subTest(allocations=allocations), patch('snowllm._platform.gpu_mem_info', return_value=info[0]),
                  patch('snowllm._platform.gpu_memory_snapshot', side_effect=[DeviceMemory.from_info(*i) for i in info[1:]])):
                with self.assertRaises(CapacityError) as error:
                    loader._load_placed(self.build, {}, self.kv, self.dmap, 'auto', planned=plan)
                self.assertEqual(error.exception.gpu_shortfall, 1)
                self.assertEqual(self.builds, [True])
                self.assertIsNone(plan.activation_layout.buffer)
                gc.collect()
                self.assertEqual(st.cuda.memory_allocated(), before)
                self.assertEqual(st.cuda.allocation_count() - count, allocations)

    def test_uma_full_utilization_still_rejects_pending_mapping_overage(self):
        layout = StartupLayout(512, 0, 0, 1, 0, (), 0)
        memory = DeviceMemory(1024, 512, 0, 800, 700, mapped=188)
        self.assertEqual(memory.legacy_info(1024, host_change=101), (0, 1024))
        with patch('snowllm._platform.gpu_memory_snapshot', return_value=memory):
            with self.assertRaises(CapacityError) as error:
                reserve_startup(layout, 1024, host_change=101, util=1.)
        self.assertEqual(error.exception.gpu_shortfall, 1)

    def test_slots_are_private_and_views_keep_a_region_live(self):
        layout = StartupLayout(weights=63, draft=77, workspace=128, units=4,
                               snapshots=0, sizes=(19, 19), scratch=256)
        self.assertEqual(layout.draft_offset, WEIGHT_ALIGN)
        self.assertEqual(layout.scratch_offset, ALIGN)
        self.assertEqual(layout.size, layout.weights + layout.draft
                         + sum(layout.sizes) + layout.padding)
        first, second = StartupStorage(layout), StartupStorage(layout)
        with st.core.device_storage(first.provide):
            a = st.empty(19, dtype=st.uint8, device='cuda')
            view = a[3:]
            del a
            b = st.empty(19, dtype=st.uint8, device='cuda')
            self.assertNotEqual(view.data_ptr() - 3, b.data_ptr())
            self.assertIsNone(first.provide(19, b.device))
            self.assertEqual(len(second.slots[19]), 2)
            self.assertEqual(len(layout.slots[19]), 2)
            address = view.data_ptr() - 3
            del view
            c = st.empty(19, dtype=st.uint8, device='cuda')
            self.assertEqual(c.data_ptr(), address)
        self.assertEqual(c.untyped_storage().nbytes(), 19)
        self.assertNotEqual(first.buffer.data_ptr(), second.buffer.data_ptr())
        with self.assertRaises(PlanMismatch):
            second.region(layout.size - 1, 2)
