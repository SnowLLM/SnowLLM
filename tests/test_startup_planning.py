# SPDX-License-Identifier: Apache-2.0
import gc
import unittest
from unittest.mock import patch

from snowllm import tensor as st

from snowllm import ops, snow
from snowllm._platform import pinned_tensor_bytes
from snowllm.checkpoint import loader
from snowllm.engine.block_manager import Staging, TableMirror
from snowllm.engine.host_io import MappedBuffer, _mapped_hosts, host_view, pinned_tensor
from snowllm.memory_report import MemoryReport
from snowllm.models import placement
from snowllm.ops._common import DryLoad, _host_buffer_size

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class DryLoadTests(unittest.TestCase):
    def test_factory_inference_never_reserves_weight_scratch(self):
        from snowllm.checkpoint.weight_pool import plan_weights

        def build():
            return (snow.arange(64, dtype=st.int32, device='cuda'),
                    snow.full((16,), 1., device='cuda'))

        with ops.dry_load() as dry:
            snow.full((8,), 1, device='cpu')
            self.assertEqual(dry.peak_device, 0)
            weights, plan = plan_weights(dry, build, unified=True)
            self.assertEqual(dry.peak_device, sum(t.nbytes for t in weights))
            self.assertEqual(plan.scratch_bytes, 0)

    def test_pinned_and_mapped_transfers_have_distinct_costs(self):
        with ops.dry_load() as dry:
            buf = MappedBuffer(st.int32)
            buf.reserve(64)
            host = host_view(buf.device[8:])
            self.assertIs(host.untyped_storage(), buf.host.untyped_storage())
            self.assertEqual(host.storage_offset(), 8)
            self.assertIs(host.cpu(), host)
            self.assertTrue(host.to('cpu', dtype=st.float32).is_meta)
            self.assertIs(snow.to_device(buf.device), buf.device)
            self.assertEqual(dry.peak_device, 0)
            del buf
            self.assertEqual(dry.host, 256)
            uploaded = snow.to_device(host)
            self.assertIsNot(uploaded, host)
            self.assertEqual(dry.device, 224)
            self.assertTrue(uploaded.cpu().is_meta)
            self.assertIsNone(host_view(uploaded))
            del host
            self.assertEqual(dry.host, 0)

    def test_direct_pinned_allocation_never_calls_hip_during_planning(self):
        with ops.dry_load() as dry, patch.object(st.cuda, 'malloc', side_effect=AssertionError):
            host = st.empty(32, dtype=st.float32, pin_memory=True)
            self.assertTrue(host.is_pinned() and host.is_cpu and host.is_meta)
            self.assertEqual(dry.pinned_host, pinned_tensor_bytes(128))
            self.assertEqual(dry.peak_device, 0)

    def test_strided_transfers_charge_only_the_dense_gpu_temporary(self):
        for direction in ('upload', 'download'):
            with self.subTest(direction=direction), ops.dry_load() as dry:
                host = st.empty(3, 4, dtype=st.float32, device='meta_cpu')
                gpu = st.empty(4, 3, dtype=st.bfloat16, device='cuda').T
                dst, src = (gpu, host) if direction == 'upload' else (host, gpu)
                dst.copy_(src)
                self.assertEqual(dry.device, gpu.nbytes)
                self.assertEqual(dry.peak_device, 2 * gpu.nbytes)

    def test_disk_load_charges_each_device_storage_once(self):
        with ops.dry_load() as dry:
            slab = ops.zero_bytes(4096)
            spill = ops.zero_bytes(512)
            host = dry.meta((128,), st.uint8, host=True)
            tmp = ops.empty_bytes(256)
            weight = ops.empty_bytes(64)
            view = tmp[1:]
            del tmp
            self.assertEqual(dry.device, slab.nbytes + spill.nbytes + 256 + weight.nbytes)
            self.assertEqual(dry.peak_device, dry.device)
            del view
            self.assertEqual(dry.device, slab.nbytes + spill.nbytes + weight.nbytes)
            self.assertEqual(dry.host, host.nbytes)

    def test_disk_packing_buffer_is_only_charged_in_staging(self):
        from types import SimpleNamespace
        from snowllm.ops import expert_cache

        specs = {0: (('kquant', 2), ('kquant', 2), ())}
        geo = SimpleNamespace(num_layers=1, moe_num_experts=4, moe_topk=2, moe_num_shared=1,
                              hidden=32, moe_inter=32)
        cache = SimpleNamespace(directories=['disk'], plan=lambda *args: 4096)
        with (ops.dry_load() as dry, patch.object(expert_cache, '_specs', return_value=specs),
              patch.object(expert_cache.moe, '_expert_sizes', return_value=((512, 0), 0)),
              patch.object(expert_cache.ExpertDiskCache, 'from_env', return_value=cache)):
            store = expert_cache.ExpertStore(None, geo, capacity=2)
            buffers = (store.host_packed, store.host_ids, store.host_map)
            self.assertEqual(store.host_packed.nbytes, 4096)
            self.assertEqual(store.host_staging_bytes, (48 << 20) + sum(
                pinned_tensor_bytes(t.nbytes) for t in buffers))
            self.assertEqual(dry.peak_host, 0)

    def assert_totals(self, dry):
        self.assertEqual(dry.device, sum(n for n, h in dry._live.values() if not h))
        self.assertEqual(dry.host, sum(n for n, h in dry._live.values() if h))
        self.assertEqual(dry.pinned_host, sum(
            _host_buffer_size(n) if dry._host_padding[tag] else pinned_tensor_bytes(n)
            for tag, (n, h) in dry._live.items() if h))
        self.assertEqual(dry.mapped_host_bytes, sum(
            _host_buffer_size(n) if dry._host_padding[tag] else pinned_tensor_bytes(n)
            for tag, (n, h) in dry._live.items() if h and tag in dry._placements))

    def test_aliases_reclassification_resize_and_release(self):
        dry = DryLoad()
        base = dry.meta((1024,), st.uint8)
        view = dry.note(base[128:256])
        self.assertEqual(dry.device, 1024)
        dry.placement = ('experts', 2)
        dry.note(view, host=True)
        self.assertEqual(dry.device, 0)
        self.assertEqual(dry.placed_bytes(), {('experts', 2): 1024})
        self.assert_totals(dry)
        base.untyped_storage().size = 2048
        dry.note(base)
        self.assertEqual(dry.host, 2048)
        self.assert_totals(dry)
        base.untyped_storage().size = 512
        dry.note(base)
        self.assertEqual(dry.peak_host, _host_buffer_size(2048))
        self.assert_totals(dry)
        del base
        gc.collect()
        self.assertEqual(dry.host, 512)
        del view
        gc.collect()
        self.assertEqual((dry.device, dry.host, dry.pinned_host, dry.mapped_host_bytes), (0, 0, 0, 0))
        self.assertEqual(dry.placed_bytes(), {})

    def test_peaks_and_repeated_notes_do_not_double_count(self):
        dry = DryLoad()
        a = dry.meta((64,), st.uint8)
        b = dry.meta((128,), st.uint8)
        for _ in range(10):
            dry.note(a)
        del b
        self.assertEqual(dry.peak_device, 192)
        self.assertEqual(dry.device, 64)
        dry.note(a, host=True)
        dry.note(a, host=True)
        self.assertEqual(dry.host, 64)
        self.assert_totals(dry)
        del a
        self.assertEqual(dry.peak_device, 192)
        self.assert_totals(dry)

    def test_staging_and_mapped_messages_never_pin_during_planning(self):
        mapped_before = dict(_mapped_hosts)
        with patch('snowllm.capacity.reserve_host', side_effect=AssertionError('real pin')), \
             patch('snowllm.engine.host_io.device_pointer', side_effect=AssertionError('real map')), \
             patch('snowllm.engine.host_io.ctypes.memmove', side_effect=AssertionError('real write')), \
             patch('snowllm.tensor.cuda.Event', side_effect=AssertionError('real event')), \
             ops.dry_load() as dry:
            stage = Staging(65540)
            ids, slots = stage(([42],), ([1],))
            self.assertIs(host_view(ids).untyped_storage(), stage.i64.host.untyped_storage())
            self.assertIs(host_view(slots).untyped_storage(), stage.i32.host.untyped_storage())
            table = TableMirror(2, 16)
            self.assertIs(host_view(table.dev).untyped_storage(), table.host.untyped_storage())
            extra = pinned_tensor((8,), st.int64)
            mapped = MappedBuffer(st.int32)
            mapped.reserve(32)
            mapped.write([1, 2, 3])
            self.assertEqual(dry.peak_device, 0)
            # On Windows each pinned allocation is charged in whole pages.
            allocations = (65540 * 8, 65540 * 4, 2 * 16 * 4, 64, 128)
            self.assertEqual(dry.host, sum(allocations))
            self.assertEqual(dry.pinned_host, sum(map(pinned_tensor_bytes, allocations)))
            self.assertEqual(mapped.device.untyped_storage()._cdata,
                             mapped.host.untyped_storage()._cdata)
            self.assertEqual(_mapped_hosts, mapped_before)
            self.assertTrue(extra.is_meta and extra.is_cpu and extra.is_pinned())
            self.assert_totals(dry)


class WeightCapacityTests(unittest.TestCase):
    def test_disk_plan_rechecks_slots_before_loading(self):
        from types import SimpleNamespace
        targets = []
        def build(dmap, *, offload):
            targets.append(offload)
            store = SimpleNamespace(host_staging_bytes=0, disk_weight_bytes=offload,
                                    disk_saved_bytes=offload)
            return SimpleNamespace(moe_offload_plan=store)
        def need(make, cfg, kv, budget):
            model = make()
            saved = model.moe_offload_plan.disk_saved_bytes
            staging = 12 if saved else 0
            return 40 + staging - (saved or 0)
        kv = dict(max_disk_bytes=100)
        with patch.object(loader, 'dry_need', side_effect=need), \
             patch.object(placement, 'auto_budget', return_value=0):
            _, target, _ = loader._memory_device_map({'num_experts_per_tok': 2}, kv, build, {}, {}, 0)
        self.assertEqual(target, 52)
        self.assertEqual([t for t in targets if t], [40, 40, 52, 52])

    def test_weight_shortage_skips_build_and_gives_relevant_advice(self):
        build = unittest.mock.Mock(side_effect=AssertionError('model rebuilt'))
        kv = dict(util=1., host_offload_allowed=True, draft_weight_bytes=20, host_taken=5)
        report = MemoryReport()
        with patch('snowllm._platform.gpu_mem_info', return_value=(70, 100)), \
             patch.object(placement, 'auto_budget', return_value=35), \
             patch('snowllm.memory_report.current', return_value=report):
            with self.assertRaisesRegex(RuntimeError, r'at least 20\.000 B more memory') as failure:
                loader._memory_device_map({}, kv, build, {'experts': 50}, {}, 100)
        self.assertFalse(build.called)
        self.assertEqual(report.weight_lower_bound, (120, 70, 30))
        message = str(failure.exception)
        self.assertNotIn('--max-model-len', message)
        self.assertIn('--max-host-mem', message)
        self.assertIn('KV cache and workspace not included', message)
        self.assertIn('at least 20.000 B more memory needed', '\n'.join(report.lines('failed')))

    def test_disk_offload_and_peak_scratch_do_not_cause_false_weight_rejection(self):
        with patch('snowllm._platform.gpu_mem_info', return_value=(100, 100)), \
             patch.object(placement, 'auto_budget', return_value=0):
            loader._check_weight_capacity(200, dict(max_disk_bytes=0), 0)
            loader._check_weight_capacity(100, dict(util=1., reserve=1000), 0)
            loader._check_weight_capacity(100, dict(util=1., draft_weight_bytes=0,
                                                   draft_resident=1000), 0)

    def test_host_eligibility_and_disabled_offload_are_respected(self):
        with patch('snowllm._platform.gpu_mem_info', return_value=(100, 100)), \
             patch.object(placement, 'auto_budget', return_value=100):
            for allowed, movable in ((True, 9), (False, 100)):
                with self.subTest(allowed=allowed, movable=movable), \
                     self.assertRaisesRegex(RuntimeError, 'weights alone'):
                    loader._check_weight_capacity(110, dict(util=1., host_offload_allowed=allowed), movable)
            loader._check_weight_capacity(110, dict(util=1., host_offload_allowed=True), 10)

    def test_host_padding_is_measured_without_an_extra_model_build(self):
        builds = []
        def build(dmap, offload=None):
            builds.append(dmap)
            with placement.place(dmap, 'experts', 0):
                return ops.empty_bytes(32)
        def need(build, cfg, kv, budget):
            with ops.dry_load():
                model = build()
                return 0 if ops.drying().host else 32
        with patch('snowllm._platform.gpu_mem_info', return_value=(1024, 1024)), \
             patch.object(placement, 'auto_budget', return_value=_host_buffer_size(32)), \
             patch.object(loader, 'dry_need', side_effect=need):
            result, _, _ = loader._memory_device_map({}, dict(util=1., host_offload_allowed=True),
                build, {'experts': 32}, {'experts': {0: 32}}, 32)
        self.assertEqual(result.host_bytes, 32)
        self.assertEqual(len(builds), 2)

    def test_workload_shortage_updates_the_report_without_searching_context(self):
        report = MemoryReport(values={'total': 150, 'room': 100})
        kv = dict(ctx=8192, util=1., host_offload_allowed=True)
        with patch('snowllm._platform.gpu_mem_info', return_value=(100, 100)), \
             patch.object(placement, 'auto_budget', return_value=50), \
             patch('snowllm.memory_report.current', return_value=report), \
             patch.object(loader, 'dry_need', side_effect=[20, 20]) as dry:
            with self.assertRaisesRegex(RuntimeError, '20 B'):
                loader._memory_device_map({}, kv, lambda: None,
                    {'experts': 100}, {'experts': {0: 100}}, 100)
        self.assertEqual(report.values['total'] - report.values['room'], 20)
        self.assertEqual([call.args[2]['ctx'] for call in dry.call_args_list], [8192, 8192])
        self.assertIsNone(report.suggestion)


class RemainingBudgetTests(unittest.TestCase):
    def test_shared_workspace_reserves_only_measured_driver_growth_in_each_phase(self):
        from types import SimpleNamespace
        from snowllm import engine
        from snowllm.workspace import SharedWorkspace

        runner = SimpleNamespace(max_prefill_tokens=128, minimum_bytes=lambda rows: 50,
                                 arena_bytes=300, act_bytes_for=lambda rows: 400)
        for disk, costs, load, runtime, workspace, need in (
                (True, (50, 30), 850, 1100, 200, 0),
                (True, (50, 30), 760, 1100, 0, 20),
                (False, (50, 30), 850, 980, 300, 20),
                (True, (0, 0), 800, 950, 300, 0)):
            store = SimpleNamespace(active=disk, host_staging_bytes=int(disk))
            model = SimpleNamespace(config={'max_position_embeddings': 1024}, moe_offload_plan=store)
            memory = SimpleNamespace(total=1100, allowance=unittest.mock.Mock(side_effect=[load, runtime]))
            plan = SimpleNamespace(weights=SimpleNamespace(scratch_bytes=200), workspace_bytes=0)
            kv = dict(ctx=512, slots=1, chunk=128, util=1., driver_costs=costs, aux_mapped_peak=1)
            with (self.subTest(disk=disk, costs=costs, load=load), SharedWorkspace('gpu').scope(),
                  patch.object(engine, 'gpu_memory_snapshot', return_value=memory),
                  patch.object(engine, 'Runner', return_value=runner),
                  patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0),
                  patch('snowllm.engine.capacity.record_memory') as report):
                got = engine.carve_out_need(model, {}, kv, 100, 500, load_peak=700, load_plan=plan)
                self.assertEqual(got, need)
                self.assertEqual(plan.workspace_bytes, workspace)
                self.assertEqual(plan.runtime_bytes, 450)
                self.assertEqual(report.call_args.kwargs['load_room'], load - (sum(costs) if disk else 0))
                self.assertEqual(report.call_args.kwargs['room'], runtime - (sum(costs) if disk else costs[0]))

    def test_loader_reuses_only_the_arena_and_counts_each_backing_once(self):
        from types import SimpleNamespace
        from snowllm import engine
        from snowllm.workspace import SharedWorkspace

        model = SimpleNamespace(config={'max_position_embeddings': 1024})
        runner = SimpleNamespace(max_prefill_tokens=128, minimum_bytes=lambda rows: 50,
                                 arena_bytes=300, act_bytes_for=lambda rows: 400)
        kv = dict(ctx=512, slots=1, chunk=128, util=1.)
        for load_room, shared_size, scratch, reserved, peak, runtime in (
                (900, 0, 200, 300, 800, 450),
                (750, 0, 200, 200, 700, 450),
                (900, 0, 350, 350, 850, 450),
                (600, 300, 200, 300, 500, 150),
                (600, 250, 200, 200, 500, 450),
                (600, 0, 200, 0, 700, 450)):
            shared = SharedWorkspace('gpu')
            shared.nbytes = shared_size
            memory = SimpleNamespace(total=1000, allowance=unittest.mock.Mock(side_effect=[load_room, 1000]))
            plan = SimpleNamespace(weights=SimpleNamespace(scratch_bytes=scratch), workspace_bytes=0)
            with self.subTest(load_room=load_room, shared=shared_size, scratch=scratch), shared.scope(), \
                 patch.object(engine, 'gpu_memory_snapshot', return_value=memory), \
                 patch.object(engine, 'Runner', return_value=runner), \
                 patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0), \
                 patch('snowllm.engine.capacity.record_memory') as report:
                need = engine.carve_out_need(model, {}, kv, 100, 500, load_peak=700, load_plan=plan)
                self.assertEqual(need, max(0, peak - load_room))
                self.assertEqual(report.call_args.kwargs['load_peak'], peak)
                self.assertEqual(plan.workspace_bytes, reserved)
                self.assertEqual(plan.runtime_bytes, runtime)

    def test_native_host_allocations_are_deducted_once(self):
        from types import SimpleNamespace
        from snowllm import capacity, host_alloc
        from snowllm.ops import _common
        unit = 1 << 30
        for reserved in (8*unit, 10*unit):
            with self.subTest(reserved=reserved), \
                 patch.object(host_alloc, 'allocated_bytes', return_value=reserved), \
                 patch.object(host_alloc, '_enabled', True), \
                 patch.object(_common, '_host_pinned', 0), \
                 patch.object(capacity, 'budget', capacity.MemoryBudget(max_host_mem_gib=12)), \
                 patch.object(capacity, '_host_reserved', 0), \
                 patch('snowllm._platform.host_total', return_value=32*unit), \
                 patch('snowllm._platform.host_available', return_value=24*unit), \
                 patch('snowllm._platform.host_mapping_room', return_value=None):
                self.assertEqual(ops.host_pinned_bytes(), reserved)
                self.assertEqual(capacity.host_room(ops.host_pinned_bytes()), 12*unit-reserved)
                self.assertEqual(host_alloc.memory_info(), (12*unit-reserved, 12*unit))

    def test_gpu_runner_deducts_existing_allocations_from_the_shared_ceiling(self):
        from snowllm.capacity import MemoryBudget
        from snowllm.engine.runner import Runner
        from types import SimpleNamespace
        for unit in (10**9, 1 << 30):
            total, used = 96*unit, 8*unit
            limits = MemoryBudget(max_gpu_mem_gib=12*unit/(1 << 30))
            runner = SimpleNamespace(gpu_util=limits.gpu_utilization(total), reserve_bytes=0, vision_bytes=0)
            with self.subTest(unit=unit), \
                 patch('snowllm.engine.runner.gpu_mem_info', return_value=(total-used, total)):
                self.assertEqual(Runner._allowance(runner), 4*unit)
                runner.vision_bytes = unit
                self.assertEqual(Runner._allowance(runner), 3*unit)
                runner.reserve_bytes = unit
                self.assertEqual(Runner._allowance(runner), 2*unit)

    def test_weight_admission_sees_only_the_remaining_four_gib(self):
        from snowllm.capacity import MemoryBudget
        unit = 1 << 30
        kv = dict(util=MemoryBudget(max_gpu_mem_gib=12).gpu_utilization(96*unit))
        report = MemoryReport()
        with patch('snowllm._platform.gpu_mem_info', return_value=(88*unit, 96*unit)), \
             patch('snowllm.memory_report.current', return_value=report):
            loader._check_weight_capacity(4*unit, kv, 0)
            with self.assertRaisesRegex(RuntimeError, 'weights alone'):
                loader._check_weight_capacity(4*unit+1, kv, 0)
            self.assertEqual(report.weight_lower_bound, (4*unit+1, 4*unit, 0))

    def test_runtime_and_loading_plans_do_not_reset_or_double_deduct_the_budget(self):
        import snowllm.engine as engine
        from snowllm._platform import DeviceMemory
        from types import SimpleNamespace
        unit = 1 << 30
        model = SimpleNamespace(config={'max_position_embeddings': 1024})
        runner = SimpleNamespace(max_prefill_tokens=128, minimum_bytes=lambda rows: unit,
                                 act_bytes_for=lambda rows: unit)
        for total, util in ((96*unit, .125), (12*unit, 1.)):
            for loaded in (False, True):
                kv = dict(ctx=512, slots=1, chunk=128, util=util)
                used = 8*unit
                if loaded:
                    used += 2*unit
                    kv['loaded_weight_bytes'] = 2*unit
                with self.subTest(total=total, loaded=loaded), \
                     patch.object(engine, 'gpu_memory_snapshot', return_value=DeviceMemory.from_info(total-used, total)), \
                     patch.object(engine, 'Runner', return_value=runner), \
                     patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0), \
                     patch('snowllm.engine.capacity.record_memory') as record:
                    self.assertEqual(engine.carve_out_need(model, {}, kv, 1, 2*unit, load_peak=4*unit), 0)
                    self.assertEqual(record.call_args.kwargs['room'], 4*unit)
                    need = engine.carve_out_need(model, {}, kv, 1, 2*unit, load_peak=4*unit+1)
                    self.assertEqual(need, 0 if loaded else 1)
                    kv['reserve'] = 1
                    self.assertEqual(engine.carve_out_need(model, {}, kv, 1, 2*unit), 1)


if __name__ == '__main__':
    unittest.main()
