# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import gc
import io
import os
import sys
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from snowllm import tensor as st

from snowllm import _platform, capacity, device_alloc
from snowllm.errors import CapacityError, SnowLLMError
from _test_tags import tags

TEST_TAGS = ('gpu', 'unit')
MIB = 1 << 20


@tags('hip_shim')
class GuardTests(unittest.TestCase):
    def test_native_layout_and_device_only_recovery(self):
        self.assertEqual(ctypes.sizeof(device_alloc._Config), 64)
        self.assertEqual(ctypes.sizeof(device_alloc._Failure), 32)

        def consume(pointer):
            result = pointer._obj
            result.reason, result.host, result.hip_status = reason, host, status
            result.requested, result.room = 256, 32
            return 1

        lib = SimpleNamespace(snowllm_take_memory_failure=consume)
        with patch.object(device_alloc, '_guard', device_alloc._Guard(None, False, None, None, lib)):
            for reason, host, status, shortfall in (
                (1, 0, 0, 224), (1, 1, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0),
                (3, 1, 0, 0), (4, 1, 0, 0), (5, 0, 0, 0), (6, 0, 2, 0),
            ):
                error = device_alloc.take_rejection()
                self.assertEqual(error.gpu_shortfall, shortfall)
                self.assertEqual('windows-pagefile' in str(error), reason == 5)
            for reason, host, status in ((6, 0, 719), (8, 0, 719), (11, 1, 719)):
                with self.assertRaisesRegex(SnowLLMError, '719'):
                    device_alloc.clear_rejection()
            with self.assertRaisesRegex(SnowLLMError, 'allocation mode'):
                device_alloc.check_mode(True)

    def test_device_oom_reports_only_active_windows_job_limits(self):
        def consume(pointer):
            failure = pointer._obj
            failure.reason, failure.hip_status, failure.host = 6, 2, host
            return 1

        def query(handle, kind, pointer, size, returned):
            self.assertEqual((handle, kind, size), (None, 9, 144))
            limits = pointer._obj
            limits.flags, limits.process_memory, limits.job_memory = flags, 5 << 30, 7 << 30
            return True

        kernel = Mock()
        kernel.QueryInformationJobObject.side_effect = query
        lib = SimpleNamespace(snowllm_take_memory_failure=consume)
        with patch.object(device_alloc, '_guard', device_alloc._Guard(None, False, None, None, lib)), \
             patch.multiple(_platform, WINDOWS=True, K32=kernel):
            host = 0
            for flags in (0, 0x100, 0x200, 0x300):
                error = device_alloc.take_rejection()
                self.assertIsInstance(error, device_alloc.SegmentError)
                self.assertEqual(error.gpu_shortfall, 0)
                self.assertEqual('Windows Job Object' in str(error), bool(flags))
                self.assertEqual('process=5368709120 bytes' in str(error), bool(flags & 0x100))
                self.assertEqual('job=7516192768 bytes' in str(error), bool(flags & 0x200))
            kernel.QueryInformationJobObject.side_effect = OSError()
            self.assertNotIn('Job Object', str(device_alloc.take_rejection()))
            kernel.QueryInformationJobObject.reset_mock()
            host = 1
            self.assertIn('hipHostMalloc', str(device_alloc.take_rejection()))
            kernel.QueryInformationJobObject.assert_not_called()

    def test_linux_and_older_windows_binaries(self):
        from snowllm import _capi
        with patch.object(_platform, 'WINDOWS', False), patch.object(_platform, '_windows_adapter') as query:
            device_alloc.configure(capacity.MemoryBudget())
            query.assert_not_called()
        with patch.object(_platform, 'WINDOWS', True), \
             patch.object(_capi, 'lib', SimpleNamespace()), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            device_alloc.configure(capacity.MemoryBudget())
        self.assertTrue(any(w.category is RuntimeWarning and 'guard' in str(w.message) for w in caught))
        self.assertIsNone(device_alloc.graph_pool())

    @contextlib.contextmanager
    def _windows_guard(self, lib):
        from snowllm import _capi
        adapter = SimpleNamespace(pointer=1, uma=True, dedicated=16 << 30, shared=8 << 30,
                                  desc=SimpleNamespace(luid=bytes(8)))
        with (patch.multiple(_platform, WINDOWS=True, _windows_adapter=lambda _: adapter,
                             _com=lambda *_: None, _segment_query=lambda: None),
              patch.object(st.cuda, 'current_device', return_value=2),
              patch.object(_capi, 'lib', lib), patch.object(device_alloc, '_guard', None)):
            yield adapter

    def test_startup_warns_once_only_when_gpu_limit_exceeds_free_dedicated_memory(self):
        for budget, room, warn in (
            (capacity.MemoryBudget(), (15 << 30, 0), False),
            (capacity.MemoryBudget(), (1 << 30, 8 << 30), True),
            (capacity.MemoryBudget(max_gpu_mem_gib=12), (12 << 30, 0), False),
            (capacity.MemoryBudget(max_gpu_mem_gib=12), (11 << 30, 0), True),
            (capacity.MemoryBudget(), (None, 0), False),
            (capacity.MemoryBudget(), None, False),
        ):
            output = io.StringIO()
            lib = Mock()
            with (self.subTest(budget=budget, room=room), contextlib.redirect_stdout(output),
                  self._windows_guard(lib) as adapter,
                  patch.object(_platform, 'windows_segment_room', return_value=room) as query):
                device_alloc.configure(budget)
                device_alloc.configure(budget)
                query.assert_called_once_with(2)
                lib.snowllm_prepare_device_workspace.assert_called_once_with(False)
                text = output.getvalue()
                self.assertEqual(text.count('[planner] WARNING'), int(warn))
                if warn:
                    limit = budget.gpu_limit(adapter.dedicated)
                    used = adapter.dedicated - room[0]
                    for n in (used, limit, used + limit, adapter.dedicated):
                        self.assertIn(f'{n / 2**30:.3f} GiB', text)
                    self.assertIn('--max-gpu-mem', text)
                    self.assertIn('performance#windows-gpu-memory', text)

    def test_mapped_workspace_rolls_back_on_failure_and_reserves_once_on_retry(self):
        lib = Mock()
        lib.snowllm_device_workspace_bytes.return_value = 12345
        lib.snowllm_prepare_device_workspace.side_effect = [0, 1]
        lib.snowllm_take_memory_failure.return_value = 0
        with (self._windows_guard(lib),
              patch.object(_platform, 'windows_segment_room', side_effect=AssertionError),
              patch.object(capacity, 'reserve_host') as reserve, patch.object(capacity, 'release_host') as release):
            limits = capacity.MemoryBudget()
            with self.assertRaisesRegex(SnowLLMError, 'device workspace'):
                device_alloc.configure(limits, host=True)
            self.assertIsNone(device_alloc._guard)
            reserve.assert_called_once_with(12345, mapped=True)
            release.assert_called_once_with(12345, mapped=True)
            reserve.reset_mock()
            device_alloc.configure(limits, host=True)
            device_alloc.configure(limits, host=True)
            reserve.assert_called_once_with(12345, mapped=True)
            release.assert_called_once_with(12345, mapped=True)
            self.assertEqual(lib.snowllm_prepare_device_workspace.call_count, 2)

    def test_direct_guard_tracks_exact_bytes_and_releases_at_last_alias(self):
        from snowllm import _capi
        lib = Mock()
        lib.snowllm_device_alloc.return_value = 0x123400000
        lib.snowllm_take_memory_failure.return_value = 0
        guard = device_alloc._Guard(None, False, None, None, lib)
        stream = SimpleNamespace(cuda_stream=42)
        with patch.object(_capi, 'lib', lib), patch.object(device_alloc, '_guard', guard), \
             patch.object(st.cuda, 'current_device', return_value=0), \
             patch.object(st.cuda, 'current_stream', return_value=stream):
            before = st.cuda.memory_allocated()
            tensor = st.empty(517, dtype=st.uint8, device='cuda')
            alias = tensor[5:12]
            del tensor
            lib.snowllm_device_alloc.assert_called_once_with(517, 0, 42)
            lib.snowllm_device_free.assert_not_called()
            self.assertEqual(st.cuda.memory_allocated(), before + 517)
            del alias
            lib.snowllm_device_free.assert_called_once_with(0x123400000, 517, 0, 42)
            self.assertEqual(st.cuda.memory_allocated(), before)

    def test_fatal_free_in_finalizer_stops_this_call_and_future_workers(self):
        import asyncio
        from snowllm import _capi
        from snowllm.execution import ExecutionScheduler
        lib = Mock()
        lib.snowllm_device_alloc.return_value = 0x123400000
        guard = device_alloc._Guard(None, False, None, None, lib)
        work = Mock()

        def consume(pointer):
            if not lib.snowllm_device_free.called:
                return 0
            failure = pointer._obj
            failure.reason, failure.hip_status, failure.requested = 8, 719, 32
            lib.snowllm_take_memory_failure.side_effect = None
            lib.snowllm_take_memory_failure.return_value = 0
            return 1

        def allocate():
            tensor = st.empty(32, dtype=st.uint8, device='cuda')
            del tensor

        async def check_scheduler():
            scheduler = ExecutionScheduler()
            context = Mock()
            try:
                with self.assertRaisesRegex(SnowLLMError, '719'):
                    await scheduler.run(work, context=context)
                self.assertIn('719', scheduler.failed)
                context.activate.assert_not_called()
            finally:
                await scheduler.close()

        lib.snowllm_take_memory_failure.side_effect = consume
        with (patch.object(_capi, 'lib', lib), patch.object(sys, 'unraisablehook') as hook,
              patch.multiple(device_alloc, _guard=guard, _cleanup_failure=None),
              patch.multiple(st.cuda, _blocks={}, _counts={}, _live={}),
              patch.object(st.cuda, 'current_device', return_value=0),
              patch.object(st.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=0)),
              ThreadPoolExecutor(max_workers=1) as worker):
            with self.assertRaisesRegex(SnowLLMError, 'hipFree.*719'):
                worker.submit(device_alloc.run, allocate).result()
            with self.assertRaisesRegex(SnowLLMError, '719'):
                device_alloc.run(work)
            asyncio.run(check_scheduler())
            work.assert_not_called()
            hook.assert_not_called()

    def test_guard_failure_is_reported_without_unguarded_retry(self):
        from snowllm import _capi
        lib = Mock()
        lib.snowllm_device_alloc.return_value = None
        guard = device_alloc._Guard(None, False, None, None, lib)
        error = device_alloc.SegmentError("GPU segment budget", gpu_shortfall=13)
        with patch.object(_capi, 'lib', lib), patch.object(device_alloc, '_guard', guard), \
             patch.object(st.cuda, 'current_device', return_value=0), \
             patch.object(st.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=0)), \
             patch.object(device_alloc, 'take_rejection', return_value=error):
            with self.assertRaises(CapacityError) as raised:
                st.empty(513, device='cuda')
        self.assertEqual(raised.exception.gpu_shortfall, 13)
        lib.snowllm_device_alloc.assert_called_once_with(2052, 0, 0)

    @contextlib.contextmanager
    def _shared_experts(self, free=0):
        from snowllm import ops
        from snowllm.engine.runner import Runner
        from snowllm.models import placement

        size = 8 * MIB
        dmap = placement.DeviceMap(frozenset(), {'experts': 2 * size},
                                   per_layer={'experts': {0: size, 1: size}})
        model = SimpleNamespace(_automatic_placement=True, _initial_host_bytes=0, device_map=dmap, weights=[])
        runner = object.__new__(Runner)
        runner.model, runner.ctx_cap = model, 1
        runner._allowance = lambda: free + model.device_map.host_bytes

        def move(model, sources):
            for i, weight in enumerate(model.weights):
                if weight is not None and weight.untyped_storage()._cdata in sources:
                    model.weights[i] = None

        with patch.object(placement, 'host_budget', return_value=3 * size), \
             patch.object(placement, '_move_weights', move):
            with placement.capture_allocations() as allocations:
                for i in range(2):
                    with placement.place(dmap, 'experts', i):
                        model.weights.append(ops.empty_bytes(size))
            model._placement_allocations = allocations
            try:
                yield runner
            finally:
                model.weights.clear()

    def test_moved_expert_releases_its_exact_bytes_for_kv(self):
        from snowllm.engine.resources import PoolPlan
        size = 8 * MIB
        plan = PoolPlan(lambda n: size, minimum=1)
        with self._shared_experts() as runner:
            before = st.cuda.memory_reserved()
            self.assertEqual(runner._pool_capacity(plan), (1, 0))
            self.assertEqual(runner.model.device_map.host_bytes, size)
            self.assertEqual(st.cuda.memory_reserved(), before - size)
            self.assertTrue(runner.model.weights[1].is_cuda)

    def test_moved_expert_can_fill_remaining_budget_without_reload(self):
        from snowllm.engine.resources import PoolPlan
        plan = PoolPlan(lambda n: 12 * MIB, minimum=1)
        with self._shared_experts(free=4 * MIB) as runner:
            self.assertEqual(runner._pool_capacity(plan), (1, 0))
            self.assertEqual(runner.model.device_map.host_bytes, 8 * MIB)

    def test_kv_shortfall_is_reported_after_all_weights_moved(self):
        from snowllm.engine.resources import PoolPlan
        plan = PoolPlan(lambda n: 18 * MIB, minimum=1)
        with self._shared_experts() as runner:
            with self.assertRaises(CapacityError) as error:
                runner._pool_capacity(plan)
            self.assertEqual(error.exception.gpu_shortfall, 2 * MIB)
            self.assertEqual(runner.model.device_map.host_bytes, 16 * MIB)


@unittest.skipUnless(sys.platform == 'win32' and os.environ.get('SNOWLLM_NATIVE_MEMORY_TEST') == '1',
                     'requires a fresh Windows HIP process and the allocation guard DLL')
class NativeGuardTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(device_alloc.configure, capacity.budget)

    def test_migrated_weight_storage_can_back_multiple_kv_slabs(self):
        from snowllm import _capi, ops
        from snowllm.engine.resources import PoolPlan
        from snowllm.engine.runner import Runner
        from snowllm.models import placement
        from snowllm.ops._common import capture_host_mappings, release_unused_host_mappings

        size = 8 * MIB
        workspace = _capi.lib.snowllm_device_workspace_bytes()
        limits = capacity.MemoryBudget(max_gpu_mem_gib=(workspace + 20 * MIB) / (1 << 30),
                                       max_host_mem_gib=32 / 1024)
        device_alloc.configure(limits)
        self.addCleanup(device_alloc.trim)
        dmap = placement.DeviceMap(frozenset(), {'experts': 2 * size}, per_layer={'experts': {0: size, 1: size}})
        model = st.nn.Module()
        model._automatic_placement, model.device_map, model.weights = True, dmap, []
        runner = object.__new__(Runner)
        runner.model, runner.ctx_cap = model, 1
        runner._allowance = lambda: 20 * MIB - st.cuda.memory_allocated()
        plan = PoolPlan(lambda n: 12 * MIB, minimum=1)
        pinned = ops.host_pinned_bytes()
        with patch.object(capacity, 'budget', limits), capture_host_mappings() as mappings:
            with placement.capture_allocations() as allocations:
                for i in range(2):
                    with placement.place(dmap, 'experts', i):
                        model.weights.append(ops.empty_bytes(size).fill_(29 + i))
            model._placement_allocations = allocations
            self.assertEqual(runner._pool_capacity(plan), (1, 0))
            self.assertEqual(model.device_map.host_bytes, size)
            self.assertTrue(ops.host_mapped(model.weights[0]))
            self.assertFalse(ops.host_mapped(model.weights[1]))
            slabs = [ops.empty_bytes(4 * MIB).fill_(11 + i) for i in range(3)]
            self.assertEqual(st.cuda.memory_allocated(), 20 * MIB)
            for i in range(3):
                self.assertTrue((slabs[i].cpu().numpy() == 11 + i).all())
            for i in range(2):
                self.assertTrue((model.weights[i].cpu().numpy() == 29 + i).all())
            del slabs
            model.weights.clear()
            gc.collect()
            release_unused_host_mappings(mappings)
            self.assertEqual(ops.host_pinned_bytes(), pinned)
            self.assertEqual(st.cuda.memory_allocated(), 0)

    def test_growth_reuse_trim_and_capture(self):
        from snowllm import _capi, ops
        from snowllm.engine.graphs import capture_graph
        from snowllm.ops.arena import Arena

        size = 96 * MIB + _capi.lib.snowllm_device_workspace_bytes()
        device_alloc.configure(capacity.MemoryBudget(max_gpu_mem_gib=size / (1 << 30)))
        self.addCleanup(device_alloc.trim)
        arena = Arena()
        arena.freeze(63 * MIB)
        self.assertEqual(st.cuda.memory_allocated(), 63 * MIB)
        with self.assertRaises(CapacityError) as error:
            device_alloc.run(st.empty, 48 * MIB, dtype=st.uint8, device='cuda')
        self.assertEqual(error.exception.gpu_shortfall, 15 * MIB)
        arena.buf.fill_(19)
        arena.release()
        with ThreadPoolExecutor(max_workers=1) as worker:
            cached = worker.submit(device_alloc.run, ops.empty_bytes, 63 * MIB).result()
            self.assertEqual(st.cuda.memory_allocated(), 63 * MIB)
            del cached
        self.assertEqual(st.cuda.memory_allocated(), 0)
        larger = ops.empty_bytes(80 * MIB)
        larger.zero_()
        del larger
        device_alloc.trim()
        stream = st.cuda.Stream()
        with st.cuda.stream(stream):
            x = st.full((4 * MIB,), 4, dtype=st.uint8, device='cuda')
            x + 2
        graph = st.cuda.CUDAGraph()
        with capture_graph(graph):
            y = x + 2
        for value in (5, 9):
            x.fill_(value)
            graph.replay()
            st.cuda.synchronize()
            self.assertEqual(y[0].item(), value + 2)
        del graph, x, y
        device_alloc.trim()
        self.assertEqual(st.cuda.memory_allocated(), 0)


if __name__ == '__main__':
    unittest.main()
