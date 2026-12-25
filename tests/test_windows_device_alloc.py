# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import gc
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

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

    def test_linux_and_older_windows_binaries(self):
        from snowllm import _capi
        with patch.object(_platform, 'WINDOWS', False), patch.object(_platform, '_windows_adapter') as query:
            device_alloc.configure(capacity.MemoryBudget())
            query.assert_not_called()
        with patch.object(_platform, 'WINDOWS', True), patch.object(torch.version, 'hip', 'test'), \
             patch.object(_capi, 'lib', SimpleNamespace()), self.assertWarnsRegex(RuntimeWarning, 'guard'):
            device_alloc.configure(capacity.MemoryBudget())
        self.assertIsNone(device_alloc.graph_pool())

    def test_mapped_workspace_rolls_back_on_failure_and_reserves_once_on_retry(self):
        from snowllm import _capi
        adapter = SimpleNamespace(pointer=1, uma=True, dedicated=8 << 30, shared=4 << 30,
                                  desc=SimpleNamespace(luid=bytes(8)))
        lib = Mock()
        lib.snowllm_device_workspace_bytes.return_value = 12345
        lib.snowllm_prepare_device_workspace.side_effect = [0, 1]
        lib.snowllm_take_memory_failure.return_value = 0
        with patch.multiple(_platform, WINDOWS=True, _windows_adapter=lambda _: adapter,
                            _com=lambda *_: None, _segment_query=lambda: None), \
             patch.object(torch.version, 'hip', 'test'), patch.object(torch.cuda, 'current_device', return_value=0), \
             patch.object(_capi, 'lib', lib), patch.object(device_alloc, '_guard', None), \
             patch.object(capacity, 'reserve_host') as reserve, patch.object(capacity, 'release_host') as release:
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

    def test_only_whole_idle_segments_of_reclaimable_pools(self):
        def segment(pool_id, active, device=0):
            return dict(device=device, segment_pool_id=(0, pool_id), total_size=64, active_size=active)
        segments = [segment(1, 0), segment(1, 8), segment(2, 0), segment(1, 0, 1)]
        with patch.multiple(device_alloc, _allocator=object(), _idle=[SimpleNamespace(id=(0, 1))]), \
             patch.object(torch.cuda, 'memory_snapshot', return_value=segments):
            self.assertEqual(device_alloc.reclaimable(0), 64)

    def test_slab_segment_size_matches_native_pool_boundaries(self):
        for size in (MIB, MIB + 512, 10 * MIB - 512, 10 * MIB, 10 * MIB + 512):
            with self.subTest(size=size):
                pool = torch.cuda.MemPool()
                with torch.cuda.use_mem_pool(pool):
                    tensor = torch.empty(size, dtype=torch.uint8, device='cuda')
                    segment, = device_alloc.pool_segments(pool.id)
                    self.assertEqual(segment['total_size'], device_alloc.slab_segment_size(size))
                    del tensor

    @contextlib.contextmanager
    def _shared_experts(self, free=0):
        from snowllm import ops
        from snowllm.engine.runner import BaseRunner
        from snowllm.models import placement

        size = 8 * MIB
        dmap = placement.DeviceMap(frozenset(), {'experts': 2 * size},
                                   per_layer={'experts': {0: size, 1: size}})
        model = SimpleNamespace(_automatic_placement=True, _initial_host_bytes=0, device_map=dmap, weights=[])
        runner = object.__new__(BaseRunner)
        runner.model, runner.ctx_cap = model, 1
        runner._allowance = lambda: free + device_alloc.reclaimable(0)

        def move(model, sources):
            for i, weight in enumerate(model.weights):
                if weight is not None and weight.untyped_storage()._cdata in sources:
                    model.weights[i] = None

        with patch.multiple(device_alloc, _allocator=object(), _new_pool=torch.cuda.MemPool,
                            _idle=[], _retired=[]), patch.object(_platform, 'WINDOWS', True), \
             patch.object(placement, 'host_budget', return_value=3 * size), \
             patch.object(placement, '_move_weights', move), device_alloc.scope():
            with placement.capture_allocations() as allocations:
                for i in range(2):
                    with placement.place(dmap, 'experts', i):
                        model.weights.append(ops.empty_bytes(size))
            model._placement_allocations = allocations
            try:
                yield runner
            finally:
                model.weights.clear()

    def test_moved_expert_leaves_a_reusable_kv_block_in_the_active_pool(self):
        from snowllm import ops
        from snowllm.engine.resources import PoolPlan

        size = 8 * MIB
        plan = PoolPlan(lambda n: size, minimum=1, slab_sizes=lambda n: (size,))
        with self._shared_experts() as runner:
            ptr = runner.model.weights[0].data_ptr()
            pool = device_alloc.slab_pool_id()
            self.assertIsNotNone(pool)
            for config in ('max_split_size_mb:32', 'roundup_power2_divisions:4', 'large_segment_size_mb:40',
                           'expandable_segments:True'):
                with patch.object(torch._C, '_accelerator_getAllocatorSettings', return_value=config):
                    self.assertIsNone(device_alloc.slab_pool_id())
            with device_alloc.suspend():
                self.assertIsNone(device_alloc.slab_pool_id())
            self.assertEqual(runner._pool_capacity(plan), (1, 0))
            self.assertEqual(runner.model.device_map.host_bytes, size)
            self.assertTrue(runner.model.weights[1].is_cuda)
            self.assertEqual(device_alloc.slab_pool_id(), pool)
            self.assertEqual(device_alloc.reclaimable(0), 0)
            self.assertEqual(ops.empty_bytes(size).data_ptr(), ptr)

    def test_noncontiguous_blocks_trigger_reload_at_adjusted_host_target(self):
        from snowllm.engine.resources import PoolPlan
        from snowllm.models.placement import LoadPlacement

        # An 8 MiB hole and a 4 MiB tail in a 20 MiB segment cannot hold a 12 MiB slab.
        plan = PoolPlan(lambda n: 12 * MIB, minimum=1, slab_sizes=lambda n: (12 * MIB,))
        with self._shared_experts(free=4 * MIB) as runner:
            with self.assertRaises(CapacityError) as error:
                runner._pool_capacity(plan)
            model = runner.model
            self.assertEqual(model.device_map.host_bytes, 8 * MIB)
            missing = error.exception.gpu_shortfall
            self.assertEqual(missing, 8 * MIB)
            kv = dict(host_offload_allowed=True)
            self.assertEqual(LoadPlacement().next_target(model, kv, missing), ('host', 8 * MIB))
            self.assertEqual(LoadPlacement().next_target(model, kv, 12 * MIB), ('host', 12 * MIB))
            model._initial_host_bytes = kv['minimum_host_savings'] = 8 * MIB
            self.assertEqual(LoadPlacement().next_target(model, kv, missing), ('host', 16 * MIB))

    def test_contiguous_expert_block_can_supply_multiple_kv_slabs(self):
        from snowllm import ops
        from snowllm.engine.resources import PoolPlan

        slab = 4 * MIB
        plan = PoolPlan(lambda n: 3 * slab, minimum=1, slab_sizes=lambda n: (slab,) * 3)
        with self._shared_experts() as runner:
            ptr = runner.model.weights[0].data_ptr()
            self.assertEqual(runner._pool_capacity(plan), (1, 0))
            self.assertEqual(runner.model.device_map.host_bytes, 8 * MIB)
            kv = [ops.empty_bytes(slab) for _ in range(3)]
            self.assertEqual({t.data_ptr() for t in kv}, {ptr, ptr + slab, ptr + 4 * slab})
            del kv

    def test_reclaim_only_on_preflight_shortfall_and_outside_capture(self):
        with patch.multiple(device_alloc, _allocator=object(), routing=lambda: True, reclaimable=lambda _: 32), \
             patch.object(torch.cuda, 'current_device', return_value=0), \
             patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False) as capturing, \
             patch.object(device_alloc, 'take_rejection') as failure, patch.object(device_alloc, 'trim') as trim:
            failure.return_value = CapacityError('segment', gpu_shortfall=24)
            factory = Mock(side_effect=[torch.OutOfMemoryError(), 123])
            self.assertEqual(device_alloc.allocate(factory), 123)
            trim.assert_called_once()
            factory = Mock(side_effect=torch.OutOfMemoryError())
            failure.return_value = CapacityError('shared')
            with self.assertRaisesRegex(CapacityError, 'shared'):
                device_alloc.allocate(factory)
            capturing.return_value = True
            with self.assertRaises(torch.OutOfMemoryError):
                device_alloc.allocate(factory)
            self.assertEqual(factory.call_count, 2)
            trim.assert_called_once()

    def test_graph_pool_is_destroyed_outside_allocator_recording(self):
        events = []

        @contextlib.contextmanager
        def activate(pool):
            events.append('enter')
            yield
            events.append('exit')

        class Pool:
            id = (0, 1)

            def __del__(self):
                events.append('destroy')

        with patch.multiple(device_alloc, _allocator=object(), _idle=[], _retired=[], _new_pool=Pool), \
             patch.object(torch.cuda, 'use_mem_pool', side_effect=activate):
            with device_alloc.scope(), device_alloc.scope():
                owner = device_alloc.graph_pool()
                del owner
                gc.collect()
                self.assertEqual(events, ['enter'])
                device_alloc.release_graph_pools()
                self.assertEqual(events, ['enter', 'exit', 'destroy', 'enter'])
            self.assertEqual(events[-1], 'exit')


@unittest.skipUnless(sys.platform == 'win32' and os.environ.get('SNOWLLM_NATIVE_MEMORY_TEST') == '1',
                     'requires a fresh Windows HIP process and the allocation guard DLL')
class NativeGuardTests(unittest.TestCase):
    def test_migrated_weight_storage_can_back_multiple_kv_slabs(self):
        from snowllm import _capi, ops
        from snowllm.engine.resources import PoolPlan
        from snowllm.engine.runner import BaseRunner
        from snowllm.models import placement
        from snowllm.ops._common import capture_host_mappings, release_unused_host_mappings

        size = 8 * MIB
        workspace = _capi.lib.snowllm_device_workspace_bytes()
        limits = capacity.MemoryBudget(max_gpu_mem_gib=(workspace + 20 * MIB) / (1 << 30),
                                       max_host_mem_gib=32 / 1024)
        device_alloc.configure(limits)
        self.addCleanup(device_alloc.trim)
        dmap = placement.DeviceMap(frozenset(), {'experts': 2 * size}, per_layer={'experts': {0: size, 1: size}})
        model = torch.nn.Module()
        model._automatic_placement, model.device_map, model.weights = True, dmap, []
        runner = object.__new__(BaseRunner)
        runner.model, runner.ctx_cap = model, 1
        runner._allowance = lambda: device_alloc.reclaimable(0)
        plan = PoolPlan(lambda n: 12 * MIB, minimum=1, slab_sizes=lambda n: (4 * MIB,) * 3)
        pinned = ops.host_pinned_bytes()
        with patch.object(capacity, 'budget', limits), capture_host_mappings() as mappings, \
             device_alloc.scope(), torch.inference_mode():
            with placement.capture_allocations() as allocations:
                for i in range(2):
                    with placement.place(dmap, 'experts', i):
                        model.weights.append(ops.empty_bytes(size).fill_(29 + i))
            model._placement_allocations = allocations
            ptr = model.weights[0].data_ptr()
            self.assertEqual(runner._pool_capacity(plan), (1, 0))
            self.assertEqual(model.device_map.host_bytes, size)
            self.assertTrue(ops.host_mapped(model.weights[0]))
            self.assertFalse(ops.host_mapped(model.weights[1]))
            slabs = [ops.empty_bytes(4 * MIB).fill_(11 + i) for i in range(3)]
            self.assertEqual({t.data_ptr() for t in slabs}, {ptr, ptr + 4 * MIB, ptr + 16 * MIB})
            for i in range(3):
                self.assertTrue(slabs[i].cpu().eq(11 + i).all().item())
            for i in range(2):
                self.assertTrue(model.weights[i].cpu().eq(29 + i).all().item())
            del slabs
            model.weights.clear()
            gc.collect()
            release_unused_host_mappings(mappings)
            self.assertEqual(ops.host_pinned_bytes(), pinned)
            self.assertEqual(device_alloc.reclaimable(0), 20 * MIB)

    def test_growth_reuse_trim_and_capture(self):
        from snowllm import _capi, ops
        from snowllm.engine.graphs import capture_graph
        from snowllm.ops.arena import Arena

        size = 96 * MIB + _capi.lib.snowllm_device_workspace_bytes()
        device_alloc.configure(capacity.MemoryBudget(max_gpu_mem_gib=size / (1 << 30)))
        self.addCleanup(device_alloc.trim)
        with device_alloc.scope():
            x = ops.empty_bytes(63 * MIB)
            ptr = x.data_ptr()
            del x
            self.assertEqual(device_alloc.reclaimable(0), 64 * MIB)
            arena = Arena()
            arena.freeze(63 * MIB)
            self.assertEqual(arena.buf.data_ptr(), ptr)
            with self.assertRaises(CapacityError) as error:
                device_alloc.run(torch.empty, 48 * MIB, dtype=torch.uint8, device='cuda')
            self.assertEqual(error.exception.gpu_shortfall, 16 * MIB)
            arena.buf.fill_(19)
            arena.release()
        with ThreadPoolExecutor(max_workers=1) as worker:
            cached = worker.submit(device_alloc.run, ops.empty_bytes, 63 * MIB).result()
            self.assertEqual(cached.data_ptr(), ptr)
            del cached
        with device_alloc.scope():
            larger = ops.empty_bytes(80 * MIB)
            larger.zero_()
            del larger
            device_alloc.trim()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                x = torch.full((4 * MIB,), 4, dtype=torch.uint8, device='cuda')
                x + 2
            graph = torch.cuda.CUDAGraph()
            owner = device_alloc.graph_pool()
            with capture_graph(graph, pool=owner.id):
                y = x + 2
            for value in (5, 9):
                x.fill_(value)
                graph.replay()
                torch.cuda.synchronize()
                self.assertEqual(y[0].item(), value + 2)
            self.assertTrue(any(s['address'] <= y.data_ptr() < s['address'] + s['total_size']
                                for s in device_alloc.pool_segments(owner.id)))
            del graph, owner, x, y
            device_alloc.release_graph_pools()
            device_alloc.trim()
            self.assertEqual(device_alloc.reclaimable(0), 0)


if __name__ == '__main__':
    unittest.main()
