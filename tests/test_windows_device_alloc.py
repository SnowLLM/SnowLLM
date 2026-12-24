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
                                for s in torch.cuda.memory_snapshot(owner.id, include_traces=False)))
            del graph, owner, x, y
            device_alloc.release_graph_pools()
            device_alloc.trim()
            self.assertEqual(device_alloc.reclaimable(0), 0)


if __name__ == '__main__':
    unittest.main()
