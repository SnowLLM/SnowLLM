# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import unittest
from unittest.mock import patch

from snowllm.tensor import cuda

TEST_TAGS = ('gpu', 'unit')


class HIPTests(unittest.TestCase):
    def block(self, size, *, pinned=False):
        ptr = cuda.malloc(size, pinned=pinned)
        self.addCleanup(cuda.free, ptr, size, pinned=pinned)
        return ptr

    def test_device_properties_and_memory(self):
        props = cuda.get_device_properties()
        self.assertTrue(props.name)
        self.assertTrue(props.gcnArchName.startswith("gfx"))
        self.assertGreater(props.multi_processor_count, 0)
        self.assertGreaterEqual(props.max_threads_per_multi_processor, 256)
        self.assertGreater(cuda.device_count(), cuda.current_device())
        free, total = cuda.mem_get_info()
        self.assertGreaterEqual(total, free)
        before = cuda.memory_allocated()
        calls = cuda.allocation_count()
        self.block(187, pinned=True)
        self.assertEqual(cuda.memory_allocated(), before)
        self.assertEqual(cuda.allocation_count(), calls)
        self.block(1234)
        self.assertEqual(cuda.memory_allocated(), before + 1234)
        self.assertEqual(cuda.allocation_count(), calls + 1)
        self.assertEqual(cuda.memory_allocated(), cuda.memory_reserved())
        self.assertEqual(cuda.malloc(0), 0)
        with self.assertRaises(ValueError):
            cuda.malloc(-1)
        self.assertEqual(cuda.allocation_count(), calls + 1)

    def test_stream_events_thread_state_and_transfer(self):
        source, target = self.block(64), self.block(64)
        pinned = self.block(64, pinned=True)
        original = cuda.current_stream()
        side = cuda.Stream()
        start = cuda.Event(enable_timing=True)
        stop = cuda.Event(enable_timing=True)
        with cuda.stream(side):
            external = cuda.ExternalStream(side.cuda_stream, device=side.device)
            self.assertEqual(external.cuda_stream, cuda.current_stream().cuda_stream)
            start.record()
            cuda.memset(source, 67, 64)
            side.record_event(stop)
            with ThreadPoolExecutor(max_workers=1) as worker:
                self.assertEqual(worker.submit(cuda.current_stream).result().cuda_stream, 0)
        self.assertIs(cuda.current_stream(), original)
        original.wait_stream(external)
        cuda.memcpy(target, source, 64, non_blocking=True)
        cuda.memcpy(pinned, target, 64)
        self.assertEqual(ctypes.string_at(pinned, 64), b'C' * 64)
        self.assertTrue(stop.query())
        self.assertGreaterEqual(start.elapsed_time(stop), 0.0)

    def test_capture_keeps_intermediate_storage_until_reset(self):
        result = self.block(16)
        source = self.block(16)
        host = self.block(16, pinned=True)
        before = cuda.memory_allocated()
        graph = cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        with cuda.graph(graph):
            self.assertTrue(cuda.is_current_stream_capturing())
            tmp = cuda.malloc(16)
            cuda.memcpy(tmp, source, 16, non_blocking=True)
            cuda.memcpy(result, tmp, 16, non_blocking=True)
            cuda.free(tmp, 16)
        self.assertFalse(cuda.is_current_stream_capturing())
        self.assertEqual(cuda.memory_allocated(), before + 16)
        for value in (1, 255):
            cuda.memset(source, value, 16)
            graph.replay()
            cuda.memcpy(host, result, 16)
            self.assertEqual(ctypes.string_at(host, 16), bytes([value]) * 16)
        graph.reset()
        self.assertEqual(cuda.memory_allocated(), before)
        with self.assertRaises(RuntimeError):
            graph.replay()

    def test_capture_preserves_live_tensor_after_reset(self):
        graph = cuda.CUDAGraph()
        before = cuda.memory_allocated()
        with cuda.graph(graph):
            ptr = self.block(32)
            cuda.memset(ptr, 17, 32)
        graph.replay()
        cuda.synchronize()
        graph.reset()
        self.assertEqual(cuda.memory_allocated(), before + 32)
        target = self.block(32, pinned=True)
        cuda.memcpy(target, ptr, 32)
        self.assertEqual(ctypes.string_at(target, 32), bytes([17]) * 32)

    def test_gc_owner_cannot_use_destroyed_hip_handles(self):
        finalized = []

        class Owner:
            def __init__(self):
                self.cycle = self
                self.stream = cuda.Stream()
                self.done = self.stream.record_event()
                self.graph = cuda.CUDAGraph()
                with cuda.graph(self.graph, stream=self.stream):
                    tmp = cuda.malloc(16)
                    cuda.memset(tmp, 55, 16)
                    cuda.free(tmp, 16)

            def __del__(self):
                self.done.synchronize()
                self.stream.synchronize()
                try:
                    self.graph.replay()
                except RuntimeError:
                    finalized.append(True)
                self.graph.reset()

        gc.collect()
        before = cuda.memory_allocated()
        owner = Owner()
        cuda.synchronize()
        runtime = cuda._hip()
        # Intercept stale calls before they can reach the driver and crash the test process.
        with patch.object(runtime, 'hipEventSynchronize', return_value=0) as wait_event, \
             patch.object(runtime, 'hipStreamSynchronize', return_value=0) as wait_stream, \
             patch.object(runtime, 'hipGraphLaunch', return_value=0) as launch:
            del owner
            gc.collect()
        self.assertEqual(finalized, [True])
        wait_event.assert_not_called()
        wait_stream.assert_not_called()
        launch.assert_not_called()
        self.assertEqual(cuda.memory_allocated(), before)


if __name__ == '__main__':
    unittest.main()
