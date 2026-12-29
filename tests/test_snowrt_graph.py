# SPDX-License-Identifier: Apache-2.0
import gc
import os
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import ops, tensor as st
from snowllm.engine.graphs import CapturedGraph, GraphInputs, capture_graph
from snowllm.engine.host_io import MappedBuffer
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.sampler import Sampler
from snowllm.tensor import _snowrt, cuda, scheduling

TEST_TAGS = ('gpu', 'unit')


class GraphBackendTests(unittest.TestCase):
    def test_default_scheduler_and_explicit_override(self):
        with patch.dict(os.environ):
            os.environ.pop('SNOWLLM_GRAPH_BACKEND', None)
            self.assertEqual(cuda.CUDAGraph().backend, 'hip')
            self.assertTrue(cuda.gpu_scheduler_enabled())
            os.environ['SNOWLLM_GRAPH_BACKEND'] = 'off'
            self.assertEqual(cuda.CUDAGraph().backend, 'hip')
            self.assertFalse(cuda.gpu_scheduler_enabled())
            os.environ['SNOWLLM_GRAPH_BACKEND'] = '0'
            self.assertTrue(cuda.gpu_scheduler_enabled())
            self.assertEqual(cuda.CUDAGraph().backend, 'hip')
            os.environ['SNOWLLM_GRAPH_BACKEND'] = 'snowrt_device'
            self.assertEqual(cuda.CUDAGraph().backend, 'snowrt_device')
            with self.assertRaisesRegex(ValueError, 'hip, snowrt_host or snowrt_device'):
                cuda.CUDAGraph(backend='snowrt')
            os.environ['SNOWLLM_GRAPH_BACKEND'] = 'snowrt'
            with self.assertRaisesRegex(ValueError, 'hip, snowrt_host or snowrt_device'):
                cuda.CUDAGraph()
            self.assertEqual(cuda.CUDAGraph(backend='hip').backend, 'hip')
            with self.assertRaises(ValueError):
                cuda.CUDAGraph(backend='unknown')

    def test_host_only_bridge_is_rejected(self):
        old = SimpleNamespace(snowllm_snowrt_capture=Mock())
        with patch.object(scheduling, 'library', return_value=old), patch.object(_snowrt.sys, 'platform', 'linux'):
            with self.assertRaisesRegex(cuda.AcceleratorError, 'capture_device'):
                _snowrt.bridge.__wrapped__()
        old.snowllm_snowrt_capture.assert_not_called()

    def test_windows_hip_does_not_load_snowrt(self):
        with patch.object(_snowrt.sys, 'platform', 'win32'), patch.object(scheduling, 'library') as load:
            self.assertEqual(cuda.CUDAGraph(backend='hip').backend, 'hip')
            with self.assertRaisesRegex(cuda.AcceleratorError, 'Linux'):
                _snowrt.bridge.__wrapped__()
            load.assert_not_called()


class HIPHybridWaitTests(unittest.TestCase):
    def test_decision_and_restart(self):
        if cuda.graph_backend() != 'hip' or not cuda.gpu_scheduler_enabled():
            self.skipTest('set SNOWLLM_GRAPH_BACKEND=0')
        cuda.warmup_device(graphs=True)
        control = MappedBuffer(st.int32)
        selector = control.write([0] * 8)[:1]
        values = [1, 2, 3, -1]
        states = st.tensor(values, dtype=st.int32, device='cuda')
        result = MappedBuffer(st.int32)
        output = result.write([0] * len(values))
        graphs = []
        for i in range(len(values)):
            graph = cuda.CUDAGraph()
            with cuda.graph(graph):
                ops.copy_batch([output[i:i+1], selector], [states[i:i+1]] * 2)
            graphs.append(graph)
        plan = scheduling.dispatch(graphs, control)
        self.addCleanup(plan.reset)
        expected = 'spin' if os.getenv('SNOWLLM_HIP_WAIT') == 'spin' else (
            'event+blocking' if cuda._platform.WINDOWS else 'blocking')
        self.assertEqual(plan.wait_policy, expected)
        self.assertEqual(plan.event_wait is not None, expected == 'event+blocking')
        cuda.synchronize()
        for _ in range(2):
            result.host.zero_()
            control.host.numpy()[:3] = [0, 0, len(values)]
            plan.start(len(values))
            for i in range(len(values)):
                self.assertEqual(plan.wait_progress(i), (i + 1, i + 1 == len(values)))
                self.assertEqual(result.host.numpy()[:i+1].tolist(), values[:i+1])
        self.assertEqual(plan.launches, 8)


@unittest.skipUnless(cuda.graph_backend() == 'snowrt_host', 'set SNOWLLM_GRAPH_BACKEND=1')
class SnowRTHostTests(unittest.TestCase):
    def test_host_submit_and_restart(self):
        control, result = MappedBuffer(st.int32), MappedBuffer(st.int32)
        selector = control.write([0])
        output = result.write([0, 0, 0])
        values = st.tensor([1, 2, -1], dtype=st.int32, device='cuda')
        graphs = [cuda.CUDAGraph() for _ in range(3)]
        for i, graph in enumerate(graphs):
            self.addCleanup(graph.reset)
            with cuda.graph(graph):
                ops.copy_batch([output[i:i+1], selector], [values[i:i+1]] * 2)
        with self.assertRaisesRegex(ValueError, 'pinned'):
            cuda.GraphDispatch(graphs, selector)
        with (patch.object(cuda._hip(), 'hipGraphLaunch', side_effect=AssertionError),
              patch.object(_snowrt.bridge(), 'snowllm_snowrt_dispatch_create', side_effect=AssertionError),
              patch.object(st.Tensor, 'item', side_effect=AssertionError)):
            graphs[0].replay()
            self.assertEqual(control.host.numpy()[0], 1)
            control.host.zero_()
            plan = cuda.GraphDispatch(graphs, control.host)
            self.addCleanup(plan.reset)
            plan.start(3)
            self.assertEqual(plan.wait_progress(0), (1, False))
            self.assertEqual(plan.launches, 2)
            self.assertEqual(plan.wait_progress(0), (1, False))
            self.assertEqual(plan.wait_progress(0xffffffff), (3, True))
            self.assertEqual(result.host.numpy().tolist(), [1, 2, -1])
            control.host.zero_()
            plan.replay(3)
            self.assertEqual(plan.launches, 6)
            control.host.zero_()
            with self.assertRaisesRegex(cuda.AcceleratorError, 'graph limit'):
                plan.replay(1)
            self.assertTrue(plan.failed)
            with self.assertRaisesRegex(cuda.AcceleratorError, 'cannot resume'):
                plan.start(3)

    def test_reset_drains_only_pending_graph(self):
        control = MappedBuffer(st.int32)
        selector = control.write([0])
        values = st.tensor([1, -1], dtype=st.int32, device='cuda')
        graphs = [cuda.CUDAGraph(), cuda.CUDAGraph()]
        for i, graph in enumerate(graphs):
            self.addCleanup(graph.reset)
            with cuda.graph(graph):
                ops.copy_batch([selector], [values[i:i+1]])
        invalid = cuda.GraphDispatch(graphs, control.host)
        self.addCleanup(invalid.reset)
        control.host.numpy()[0] = len(graphs)
        with self.assertRaisesRegex(cuda.AcceleratorError, 'invalid SnowRT host'):
            invalid.start(2)
        invalid.reset()
        control.host.zero_()
        plan = cuda.GraphDispatch(graphs, control.host)
        self.addCleanup(plan.reset)
        plan.start(2)
        plan.reset()
        self.assertEqual(control.host.numpy()[0], 1)
        graphs[1].replay()
        self.assertEqual(control.host.numpy()[0], -1)


class HIPGraphDispatchTests(unittest.TestCase):
    backend = 'hip'

    def test_dispatch_selects_after_each_branch(self):
        selector = st.zeros(1, dtype=st.int32, device='cuda')
        transitions = st.tensor([1, 2, -1], dtype=st.int32, device='cuda')
        data = st.zeros(3, dtype=st.uint8, device='cuda')
        graphs = []
        for i in range(3):
            graph = cuda.CUDAGraph(backend=self.backend)
            self.addCleanup(graph.reset)
            with cuda.graph(graph):
                cuda.memset(data.data_ptr() + i, i + 1, 1)
                cuda.memcpy(selector.data_ptr(), transitions.data_ptr() + i * 4, 4, non_blocking=True)
            graphs.append(graph)
        plan = cuda.GraphDispatch(graphs, selector)
        self.addCleanup(plan.reset)
        no_readback = (patch.object(st.Tensor, 'item', side_effect=AssertionError)
                       if self.backend == 'snowrt_device' else nullcontext())
        with no_readback:
            plan.replay(2)
            self.assertEqual(data.tolist(), [1, 2, 0])
            self.assertEqual(selector.tolist(), [2])
            plan.replay(10)
            self.assertEqual(data.tolist(), [1, 2, 3])
            self.assertEqual(selector.tolist(), [-1])
            data.zero_()
            plan.replay(10)
            self.assertEqual(data.tolist(), [0, 0, 0])
            selector.zero_()
            plan.replay(10)
            self.assertEqual(data.tolist(), [1, 2, 3])
        plan.reset()
        for graph in graphs:
            graph.reset()

    def test_dispatch_validates_and_releases_branches(self):
        selector = st.zeros(1, dtype=st.int32, device='cuda')
        graph = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(graph.reset)
        with cuda.graph(graph):
            cuda.memset(selector.data_ptr(), 0, 4)
        with self.assertRaises(ValueError):
            cuda.GraphDispatch([graph, graph], selector)
        with self.assertRaises(ValueError):
            cuda.GraphDispatch([graph], selector.view(st.float32))
        plan = cuda.GraphDispatch([graph], selector)
        self.addCleanup(plan.reset)
        for steps in (0, -1, 2**32):
            with self.assertRaises(ValueError):
                plan.replay(steps)
        with self.assertRaises(RuntimeError):
            graph.reset()
        with self.assertRaises(RuntimeError):
            graph.replay()
        with self.assertRaises(RuntimeError):
            cuda.GraphDispatch([graph], selector)
        if self.backend != 'snowrt_device':
            with self.assertRaisesRegex(RuntimeError, 'SnowRT'):
                plan.start(1)
            with self.assertRaisesRegex(RuntimeError, 'SnowRT'):
                plan.wait_progress(0)
        plan.replay(2050 if self.backend == 'snowrt_device' else 2)
        plan.reset()
        with self.assertRaises(RuntimeError):
            plan.replay(1)
        transient = cuda.GraphDispatch([graph], selector)
        del transient
        gc.collect()
        graph.replay()
        graph.reset()


@unittest.skipUnless(cuda.graph_backend() == 'snowrt_device', 'opt into device submission')
class SnowRTDeviceGraphTests(HIPGraphDispatchTests):
    backend = 'snowrt_device'

    def test_graph_inputs_and_swiglu(self):
        gate = st.ones(1, 1024, device='cuda', dtype=st.bfloat16)
        up = st.ones_like(gate)
        out = st.empty_like(gate)
        graph = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(graph.reset)
        with capture_graph(graph):
            hidden = ops.swiglu(gate, up, limit=2.5, round_silu=True)
            out.copy_(ops.swiglu(hidden, up))
        record = CapturedGraph(graph, GraphInputs({'gate': gate, 'up': up}), out)
        self.assertEqual(graph.snowrt_info.packet_count, 3)
        other = cuda.Stream()
        for i, stream in enumerate([other, cuda.current_stream(), other]):
            with cuda.stream(stream):
                a = st.full(gate.shape, i - 1.5, device='cuda', dtype=st.bfloat16)
                b = st.full(up.shape, i + 0.5, device='cuda', dtype=st.bfloat16)
                expected = ops.swiglu(ops.swiglu(a, b, limit=2.5, round_silu=True), b)
                with patch.object(cuda._hip(), 'hipGraphLaunch', side_effect=AssertionError):
                    result = record.replay({'gate': a, 'up': b})
                self.assertEqual(result.view(st.int16).cpu().tolist(), expected.view(st.int16).cpu().tolist())
        graph.reset()
        self.assertIsNone(graph.snowrt_info)
        with self.assertRaises(RuntimeError):
            graph.replay()

    def test_presence_matches_eager_across_replays(self):
        sampler = Sampler(())
        sampler.reserve(5, 32, max_requests=1)
        graph = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(graph.reset)
        logits = st.zeros(5, 32, device='cuda', dtype=st.float32)
        sampler.stage_presence(None, 5, 12)
        with capture_graph(graph):
            sampler.captured_presence(logits, 12, 1.5)
        for penalty, out, drafts in ((1.5, [2, 2, 6], [3, 2, 4, 4]),
                                     (0., [5], [3, 7, 8, 9]),
                                     (1.5, [], [7, 7, 8, 6]),
                                     (1.5, list(range(8)), [9, 10, 11, 12])):
            request = Request([1, 3, 7], SamplingParams(temperature=0, presence_penalty=penalty),
                              out=out, drafts=drafts)
            reference = st.zeros_like(logits)
            with sampler.inputs.reading(reuse=True):
                sampler._filter(reference, [request] * 5)
            sampler.stage_presence(request, 5, 12)
            logits.zero_()
            graph.replay()
            self.assertEqual(logits.tolist(), reference.tolist())

    def test_invalid_spin_budget_fails_capture_cleanly(self):
        graph = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(graph.reset)
        target = st.empty(64, dtype=st.uint8, device='cuda')
        with patch.dict(os.environ, SNOWLLM_SNOWRT_SPIN_US='-1'):
            with self.assertRaisesRegex(cuda.AcceleratorError, 'SNOWLLM_SNOWRT_SPIN_US'):
                with cuda.graph(graph):
                    cuda.memset(target.data_ptr(), 1, 64)
        self.assertFalse(cuda.is_current_stream_capturing())
        with patch.dict(os.environ, SNOWLLM_SNOWRT_SPIN_US='1'):
            with cuda.graph(graph):
                cuda.memset(target.data_ptr(), 2, 64)
        for _ in range(3):
            graph.replay()
        self.assertEqual(target.tolist(), [2] * 64)

    def test_failed_import_releases_capture_and_allows_retry(self):
        graph = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(graph.reset)
        source = cuda.malloc(64, pinned=True)
        self.addCleanup(cuda.free, source, 64, pinned=True)
        before = cuda.memory_allocated()
        with self.assertRaises(cuda.AcceleratorError):
            with cuda.graph(graph):
                tmp = cuda.malloc(64)
                cuda.memcpy(tmp, source, 64, non_blocking=True)
                cuda.free(tmp, 64)
        self.assertEqual(cuda.memory_allocated(), before)
        self.assertFalse(cuda.is_current_stream_capturing())
        target = st.empty(64, dtype=st.uint8, device='cuda')
        with cuda.graph(graph):
            cuda.memset(target.data_ptr(), 37, 64)
        graph.replay()
        self.assertEqual(target.cpu().tolist(), [37] * 64)

    def test_streaming_branch_results_visible_at_progress(self):
        selector = st.zeros(1, dtype=st.int32, device='cuda')
        states = st.tensor([1, 2, -1], dtype=st.int32, device='cuda')
        results = MappedBuffer(st.int32)
        output = results.write([0] * 3)
        graphs = []
        for i in range(3):
            graph = cuda.CUDAGraph(backend=self.backend)
            self.addCleanup(graph.reset)
            with cuda.graph(graph):
                ops.copy_batch([output[i:i+1], selector], [states[i:i+1], states[i:i+1]])
            graphs.append(graph)
        plan = cuda.GraphDispatch(graphs, selector)
        self.addCleanup(plan.reset)
        with self.assertRaisesRegex(cuda.AcceleratorError, 'no active'):
            plan.wait_progress(0)
        for after in (-1, 2**32):
            with self.assertRaises(ValueError):
                plan.wait_progress(after)
        plan.start(10)
        for launch in (plan.start, plan.replay):
            with self.assertRaisesRegex(cuda.AcceleratorError, 'streaming dispatch'):
                launch(1)
        after = 0
        while True:
            completed, finished = plan.wait_progress(after)
            self.assertTrue(completed > after or finished)
            self.assertLessEqual(completed, 3)
            self.assertEqual(results.host[:completed].tolist(), [1, 2, -1][:completed])
            if finished:
                self.assertEqual(completed, 3)
                break
            after = completed
        plan.start(1)
        self.assertEqual(plan.wait_progress(0), (0, True))
        selector.zero_()
        plan.start(2)
        self.assertEqual(plan.wait_progress(0xffffffff), (2, True))
        self.assertEqual(selector.item(), 2)
        plan.replay(1)
        self.assertEqual(selector.item(), -1)

    def test_reset_and_gc_drain_streaming_work(self):
        selector = st.zeros(1, dtype=st.int32, device='cuda')
        graph = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(graph.reset)
        with cuda.graph(graph):
            cuda.memset(selector.data_ptr(), 0, 4)
        other = cuda.CUDAGraph(backend=self.backend)
        self.addCleanup(other.reset)
        with cuda.graph(other):
            cuda.memset(selector.data_ptr(), -1, 4)
        plan = cuda.GraphDispatch([graph], selector)
        self.addCleanup(plan.reset)
        plan.start(2050)
        with self.assertRaisesRegex(cuda.AcceleratorError, 'streaming dispatch'):
            other.replay()
        plan.reset()
        with self.assertRaisesRegex(RuntimeError, 'reset'):
            plan.wait_progress(0)
        transient = cuda.GraphDispatch([graph], selector)
        transient.start(2050)
        del transient
        gc.collect()
        other.replay()
        self.assertEqual(selector.item(), -1)
        graph.replay()
        self.assertEqual(selector.item(), 0)

    def test_packet_counts_exceeding_wave_size_and_ring_wrap(self):
        for count in (64, 257):
            with self.subTest(count=count):
                data = st.empty(count * 4, device='cuda', dtype=st.uint8)
                graph = cuda.CUDAGraph(backend=self.backend)
                self.addCleanup(graph.reset)
                with cuda.graph(graph):
                    for i in range(count):
                        cuda.memset(data.data_ptr() + 4 * i, i % 255 + 1, 4)
                self.assertEqual(graph.snowrt_info.packet_count, count)
                expected = [i % 255 + 1 for i in range(count) for _ in range(4)]
                for _ in range(2048 // count + 2):
                    data.zero_()
                    graph.replay()
                    self.assertEqual(data.tolist(), expected)
                graph.reset()

    def test_backend_kept_per_graph(self):
        data = st.zeros(256, device='cuda', dtype=st.uint8)
        graphs = []
        for value, backend in enumerate(('hip', 'snowrt_device'), start=1):
            graph = cuda.CUDAGraph(backend=backend)
            self.addCleanup(graph.reset)
            with cuda.graph(graph):
                cuda.memset(data.data_ptr(), value, 256)
            graphs.append(graph)
        for i in (1, 0, 1, 0):
            graphs[i].replay()
            self.assertEqual(data.tolist(), [i + 1] * 256)


if __name__ == '__main__':
    unittest.main()
