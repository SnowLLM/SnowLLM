# SPDX-License-Identifier: Apache-2.0
import os
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm.errors import SnowLLMError
from snowllm.tensor import _snowrt, cuda, scheduling

TEST_TAGS = ('hip_shim', 'unit')


class DecodeControlTests(unittest.TestCase):
    def test_decode_modes_share_the_native_control_layout(self):
        from snowllm.engine.device_decode import DeviceDecode
        from snowllm.engine.speculative.device_draft import DeviceDraft
        from snowllm.engine.speculative.device_mtp import DeviceMtp

        header = struct.pack('=5i3f', 2, 10, 20, 3, 1, .25, .5, 1.25)
        for loop, first_field in ((DeviceDecode, 'top_k'), (DeviceDraft, 'initial'), (DeviceMtp, 'prompt')):
            with self.subTest(loop=loop.__name__):
                state = loop.state_type()
                state.selector, state.emitted, state.limit = 2, 10, 20
                state.reason, state.interrupt = 3, 1
                state.presence, state.frequency, state.repetition = .25, .5, 1.25
                self.assertEqual(bytes(state)[:len(header)], header)
                self.assertEqual(getattr(loop.state_type, first_field).offset, len(header))


class HybridTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND='0')
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('SNOWLLM_HIP_WAIT', None)
        platform = patch.object(cuda._platform, 'WINDOWS', False)
        platform.start()
        self.addCleanup(platform.stop)
        self.stream = Mock()
        p = patch.object(cuda, 'current_stream', return_value=self.stream)
        p.start()
        self.addCleanup(p.stop)
        control = SimpleNamespace(host=Mock())
        control.host.numpy.return_value = [0]
        self.graphs = [Mock(backend='hip'), Mock(backend='hip')]
        self.plan = scheduling.dispatch(self.graphs, control)

    def test_event_wait_is_windows_only_and_requires_updated_dll(self):
        control = SimpleNamespace(host=Mock())
        control.host.numpy.return_value = [0]
        with patch.object(scheduling, 'library', return_value=SimpleNamespace()) as load:
            with patch.object(cuda._platform, 'WINDOWS', False):
                self.assertIsNone(scheduling.dispatch(self.graphs, control).event_wait)
            load.assert_not_called()
            with patch.object(cuda._platform, 'WINDOWS', True):
                with self.assertRaisesRegex(cuda.AcceleratorError, 'snowllm-kernels'):
                    scheduling.dispatch(self.graphs, control)
                with patch.dict(os.environ, SNOWLLM_HIP_WAIT='spin'):
                    self.assertIsNone(scheduling.dispatch(self.graphs, control).event_wait)

    def event_plan(self, lib):
        control = SimpleNamespace(host=Mock())
        control.host.numpy.return_value = [0]
        with (patch.object(cuda._platform, 'WINDOWS', True),
              patch.object(scheduling, 'library', return_value=lib)):
            return scheduling.dispatch(self.graphs, control)

    def test_native_completion_uses_original_stream_and_never_replays_on_error(self):
        lib = Mock()
        lib.snowllm_wait_create.return_value = 123
        plan = self.event_plan(lib)
        self.assertEqual(plan.wait_policy, 'event+blocking')
        fn = lib.snowllm_wait_stream
        fn.side_effect = lambda handle, stream: plan.selector.__setitem__(0, -1)
        plan.replay(1)
        fn.assert_called_once_with(123, self.stream.cuda_stream)
        self.stream.synchronize.assert_not_called()
        plan.selector[0] = 0
        fn.side_effect = None
        fn.return_value = b'failed wait'
        with self.assertRaisesRegex(cuda.AcceleratorError, 'failed wait'):
            plan.replay(1)
        self.assertTrue(plan.failed)
        with self.assertRaises(SnowLLMError):
            plan.replay(1)
        self.assertEqual(plan.launches, 2)
        lib.snowllm_wait_create.assert_called_once_with()
        del plan
        lib.snowllm_wait_destroy.assert_called_once_with(123)

    def test_event_wait_cleanup_and_allocation_failure(self):
        lib = Mock()
        lib.snowllm_wait_create.side_effect = [None, 123]
        with self.assertRaisesRegex(cuda.AcceleratorError, 'Cannot create'):
            self.event_plan(lib)
        lib.snowllm_wait_destroy.assert_not_called()
        plan = self.event_plan(lib)
        plan.reset()
        plan.reset()
        lib.snowllm_wait_destroy.assert_called_once_with(123)
        with self.assertRaisesRegex(cuda.AcceleratorError, 'closed'):
            plan.event_wait(0)
        lib.snowllm_wait_stream.assert_not_called()

    def test_levels_preserve_named_backends(self):
        for level, name in enumerate(('hip', 'snowrt_host', 'snowrt_device')):
            for backend in (str(level), name):
                with self.subTest(backend=backend), patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND=backend):
                    self.assertEqual(cuda.CUDAGraph().backend, name)
                    self.assertTrue(cuda.gpu_scheduler_enabled())

    def test_dispatch_rejects_empty_or_mixed_graphs_before_submission(self):
        for graphs in ([], [*self.graphs, Mock(backend='snowrt_host')]):
            with self.assertRaisesRegex(ValueError, 'same backend'):
                scheduling.dispatch(graphs, None)
        self.graphs[0].replay.assert_not_called()

    def test_dispatch_uses_the_selector_visible_to_the_submitter(self):
        control = SimpleNamespace(host=[11, 12], device=[21, 22])
        for backend, selector in (('snowrt_host', [11]), ('snowrt_device', [21])):
            graphs = [Mock(backend=backend)]
            with self.subTest(backend=backend), patch.object(cuda, 'GraphDispatch') as plan:
                self.assertIs(scheduling.dispatch(graphs, control), plan.return_value)
                plan.assert_called_once_with(graphs, selector)

    def test_host_read_only_waits_after_asynchronous_replay(self):
        for backend in cuda.GRAPH_BACKENDS:
            with self.subTest(backend=backend):
                self.stream.reset_mock()
                cuda.CUDAGraph(backend=backend).wait_for_host()
                self.assertEqual(self.stream.synchronize.call_count, int(backend == 'hip'))

    def test_missing_optional_and_required_symbols(self):
        with patch.object(scheduling, 'library', return_value=SimpleNamespace()):
            self.assertIsNone(scheduling.draft_step(cuda.I))
            with self.assertRaisesRegex(SnowLLMError, 'commit_rows'):
                scheduling.commit_rows()

    def test_all_backends_share_the_loaded_kernel_library(self):
        from snowllm import _capi

        with patch.object(_snowrt, 'bridge', side_effect=AssertionError):
            for backend in cuda.GRAPH_BACKENDS:
                with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND=backend):
                    self.assertIs(scheduling.library(), _capi.lib)

    def schedule(self, selectors):
        values = iter(selectors)
        self.stream.synchronize.side_effect = lambda: self.plan.selector.__setitem__(0, next(values))

    def test_read_after_completion_and_submit_before_consume(self):
        self.schedule([1, 0, -1])
        self.plan.start(4)
        self.graphs[0].replay.assert_called_once()
        self.stream.synchronize.assert_not_called()
        self.assertEqual(self.plan.wait_progress(0), (1, False))
        self.graphs[1].replay.assert_called_once()
        self.assertEqual(self.plan.wait_progress(0), (1, False))
        self.assertEqual(self.plan.wait_progress(0xffffffff), (3, True))
        self.assertEqual(self.plan.launches, 3)
        self.plan.selector[0] = 1
        self.schedule([-1])
        self.plan.replay(1)
        self.assertEqual(self.plan.launches, 4)
        self.plan.reset()
        for graph in self.graphs:
            graph.reset.assert_called_once()

    def test_invalid_selector_and_overrun_never_submit_an_extra_graph(self):
        self.schedule([2])
        with self.assertRaisesRegex(SnowLLMError, "transition"):
            self.plan.replay(2)
        self.assertEqual(self.plan.launches, 1)
        self.assertTrue(self.plan.failed)

    def test_bound_and_busy(self):
        self.schedule([1])
        self.plan.start(1)
        with self.assertRaises(SnowLLMError):
            self.plan.start(1)
        with self.assertRaises(SnowLLMError):
            self.plan.reset()
        with self.assertRaisesRegex(SnowLLMError, 'transition'):
            self.plan.wait_progress(0)
        self.graphs[1].replay.assert_not_called()

    def test_wait_failure_cannot_replay(self):
        self.stream.synchronize.side_effect = cuda.AcceleratorError("lost")
        with self.assertRaisesRegex(cuda.AcceleratorError, 'lost'):
            self.plan.replay(1)
        with self.assertRaises(SnowLLMError):
            self.plan.replay(1)
        self.graphs[0].replay.assert_called_once()
