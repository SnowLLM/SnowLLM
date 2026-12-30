# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
import ctypes
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

from snowllm import _platform, device_alloc, host_alloc, tensor
from snowllm.tensor import cuda
from _test_tags import tags

TEST_TAGS = ('cpu', 'unit', 'planner')


class HipStartupTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND='2')
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('SNOWLLM_HIP_WAIT', None)

        def allocate(ptr, size):
            ptr.value = 1234
            return 0

        self.hip = Mock()
        self.hip.hipMalloc.side_effect = allocate
        self.hip.hipMemsetAsync.return_value = self.hip.hipStreamSynchronize.return_value = 0
        self.hip.hipFree.return_value = self.hip.hipMemGetInfo.return_value = 0
        self.device = Mock(return_value=1)
        for p in (patch.multiple(cuda, _hip=Mock(return_value=self.hip), current_device=self.device,
                                 _wait_configured=set(), _warmed_devices=set(), _graph_bytes={},
                                 _blocks={}, _live={}, _counts={}, _local=threading.local()),
                  patch.object(host_alloc, '_enabled', False), patch.object(device_alloc, '_guard', None),
                  patch.object(_platform, 'WINDOWS', False)):
            p.start()
            self.addCleanup(p.stop)

    def test_planning_charges_only_the_first_host_to_device_copy(self):
        from snowllm import snow

        source = tensor.empty(2560, dtype=tensor.bfloat16, device='meta_cpu')
        trace = Mock()
        with tensor.observe(trace):
            view = source.view(-1)
            trace.note.assert_not_called()
            weight = snow.to_device(view)
            self.assertIsNot(weight.untyped_storage(), source.untyped_storage())
            self.assertEqual(weight.nbytes, 5120)
            self.assertIs(snow.to_device(weight), weight)
            trace.note.assert_called_once_with(weight)
        self.assertFalse(self.hip.method_calls)

    def test_default_level_zero_uses_low_cpu_wait(self):
        os.environ.pop('SNOWLLM_GRAPH_BACKEND')
        self.assertTrue(cuda.gpu_scheduler_enabled())
        self.assertEqual(cuda.graph_backend(), 'hip')
        for windows in (True, False):
            with patch.object(_platform, 'WINDOWS', windows):
                self.assertEqual(cuda.hip_wait_policy(), 'event+blocking' if windows else 'blocking')

    def test_scheduler_off_keeps_runtime_defaults(self):
        os.environ['SNOWLLM_GRAPH_BACKEND'] = 'off'
        for windows in (True, False):
            with patch.object(_platform, 'WINDOWS', windows):
                self.assertEqual(cuda.hip_wait_policy(), 'default')
                cuda._configure_hip_wait()
        self.assertFalse(self.hip.method_calls)

    def test_low_cpu_only_selects_device_blocking_on_level_zero(self):
        def read(ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint))[0] = 4
            return 0

        self.hip.hipGetDeviceFlags.side_effect = read
        for backend in ('0', '2', '1'):
            os.environ['SNOWLLM_GRAPH_BACKEND'] = backend
            for windows in (True, False):
                with self.subTest(backend=backend, windows=windows), patch.object(_platform, 'WINDOWS', windows):
                    self.hip.reset_mock()
                    if backend == '0':
                        self.assertEqual(cuda.hip_wait_policy(), 'event+blocking' if windows else 'blocking')
                        cuda._configure_hip_wait()
                        self.hip.hipGetDeviceFlags.assert_called_once()
                    else:
                        self.assertEqual(cuda.hip_wait_policy(), 'default')
                        cuda._configure_hip_wait()
                        self.assertFalse(self.hip.method_calls)

    def test_hip_names_default_to_low_cpu(self):
        for name in ('hip', 'hip_hybrid', '0'):
            with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND=name):
                self.assertEqual(cuda.hip_wait_policy(), 'blocking')
                with patch.dict(os.environ, SNOWLLM_HIP_WAIT='low_cpu'):
                    self.assertEqual(cuda.hip_wait_policy(), 'blocking')

    def test_spin_only_changes_level_zero_and_preserves_other_flags(self):
        def read(ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint))[0] = next(values)
            return 0

        self.hip.hipGetDeviceFlags.side_effect = read
        self.hip.hipSetDeviceFlags.return_value = 0
        for windows in (True, False):
            with self.subTest(windows=windows), patch.object(_platform, 'WINDOWS', windows):
                self.hip.reset_mock()
                for backend in ('1', '2'):
                    with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND=backend, SNOWLLM_HIP_WAIT='spin'):
                        cuda._configure_hip_wait()
                self.assertFalse(self.hip.method_calls)
                values = iter((0x1c, 0x19, 0x19, 0x1c, 0x1c))
                with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND='0', SNOWLLM_HIP_WAIT='spin'):
                    self.assertEqual(cuda.hip_wait_policy(), 'spin')
                    cuda._configure_hip_wait()
                    cuda._configure_hip_wait()
                    self.hip.hipSetDeviceFlags.assert_called_once_with(0x19)
                    with self.assertRaisesRegex(cuda.AcceleratorError, 'expected 0x19'):
                        cuda._configure_hip_wait()

    def test_bad_wait_choice_fails_before_hip_calls(self):
        os.environ['SNOWLLM_GRAPH_BACKEND'] = '0'
        for setting in ('unknown', 'event', 'slots', 'blocking', 'default'):
            with patch.dict(os.environ, SNOWLLM_HIP_WAIT=setting):
                with self.assertRaisesRegex(cuda.AcceleratorError, 'SNOWLLM_HIP_WAIT'):
                    cuda._configure_hip_wait()
        self.assertFalse(self.hip.method_calls)

    def test_blocking_wait_preserves_other_flags_and_checks_result(self):
        os.environ['SNOWLLM_GRAPH_BACKEND'] = '0'
        values = iter((0x19, 0x1c, 0x1c, 0x19, 0x19))

        def read(ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint))[0] = next(values)
            return 0

        self.hip.hipGetDeviceFlags.side_effect = read
        self.hip.hipSetDeviceFlags.return_value = 0
        with patch.object(_platform, 'WINDOWS', True):
            cuda._configure_hip_wait()
            cuda._configure_hip_wait()
            self.hip.hipSetDeviceFlags.assert_called_once_with(0x1c)
            with self.assertRaisesRegex(cuda.AcceleratorError, 'expected 0x1c'):
                cuda._configure_hip_wait()

    def test_device_wait_configured_once_before_first_allocation(self):
        with patch.object(cuda, '_configure_hip_wait') as configure:
            self.hip.attach_mock(configure, 'configure')
            cuda.warmup_device()
            cuda.warmup_device()
            configure.assert_called_once_with()
            self.assertEqual(self.hip.method_calls[:2], [call.configure(), call.hipMalloc(ANY, 4096)])

    def test_wait_configured_before_stream_created_ahead_of_warmup(self):
        self.hip.hipStreamCreateWithPriority.return_value = 0
        self.hip.hipStreamDestroy.return_value = 0
        with patch.object(cuda, '_configure_hip_wait') as configure:
            self.hip.attach_mock(configure, 'configure')
            stream = cuda.Stream()
            cuda.warmup_device()
            configure.assert_called_once_with()
            self.assertEqual(self.hip.method_calls[:2], [call.configure(), call.hipStreamCreateWithPriority(ANY, 1, 0)])
            stream._release()

    def test_rejected_wait_policy_stops_before_dispatch(self):
        os.environ['SNOWLLM_GRAPH_BACKEND'] = '0'
        self.hip.hipGetDeviceFlags.return_value = 0
        self.hip.hipSetDeviceFlags.return_value = 1
        self.hip.hipGetErrorName.return_value = b'hipErrorInvalidValue'
        with patch.object(_platform, 'WINDOWS', True):
            with self.assertRaisesRegex(cuda.AcceleratorError, 'hipSetDeviceFlags'):
                cuda.warmup_device()
        self.hip.hipMalloc.assert_not_called()
        self.assertNotIn(1, cuda._warmed_devices)

    def test_first_budget_includes_dispatch_cost_without_probe_storage(self):
        _platform.device_mem_info()
        for _ in range(2):
            cuda.warmup_device()
            _platform.device_mem_info()
        self.assertEqual(self.hip.method_calls, [
            call.hipMemGetInfo(ANY, ANY), call.hipMalloc(ANY, 4096),
            call.hipMemsetAsync(1234, 0, 4096, 0), call.hipStreamSynchronize(0),
            call.hipFree(1234), call.hipMemGetInfo(ANY, ANY), call.hipMemGetInfo(ANY, ANY)])
        self.assertEqual(cuda.memory_allocated(), 0)
        self.device.return_value = 2
        cuda.warmup_device()
        self.assertEqual(self.hip.hipFree.call_count, 2)

    def test_failed_dispatch_releases_buffer_and_allows_retry(self):
        self.hip.hipStreamSynchronize.side_effect = [RuntimeError('sync'), 0]
        with self.assertRaisesRegex(RuntimeError, 'sync'):
            cuda.warmup_device()
        self.hip.hipMemGetInfo.assert_not_called()
        self.hip.hipFree.assert_called_once_with(1234)
        self.assertEqual(cuda.memory_allocated(), 0)
        cuda.warmup_device()
        self.assertEqual(self.hip.hipMalloc.call_count, 2)

    def test_graph_budget_excludes_persistent_driver_cost(self):
        probe = Mock()
        with (patch.object(cuda, 'CUDAGraph', return_value=probe),
              patch.object(cuda, 'graph', return_value=nullcontext()),
              patch.object(cuda, 'mem_get_info', side_effect=[(100, 200), (108, 200)])):
            self.assertEqual(cuda.warmup_device(graphs=True), 8)
            self.assertEqual(cuda.warmup_device(graphs=True), 8)
            self.assertEqual(cuda.warmup_device(), 0)
        probe.reset.assert_called_once()
        self.hip.hipFree.assert_called_once_with(1234)

    def test_observation_and_capture_do_not_touch_hip(self):
        with tensor.observe(object()):
            cuda.warmup_device()
        with patch.object(cuda._local, 'capture', object(), create=True):
            cuda.warmup_device()
        self.device.assert_not_called()
        self.assertFalse(self.hip.method_calls)

    def test_windows_graph_warmup_measures_resident_delta(self):
        adapter = SimpleNamespace(uma=True, dedicated=500, memory_info=Mock())
        adapter.memory_info.side_effect = [(450, 380), (400, 364)]
        with (patch.object(cuda, 'CUDAGraph'), patch.object(cuda, 'graph', return_value=nullcontext()),
              patch.object(_platform, 'WINDOWS', True),
              patch.object(device_alloc, 'ensure_resident') as check,
              patch.object(_platform, 'prepare_gpu_commit'),
              patch.object(_platform, '_windows_adapter', return_value=adapter),
              patch.object(_platform, '_mapped_host_bytes', return_value=80),
              patch.object(cuda, 'memory_reserved', return_value=0)):
            self.assertEqual(cuda.warmup_device(graphs=True), 16)
            check.assert_called_once()
            self.assertEqual(check.call_args.args[0].data_ptr(), 1234)
        self.hip.hipMemGetInfo.assert_not_called()

    @tags('hip_shim')
    def test_windows_pinned_pool_and_disk_stream_use_released_bytes(self):
        from snowllm.engine.startup import windows_driver_costs
        for disk, samples, expected in ((True, (180, 150, 100), (50, 30)),
                                        (False, (150, 100), (50, 0)),
                                        (True, (180, 180, 180), (0, 0))):
            snapshots = [SimpleNamespace(resident=n) for n in samples]
            with (self.subTest(samples=samples), patch.object(_platform, 'WINDOWS', True),
                  patch.object(_platform, 'device_memory_snapshot', side_effect=snapshots),
                  patch('snowllm.engine.graphs._capture_stream') as capture,
                  patch('snowllm.engine.host_io.pinned_tensor') as pinned,
                  patch.object(cuda, 'Stream') as stream):
                self.assertEqual(windows_driver_costs(graphs=True, disk=disk), expected)
                capture.assert_called_once_with(stream, 1)
                pinned.assert_called_once_with((1,), tensor.int32)
                self.assertEqual(stream.call_count, int(disk))
        self.assertEqual(windows_driver_costs(graphs=True, disk=True), (0, 0))
        self.assertFalse(self.hip.method_calls)

    def test_host_and_windows_guard_preserve_allocator_routing(self):
        for host, prefix in ((True, 'host'), (False, 'device')):
            lib = Mock()
            alloc = getattr(lib, f'snowllm_{prefix}_alloc')
            alloc.return_value = 2345
            with (self.subTest(host=host),
                  patch.dict(sys.modules, {'snowllm._capi': SimpleNamespace(lib=lib)}),
                  patch.object(host_alloc, '_enabled', host),
                  patch.object(device_alloc, 'ensure_resident'),
                  patch.object(device_alloc, 'native_enabled', return_value=not host),
                  patch.object(_platform, 'WINDOWS', True), patch.object(cuda, '_warmed_devices', set()),
                  patch.object(_platform, '_windows_device_mem_info', return_value=(42, 100)) as query):
                cuda.warmup_device()
                self.assertEqual(_platform.device_mem_info(), (42, 100))
                alloc.assert_called_once_with(4096, 1, 0)
                getattr(lib, f'snowllm_{prefix}_free').assert_called_once_with(2345, 4096, 1, 0)
                query.assert_called_once_with(1, 0, 0, host_change=0)
        self.hip.hipMalloc.assert_not_called()
