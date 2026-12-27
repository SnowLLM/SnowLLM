# SPDX-License-Identifier: Apache-2.0
import asyncio
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import _harness
from snowllm import tensor as st

from snowllm import _capi, _platform, device_alloc
from snowllm.engine import runner
from snowllm.errors import SnowLLMError
from snowllm.execution import ExecutionScheduler
from snowllm.ops import _common

TEST_TAGS = ('hip_shim', 'unit')


class WindowsMemoryErrorTests(unittest.TestCase):
    def test_residency_after_multiple_allocations_touches_each_page_then_syncs_once(self):
        import mmap
        page = mmap.PAGESIZE
        events = []
        def touch(view, value):
            self.assertEqual(value, 0)
            events.extend(view.data_ptr() + i * view.stride(0) for i in range(view.numel()))

        with (patch.object(st.Tensor, 'bitwise_or_', touch),
              patch.object(st.cuda.Stream, 'synchronize', lambda _: events.append('sync'))):
            a = st.empty(2 * page + 1, dtype=st.uint8, device='cuda')
            b = st.empty(page + 1, dtype=st.uint8, device='cuda')
            self.assertEqual(events, [])
            with patch.object(_platform, 'WINDOWS', False):
                device_alloc.ensure_resident(a, b, stage='test')
            self.assertEqual(events, [])
            with patch.object(_platform, 'WINDOWS', True):
                device_alloc.ensure_resident(a, None, b[1:], stage='test')
            expected = []
            for block in (a, b[1:]):
                start = block.data_ptr()
                expected.append(start)
                expected.extend(range((start // page + 1) * page, start + block.nbytes, page))
            self.assertEqual(events, expected + ['sync'])

    def test_residency_reports_submission_and_sync_failures_without_capacity_retry(self):
        def performance(info, size):
            info._obj.PageSize = 4096
            info._obj.CommitTotal = 97 << 18
            info._obj.CommitLimit = 98 << 18
            info._obj.PhysicalAvailable = 3 << 18
            info._obj.PhysicalTotal = 32 << 18
            return True

        block = st.empty(8192, dtype=st.uint8, device='cuda')
        for failing in ('launch', 'sync'):
            cause = st.AcceleratorError('HIP status 719')
            with (self.subTest(failing=failing), patch.object(_platform, 'WINDOWS', True),
                  patch.object(_platform, 'K32', SimpleNamespace(K32GetPerformanceInfo=performance)),
                  patch.object(st.Tensor, 'bitwise_or_', side_effect=cause if failing == 'launch' else None),
                  patch.object(st.cuda.Stream, 'synchronize', side_effect=cause if failing == 'sync' else None),
                  self.assertRaises(device_alloc.ResidencyError) as error):
                device_alloc.ensure_resident(block, stage='before weight loading')
            self.assertIs(error.exception.__cause__, cause)
            failure, memory, docs, issue = str(error.exception).splitlines()
            self.assertEqual(failure, 'GPU residency check failed before weight loading. HIP status 719')
            self.assertEqual(memory, 'buffers=1 (8192 B) | commit=97.00/98.00 GiB | RAM available=3.00/32.00 GiB')
            self.assertIn(_platform.WINDOWS_PAGEFILE_GUIDE, docs)
            self.assertIn('https://github.com/SnowLLM/SnowLLM/issues/new?template=01-bug.yml', issue)

    def test_late_launch_failure_keeps_original_error_if_commit_query_fails(self):
        scheduler = ExecutionScheduler()
        self.addCleanup(scheduler.shutdown)
        cause = RuntimeError('file_reader_read: hip status 719')
        with (patch.object(_platform, 'WINDOWS', True),
              patch.object(_platform, 'windows_memory_info', side_effect=OSError()),
              self.assertRaisesRegex(SnowLLMError, 'model startup.*file_reader_read.*719') as error):
            scheduler.build(Mock(side_effect=cause))
        self.assertIs(error.exception.__cause__, cause)
        self.assertIn('windows-pagefile', scheduler.failed)
        self.assertIn('Open an issue', scheduler.failed)
        self.assertEqual(len(scheduler.failed.splitlines()), 4)
        self.assertEqual(scheduler.failed.splitlines()[1], 'commit=unavailable | RAM available=unavailable')
        self.assertNotIn('residency check', scheduler.failed)

    def test_cleanup_failure_preserves_the_original_residency_diagnostic(self):
        block = st.empty(4096, dtype=st.uint8, device='cuda')
        for cleanup in ('wrapper', 'finalizer'):
            scheduler = ExecutionScheduler()
            self.addCleanup(scheduler.shutdown)

            def load():
                try:
                    device_alloc.ensure_resident(block, stage='before draft weight loading')
                except device_alloc.ResidencyError as exc:
                    if cleanup == 'wrapper':
                        raise RuntimeError('context cleanup failed') from exc
                    device_alloc.finalize(Mock(side_effect=RuntimeError('hipFree: HIP status 719')))
                    raise

            cause = st.AcceleratorError('hipStreamSynchronize:\nHIP status 719')
            with (self.subTest(cleanup=cleanup), patch.object(_platform, 'WINDOWS', True),
                  patch.object(_platform, 'windows_memory_info', return_value=(1, 2, 3, 4)),
                  patch.object(device_alloc, '_cleanup_failure', None),
                  patch.object(st.Tensor, 'bitwise_or_'),
                  patch.object(st.cuda.Stream, 'synchronize', side_effect=cause),
                  self.assertRaises(device_alloc.ResidencyError) as error):
                scheduler.build(load)
            self.assertEqual(str(error.exception), scheduler.failed)
            self.assertEqual(len(scheduler.failed.splitlines()), 4)
            self.assertIn('before draft weight loading. hipStreamSynchronize: HIP status 719', scheduler.failed)
            self.assertNotIn('hipFree', scheduler.failed)
            self.assertEqual(scheduler.failed.count('windows-pagefile'), 1)
            self.assertEqual(scheduler.failed.count('01-bug.yml'), 1)
            with self.assertRaisesRegex(RuntimeError, '719'):
                scheduler.build(lambda: self.fail('failed executor must reject new work'))

    def test_secondary_hip_free_failure_does_not_hide_the_failed_reader(self):
        scheduler = ExecutionScheduler()
        self.addCleanup(scheduler.shutdown)

        def load():
            try:
                raise RuntimeError('file_reader_read: hip status 719')
            finally:
                raise RuntimeError('hipFree: HIP status 719')

        with (patch.object(_platform, 'WINDOWS', True),
              patch.object(_platform, 'windows_memory_info', return_value=(1, 2, 3, 4)),
              self.assertRaises(device_alloc.WindowsExecutionError) as error):
            scheduler.build(load)
        self.assertIn('file_reader_read: hip status 719', scheduler.failed)
        self.assertNotIn('hipFree', scheduler.failed)
        self.assertIn('hipFree', str(error.exception.__cause__))
        self.assertEqual(str(error.exception), scheduler.failed)

    def test_inference_failure_is_reported_even_after_successful_probe(self):
        scheduler = ExecutionScheduler()
        self.addCleanup(scheduler.shutdown)
        block = st.empty(4096, dtype=st.uint8, device='cuda')
        context = SimpleNamespace(activate=Mock())
        cause = RuntimeError('hipStreamSynchronize: hipErrorLaunchFailure (HIP status 719)')
        with (patch.object(_platform, 'WINDOWS', True),
              patch.object(_platform, 'windows_memory_info', return_value=(4 << 30, 10 << 30, 3 << 30, 8 << 30)),
              patch.object(st.Tensor, 'bitwise_or_'), patch.object(st.cuda.Stream, 'synchronize')):
            scheduler.build(lambda: device_alloc.ensure_resident(block, stage='before weight loading'))
            with self.assertRaisesRegex(SnowLLMError, 'model execution.*hipStreamSynchronize.*719') as error:
                asyncio.run(scheduler.run(Mock(side_effect=cause), context=context))
        self.assertIs(error.exception.__cause__, cause)
        self.assertEqual(scheduler.failed, str(error.exception))
        self.assertIn('4.00/10.00 GiB', scheduler.failed)
        self.assertIn('RAM available=3.00/8.00 GiB', scheduler.failed)
        self.assertNotIn('buffers=', scheduler.failed)
        self.assertNotIn('residency check', scheduler.failed)

    def test_host_preflight_reserves_cpu_and_gpu_commit_before_releasing_guard(self):
        def performance(info, size):
            info._obj.PageSize = 4096
            info._obj.CommitLimit = info._obj.CommitTotal = 100
            return True

        kernel = SimpleNamespace(K32GetPerformanceInfo=performance,
                                 VirtualAlloc=Mock(return_value=1234),
                                 VirtualFree=Mock(return_value=True))
        with patch.object(_platform, 'WINDOWS', True), patch.object(_platform, 'K32', kernel):
            _platform.prepare_host_commit(8192)
        kernel.VirtualAlloc.assert_called_once_with(None, 2 * 8192 + (256 << 20), 0x3000, 0x04)
        kernel.VirtualFree.assert_called_once_with(1234, 0, 0x8000)

    def test_host_buffer_preflights_before_mapping(self):
        events = []
        with patch.object(_common, 'prepare_host_commit', side_effect=lambda n: events.append(n)), \
             patch.object(_common.mmap, 'mmap', side_effect=OSError('stop before allocating')):
            with self.assertRaisesRegex(OSError, 'stop before allocating'):
                _common._host_buffer(8192)
        self.assertEqual(events, [_common._host_buffer_size(8192)])

    def test_linux_host_preflight_does_not_call_windows(self):
        with patch.object(_platform, 'WINDOWS', False), \
             patch.object(_platform, '_prepare_commit', side_effect=AssertionError()):
            _platform.prepare_host_commit(8192)

    def guidance(self, error):
        text = str(error)
        self.assertIn("SnowLLM recommends", text)
        self.assertIn("physical RAM capacity", text)
        self.assertIn("page file's Initial size and Maximum size", text)
        self.assertNotIn("GPU's total memory (VRAM)", text)
        self.assertIn('https://snowllm.dev/docs/guides/windows-pagefile', text)

    def test_commit_failure_retains_windows_cause_and_adds_guidance(self):
        def performance(info, size):
            info._obj.PageSize = 4096
            info._obj.CommitLimit = info._obj.CommitTotal = 100
            return True

        kernel = SimpleNamespace(K32GetPerformanceInfo=performance,
                                 VirtualAlloc=Mock(return_value=None), VirtualFree=Mock())
        with patch.object(_platform, 'WINDOWS', True), patch.object(_platform, 'K32', kernel), \
             patch('snowllm.device_alloc.routing', return_value=False), \
             patch.object(ctypes, 'get_last_error', return_value=1455, create=True), \
             patch.object(ctypes, 'WinError', return_value=OSError('paging file too small'), create=True):
            with self.assertRaises(MemoryError) as error:
                _platform.prepare_gpu_commit(8192)
        self.guidance(error.exception)
        self.assertIn('8192 GPU bytes', str(error.exception))
        self.assertIn('paging file too small', str(error.exception))
        kernel.VirtualFree.assert_not_called()

    def test_kv_commit_failure_preserves_the_budget_and_cause(self):
        from snowllm.engine.resources import PoolPlan
        model_runner = object.__new__(runner.Runner)
        model_runner.model = SimpleNamespace()
        model_runner.gpu_util = .8
        model_runner._allowance = lambda: 4096
        plan = PoolPlan(lambda n: n*100, minimum=10, requested=20)
        cause = MemoryError('commit exhausted')
        with patch.object(runner, 'prepare_gpu_commit', side_effect=cause) as prepare:
            with self.assertRaises(MemoryError) as error:
                model_runner._pool_capacity(plan)
        self.assertIs(error.exception, cause)
        self.assertEqual(model_runner.gpu_util, .8)
        prepare.assert_called_once_with(2000)

    def test_both_snow_factories_preserve_oom_type_and_cause(self):
        for function, name in ((_common.empty_bytes, 'empty'), (_common.zero_bytes, 'zeros')):
            with self.subTest(allocator=name):
                cause = st.OutOfMemoryError('HIP out of memory: requested 8192 bytes')
                with patch.object(_common, 'WINDOWS', True), \
                     patch('snowllm.snow.storage.buffer', side_effect=cause):
                    with self.assertRaises(st.OutOfMemoryError) as error:
                        function(8192)
                self.guidance(error.exception)
                self.assertIn('requested 8192 bytes', str(error.exception))
                self.assertIs(error.exception.__cause__, cause)

    def test_linux_allocation_failure_is_unchanged(self):
        cause = st.OutOfMemoryError('HIP out of memory')
        with patch.object(_common, 'WINDOWS', False), \
             patch('snowllm.snow.storage.buffer', side_effect=cause):
            with self.assertRaises(st.OutOfMemoryError) as error:
                _common.empty_bytes(8192)
        self.assertIs(error.exception, cause)

    def test_only_windows_native_oom_gets_pagefile_guidance(self):
        for windows, status in ((True, 2), (False, 2), (True, 1)):
            with self.subTest(windows=windows, status=status), \
                 patch.object(_capi, 'WINDOWS', windows), \
                 patch.object(_capi.lib, 'snowllm_error_string', return_value=b'original HIP error'):
                with self.assertRaises(_capi.SnowLLMError) as error:
                    _capi.check(status, 'allocation')
                self.assertIn(f'allocation: hip status {status}: original HIP error', str(error.exception))
                if windows and status == 2:
                    self.guidance(error.exception)
                else:
                    self.assertNotIn('page file', str(error.exception))


if __name__ == '__main__':
    unittest.main()
