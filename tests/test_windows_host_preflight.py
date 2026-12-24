# SPDX-License-Identifier: Apache-2.0
import contextlib
import mmap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from snowllm import _platform, capacity, ops
from snowllm.checkpoint import reader
from snowllm.checkpoint.gguf import sequential
from snowllm.engine.host_io import pinned_tensor
from snowllm.errors import CapacityError, SnowLLMError
from snowllm.ops import _common

TEST_TAGS = ('hip_shim', 'unit')
MIB = 1 << 20
PAGE = mmap.PAGESIZE


class WindowsHostPreflightTests(unittest.TestCase):
    def setUp(self):
        self.adapter = SimpleNamespace(uma=True, dedicated=16 << 30, shared=8 << 30,
                                       mapping_limit=7 << 30, desc=_platform._AdapterDesc(),
                                       memory_info=Mock(return_value=(23 << 30, 20 << 30)))
        self.adapter.desc.luid[0] = 0x12345678
        self.adapter.desc.dedicated = self.adapter.dedicated
        self.adapter.desc.shared = self.adapter.shared
        self.shared_free = 137 * MIB
        context = contextlib.ExitStack()
        self.addCleanup(context.close)
        context.enter_context(patch.multiple(
            _platform, WINDOWS=True, host_available=lambda: 4 << 30, host_total=lambda: 16 << 30,
            _windows_adapter=lambda device: self.adapter if device == 2 else None,
            _segment_query=lambda: self.query))
        context.enter_context(patch.object(torch.version, 'hip', 'test'))
        context.enter_context(patch.object(torch.cuda, 'current_device', return_value=2))
        context.enter_context(patch.multiple(capacity, _host_reserved=0, _host_pageable=0,
                                             budget=capacity.MemoryBudget()))
        context.enter_context(patch.multiple(_common, WINDOWS=True, _host_pinned=0))

    def query(self, request):
        stats = request._obj
        self.assertEqual(stats.luid.low, self.adapter.desc.luid[0])
        if stats.kind == 0:
            stats.result.segment_count = 3
        else:
            self.assertEqual(stats.kind, 3)
            stats.result.segment.aperture = int(stats.segment != 0)
            stats.result.segment.resident = (14 << 30, 5 << 30, (3 << 30) - self.shared_free)[stats.segment]
        return 0

    def test_residency_includes_other_clients_and_counts_our_mappings_once(self):
        self.assertEqual(_platform.windows_segment_room(2), (2 << 30, 137 * MIB))
        with patch.object(_common, '_host_pinned', 5 << 30):
            self.assertEqual(capacity.host_room(5 << 30), 137 * MIB)
            self.shared_free = 128 * MIB
            capacity.check_host(128 * MIB, 5 << 30)
            with self.assertRaisesRegex(CapacityError, 'Windows shared GPU memory budget') as caught:
                capacity.check_host(192 * MIB, 5 << 30)
            self.assertEqual(caught.exception.gpu_shortfall, 0)
            self.shared_free = -PAGE
            self.assertEqual(capacity.host_room(), 0)

    def test_existing_tighter_limits_and_failed_query(self):
        self.adapter.memory_info.return_value = (21 << 30, (21 << 30) - 32 * MIB)
        self.assertEqual(capacity.host_room(), 32 * MIB)
        self.adapter.memory_info.return_value = (23 << 30, 20 << 30)
        for failure in (Mock(return_value=None), Mock(return_value=lambda request: 1),
                        Mock(return_value=Mock(side_effect=OSError()))):
            with patch.object(_platform, '_segment_query', failure):
                self.assertEqual(capacity.host_room(), 3 << 30)
        self.adapter.uma = False
        with patch.object(_platform, '_segment_query', side_effect=AssertionError()):
            self.assertEqual(capacity.host_room(), 4 << 30)

    def test_page_rounded_mapping_stops_before_registration(self):
        self.shared_free = _common.HOST_ALIGN + PAGE + 1
        expected = _common.HOST_ALIGN + 2 * PAGE
        with ops.dry_load() as dry, ops.host_memory():
            weight = ops.empty_bytes(PAGE + 1)
            self.assertEqual(dry.pinned_host, expected)
        with patch.object(_common, '_register', side_effect=AssertionError()), ops.host_memory():
            with self.assertRaisesRegex(SnowLLMError, f'host mapping needs {expected} bytes'):
                ops.empty_bytes(weight.numel())
        self.assertEqual(_common._host_pinned, 0)

    def test_pinned_cache_miss_checked_at_torch_size(self):
        self.shared_free = 3 * PAGE
        with ops.dry_load() as dry:
            buffer = pinned_tensor((3 * PAGE,), torch.uint8)
            self.assertEqual(dry.pinned_host, 4 * PAGE)
        with patch.object(torch, 'empty', side_effect=AssertionError()):
            with self.assertRaisesRegex(SnowLLMError, f'host mapping needs {4 * PAGE} bytes'):
                pinned_tensor(buffer.shape, buffer.dtype)
        self.assertEqual(capacity._host_reserved, 0)

    def test_cpu_and_mapped_charges_roll_back_independently(self):
        with patch('snowllm.host_alloc.refresh_limit', side_effect=SnowLLMError('limit')):
            with self.assertRaisesRegex(SnowLLMError, 'limit'):
                capacity.reserve_host(PAGE)
        self.assertEqual((capacity._host_reserved, capacity._host_pageable), (0, 0))
        capacity.reserve_host(PAGE)
        self.addCleanup(capacity.release_host, PAGE)
        with patch.object(torch, 'empty', side_effect=MemoryError()):
            with self.assertRaises(MemoryError):
                pinned_tensor((3 * PAGE,), torch.uint8)
        self.assertEqual((capacity._host_reserved, capacity._host_pageable), (PAGE, PAGE))
        self.assertEqual(_platform._mapped_host_bytes(), 0)

    def test_optional_gguf_read_ahead_obeys_rounded_banks_and_live_room(self):
        reads = sequential.WeightReads()
        reads.requests = [('sample', [('weights', 0, sequential.WINDOW * 2)])]
        with patch.object(sequential, 'SequentialReads', side_effect=CapacityError('late pressure')) as create:
            with reads.loading(False):
                self.assertIsNone(reads.reader)
            create.assert_not_called()
            self.shared_free = 256 * MIB
            with reads.loading(False):
                self.assertIsNone(reads.reader)
            create.assert_called_once()

    def test_host_only_reader_bypasses_full_shared_segment(self):
        self.shared_free = 0
        with patch.object(reader.lib, 'snowllm_file_reader_create', side_effect=AssertionError()), \
             patch.object(reader.lib, 'snowllm_file_reader_create_host', return_value=123), \
             patch.object(reader.lib, 'snowllm_file_reader_destroy') as destroy:
            with self.assertRaisesRegex(SnowLLMError, 'Windows shared GPU memory budget'):
                reader.FileReader(8, 4 * MIB, 12)
            with reader.FileReader(8, 4 * MIB, 12, host_only=True):
                self.assertEqual(capacity._host_reserved, 48 * MIB)
                self.assertEqual(_platform._mapped_host_bytes(), 0)
            destroy.assert_called_once_with(123)
        self.assertEqual((capacity._host_reserved, capacity._host_pageable), (0, 0))

    def test_native_reader_rejection_preserves_reason_and_releases_charge(self):
        pressure = CapacityError('hipHostMalloc denied')
        guard = SimpleNamespace(clear_rejection=Mock(), take_rejection=Mock(return_value=pressure))
        with patch.object(reader, 'device_alloc', guard), patch.object(reader, 'WINDOWS', True), \
             patch.object(reader.lib, 'snowllm_file_reader_create', return_value=None):
            with self.assertRaises(CapacityError) as raised:
                reader.FileReader(8, 4 * MIB, 12)
        self.assertIs(raised.exception, pressure)
        guard.clear_rejection.assert_called_once()
        self.assertEqual((capacity._host_reserved, capacity._host_pageable), (0, 0))


if __name__ == '__main__':
    unittest.main()
