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
                                       desc=_platform._AdapterDesc(),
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
        context.enter_context(patch.object(torch.cuda, 'memory_reserved', return_value=0))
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

    def test_readers_can_use_required_host_memory_before_offload(self):
        from snowllm.checkpoint import loader
        from snowllm.models import placement
        capacity.budget = capacity.MemoryBudget(max_gpu_mem_util=1, max_host_mem_gib=4)
        with patch.object(_platform, '_com', return_value=Mock()), \
             patch.object(_platform._WindowsAdapter, 'memory_info', return_value=(15 << 30, 1 << 30)) as info, \
             patch.object(reader.lib, 'snowllm_file_reader_create', return_value=123) as create, \
             patch.object(reader.lib, 'snowllm_file_reader_destroy'):
            self.adapter = _platform._WindowsAdapter(1, self.adapter.desc, True)
            self.assertEqual(placement.auto_budget(), 0)
            loader._check_host_plan({}, 0, staging=48*MIB)
            with self.assertRaises(CapacityError):
                loader._check_host_plan({}, 1, staging=48*MIB)
            with reader.FileReader(8, 4 * MIB, 12), reader.FileReader(8, 4 * MIB, 12):
                self.assertEqual(create.call_count, 2)
                self.assertEqual(_platform._mapped_host_bytes(), 96 * MIB)
                info.return_value = (15 << 30, (1 << 30) + 96 * MIB)
                self.assertEqual(placement.auto_budget(), 0)
                self.assertEqual(_platform._windows_device_mem_info(2, 0)[0], (14 << 30) - 96 * MIB)
                info.return_value = (18 << 30, (1 << 30) + 96 * MIB)
                self.assertEqual(placement.auto_budget(), self.shared_free)
            self.assertEqual(_platform._mapped_host_bytes(), 0)

    def test_device_fraction_and_absolute_caps_leave_only_the_remainder_for_weights(self):
        from snowllm.models import placement
        gib = 1 << 30
        self.adapter.memory_info.return_value = (15 * gib, 5 * gib)
        with patch.object(_common, '_host_pinned', 2 * gib), \
             patch.object(_platform, 'host_available', return_value=12 * gib), \
             patch.object(_platform, '_segment_query', return_value=None):
            for limits, extra in ((dict(max_gpu_mem_util=1.), 0), (dict(max_gpu_mem_util=.75), 1),
                                  (dict(max_gpu_mem_gib=8), 5), (dict(max_gpu_mem_gib=4), 6)):
                capacity.budget = capacity.MemoryBudget(max_host_mem_gib=12, **limits)
                with self.subTest(limits=limits):
                    self.assertEqual(placement.auto_budget(), extra * gib)
            capacity.budget = capacity.MemoryBudget(max_gpu_mem_gib=8, max_host_mem_gib=4)
            self.assertEqual(placement.auto_budget(), 2 * gib)
            with self.assertRaisesRegex(SnowLLMError, 'host memory budget'):
                capacity.check_host(2 * gib + 1, 2 * gib)

    def test_required_mapping_still_needs_available_dxgi_ram_and_shared_space(self):
        capacity.budget = capacity.MemoryBudget(max_gpu_mem_util=1)
        need = 48 * MIB
        self.adapter.memory_info.return_value = (15 << 30, (15 << 30) - need)
        with patch.object(_platform, '_segment_query', return_value=None):
            capacity.check_host(need)
            with self.assertRaisesRegex(CapacityError, 'Windows shared GPU memory budget'):
                capacity.check_host(need + 1)
        with patch.object(_platform, 'host_available', return_value=need - 1):
            with self.assertRaisesRegex(SnowLLMError, 'available host memory'):
                capacity.check_host(need)
        self.shared_free = need - 1
        with self.assertRaisesRegex(CapacityError, 'Windows shared GPU memory budget'):
            capacity.check_host(need)
        self.assertEqual(capacity._host_reserved, 0)

    def test_offload_respects_both_phases_and_only_mapped_bytes_use_dxgi(self):
        from snowllm.checkpoint import loader
        from snowllm.models import placement
        capacity.budget = capacity.MemoryBudget(max_gpu_mem_gib=12, max_host_mem_gib=1)
        kv = dict(reader_bytes=96*MIB, aux_host_peak=144*MIB, aux_mapped_peak=112*MIB,
                  engram_bytes=32*MIB)
        self.adapter.memory_info.return_value = ((12 << 30) + 224*MIB, (1 << 30) + 96*MIB)
        with patch.object(capacity, '_host_reserved', 96*MIB):
            self.assertEqual(loader._offload_budget(kv), 112*MIB)
            loader._check_host_plan(kv, 112*MIB)
            with self.assertRaisesRegex(CapacityError, f'host mapping needs {128*MIB + 1} bytes, '
                                                       f'but only {128*MIB} bytes remain'):
                loader._check_host_plan(kv, 112*MIB + 1)
            self.assertEqual(loader._offload_budget(kv, transient=48*MIB), 80*MIB)
            loader._check_host_plan(kv, 80*MIB, transient=48*MIB)
            with self.assertRaises(CapacityError):
                loader._check_host_plan(kv, 80*MIB + 1, transient=48*MIB)
            model = SimpleNamespace(device_map=SimpleNamespace(host_bytes=0))
            loader._set_host_reserve(model, kv)
            self.assertEqual(placement.host_budget(model), 112*MIB)
        self.shared_free += 96*MIB
        self.adapter.memory_info.return_value = ((12 << 30) + 224*MIB, 1 << 30)
        loader._set_host_reserve(model, kv, loaded=True)
        self.assertEqual(placement.host_budget(model), 112*MIB)
        self.assertEqual(model._placement_host_reserve, 144*MIB)

    def test_host_allocator_does_not_reserve_a_second_device_pool(self):
        self.adapter.memory_info.return_value = (15 << 30, 1 << 30)
        capacity.budget = capacity.MemoryBudget(max_gpu_mem_util=1.)
        with patch('snowllm.host_alloc.enabled', return_value=True):
            self.assertEqual(capacity.host_room(), self.shared_free)

    def test_runner_charges_only_pending_mappings_as_buffers_become_live(self):
        from snowllm.engine.runner import BaseRunner
        capacity.budget = capacity.MemoryBudget(max_gpu_mem_util=1.)
        model = SimpleNamespace(_placement_pageable=32*MIB)
        runner = SimpleNamespace(model=model, gpu_util=1., reserve_bytes=0, vision_bytes=0)
        for live in (0, 16*MIB, 64*MIB):
            model._placement_host_reserve = 96*MIB - live
            self.adapter.memory_info.return_value = (12 << 30, (4 << 30) + live)
            with self.subTest(live=live), patch.object(capacity, '_host_reserved', live), \
                 patch.object(_platform, '_torch_memory', return_value=(4 << 30, 0)):
                self.assertEqual(BaseRunner._allowance(runner), (8 << 30) - 64*MIB)

    def test_device_planning_replaces_readers_with_the_runtime_floor(self):
        from snowllm import engine
        from snowllm.engine import capacity as planning
        gib = 1 << 30
        reader_bytes, stage = 96*MIB, 8*MIB
        model = SimpleNamespace(config={'max_position_embeddings': 1024},
                                moe_offload_plan=SimpleNamespace(host_staging_bytes=stage))
        runner = SimpleNamespace(candidates=lambda: [128], minimum_bytes=lambda rows: gib,
                                 act_bytes_for=lambda rows: gib)
        for runtime in (32*MIB, 160*MIB):
            for loaded in (False, True):
                kv = dict(ctx=512, slots=1, chunk=128, util=1., reader_bytes=reader_bytes,
                          aux_mapped_peak=runtime)
                reserved = 4*gib
                mapped = reader_bytes
                if loaded:
                    kv['loaded_weight_bytes'] = 2*gib
                    reserved += 2*gib
                    mapped += stage
                self.adapter.memory_info.return_value = (12*gib, reserved + mapped)
                with self.subTest(runtime=runtime, loaded=loaded), \
                     patch.object(capacity, '_host_reserved', mapped), \
                     patch.object(_platform, '_torch_memory', return_value=(reserved, 0)), \
                     patch.object(engine, '_runner_for', return_value=lambda *a, **kw: runner), \
                     patch.object(planning, 'auxiliary_bytes', return_value=0), \
                     patch.object(planning, 'record_memory') as record:
                    load_room = 8*gib - reader_bytes - stage
                    need = engine.carve_out_need(model, {}, kv, 1, 2*gib, load_peak=load_room+1)
                    self.assertEqual(need, 0 if loaded else 1)
                    self.assertEqual(record.call_args.kwargs['room'], 8*gib - runtime - stage)
                    self.assertEqual(record.call_args.kwargs['load_room'], load_room)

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
