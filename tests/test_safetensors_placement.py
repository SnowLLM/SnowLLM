# SPDX-License-Identifier: Apache-2.0
import contextlib
import gc
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from snowllm import capacity, ops, tensor as st
from snowllm.checkpoint import loader
from snowllm.checkpoint.reader import Reader
from snowllm.models import placement

TEST_TAGS = ('gpu', 'unit', 'planner')


@contextlib.contextmanager
def observe_allocations():
    base = st.cuda.memory_allocated()
    alloc = st.cuda.malloc
    usage = SimpleNamespace(peak=0)

    def observe(*args, **kwargs):
        ptr = alloc(*args, **kwargs)
        usage.peak = max(usage.peak, st.cuda.memory_allocated() - base)
        return ptr

    with patch.object(st.cuda, 'malloc', observe):
        yield usage


class Model:
    def __call__(self, x):
        def values(t):
            return t.cpu().numpy().astype(np.float32)

        for gate_up, down in zip(self.gate_up, self.down):
            gate, up = np.split(values(gate_up), 2)
            x = np.tanh(x @ gate.T + x @ up.T)
            x = x @ values(down).T
        return x @ values(self.head).T


def load_weights(w, cfg, want, fp8, mtp, device_map=None):
    model = Model()
    model.gate_up, model.down = [], []
    for i in want:
        for role, target in (('gate_up', model.gate_up), ('down', model.down)):
            with placement.place(device_map, 'experts.' + role, i):
                raw = w.read_dequant(f'layer.{i}.{role}')
                value = ops.empty_shaped(raw.shape, raw.dtype)
                value.copy_(raw)
                target.append(value)
    with placement.place(device_map, 'head'):
        raw = w.read_dequant('head')
        model.head = ops.empty_shaped(raw.shape, raw.dtype)
        model.head.copy_(raw)
    return model


class SafetensorsPlacementTests(unittest.TestCase):
    runtime = 4 << 20

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original_budget = capacity.budget
        capacity.configure(capacity.MemoryBudget(max_host_mem_gib=1))
        self.addCleanup(capacity.configure, self.original_budget)
        self.reserved = capacity._host_reserved
        self.generator = np.random.default_rng(119)

    def checkpoint(self, fp8=False):
        cfg = dict(architectures=['PlacementTestModel'], model_type='placement_test',
                   num_hidden_layers=2, max_position_embeddings=1024)
        if fp8:
            cfg['quantization_config'] = dict(quant_method='fp8')
        (self.root / 'config.json').write_text(json.dumps(cfg))
        mapping = {}
        for i in range(3):
            shapes = {f'layer.{i}.gate_up': (64, 32), f'layer.{i}.down': (32, 32)} if i < 2 else {'head': (16, 32)}
            values = {}
            for key, shape in shapes.items():
                value = self.generator.standard_normal(shape, dtype=np.float32) * .1
                if fp8:
                    values[key] = value.astype(st.float8_e4m3fn)
                    values[key + '_scale_inv'] = np.ones((1, 1), np.float32)
                else:
                    values[key] = value.astype(st.bfloat16)
            name = f'model-{i}.safetensors'
            save_file(values, str(self.root / name))
            mapping.update(dict.fromkeys(values, name))
        (self.root / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=mapping)))

    @contextlib.contextmanager
    def backend(self, room=16 << 20):
        from snowllm._platform import DeviceMemory
        from snowllm.engine.startup import RuntimeBudget
        memory = DeviceMemory.from_info(room, room)

        def need(model, cfg, kv, budget, weights, **kwargs):
            # The real runner records these fixed costs during the first pass.
            kwargs['load_plan'].runtime_spec = RuntimeBudget(
                self.runtime, arena=0, resident=0, external=0, driver=0, graph=0, disk=False)
            return max(0, weights + self.runtime - room)
        mod = SimpleNamespace(validate_config=lambda cfg: None)
        with patch.object(loader.models, 'resolve', return_value=(mod, load_weights)), \
             patch('snowllm.engine.carve_out_need', side_effect=need), \
             patch('snowllm.engine.gpu_memory_snapshot', return_value=memory), \
             patch('snowllm._platform.gpu_mem_info', return_value=(room, room)):
            yield

    def test_bf16_and_fp8_manual_placement_preserve_values(self):
        for fp8 in (False, True):
            with self.subTest(fp8=fp8):
                self.checkpoint(fp8)
                with self.backend():
                    baseline = loader.load(self.root, mtp=False, vision=False)
                    mapped = loader.load(self.root, mtp=False, vision=False,
                                         device_map='experts.down:1,head')
                self.assertTrue(ops.host_mapped(mapped.down[0]))
                self.assertFalse(ops.host_mapped(mapped.down[1]))
                self.assertFalse(any(ops.host_mapped(t) for t in mapped.gate_up))
                self.assertTrue(ops.host_mapped(mapped.head))
                self.assertEqual(mapped.device_map.host_bytes, (32*32 + 16*32)*2)
                x = self.generator.standard_normal((2, 32), dtype=np.float32)
                np.testing.assert_array_equal(mapped(x), baseline(x))
                self.assertEqual(capacity._host_reserved, self.reserved)
                del baseline, mapped, x
                gc.collect()

    def test_automatic_placement_only_covers_the_shortage(self):
        for fp8 in (False, True):
            with self.subTest(fp8=fp8):
                self.checkpoint(fp8)
                total = (2*(64*32 + 32*32) + 16*32)*2
                kv = dict(memory_auto=True, host_offload_allowed=True, util=1., ctx=128)
                with self.backend(self.runtime + total + 1024), \
                     patch.object(loader, '_plan_load', wraps=loader._plan_load) as plan:
                    baseline = loader.load(self.root, mtp=False, vision=False, kv=kv)
                self.assertEqual(plan.call_count, 1)
                self.assertEqual(baseline.device_map.host_bytes, 0)
                with self.backend(self.runtime + total - 4096), \
                     patch.object(loader, '_plan_load', wraps=loader._plan_load) as plan:
                    mapped = loader.load(self.root, mtp=False, vision=False, kv=kv)
                self.assertEqual(plan.call_count, 1)
                self.assertGreaterEqual(mapped.device_map.host_bytes, 4096)
                self.assertLess(mapped.device_map.host_bytes, total)
                self.assertTrue(mapped._automatic_placement)
                x = self.generator.standard_normal((2, 32), dtype=np.float32)
                np.testing.assert_array_equal(mapped(x), baseline(x))
                del baseline, mapped, x
                gc.collect()

    def test_budget_failures_happen_before_weight_reads(self):
        self.checkpoint()
        total = (2*(64*32 + 32*32) + 16*32)*2
        for disk in (None, 64 << 20):
            kv = dict(memory_auto=True, util=1., ctx=128, max_disk_bytes=disk)
            with self.subTest(disk=disk), self.backend(self.runtime + total - 4096), \
                 patch('snowllm.checkpoint.reader.read_device_range') as read:
                expected = 'max-host-mem' if disk is None else 'no routed experts'
                with self.assertRaisesRegex(loader.SnowLLMError, expected):
                    loader.load(self.root, mtp=False, vision=False, kv=kv)
                read.assert_not_called()

    def test_reader_and_runtime_reservations_do_not_overlap(self):
        self.checkpoint()
        kv = dict(memory_auto=True, host_offload_allowed=True, util=1., ctx=128)
        capacity.configure(capacity.MemoryBudget(max_host_mem_gib=1/16))

        def need(model, cfg, options, *args, **kwargs):
            reader = capacity._host_reserved - self.reserved
            self.assertEqual(options['reader_bytes'], reader)
            self.assertEqual(reader, 48 << 20)
            options.update(aux_host_peak=56 << 20, aux_mapped_peak=40 << 20)
            self.assertEqual(loader._host_reserve(options), 8 << 20)
            self.assertEqual(loader._host_reserve(options, mapped=True), 0)
            return 0

        with self.backend(), patch('snowllm.engine.carve_out_need', side_effect=need) as plan:
            model = loader.load(self.root, mtp=False, vision=False, kv=kv)
        self.assertTrue(plan.called)
        self.assertEqual(capacity._host_reserved, self.reserved)
        self.assertEqual(model._placement_host_reserve, 56 << 20)
        self.assertEqual(model._placement_pageable, 16 << 20)
        self.assertNotIn('reader_bytes', kv)

    def test_reader_cache_has_the_same_dry_and_actual_peak(self):
        self.checkpoint(True)
        for cache in (0, 2):
            with self.subTest(cache=cache), Reader(self.root, queue_depth=2, chunk_bytes=4096,
                                                  num_buffers=3, shard_cache=cache) as reader:
                self.assertEqual(capacity._host_reserved, self.reserved + 3*4096)
                w = loader.WeightSource(reader)
                keys = list(reader.keys())
                peaks = []
                for _ in range(2):
                    with ops.dry_load() as dry:
                        with reader.loading():
                            values = [w.read_dequant(k) for k in keys if not k.endswith('_scale_inv')]
                        peaks.append(dry.peak_device)
                        self.assertFalse(reader._cache)
                    del values
                self.assertEqual(peaks[0], peaks[1])
                with observe_allocations() as observed:
                    with reader.loading():
                        values = [w.read_dequant(k) for k in keys if not k.endswith('_scale_inv')]
                self.assertEqual(peaks[0], observed.peak)
                self.assertFalse(reader._cache)
                del values
        self.assertEqual(capacity._host_reserved, self.reserved)

    def test_manual_host_limit_includes_mapping_alignment_before_reads(self):
        self.checkpoint()
        raw = (32*32 + 16*32)*2
        limit = ops.host_pinned_bytes() + self.reserved + (48 << 20) + raw + (1 << 16)
        capacity.configure(capacity.MemoryBudget(max_host_mem_gib=limit / (1 << 30)))
        with self.backend(), patch('snowllm.checkpoint.reader.read_device_range') as read:
            with self.assertRaisesRegex(loader.SnowLLMError, 'host memory budget'):
                loader.load(self.root, mtp=False, vision=False, device_map='experts.down:1,head')
            read.assert_not_called()
        self.assertEqual(capacity._host_reserved, self.reserved)

    def test_loading_peak_is_checked_before_any_weight_reads(self):
        self.checkpoint(True)
        with self.backend(room=2048), patch('snowllm.checkpoint.reader.read_device_range') as read:
            with self.assertRaisesRegex(loader.SnowLLMError, 'loading needs'):
                loader.load(self.root, mtp=False, vision=False, kv=dict(ctx=128, util=1.))
            read.assert_not_called()

    def test_reader_creation_failure_releases_its_io_budget(self):
        self.checkpoint()
        with patch('snowllm.checkpoint.reader.lib.snowllm_file_reader_create', return_value=None):
            with self.assertRaisesRegex(loader.SnowLLMError, 'io_uring_setup'):
                Reader(self.root)
        self.assertEqual(capacity._host_reserved, self.reserved)

    def test_unindexed_reader_selects_standalone_weights(self):
        shard = self.root / 'model-00001-of-00002.safetensors'
        save_file({'partial': np.zeros(1, np.float32)}, str(shard))
        with self.assertRaisesRegex(loader.SnowLLMError, 'model.safetensors.index.json'):
            Reader(self.root)
        model = self.root / 'model.safetensors'
        save_file({'whole': np.ones(1, np.float32)}, str(model))
        with Reader(self.root, queue_depth=1, chunk_bytes=4096, num_buffers=2) as reader:
            self.assertEqual(reader.weight_map, {'whole': model.name})
        model.unlink()
        single = shard.rename(self.root / 'model-00001-of-00001.safetensors')
        with Reader(self.root, queue_depth=1, chunk_bytes=4096, num_buffers=2) as reader:
            self.assertEqual(reader.weight_map, {'partial': single.name})

    def test_draft_plan_matches_mapped_transfers_and_q8_scratch(self):
        from snowllm import snow
        from snowllm.checkpoint.gguf.dflash import OnLoadQ8DraftSource
        from snowllm.checkpoint.weight_pool import plan_weights
        from snowllm.engine import _draft_source

        path = self.root / "model.safetensors"
        norm = np.arange(2560, dtype=np.float32).astype(st.bfloat16)
        matrix = np.ones((16, 32), st.bfloat16)
        save_file({"norm.weight": norm, "proj.weight": matrix}, path)

        def load(src):
            weight = snow.to_device(src.dense("norm.weight"))
            packed = OnLoadQ8DraftSource(src.sd).packed("proj.weight")
            joined = snow.to_device(snow.cat([src.dense("proj.weight")] * 2))
            return weight, packed, joined

        src = _draft_source(str(path))
        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, lambda: load(src))
        self.assertIn((None, norm.nbytes), plan.slots)
        buffer = st.empty(plan.device, device="cuda", dtype=st.uint8)
        scratch = st.empty(plan.scratch_bytes, device="cuda", dtype=st.uint8)
        with contextlib.closing(_draft_source(str(path), dry=False)) as src:
            with plan.materialize(workspace=scratch, buffer=buffer):
                weight, packed, joined = load(src)
        np.testing.assert_array_equal(weight.cpu().numpy(), norm)
        np.testing.assert_array_equal(joined.cpu().numpy(), np.concatenate([matrix, matrix]))
        self.assertEqual(packed.nbytes, 16 * 34)

    def test_draft_mapped_weights_keep_views_alive_and_leave_file_unchanged(self):
        from snowllm import snow
        from snowllm.engine import _draft_source

        path = self.root / "model.safetensors"
        expected = np.arange(72, dtype=np.float32).reshape(9, 8).astype(st.bfloat16)
        save_file({"weight": expected, "bias": np.zeros(8, st.float32)}, path)
        original = path.read_bytes()
        dry = _draft_source(str(path))
        self.assertTrue(dry.dense("weight").is_meta)
        source = _draft_source(str(path), dry=False)
        weight = source.dense("weight")[1::2]
        self.assertEqual(weight.dtype, dry.dense("weight").dtype)
        source.close()
        gc.collect()
        loaded = snow.to_device(weight)
        np.testing.assert_array_equal(loaded.cpu().numpy(), expected[1::2])
        np.testing.assert_array_equal(snow.to_device(weight, dtype=st.float32).cpu().numpy(),
                                      expected[1::2].astype(np.float32))
        weight.zero_()
        self.assertEqual(path.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
