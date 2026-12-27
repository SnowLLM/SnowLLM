# SPDX-License-Identifier: Apache-2.0
import os
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from snowllm import models, ops, tensor as st
from snowllm._capi import ABI_VERSION, GEO_INKLING2_MINI, GEO_LFM25_8B_A1B, lib
from snowllm.errors import SnowLLMError
from snowllm.models.deepseek_v4.weights import ExpertCachePolicy
from snowllm.ops.disk_moe import Catalog, Layout, Plane, Records, Store, building

from _tensor_reference import array, assert_close, equal, randn
from _test_tags import tags

TEST_TAGS = ('gpu', 'unit')


class DiskExpertTests(unittest.TestCase):
    def setUp(self):
        ops.select_geometry(GEO_LFM25_8B_A1B)
        self.catalog = Catalog()
        self.layout = Layout(4, (), (Plane(3, groups=2, padding=2),))
        self.catalog.add(0, self.layout)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_pack_iq'), 'requires persistent IQ disk experts')
    def test_iq_gguf_prepack_and_restart(self):
        self._check_persistent_iq(graph_mode=False)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_pack_iq'), 'requires persistent IQ disk experts')
    def test_iq_gguf_prepack_and_graph_replay(self):
        self._check_persistent_iq(graph_mode=True)

    def _check_persistent_iq(self, graph_mode):
        from snowllm.engine.graphs import ExpertGraph, capture_graph
        from snowllm._capi import GEO_DEEPSEEK_V41_FLASH
        from snowllm.ops.disk_moe import standard_planes, tensors
        ops.select_geometry(GEO_DEEPSEEK_V41_FLASH)
        rng = np.random.default_rng(107)
        cases = [('IQ1_S', 'IQ1_S', 50, 50), ('IQ1_S', 'IQ2_XXS', 50, 66),
                 ('IQ1_S', 'IQ2_XS', 50, 74), ('IQ2_XXS', 'IQ2_S', 66, 82)]
        for gate, down, gb, db in cases:
            with self.subTest(gate=gate, down=down), tempfile.TemporaryDirectory() as root:
                gf, df = ops.LOWBIT_FORMATS[gate], ops.LOWBIT_FORMATS[down]
                path = Path(root) / 'experts.gguf'
                parts, starts = {}, {}
                with path.open('wb') as f:
                    for role, size in (('gate', gb), ('up', gb), ('down', db)):
                        name = f'blk.0.ffn_{role}_exps.weight'
                        starts[name] = f.tell()
                        data = st.from_numpy(rng.integers(256, size=(4, 46080 * size), dtype=np.uint8))
                        parts[name] = data
                        f.write(memoryview(data.numpy()))

                class Source(dict):
                    def ranges(self, name, offset, count):
                        yield path, starts[name] + offset, count

                def reference(e):
                    g, u, d = (data[e].cuda() for data in parts.values())
                    return (ops.moe_lowbit_shuffle_gate_up_split(g, u, gf, 1),
                            ops.moe_lowbit_shuffle_down(d, df, 1))

                g, d = reference(0)
                layout = Layout(4, standard_planes(g, None, 1, 4608), standard_planes(d, None, 1, 5120))
                catalog = Catalog()
                catalog.add(0, layout)
                with patch.dict(os.environ, SNOWLLM_MOE_CACHE_DIRS=root):
                    for cycle in range(3):
                        store = Store(catalog, None, 2, 'all', 2, None)
                        try:
                            buffers = store.buffers(0, 'gate_up') + store.buffers(0, 'down')
                            records = Records(layout, 'all', buffers, 2)
                            layer = store.layer(0, layout)
                            layer.native = store.register_iq(0, records, Source(parts), gf, df)
                            self.assertEqual(store.expert_cache_bytes, os.fstat(records.file.fileno()).st_size)
                            self.assertEqual(store.iq_cache.ready, 4)
                            self.assertEqual(store.iq_cache.reused, (0, 1, 4)[cycle])
                            self.assertEqual(os.fstat(records.file.fileno()).st_size, 4096 + 4 * records.size)
                            self.assertEqual(list(records.ranges(2)), [(records.file, 4096 + 2 * records.size, 0, records.size)])
                            before = os.fstat(records.file.fileno()).st_mtime_ns
                            graph = None
                            if graph_mode:
                                graph = ExpertGraph(store)
                                with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                                    store.acquire(layer, 2, True)
                                self.assertEqual(len(graph.steps), 1)

                            def acquire(pair):
                                store.ids[:2].copy_(st.tensor(pair, dtype=store.ids.dtype))
                                if graph is not None:
                                    graph.replay()
                                else:
                                    with store.execution():
                                        store.acquire(layer, 2, True)
                                return store.ids[:2].tolist()

                            if cycle == 2:
                                path.write_bytes(b'')
                            for pair in ((0, 1), (1, 0), (2, 3), (0, 3)):
                                for e, slot in zip(pair, acquire(pair), strict=True):
                                    gate_up, down = reference(e)
                                    expected = tensors(gate_up, None) + tensors(down, None)
                                    for plane, got, want in zip(records.planes, buffers, expected, strict=True):
                                        start = slot * plane.width
                                        actual = got.view(plane.groups, -1)[:, start:start + plane.width]
                                        self.assertTrue(equal(actual, want.view(plane.groups, -1)[:, :plane.width]))
                            self.assertEqual(before, os.fstat(records.file.fileno()).st_mtime_ns)
                            if cycle == 0:
                                # Simulate legacy miss counters and missing payloads alongside one ready expert.
                                records.file.seek(1)
                                records.file.write(bytes([3, 2, 1, 0]))
                                records.file.truncate(4096 + records.size)
                        finally:
                            store.close()

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_layer_slots'), 'requires per-layer disk slots')
    def test_v41_default_replay_budget(self):
        from types import SimpleNamespace
        from snowllm.checkpoint import loader
        from snowllm.ops.disk_moe import binding

        cfg = dict(model_type='deepseek_v4', variant='v41_flash', num_experts_per_tok=6,
                   kv_source_layers=[2, 8, 14, 20], sliding_window=128)
        module, _ = models.resolve(["DeepseekV4ForCausalLM"])
        layers = range(6, 30)
        def materialize(dmap):
            catalog = binding(6)
            if isinstance(catalog, Catalog):
                for i in layers:
                    width = 6912000 if i < 20 else 7649280
                    catalog.add(i, Layout(384, (), (Plane(width),), batch_rows=8192))
            return SimpleNamespace()

        def placed(build, cfg, kv, dmap, *args, **kwargs):
            with ops.dry_load():
                return build(dmap).moe_offload_plan

        def plan(count=222, mode='all', target=None, **kv):
            with patch.object(loader, '_load_placed', placed):
                policy = models.expert_cache_policy(module, cfg, kv)
                return loader._place_model(materialize, cfg, kv, '', None, count, mode, target,
                                           cache_policy=policy)

        uniform = plan(dsv41_expert_cache_ratio=1.0)
        self.assertEqual(uniform.capacities, dict.fromkeys(layers, 222))
        split = plan()
        self.assertEqual(split.capacities, {i: 239 if i < 20 else 198 for i in layers})
        self.assertGreaterEqual(split.disk_saved_bytes, uniform.disk_saved_bytes)
        self.assertGreater(split.disk_weight_bytes, uniform.disk_weight_bytes)
        self.assertEqual(plan(max_disk_bytes=uniform.disk_weight_bytes).capacities, uniform.capacities)
        self.assertEqual(plan(max_disk_bytes=split.disk_weight_bytes).capacities, split.capacities)
        self.assertEqual(plan(chunk=128).capacities, uniform.capacities)
        self.assertEqual(plan(ctx=128).capacities, uniform.capacities)
        self.assertEqual(plan(mode='down').capacities, uniform.capacities)
        for count in (6, 383, 384):
            self.assertEqual(plan(count).capacities, dict.fromkeys(layers, count))
        for count in (111, 222, 300):
            for ratio in (0.8, 1.2, 1.5):
                custom = plan(count, dsv41_expert_cache_ratio=ratio)
                self.assertAlmostEqual(custom.capacities[6] / custom.capacities[20], ratio, delta=0.025)
                self.assertGreaterEqual(custom.disk_saved_bytes, plan(count, dsv41_expert_cache_ratio=1).disk_saved_bytes)
        for ratio in (0, -1, float('inf'), float('nan')):
            with self.assertRaisesRegex(SnowLLMError, 'positive and finite'):
                plan(dsv41_expert_cache_ratio=ratio)
        cfg['variant'] = ''
        self.assertEqual(plan().capacities, uniform.capacities)
        with self.assertRaisesRegex(SnowLLMError, 'DeepSeek V4.1 Flash'):
            plan(dsv41_expert_cache_ratio=1.2)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_layer_slots'), 'requires per-layer disk slots')
    def test_replay_after_automatic_disk_sizing(self):
        catalog = Catalog()
        for i in range(6, 30):
            catalog.add(i, Layout(384, (), (Plane(512),), batch_rows=8192))
        with ops.dry_load():
            target = Store(catalog, None, 6, 'all', 222, None).disk_saved_bytes
            split = Store(catalog, None, 6, 'all', 0, target, cache_policy=ExpertCachePolicy(20, 128))
            self.assertEqual((split.capacity, split.capacities[6], split.capacities[20]), (222, 237, 197))
            self.assertGreaterEqual(split.disk_saved_bytes, target)
            self.assertEqual(Store(*split.options).capacities, split.capacities)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_layer_slots'), 'requires per-layer disk slots')
    def test_replay_cache_uses_shared_overflow_budget(self):
        catalog = Catalog()
        for i in (6, 19, 20, 27, 29):
            catalog.add(i, Layout(16, (), (Plane(512),), batch_rows=64))
        with ops.dry_load():
            base = Store(catalog, None, 2, 'all', 8, None)
            split = Store(catalog, None, 2, 'all', 8, None, cache_policy=ExpertCachePolicy(20, 128, ratio=10 / 6))
            self.assertEqual(split.capacities, {6: 10, 19: 10, 20: 6, 27: 6, 29: 6})
            self.assertEqual(split.disk_saved_bytes, base.disk_saved_bytes)
            self.assertEqual(split.overflow_bytes, 10 * 512)
            self.assertEqual(Store(*split.options).capacities, split.capacities)
            for i, slots in split.capacities.items():
                self.assertEqual(split.buffers(i, 'down')[0].numel(), slots * 512)
                self.assertEqual(split.overflow_offsets[i][0], 16 - slots)
            for cut in (6, 30):
                self.assertEqual(Store(catalog, None, 2, 'all', 8, None, cache_policy=ExpertCachePolicy(cut, 128, ratio=10 / 6)).capacities,
                                 base.capacities)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_layer_slots'), 'requires per-layer disk slots')
    def test_replay_proxy_uses_local_lru_boundaries(self):
        catalog = Catalog()
        layout = Layout(8, (), (Plane(512),))
        for i in (19, 20):
            catalog.add(i, layout)
        store = Store(catalog, None, 2, 'all', 4, None, cache_policy=ExpertCachePolicy(20, 128, ratio=3))
        self.addCleanup(store.close)
        self.assertEqual(store.route_rows, 3)
        with tempfile.TemporaryFile() as file:
            file.write(b''.join(bytes([e + 1]) * 512 for e in range(8)))
            file.flush()
            st.cuda.synchronize()
            for i, slots in ((19, 6), (20, 2)):
                layer = store.layer(i, layout)
                self.assertEqual(layer.chunk_rows(8), slots // 2)
                buf, = store.buffers(i, 'down')
                records = Records(layout, 'all', [buf], slots)
                records.file = file
                layer.native = store.register(records)
                for ids in (list(range(slots)), [0, 7], [0, 1]):
                    with store.execution():
                        store.ids[:len(ids)].copy_(st.tensor(ids, dtype=st.int32))
                        store.acquire(layer, len(ids), True)
                        mapped = store.ids[:len(ids)].tolist()
                        self.assertTrue(all(0 <= v < slots for v in mapped))
                        self.assertEqual(array(buf).reshape(slots, 512)[mapped, 0].tolist(), [v + 1 for v in ids])
                self.assertEqual(layer.stats(), (2, slots + 2))

    def test_v41_ratio_with_one_full_length_layer(self):
        policy = ExpertCachePolicy(20, 128)
        layers = range(19, 40)
        budget = 222 * len(layers)
        slots = policy.capacities(layers, 222, 6, 384, 8192, lambda counts: sum(counts.values()) <= budget)
        self.assertLessEqual(sum(slots.values()), budget)
        self.assertAlmostEqual(slots[19] / slots[20], 1.2, delta=0.01)
        self.assertEqual(len(set(slots.values())), 2)

    def test_budget_counts_strided_planes(self):
        with ops.dry_load():
            store = Store(self.catalog, None, 2, 'all', 0, 11)
            self.assertEqual((store.capacity, store.disk_saved_bytes), (2, 12))
            with self.assertRaisesRegex(SnowLLMError, 'maximum 12'):
                Store(self.catalog, None, 2, 'all', 0, 13)

    def test_graph_estimate_only_consumes_available_expert_slots(self):
        with ops.dry_load():
            normal = Store(self.catalog, None, 2, 'all', 0, 6)
            preferred = Store(self.catalog, None, 2, 'all', 0, 6, graph_bytes=6)
            limited = Store(self.catalog, None, 2, 'all', 0, 6, graph_bytes=6, disk_limit=6)
            self.assertEqual((normal.capacity, preferred.capacity, limited.capacity), (3, 2, 3))
            self.assertEqual(Store(*preferred.options).capacity, preferred.capacity)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_materialize'), 'requires whole-layer staging')
    def test_full_layer_scratch_is_shared_and_can_yield_to_the_memory_target(self):
        for layer in range(4):
            self.catalog.add(layer, Layout(8, (), (Plane(512),), full_prefill=True))
        with ops.dry_load():
            wide = Store(self.catalog, None, 2, 'all', 4, None, 8)
            self.assertEqual(wide.overflow_bytes, 8 * 512)
            self.assertEqual(wide.disk_saved_bytes, 4 * 4 * 512 - wide.overflow_bytes)
            tight = Store(self.catalog, None, 2, 'all', 0, 4 * 6 * 512, 8)
            self.assertEqual((tight.capacity, tight.overflow_bytes), (2, 0))
            self.assertEqual(tight.disk_saved_bytes, tight.offload_target)
            fits = Store(self.catalog, None, 2, 'all', 0, 4 * 4 * 512, 2)
            self.assertEqual((fits.capacity, fits.overflow_bytes), (4, 0))

    def test_only_selected_layers_share_disk_cache_and_budget(self):
        from snowllm.models import placement
        from snowllm.ops.disk_moe import binding
        for i in range(4):
            self.catalog.add(i, Layout(4, (), (Plane(256),)))
        dmap = placement.parse('experts[0]=host,experts[2-3]=disk', {'experts': 4096},
                               per_layer={'experts': dict.fromkeys(range(4), 1024)})
        with ops.dry_load():
            store = Store(self.catalog, dmap, 2, 'all', 0, 1024)
            self.assertEqual((store.host_layers, set(store.specs)), ([0], {2, 3}))
            with building(store):
                self.assertIsNone(binding(0))
                self.assertIsNone(binding(1))
                self.assertIs(binding(2), store)
            self.assertEqual(store.disk_saved_bytes, 1024)
            with self.assertRaisesRegex(SnowLLMError, 'maximum 1024'):
                Store(self.catalog, dmap, 2, 'all', 0, 1025)

    def test_legacy_store_counts_resident_layers_in_gpu_budget(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from snowllm.models import placement
        from snowllm.ops import expert_cache
        specs = dict.fromkeys(range(4), (('kquant', 2), ('kquant', 2), ()))
        dmap = placement.parse('experts[0]=host,experts[2-3]=disk', {'experts': 16384},
                               per_layer={'experts': dict.fromkeys(range(4), 4096)})
        geo = SimpleNamespace(num_layers=4, moe_num_experts=4, moe_topk=2, moe_num_shared=1)
        with ops.dry_load(), patch.object(expert_cache, '_specs', return_value=specs), \
             patch.object(expert_cache.moe, '_expert_sizes', side_effect=lambda kind, fmt, n, role: ((512*n, 0), 0)), \
             patch.object(expert_cache.ExpertDiskCache, 'from_env', return_value=None):
            store = expert_cache.ExpertStore(None, geo, capacity=2, device_map=dmap)
            self.assertEqual((store.resident_layers, store.host_layers, set(store.specs)), ((1,), (0,), {2, 3}))
            self.assertEqual((store.fixed_bytes, store.host_bytes), (4096, 4096))
            spill = store.spill.numel() if store.spill is not None else 0
            self.assertEqual(store.disk_saved_bytes, 3584 - spill)

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_submit'), 'requires the native disk proxy')
    def test_proxy_eviction_short_read_and_stream_handoff(self):
        with tempfile.TemporaryFile() as file:
            store = Store(self.catalog, None, 2, 'all', 2, None)
            self.addCleanup(store.close)
            self.assertTrue(all(t.is_pinned() for t in (store.ids, store.mapping, *store.stages)))
            gpu = st.zeros((2, 8), dtype=st.uint8, device='cuda')
            st.cuda.current_stream().synchronize()  # Finish zeroing before the proxy writes from its I/O stream.
            records = Records(self.layout, 'all', [gpu], 2)
            records.file = file
            record = lambda e: bytes([10 + e] * 3 + [20 + e] * 3).ljust(records.size, b'\0')
            for e in range(3):
                file.write(record(e))
            file.flush()
            layer = store.layer(0, self.layout)
            layer.native = store.register(records)
            streams = [st.cuda.Stream(), st.cuda.Stream()]
            def request(ids, stream):
                with st.cuda.stream(stream), store.execution():
                    store.ids[:2].copy_(st.tensor(ids, dtype=st.int32))
                    store.acquire(layer, 2, True)
                    return gpu.clone(), store.ids[:2].tolist()
            a, slots = request([1, 0], streams[0])
            request([1, 0], streams[1])
            c, other = request([2, 1], streams[0])
            with self.assertRaises(SnowLLMError):
                request([3, 1], streams[1])
            file.write(record(3))
            file.flush()
            d, final = request([3, 3], streams[0])
            st.cuda.synchronize()
            for data, slot, expert in ((a, slots[0], 1), (c, other[0], 2), (d, final[0], 3)):
                start = slot * 3
                self.assertEqual(data[:, start:start+3].tolist(), [[10+expert]*3, [20+expert]*3])
            self.assertEqual(layer.stats(), (3, 5))
            store.close()
            with self.assertRaisesRegex(SnowLLMError, 'closed'):
                request([0, 1], streams[0])

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_graph_buffers'), 'requires graph disk proxy')
    def test_graph_replay_reads_current_ids_and_reports_short_read(self):
        from snowllm.engine.graphs import ExpertGraph, capture_graph
        with tempfile.TemporaryFile() as file:
            store = Store(self.catalog, None, 2, 'all', 2, None)
            self.addCleanup(store.close)
            data, = store.buffers(0, 'down')
            records = Records(self.layout, 'all', [data], 2)
            records.file = file
            for e in range(3):
                file.write(bytes([10 + e]*3 + [20 + e]*3).ljust(records.size, b'\0'))
            file.flush()
            layer = store.layer(0, self.layout)
            layer.native = store.register(records)
            shape = (2,)
            ids = st.zeros(shape, dtype=st.int32, device='cuda')
            slots = st.empty_like(ids)
            graph = ExpertGraph(store)
            with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                store.ids[:2].copy_(ids, non_blocking=True)
                store.acquire(layer, 2, True)
                slots.copy_(store.ids[:2], non_blocking=True)
            self.assertEqual(len(graph.steps), 1)
            self.assertEqual(layer.stats(), (0, 0))
            for pair in ([0, 1], [1, 0], [2, 1]):
                ids.copy_(st.tensor(pair, dtype=ids.dtype))
                graph.replay()
                for expert, slot in zip(pair, slots.tolist()):
                    for row in range(2):
                        at = row * 8 + slot * 3
                        self.assertEqual(data[at:at+3].tolist(), [10 + 10*row + expert]*3)
            self.assertEqual(layer.stats(), (3, 3))
            ids.fill_(3)
            with self.assertRaises(SnowLLMError):
                graph.replay()

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_graph_buffers'), 'requires graph disk proxy')
    def test_one_raw_graph_with_multiple_staging_rounds(self):
        catalog = Catalog()
        layout = Layout(32, (), (Plane(16, groups=2, padding=16),))
        catalog.add(0, layout)
        with tempfile.TemporaryFile() as file:
            store = Store(catalog, None, 2, 'all', 24, None)
            self.addCleanup(store.close)
            data, = store.buffers(0, 'down')
            records = Records(layout, 'all', [data], store.capacity)
            records.file = file
            for e in range(32):
                file.write(bytes([e] * 16 + [32 + e] * 16).ljust(records.size, b'\0'))
            file.flush()
            layer = store.layer(0, layout)
            layer.native = store.register(records)
            count = store.graph_width + 2
            self.assertLessEqual(count, store.capacity)
            ids = st.arange(count, device='cuda', dtype=st.int32)
            slots = st.empty_like(ids)
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph):
                store.ids[:count].copy_(ids, non_blocking=True)
                store.acquire(layer, count, True)
                slots.copy_(store.ids[:count], non_blocking=True)
            # Reuse the same graph when duplicate routes leave the second wave empty.
            for route in (list(range(count)), [3] * count, list(range(32-count, 32)), list(range(count))):
                ids.copy_(st.tensor(route, dtype=ids.dtype))
                graph.replay()
                for expert, slot in zip(route, slots.tolist(), strict=True):
                    for row in range(2):
                        at = 16 * (row * (store.capacity+1) + slot)
                        self.assertEqual(data[at:at+16].tolist(), [32*row + expert]*16)
            store.check_graph()

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv('SNOWLLM_MINICPM_MOE_GGUF') and hasattr(lib, 'snowllm_moe_disk_batch'),
                         'requires a MiniCPM-V GGUF and the native batch scheduler')
    def test_minicpm_readiness_across_waves_and_graph_replays(self):
        from snowllm.checkpoint.gguf.names import config
        from snowllm.checkpoint.gguf.source import find_gguf, GGUFReader, GGUFWeightSource
        from snowllm.engine.graphs import ExpertGraph, capture_graph
        from snowllm.models import resolve
        from snowllm.models.qwen3_5 import weights as qw

        model = Path(os.environ['SNOWLLM_MINICPM_MOE_GGUF'])
        with GGUFReader(model if model.is_file() else find_gguf(model)) as reader:
            raw = config(reader.gguf)
            cfg = raw.get('text_config', raw)
            resolve(raw['architectures'])[0].validate_config(cfg)
            source = GGUFWeightSource(reader, cfg)
            geo = qw.ModelGeometry.from_config(cfg)
            def load():
                return qw.load_moe_kquant(source, qw.PREFIX + 'layers.0.', None, geo, layer=0).bind_disk(0)

            catalog = Catalog()
            with ops.dry_load(), building(catalog):
                load()
            from snowllm.models.moe import ResidentMoE
            from snowllm.ops.disk_moe import OffloadMoE
            resident = load()
            self.assertIsInstance(resident.backend, ResidentMoE)
            if hasattr(lib, 'snowllm_disk_proxy_overflow'):
                with ops.dry_load():
                    short = Store(catalog, None, geo.moe_topk, 'all', 2 * geo.moe_topk, None, 1)
                    self.assertEqual(short.overflow_offsets[0][0], short.experts - short.capacity)
            rows = 64
            store = Store(catalog, None, geo.moe_topk, 'all', 2 * geo.moe_topk, None, rows)
            self.addCleanup(store.close)
            with building(store):
                cached = load()
            self.assertIsInstance(cached.backend, OffloadMoE)
            self.assertEqual(cached.cache.rows, rows)
            self.assertEqual(store.ids.numel(), rows * store.ids_per_row)
            self.assertTrue(store.hit_map.is_pinned())
            gen = np.random.default_rng(501)
            x = randn(rows, geo.hidden, generator=gen, device='cuda', dtype=st.bfloat16)
            ref, out = st.empty_like(x), st.empty_like(x)
            scratch = ops.empty_bytes(max(ops.inference_moe_workspace_bytes(rows),
                                          cached.cache.workspace_bytes(rows)))
            def run(v, y):
                cached.cache.forward(v, cached.router_w, cached.shared_gate_up_w,
                                     cached.shared_down_w, y, scratch)
            def compare(v, y):
                expected = ref[:len(v)]
                ops.inference_moe(v, resident.router_w, resident.gate_up_w, resident.down_w,
                                  resident.shared_gate_up_w, resident.shared_down_w, expected, scratch)
                assert_close(y, expected, rtol=.008, atol=.001)

            if hasattr(lib, 'snowllm_disk_proxy_overflow'):
                experts = store.experts
                self.assertEqual(store.overflow_offsets[0][0], experts - store.capacity)
                raw = np.zeros((experts + 1, geo.hidden), dtype=x.dtype)
                ids = np.arange(experts)
                raw[ids, ids // geo.moe_topk] = 1
                router = ops.moe_shuffle_router(st.from_numpy(raw).to(x.device))
                n = experts // geo.moe_topk
                v = x[:n].clone()
                v[:, :n] = st.from_numpy(np.eye(n, dtype=x.dtype)).to(x.device)
                cached.cache.forward(v, router, cached.shared_gate_up_w, cached.shared_down_w, out[:n], scratch)
                ops.inference_moe(v, router, resident.gate_up_w, resident.down_w,
                                  resident.shared_gate_up_w, resident.shared_down_w, ref[:n], scratch)
                assert_close(out[:n], ref[:n], rtol=.008, atol=.001)
                self.assertEqual(cached.cache.stats(), (0, experts))

                # A single replay can route more distinct experts than persistent slots.
                four = v[:4].clone()
                graph = ExpertGraph(store)
                with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                    cached.backend.forward(four, router, cached.shared_gate_up_w,
                                           cached.shared_down_w, out[:4], scratch)
                other = st.cuda.Stream()
                other.wait_stream(st.cuda.current_stream())
                with st.cuda.stream(other):
                    graph.replay()
                    assert_close(out[:4], ref[:4], rtol=.008, atol=.001)
                before = cached.backend.stats()
                graph.replay()
                after = cached.backend.stats()
                self.assertEqual((after[0] - before[0], after[1] - before[1]),
                                 (store.capacity, 4 * geo.moe_topk - store.capacity))
                assert_close(out[:4], ref[:4], rtol=.008, atol=.001)
            run(x, out)
            compare(x, out)
            before = cached.cache.stats()
            self.assertGreater(before[1], store.capacity)
            run(x[-1:], out[:1])
            compare(x[-1:], out[:1])
            self.assertEqual(cached.cache.stats(), (before[0] + geo.moe_topk, before[1]))
            for n in (1, 4):
                v, y = x[:n].clone(), out[:n]
                graph = ExpertGraph(store)
                with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                    run(v, y)
                self.assertEqual(len(graph.steps), 3 if n > cached.cache.graph_rows else 1)
                for offset in (5, 1, 5):
                    v.copy_(x[offset:offset+n])
                    graph.replay()
                    compare(v, y)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv('SNOWLLM_QWEN38_MOE_GGUF') and (ABI_VERSION >= 101 or hasattr(lib, 'snowllm_moe_disk_batch_down')),
                         'requires a mixed-quant Qwen3.8 Flash Next GGUF and whole-batch kernels')
    def test_mixed_expert_formats_prefill_and_decode(self):
        from snowllm.checkpoint.gguf.names import config
        from snowllm.checkpoint.gguf.source import find_gguf, GGUFReader, GGUFWeightSource
        from snowllm.engine.graphs import ExpertGraph, capture_graph
        from snowllm.models.qwen4exp import weights as qw
        path = Path(os.environ['SNOWLLM_QWEN38_MOE_GGUF'])
        with GGUFReader(path if path.is_file() else find_gguf(path)) as reader:
            cfg = config(reader.gguf)['text_config']
            qw.validate_config(cfg)
            geo = qw.Qwen4ExpGeometry.from_config(cfg)
            source = GGUFWeightSource(reader, cfg)
            def mixed(i):
                prefix = qw.PREFIX + f'layers.{i}.mlp.experts.'
                return (source.quant_names(prefix + 'gate_up_proj')[0] in ops.LOWBIT_FORMATS
                        and source.quant_names(prefix + 'down_proj')[0] not in ops.LOWBIT_FORMATS)

            layer = next((i for i in range(geo.num_layers) if mixed(i)), None)
            self.assertIsNotNone(layer, 'expected a mixed low-bit and K-quant expert layer')

            def load():
                return qw.load_moe(source, qw.PREFIX + f'layers.{layer}.', geo, layer=layer)

            catalog = Catalog()
            with ops.dry_load(), building(catalog):
                load()
            resident = load()
            self.assertIsInstance(resident.gate_up, ops.LowBitExpertWeight)
            self.assertIsInstance(resident.down, ops.KQuantExpertWeight)
            rng = np.random.default_rng(88)
            x = randn(64, geo.hidden, device='cuda', dtype=st.bfloat16, generator=rng)
            for mode in ('all', 'down'):
                store = Store(catalog, None, geo.moe_topk, mode, 2 * geo.moe_topk, None, len(x))
                try:
                    with building(store):
                        cached = load()
                    self.assertEqual(cached.cache.batch_rows, len(x))
                    for n in (len(x), len(x), 1, 1):
                        results = []
                        for m in (resident, cached):
                            y = st.empty_like(x[:n])
                            ws = ops.empty_bytes(m.backend.workspace_bytes(n))
                            m.backend.forward(x[:n], m.router_w, m.shared_gate_up, m.shared_down, y, ws)
                            results.append(array(y).astype(np.float32))
                        self.assertLess(np.linalg.norm(results[0] - results[1]), 0.008 * np.linalg.norm(results[0]))
                    self.assertGreater(cached.cache.stats()[1], store.capacity)
                    if hasattr(lib, 'snowllm_moe_disk_graph_rows'):
                        inputs = x[:8].clone()
                        output, expected = st.empty_like(inputs), st.empty_like(inputs)
                        ws = ops.empty_bytes(max(m.backend.workspace_bytes(len(inputs)) for m in (resident, cached)))
                        graph = ExpertGraph(store)
                        with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                            cached.backend.forward(inputs, cached.router_w, cached.shared_gate_up, cached.shared_down, output, ws)
                        inputs.copy_(x[8:16])
                        graph.replay()
                        resident.backend.forward(inputs, resident.router_w, resident.shared_gate_up, resident.shared_down, expected, ws)
                        assert_close(output, expected, rtol=.008, atol=.001)
                finally:
                    store.close()

    @unittest.skipUnless(hasattr(lib, 'snowllm_disk_proxy_materialize'), 'requires full-layer prefill')
    def test_vq_spill_and_decode_keep_logical_expert_offsets(self):
        import struct
        from types import SimpleNamespace
        from snowllm._capi import GEO_DEEPSEEK_V4_FLASH
        from snowllm.checkpoint.vq import VQBlob
        from snowllm.ops.disk_moe import vq_blob
        from snowllm.ops.vq_moe import VQExpertWeight, execute_vq, resident_vq, vq_moe_workspace_bytes
        ops.select_geometry(GEO_DEEPSEEK_V4_FLASH)
        experts, hidden, k = 8, 32, 2
        book = 16 + 24 * experts
        payload = bytearray(book) + bytes([0x38]) * (4096 * 8)
        struct.pack_into('<4sIII', payload, 0, b'DQVL', 3, 0, experts)
        for index in range(3 * experts):
            offset = len(payload)
            struct.pack_into('<Q', payload, 16 + 8 * index, offset)
            payload.extend(struct.pack('<4sHHIIIIQ', b'DQV3', 8, 4096, hidden, hidden, 1, 12, book))
            payload.extend(struct.pack('<e', (1 + index) / 64) * hidden)
            payload.extend(bytes(hidden * 6 + 8))
        layout = VQBlob.from_bytes(payload)
        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            path = Path(directory, 'weights')
            path.write_bytes(payload)
            gguf = SimpleNamespace(read=lambda name, off, n: payload[off:off+n],
                                   ranges=lambda name, off, n: [(path, off, n)])
            reader = SimpleNamespace(gguf=gguf, raw=lambda name, out: out.copy_(st.frombuffer(payload, dtype=st.uint8)))
            catalog = Catalog()
            with ops.dry_load(), building(catalog):
                vq_blob(reader, 'experts', layout, 0)
            store = Store(catalog, None, k, 'all', 4, None)
            # Release the native file handle before Windows removes the directory.
            cleanup.callback(store.close)
            with building(store):
                blob, compact, cache = vq_blob(reader, 'experts', layout, 0)
            reference = VQExpertWeight(st.frombuffer(payload, dtype=st.uint8).cuda(), layout)
            cached = VQExpertWeight(blob, compact)
            basis = np.eye(4, hidden, dtype=st.bfloat16)
            x = st.from_numpy(basis).cuda()
            router = st.from_numpy(np.repeat(basis, k, axis=0)).cuda()
            shared = st.zeros((hidden, hidden), dtype=x.dtype, device=x.device)
            def run(backend, weight, inp):
                ws = ops.empty_bytes(vq_moe_workspace_bytes(len(inp), weight, k)).zero_()
                out = st.empty_like(inp)
                execute_vq(backend, inp, router, None, weight, shared, shared, shared, out, ws, topk=k)
                return out
            for inp in (x, st.from_numpy(basis[::-1].copy()).cuda(), x[:1], x[:1]):
                expect = run(resident_vq, reference, inp)
                actual = run(cache, cached, inp)
                self.assertTrue(equal(expect, actual))
            self.assertEqual(cache.stats()[1], 12)
            # Wide prefill only stages the six routed records, leaving expert zero uninitialized.
            start = cache.records.prefix
            cache.full_blob[start:start + cache.records.size].zero_()
            expect = run(resident_vq, reference, x[1:])
            self.assertTrue(np.count_nonzero(array(expect)))
            self.assertTrue(equal(expect, run(cache, cached, x[1:])))

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv('SNOWLLM_INKLING_GGUF') and hasattr(lib, 'snowllm_disk_proxy_submit'),
                         'requires an Inkling GGUF and the native disk proxy')
    def test_checkpoint_projections_across_slot_evictions(self):
        from snowllm.checkpoint.gguf.inkling2 import config
        from snowllm.checkpoint.gguf.source import GGUFReader
        from snowllm.models.inkling2.experts import InklingMoE
        ops.select_geometry(GEO_INKLING2_MINI)
        with GGUFReader(Path(os.environ['SNOWLLM_INKLING_GGUF'])) as reader:
            cfg = config(reader.gguf)
            catalog = Catalog()
            with ops.dry_load(), building(catalog):
                InklingMoE(reader, cfg, 0)
            reference = InklingMoE(reader, cfg, 0)
            generator = np.random.default_rng(35)
            x = randn(3, cfg['hidden_size'], device='cuda', dtype=st.bfloat16, generator=generator)
            for mode in ('all', 'down'):
                with self.subTest(mode=mode):
                    store = Store(catalog, None, reference.topk, mode, reference.topk, None)
                    self.addCleanup(store.close)
                    with building(store):
                        cached = InklingMoE(reader, cfg, 0)
                    assert_close(cached(x, True), reference(x, True), rtol=.008, atol=.001)
                    cached(x[:1])
                    before = cached.cache.stats()
                    assert_close(cached(x[:1]), reference(x[:1]), rtol=.008, atol=.001)
                    self.assertEqual(cached.cache.stats(), (before[0] + reference.topk, before[1]))
                    from snowllm.engine.graphs import ExpertGraph, capture_graph
                    graph = ExpertGraph(store)
                    state = x[:1].clone()
                    with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                        result = cached(state)
                    for idx in (1, 2, 0):
                        state.copy_(x[idx:idx+1])
                        graph.replay()
                        assert_close(result, reference(state), rtol=.008, atol=.001)
                    store.close()
