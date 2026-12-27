# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from snowllm import tensor as st

from snowllm._capi import lib
from snowllm.checkpoint.gguf import TYPES
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.models.gemma4.weights import ExpertMatrix
from snowllm.ops.gemma4 import pack_expert_weights, post_norm_residual, routed_experts
from snowllm.ops.inkling import normalize_rows
from snowllm.ops.mlp import geglu

from _tensor_reference import array, equal, normal_factory, randn, softmax
from _test_tags import tags

TEST_TAGS = ('gpu', 'unit', 'numerical')


@unittest.skipUnless(hasattr(lib, "snowllm_gemma4_pack_expert_weights"), "requires Gemma 4 kernels")
class Gemma4ExpertsTest(unittest.TestCase):
    @tags('hip_shim', 'planner')
    def test_disk_plan_replays_resident_and_chunked_experts(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        from snowllm import ops
        from snowllm.ops.disk_moe import plan_expert_workspace

        rows, topk, hidden = 19, 8, 2816
        store = SimpleNamespace(active=True, mode="down", execution=nullcontext)
        cache = SimpleNamespace(store=store, full=False, cache_rows=3,
                                chunk_rows=lambda n: min(n, 3), remap=lambda ids: None)
        wide = SimpleNamespace(store=store, full=True, cache_rows=3, chunk_rows=lambda n: min(n, 18),
                               materialize=lambda n, ids: None, remap=lambda ids: None)

        def run(backend):
            x = st.empty(rows, hidden, device="cuda", dtype=st.bfloat16)
            ids = st.empty(rows, topk, device="cuda", dtype=st.int32)
            weights = st.empty(rows, topk, device="cuda", dtype=st.float32)
            data = st.empty(64, device="cuda", dtype=st.uint8)
            gate = ExpertMatrix(data, TYPES[12], (128, 1408, hidden))
            down = ExpertMatrix(data, TYPES[8], (128, hidden, 704))
            if backend is wide:
                wide.full_gate, wide.full_down = gate, down
            return routed_experts(x, ids, weights, gate, down, backend)

        with (patch.object(st.cuda, "memcpy"),
              patch.object(lib, "snowllm_gemma4_packed_expert_bytes", return_value=64),
              patch.object(lib, "snowllm_gemma4_cached_experts", return_value=0) as cached,
              patch.object(lib, "snowllm_inkling_combine_experts", return_value=0) as combine):
            arena = ops.Arena()
            arena.plan(("resident",), rows, lambda: run(None), lifetimes="uses")
            resident = arena.planner.plans[("resident",)]
            self.assertEqual(resident.sigs, [(st.int32, 1), (st.bfloat16, 3), (st.bfloat16, 3), (st.bfloat16, 2)])
            for initial in (None, cache):
                arena = ops.Arena()
                key = ("experts",)
                with plan_expert_workspace(store):
                    arena.plan(key, rows, lambda: run(initial), lifetimes="uses")
                plan = arena.planner.plans[key]
                self.assertEqual(plan.sigs, resident.sigs)
                self.assertEqual(plan.sizes, {**resident.sizes, 0: resident.sizes[0] + 128 * 4})
                self.assertFalse(plan.overlaps())
                arena.planner.buf = st.empty(plan.high, dtype=st.uint8, device="cuda")
                for backend, chunks in ((None, [rows]), (cache, [3] * 6 + [1]), (wide, [18, 1])):
                    with self.subTest(source=initial is not None, chunks=chunks), arena.activate():
                        cached.reset_mock()
                        combine.reset_mock()
                        self.assertTrue(arena.planner.begin(key))
                        out = run(backend)
                        arena.end_plan()
                        self.assertEqual(out.shape, (rows, hidden))
                        self.assertEqual([c.args[3] for c in combine.call_args_list], chunks)
                        self.assertEqual([c.args[10] for c in cached.call_args_list], chunks)
                        for call in cached.call_args_list:
                            gate_ids, down_ids, sort_plan = call.args[1], call.args[2], call.args[9]
                            if backend is None:
                                self.assertEqual(gate_ids, down_ids)
                                self.assertIsNone(call.args[4])
                                self.assertIsNone(call.args[6])
                            elif call.args[10] > backend.cache_rows:
                                self.assertEqual(gate_ids, down_ids)
                            else:
                                self.assertNotEqual(gate_ids, down_ids)
                                self.assertEqual(sort_plan - down_ids, 3 * topk * 4)
                            self.assertEqual(sort_plan % 32, 0)

    @unittest.skipUnless(hasattr(lib, "snowllm_mlp_geglu_rows"), "requires row-strided GEGLU")
    def test_shared_geglu_reads_each_projection_stride(self):
        normal = normal_factory(53)
        gate = normal(3, 2176, device="cuda", dtype=st.bfloat16)[:, :2112]
        up = normal(3, 2208, device="cuda", dtype=st.bfloat16)[:, 1:2113]
        reference = geglu(gate.contiguous(), up.contiguous())
        self.assertTrue(equal(geglu(gate, up), reference))

    @unittest.skipUnless(hasattr(lib, "snowllm_gemma4_post_norm_residual"), "requires Gemma post-normalization")
    def test_post_norm_updates_fp32_residual_at_bf16_boundaries(self):
        width, eps = 2816, 1e-6
        rng = np.random.default_rng(1171)
        weights = randn(4, width, generator=rng, device="cuda", dtype=st.float32)
        scale = st.tensor([-1.125], device="cuda", dtype=st.float32)
        for rows in (1, 3):
            residual = randn(rows, width, generator=rng, device="cuda", dtype=st.float32)
            attention, shared, routed = randn(3, rows, width, generator=rng, device="cuda", dtype=st.bfloat16)
            expected = residual + normalize_rows(attention, eps, weights[0]).float()
            self.assertIs(post_norm_residual(residual, attention, weights[0], eps), residual)
            self.assertTrue(equal(residual, expected))
            branches = normalize_rows(shared, eps, weights[1]).float() + normalize_rows(routed, eps, weights[2]).float()
            expected = (expected + normalize_rows(branches, eps, weights[3]).float()) * scale
            self.assertIs(post_norm_residual(residual, shared, weights[1], eps, routed, weights[2],
                                             weights[3], scale), residual)
            self.assertTrue(equal(residual, expected))

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_GEMMA4_GGUF") and hasattr(lib, "snowllm_gemma4_cached_experts"),
                         "requires the Gemma 4 Q4_K_M GGUF and cached expert kernels")
    def test_evicted_experts_match_resident_projections(self):
        from snowllm.checkpoint.gguf.source import GGUFReader, find_gguf
        from snowllm.engine.graphs import ExpertGraph, capture_graph
        from snowllm.models.gemma4.weights import _experts
        from snowllm.ops.disk_moe import Catalog, Store, building
        from snowllm.ops.gemma4 import bind_disk_experts

        path = Path(os.environ["SNOWLLM_GEMMA4_GGUF"])
        starts = st.tensor([120, 0, 48, 120, 0, 48], device="cuda", dtype=st.int32)
        ids = starts[:, None] + st.arange(8, device="cuda", dtype=st.int32)
        rng = np.random.default_rng(41)
        x = randn(len(ids), 2816, generator=rng, dtype=st.bfloat16, device="cuda")
        weights = st.from_numpy(softmax(rng.random((len(ids), 8), dtype=np.float32))).cuda()
        with GGUFReader(path if path.is_file() else find_gguf(path)) as reader:
            seen = set()
            for i in range(30):
                down_name = f"blk.{i}.ffn_down_exps.weight"
                fmt = reader.gguf[down_name].quant.name
                if fmt in seen:
                    continue
                seen.add(fmt)
                gate = _experts(reader, f"blk.{i}.ffn_gate_up_exps.weight", (128, 1408, 2816), ("Q4_K",), i)
                down = _experts(reader, down_name, (128, 2816, 704), (fmt,), i)
                baseline = st.cat([routed_experts(x[j:j+2], ids[j:j+2], weights[j:j+2], gate, down)
                                      for j in range(0, len(ids), 2)])
                for mode in ("all", "down"):
                    with self.subTest(format=fmt, mode=mode):
                        layer = SimpleNamespace(expert_gate_up=gate, expert_down=down)
                        catalog = Catalog()
                        with building(catalog):
                            bind_disk_experts(layer, i)
                        store = Store(catalog, None, 8, mode, 16, None)
                        try:
                            with building(store):
                                bind_disk_experts(layer, i)
                            result = routed_experts(x, ids, weights, layer.expert_gate_up,
                                                    layer.expert_down, layer.expert_cache)
                            self.assertTrue(equal(baseline, result))
                            cache = layer.expert_cache
                            if hasattr(lib, "snowllm_disk_proxy_materialize"):
                                self.assertEqual(cache.stats(), (0, 24))
                                again = routed_experts(x, ids, weights, layer.expert_gate_up, layer.expert_down, cache)
                                self.assertTrue(equal(baseline, again))
                                self.assertEqual(cache.stats(), (16, 32))
                                if mode == "all":
                                    for graph in (ExpertGraph(store), st.cuda.CUDAGraph()):
                                        inputs = ids.clone()
                                        with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                                            captured = routed_experts(x, inputs, weights, layer.expert_gate_up,
                                                                      layer.expert_down, cache)
                                        inputs.copy_(st.cat((ids[-1:], ids[:-1])))
                                        graph.replay()
                                        expected = routed_experts(x, inputs, weights, gate, down)
                                        self.assertTrue(equal(captured, expected))
                                        store.check_graph()
                            else:
                                self.assertEqual(cache.stats(), (16, 32))
                        finally:
                            store.close()

    def test_packed_gate_and_ragged_down_with_selected_routes(self):
        device = st.device("cuda")
        rng = np.random.default_rng(511)
        hidden, inter, experts, tokens = 2816, 704, 128, 32
        selected = [0, 3, 6, 15, 26, 40, 88, 127]
        x = randn(tokens, hidden, dtype=st.bfloat16, device=device, generator=rng)
        order = rng.random((tokens, 8)).argsort(axis=1)
        ids = np.array(selected, dtype=np.int32)[order]
        ids[0, 0] = ids[0, 1]
        ids[0, 2] = -1
        ids[-1, 3] = -1
        coefficients = softmax(rng.random((tokens, 8), dtype=np.float32))
        device_ids = st.from_numpy(ids).cuda()
        device_coefficients = st.from_numpy(coefficients).cuda()

        def matrix(fmt, rows, cols):
            raw = st.zeros((experts, rows, cols // fmt.block, fmt.size), dtype=st.uint8, device=device)
            dense = {}
            for expert in selected:
                values = raw[expert]
                values.copy_(st.from_numpy(rng.integers(256, size=values.shape, dtype=np.uint8)))
                scales = values.view(st.float16)
                scales[..., 0] = .002
                if fmt.name in ("Q4_K", "Q5_1"):
                    scales[..., 1] = .001 if fmt.name == "Q4_K" else -.017
                unpacked = dequantize(values.flatten(), fmt.name, rows * cols, st.float32)
                dense[expert] = array(unpacked).reshape(rows, cols)
            return ExpertMatrix(pack_expert_weights(raw, fmt), fmt, (experts, rows, cols)), dense

        gate, gate_weights = matrix(TYPES[12], 2 * inter, hidden)
        activated = {}
        inputs = array(x).astype(np.float32)
        for expert, w in gate_weights.items():
            token, slot = np.nonzero(ids == expert)
            g, u = np.split(inputs[token] @ w.T, 2, axis=1)
            gelu = .5 * g * (1 + np.tanh(.7978845608 * (g + .044715 * g**3)))
            activated[expert] = token, slot, (gelu * u).astype(st.bfloat16)
        del gate_weights

        for fmt in (TYPES[6], TYPES[7], TYPES[8]):
            with self.subTest(format=fmt.name):
                down, down_weights = matrix(fmt, hidden, inter)
                states = np.zeros((tokens, 8, hidden), dtype=st.bfloat16)
                for expert, w in down_weights.items():
                    token, slot, mid = activated[expert]
                    states[token, slot] = mid.astype(np.float32) @ w.T
                weighted = states.astype(np.float32) * coefficients[..., None]
                expected = weighted.sum(axis=1).astype(st.bfloat16).astype(np.float32)
                for m in (1, 9, 16, 17, tokens, 1025, 8193):
                    with self.subTest(rows=m):
                        rows = st.arange(m, device=device) % tokens
                        actual = routed_experts(x[rows], device_ids[rows], device_coefficients[rows], gate, down)
                        reference = expected[np.arange(m) % tokens]
                        diff = array(actual).astype(np.float32) - reference
                        relative = np.linalg.norm(diff, axis=1) / np.linalg.norm(reference, axis=1)
                        self.assertLess(relative.max(), .025)
