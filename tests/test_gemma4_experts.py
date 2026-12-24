# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from snowllm._capi import lib
from snowllm.checkpoint.gguf import TYPES
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.models.gemma4.weights import ExpertMatrix
from snowllm.ops.gemma4 import pack_expert_weights, post_norm_residual, routed_experts
from snowllm.ops.inkling import normalize_rows
from snowllm.ops.mlp import geglu

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit', 'numerical')


@unittest.skipUnless(hasattr(lib, "snowllm_gemma4_pack_expert_weights"), "requires Gemma 4 kernels")
class Gemma4ExpertsTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(lib, "snowllm_mlp_geglu_rows"), "requires row-strided GEGLU")
    def test_shared_geglu_reads_each_projection_stride(self):
        gate = torch.randn(3, 2176, device="cuda", dtype=torch.bfloat16)[:, :2112]
        up = torch.randn(3, 2208, device="cuda", dtype=torch.bfloat16)[:, 1:2113]
        reference = geglu(gate.contiguous(), up.contiguous())
        self.assertTrue(torch.equal(geglu(gate, up), reference))

    @unittest.skipUnless(hasattr(lib, "snowllm_gemma4_post_norm_residual"), "requires Gemma post-normalization")
    def test_post_norm_updates_fp32_residual_at_bf16_boundaries(self):
        width, eps = 2816, 1e-6
        rng = torch.Generator(device="cuda").manual_seed(1171)
        weights = torch.randn(4, width, generator=rng, device="cuda", dtype=torch.float32)
        scale = torch.tensor([-1.125], device="cuda", dtype=torch.float32)
        for rows in (1, 3):
            residual = torch.randn(rows, width, generator=rng, device="cuda", dtype=torch.float32)
            attention, shared, routed = torch.randn(3, rows, width, generator=rng, device="cuda", dtype=torch.bfloat16)
            expected = residual + normalize_rows(attention, eps, weights[0]).float()
            self.assertIs(post_norm_residual(residual, attention, weights[0], eps), residual)
            self.assertTrue(torch.equal(residual, expected))
            branches = normalize_rows(shared, eps, weights[1]).float() + normalize_rows(routed, eps, weights[2]).float()
            expected = (expected + normalize_rows(branches, eps, weights[3]).float()) * scale
            self.assertIs(post_norm_residual(residual, shared, weights[1], eps, routed, weights[2],
                                             weights[3], scale), residual)
            self.assertTrue(torch.equal(residual, expected))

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
        starts = torch.tensor([120, 0, 48, 120, 0, 48], device="cuda", dtype=torch.int32)
        ids = starts[:, None] + torch.arange(8, device="cuda", dtype=torch.int32)
        rng = torch.Generator(device="cuda").manual_seed(41)
        x = torch.randn(len(ids), 2816, generator=rng, dtype=torch.bfloat16, device="cuda")
        weights = torch.rand(len(ids), 8, generator=rng, device="cuda").softmax(dim=1)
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
                baseline = torch.cat([routed_experts(x[j:j+2], ids[j:j+2], weights[j:j+2], gate, down)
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
                            self.assertTrue(torch.equal(baseline, result))
                            cache = layer.expert_cache
                            if hasattr(lib, "snowllm_disk_proxy_materialize"):
                                self.assertEqual(cache.stats(), (0, 24))
                                again = routed_experts(x, ids, weights, layer.expert_gate_up, layer.expert_down, cache)
                                self.assertTrue(torch.equal(baseline, again))
                                self.assertEqual(cache.stats(), (16, 32))
                                if mode == "all":
                                    for graph in (ExpertGraph(store), torch.cuda.CUDAGraph()):
                                        inputs = ids.clone()
                                        with capture_graph(graph, pool=torch.cuda.graph_pool_handle()):
                                            captured = routed_experts(x, inputs, weights, layer.expert_gate_up,
                                                                      layer.expert_down, cache)
                                        inputs.copy_(ids.roll(1, 0))
                                        graph.replay()
                                        expected = routed_experts(x, inputs, weights, gate, down)
                                        self.assertTrue(torch.equal(captured, expected))
                                        store.check_graph()
                            else:
                                self.assertEqual(cache.stats(), (16, 32))
                        finally:
                            store.close()

    def test_packed_gate_and_ragged_down_with_selected_routes(self):
        device = torch.device("cuda")
        rng = torch.Generator(device=device).manual_seed(511)
        hidden, inter, experts, tokens = 2816, 704, 128, 32
        selected = [0, 3, 6, 15, 26, 40, 88, 127]
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device, generator=rng)
        order = torch.rand(tokens, 8, device=device, generator=rng).argsort(dim=1)
        ids = torch.tensor(selected, device=device, dtype=torch.int32)[order]
        ids[0, 0] = ids[0, 1]
        ids[0, 2] = -1
        ids[-1, 3] = -1
        coefficients = torch.rand(tokens, 8, device=device, generator=rng).softmax(dim=1)

        def matrix(fmt, rows, cols):
            raw = torch.zeros((experts, rows, cols // fmt.block, fmt.size), dtype=torch.uint8, device=device)
            dense = {}
            for expert in selected:
                values = raw[expert]
                values.random_(0, 256, generator=rng)
                scales = values.view(torch.float16)
                scales[..., 0] = .002
                if fmt.name in ("Q4_K", "Q5_1"):
                    scales[..., 1] = .001 if fmt.name == "Q4_K" else -.017
                dense[expert] = dequantize(values.flatten(), fmt.name, rows * cols, torch.float32).view(rows, cols)
            return ExpertMatrix(pack_expert_weights(raw, fmt), fmt, (experts, rows, cols)), dense

        gate, gate_weights = matrix(TYPES[12], 2 * inter, hidden)
        activated = {}
        for expert, w in gate_weights.items():
            token, slot = (ids == expert).nonzero(as_tuple=True)
            g, u = (x[token].float() @ w.T).chunk(2, dim=1)
            mid = (torch.nn.functional.gelu(g, approximate="tanh") * u).bfloat16()
            activated[expert] = token, slot, mid
        del gate_weights

        for fmt in (TYPES[6], TYPES[7], TYPES[8]):
            with self.subTest(format=fmt.name):
                down, down_weights = matrix(fmt, hidden, inter)
                states = torch.zeros(tokens, 8, hidden, dtype=torch.bfloat16, device=device)
                for expert, w in down_weights.items():
                    token, slot, mid = activated[expert]
                    states[token, slot] = (mid.float() @ w.T).bfloat16()
                expected = (states.float() * coefficients[..., None]).sum(dim=1).bfloat16().float()
                for m in (1, 9, 16, 17, tokens, 1025, 8193):
                    with self.subTest(rows=m):
                        rows = torch.arange(m, device=device) % tokens
                        actual = routed_experts(x[rows], ids[rows], coefficients[rows], gate, down).float()
                        reference = expected[rows]
                        relative = (actual - reference).norm(dim=1) / reference.norm(dim=1)
                        self.assertLess(relative.max().item(), .025)
