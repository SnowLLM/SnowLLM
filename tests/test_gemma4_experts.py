# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from snowllm._capi import lib
from snowllm.checkpoint.gguf import TYPES
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.models.gemma4.weights import ExpertMatrix
from snowllm.ops.gemma4 import pack_expert_weights, post_norm_residual, routed_experts
from snowllm.ops.inkling import normalize_rows
from snowllm.ops.mlp import geglu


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
                if fmt.name == "Q4_K":
                    scales[..., 1] = .001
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

        for fmt in (TYPES[6], TYPES[8]):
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
