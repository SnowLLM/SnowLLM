# SPDX-License-Identifier: Apache-2.0
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from snowllm import ops
from snowllm._capi import lib
from snowllm.checkpoint.gguf import GGUF
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.checkpoint.gguf.source import GGUFReader
from snowllm.models.gemma4.weights import DenseMatrix, _router
from snowllm.models.projection import pack_kquant
from snowllm.ops.gemma4 import route_bf16
from snowllm.ops.inkling import packed_logits
from snowllm.ops.moe import topk_scaled
from test_qwen4exp_fused_gguf import checkpoint

TEST_TAGS = ('gpu', 'unit', 'numerical')


class Gemma4RouterWeightTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = pathlib.Path(directory.name) / "model.gguf"
        hidden, experts = 256, 128
        generator = torch.Generator().manual_seed(196)
        bf16 = torch.randn(experts, hidden, generator=generator).bfloat16()
        inexact = bf16.float()
        inexact.view(torch.int32)[-1, -1] |= 0x100
        self.weights = {"bf16": bf16, "exact": bf16.float(), "inexact": inexact}
        checkpoint(path, [(name, (hidden, experts), 30 if w.dtype == torch.bfloat16 else 0,
                           w.view(torch.uint8).numpy().tobytes()) for name, w in self.weights.items()],
                   {"general.architecture": "gemma4"})
        cut = GGUF(path).file_offset("inexact") + inexact.nbytes - 3
        data = path.read_bytes()
        self.path = path.with_suffix(".gguf.part1-of-2")
        self.path.write_bytes(data[:cut])
        path.with_suffix(".gguf.part2-of-2").write_bytes(data[cut:])

    def test_lossless_check_across_gguf_parts(self):
        checkpoint = GGUF(self.path)
        for name in self.weights:
            with self.subTest(name=name):
                self.assertEqual(checkpoint.is_bf16_exact(name), name != "inexact")

    def test_router_load_matches_dry_plan_and_checkpoint(self):
        source = self.weights["bf16"]
        packed_bits = ops.gemm_bf16_shuffle_b(source.cuda(), *source.shape).cpu().view(torch.int16)
        with GGUFReader(self.path, queue_depth=1, chunk_bytes=1 << 16, num_buffers=2) as reader:
            for name, weight in self.weights.items():
                with self.subTest(name=name):
                    experts, hidden = weight.shape
                    with ops.dry_load() as plan:
                        planned = _router(reader, name, experts, hidden)
                        self.assertTrue(planned.is_meta)
                        self.assertEqual(plan.device, planned.nbytes)
                    actual = _router(reader, name, experts, hidden)
                    self.assertEqual((actual.dtype, actual.shape), (planned.dtype, planned.shape))
                    if name == "inexact":
                        self.assertEqual(actual.dtype, torch.float32)
                        self.assertTrue(actual.is_contiguous())
                        torch.testing.assert_close(actual.cpu(), weight.T, rtol=0, atol=0)
                    else:
                        self.assertEqual(actual.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(actual.cpu().view(torch.int16), packed_bits))
                        basis = torch.eye(hidden, dtype=torch.bfloat16, device="cuda")
                        logits = packed_logits(basis, actual, experts)
                        self.assertEqual(logits.dtype, torch.float32)
                        # BF16 WMMA products with signed zero can shift an FP32 accumulator by one ULP.
                        np.testing.assert_array_max_ulp(logits.cpu().numpy(), weight.T.float().numpy(), maxulp=1)


@unittest.skipUnless(hasattr(lib, "snowllm_gather_embedding_packed"), "requires packed embedding lookup")
class Gemma4ProjectionTest(unittest.TestCase):
    def test_router_prefill_plan_serves_shorter_cached_suffix(self):
        hidden, experts = 2816, 128
        x = torch.randn(5121, hidden, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(experts, hidden, device="cuda", dtype=torch.bfloat16)
        packed = ops.gemm_bf16_shuffle_b(w, experts, hidden)
        arena = ops.Arena()
        for rows in (5121, 257):
            def run():
                return packed_logits(x[:rows], packed, experts)

            expected = run()
            actual = arena.execute(("router",), rows, run)
            self.assertTrue(torch.equal(actual, expected))

    def test_scaled_router_matches_materialized_logits(self):
        generator = torch.Generator().manual_seed(195)
        experts, hidden, topk = 128, 2816, 8
        x = torch.randn(2, hidden, generator=generator).bfloat16().cuda()
        x[1].zero_()
        weight = torch.randn(experts, hidden, generator=generator).bfloat16().cuda()
        packed = ops.gemm_bf16_shuffle_b(weight, experts, hidden)
        scale = torch.linspace(.5, 1.5, experts, device=x.device)
        for rows in (1, 2):
            with self.subTest(rows=rows):
                expected = topk_scaled(packed_logits(x[:rows], packed, experts), scale, topk)
                actual = route_bf16(x[:rows], packed, scale, topk)
                for a, b in zip(actual, expected):
                    self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))

    def test_tied_head_and_scaled_embedding(self):
        generator = torch.Generator().manual_seed(44)
        vocab, hidden = 256, 512
        ids = torch.tensor([0, 177, 255, 35, 177])
        scale = hidden**.5
        x = torch.randn(3, hidden, generator=generator).bfloat16()
        for name, fmt, block, size, scale_offset in (("Q6_K", 6, 256, 210, 208), ("Q8_0", 8, 32, 34, 0)):
            with self.subTest(format=name):
                raw = torch.randint(256, (vocab, hidden // block, size), generator=generator, dtype=torch.uint8)
                raw[..., scale_offset:scale_offset+2].view(torch.float16).fill_(.003)
                raw = raw.flatten()
                ref = dequantize(raw, name, vocab * hidden).reshape(vocab, hidden).float()
                matrix = DenseMatrix(pack_kquant(raw.cuda(), fmt, vocab, hidden), vocab, hidden, torch.float32)
                torch.testing.assert_close(matrix.lookup(ids.cuda(), scale).cpu(), ref[ids] * scale, rtol=0, atol=0)
                output = matrix.linear(x.cuda()).cpu()
                self.assertEqual(output.dtype, torch.float32)
                expected = x.float() @ ref.T
                self.assertLess((output - expected).norm().item(), expected.norm().item() * .004)
