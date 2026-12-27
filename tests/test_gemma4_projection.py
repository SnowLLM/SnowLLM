# SPDX-License-Identifier: Apache-2.0
import pathlib
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from snowllm import ops, tensor as st
from snowllm._capi import lib
from snowllm.checkpoint.gguf import GGUF
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.checkpoint.gguf.source import GGUFReader
from snowllm.models.gemma4.assistant import Gemma4Assistant, _input
from snowllm.models.gemma4.model import Gemma4TextModel
from snowllm.models.gemma4.vision import pool
from snowllm.models.gemma4.weights import _router
from snowllm.models.projection import Linear
from snowllm.ops.gemma4 import route_bf16
from snowllm.ops.inkling import packed_logits
from snowllm.ops.moe import topk_scaled
from _tensor_reference import array, assert_close, equal, normal_factory, randn
from test_qwen4exp_fused_gguf import checkpoint

TEST_TAGS = ('gpu', 'unit', 'numerical')


class Gemma4InputTest(unittest.TestCase):
    def test_padded_projection_stays_compact_in_single_row_replay(self):
        rng = np.random.default_rng(572)
        rows, n, width = 193, 256, 512
        raw = st.from_numpy(rng.integers(256, size=(n, width // 32, 34), dtype=np.uint8))
        raw[..., :2].view(st.float16).fill_(.003)
        matrix = Linear.from_kquant(raw.flatten().cuda(), 8, n, width, rows=rows, compact=True)
        x = randn(5, width, generator=rng, device="cuda", dtype=st.bfloat16)
        arena = ops.Arena()
        for count in (5, 1):
            expected = ops.project_packed(x[:count], matrix.weight, n=n, k=width)[:, :rows]
            actual = arena.execute(("gemma_padded",), count, lambda: matrix(None, x[:count]))
            self.assertEqual(actual.stride(0), rows)
            self.assertTrue(equal(actual, expected))
            out = st.empty_like(actual)
            self.assertIs(matrix(None, x[:count], out=out), out)
            self.assertTrue(equal(out, expected))
        self.assertFalse(arena.planner.missed)

    def test_assistant_reuses_input_state_for_next_step(self):
        rng = np.random.default_rng(553)

        def matrix(rows, width):
            raw = st.from_numpy(rng.integers(256, size=(rows, width // 32, 34), dtype=np.uint8))
            raw[..., :2].view(st.float16).fill_(.003)
            return Linear.from_kquant(raw.flatten().cuda(), 8, rows, width)

        assistant = Gemma4Assistant([], (), 1, 1e-6, {}, matrix(256, 1024), matrix(512, 256),
                                    matrix(256, 256), st.ones(256, device='cuda'))
        state = randn(2, 512, generator=rng, device='cuda', dtype=st.bfloat16)
        embedding = randn(2, 512, generator=rng, device='cuda', dtype=st.bfloat16)
        args = None, None, None, lambda ids: embedding
        expected, logits = assistant(state, *args)
        actual, replay = assistant(state, *args, state_out=state)
        self.assertIs(actual, state)
        self.assertTrue(equal(actual, expected))
        self.assertTrue(equal(replay, logits))

    def test_assistant_stacks_embedding_and_state_per_token(self):
        normal = normal_factory(211)
        embedding = normal(2, 2816, device="cuda")
        hidden = normal(2, 2816, device="cuda", dtype=st.bfloat16)
        expected = np.concatenate((array(embedding).astype(st.bfloat16), array(hidden)), axis=1)
        assert_close(_input(embedding, hidden), expected, rtol=0, atol=0)

    def test_vision_pool_rounds_tiles_before_rescaling(self):
        normal = normal_factory(212)
        x = normal(54, 1152, device="cuda", dtype=st.bfloat16)
        pooled = st.empty(6, 1152, device="cuda", dtype=st.bfloat16)
        work = st.empty(6, 1152, device="cuda")
        bias, scale = (normal(1152, device="cuda") for _ in range(2))
        pool(x, 6, 9, pooled, work, bias, scale)
        tiles = array(x).astype(np.float32).reshape(2, 3, 3, 3, 1152)
        rounded = tiles.mean((1, 3)).reshape(6, 1152).astype(st.bfloat16)
        expected = (rounded.astype(np.float32) * np.float32(1152**.5) - array(bias)) * array(scale)
        assert_close(pooled, expected.astype(st.bfloat16), rtol=0, atol=0)


class Gemma4RouterWeightTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = pathlib.Path(directory.name) / "model.gguf"
        hidden, experts = 256, 128
        generator = np.random.default_rng(196)
        bf16 = randn(experts, hidden, generator=generator).bfloat16()
        inexact = bf16.float()
        inexact.numpy().view(np.int32)[-1, -1] |= 0x100
        self.weights = {"bf16": bf16, "exact": bf16.float(), "inexact": inexact}
        checkpoint(path, [(name, (hidden, experts), 30 if w.dtype == st.bfloat16 else 0,
                           w.view(st.uint8).numpy().tobytes()) for name, w in self.weights.items()],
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
        packed_bits = ops.gemm_bf16_shuffle_b(source.cuda(), *source.shape).cpu().view(st.int16)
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
                        self.assertEqual(actual.dtype, st.float32)
                        self.assertTrue(actual.is_contiguous())
                        assert_close(actual.cpu(), weight.T, rtol=0, atol=0)
                    else:
                        self.assertEqual(actual.dtype, st.bfloat16)
                        self.assertTrue(equal(actual.cpu().view(st.int16), packed_bits))
                        basis = st.from_numpy(np.eye(hidden, dtype=st.bfloat16)).cuda()
                        logits = packed_logits(basis, actual, experts)
                        self.assertEqual(logits.dtype, st.float32)
                        # BF16 WMMA products with signed zero can shift an FP32 accumulator by one ULP.
                        np.testing.assert_array_max_ulp(logits.cpu().numpy(), weight.T.float().numpy(), maxulp=1)


@unittest.skipUnless(hasattr(lib, "snowllm_gather_embedding_packed"), "requires packed embedding lookup")
class Gemma4ProjectionTest(unittest.TestCase):
    def test_router_prefill_plan_serves_shorter_cached_suffix(self):
        hidden, experts = 2816, 128
        normal = normal_factory(193)
        x = normal(5121, hidden, device="cuda", dtype=st.bfloat16)
        w = normal(experts, hidden, device="cuda", dtype=st.bfloat16)
        packed = ops.gemm_bf16_shuffle_b(w, experts, hidden)
        arena = ops.Arena()
        for rows in (5121, 257):
            def run():
                return packed_logits(x[:rows], packed, experts)

            expected = run()
            actual = arena.execute(("router",), rows, run)
            self.assertTrue(equal(actual, expected))

    def test_scaled_router_matches_materialized_logits(self):
        generator = np.random.default_rng(195)
        experts, hidden, topk = 128, 2816, 8
        x = randn(2, hidden, generator=generator).bfloat16().cuda()
        x[1].zero_()
        weight = randn(experts, hidden, generator=generator).bfloat16().cuda()
        packed = ops.gemm_bf16_shuffle_b(weight, experts, hidden)
        scale = st.linspace(.5, 1.5, experts, device=x.device)
        for rows in (1, 2):
            with self.subTest(rows=rows):
                expected = topk_scaled(packed_logits(x[:rows], packed, experts), scale, topk)
                actual = route_bf16(x[:rows], packed, scale, topk)
                for a, b in zip(actual, expected):
                    self.assertTrue(equal(a.view(st.int32), b.view(st.int32)))

    def test_tied_head_and_scaled_embedding(self):
        generator = np.random.default_rng(44)
        vocab, hidden = 256, 512
        ids = st.tensor([0, 177, 255, 35, 177])
        scale = hidden**.5
        x = randn(3, hidden, generator=generator).bfloat16()
        for name, fmt, block, size, scale_offset in (("Q6_K", 6, 256, 210, 208), ("Q8_0", 8, 32, 34, 0)):
            with self.subTest(format=name):
                raw = st.from_numpy(generator.integers(256, size=(vocab, hidden // block, size), dtype=np.uint8))
                raw[..., scale_offset:scale_offset+2].view(st.float16).fill_(.003)
                raw = raw.flatten()
                ref = dequantize(raw, name, vocab * hidden).reshape(vocab, hidden).float()
                matrix = Linear.from_kquant(raw.cuda(), fmt, vocab, hidden, dtype=st.float32)
                model = object.__new__(Gemma4TextModel)
                model.weights, model.scale = SimpleNamespace(embed=matrix, head=matrix), scale
                assert_close(model.embed_tokens(ids.cuda()).cpu(), ref[ids] * scale, rtol=0, atol=0)
                output = model.weights.head(None, x.cuda()).cpu()
                self.assertEqual(output.dtype, st.float32)
                expected = array(x.float()) @ array(ref).T
                self.assertLess(np.linalg.norm(array(output) - expected), np.linalg.norm(expected) * .004)
