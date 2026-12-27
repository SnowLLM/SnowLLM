# SPDX-License-Identifier: Apache-2.0
import os
from importlib.util import find_spec
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from snowllm import tensor as st

from _tensor_reference import array, assert_close, randn

from snowllm.checkpoint.gguf import GGUF
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.checkpoint.tokenizer import load_tokenizer
from snowllm.models.inkling2 import InklingTextModel

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit', 'numerical')


class InklingDecoderTest(unittest.TestCase):
    def test_unaligned_bf16_and_fp32_projections_are_packed_at_load(self):
        from snowllm.models.inkling2.model import InklingLayer
        from snowllm.ops.inkling import unpacked_linear

        gen = np.random.default_rng(915)
        cfg = dict(layer_types=["sliding_attention"], n_layers_per_attn_res_block=1, hidden_size=253)
        tensors, weights = {}, {}
        for key, fmt, dtype in (("attn_q", "BF16", st.bfloat16), ("attn_output", "F32", st.float32)):
            name = f"blk.0.{key}.weight"
            weights[name] = randn(193, 253, device="cuda", dtype=dtype, generator=gen)
            tensors[name] = SimpleNamespace(shape=weights[name].shape, quant=SimpleNamespace(name=fmt))
        reader = SimpleNamespace(gguf=SimpleNamespace(tensors=tensors), tensor=lambda name, dtype: weights[name])
        with patch("snowllm.models.inkling2.model.InklingMoE"):
            layer = InklingLayer(reader, cfg, 0, None)
        self.assertEqual(layer.projections["attn_q"].k, 256)
        self.assertEqual(layer.weights["attn_output"].shape, (253, 193))
        for count, prefill in ((1, False), (5, True)):
            x = randn(count, 253, device="cuda", generator=gen)
            for key in ("attn_q", "attn_output"):
                expected = unpacked_linear(x, weights[f"blk.0.{key}.weight"], prefill)
                actual = layer.linear(x, key, prefill)
                self.assertEqual(actual.dtype, expected.dtype)
                assert_close(actual, expected, atol=0, rtol=0)

    def test_qkv_input_norm_strides(self):
        from snowllm.ops.inkling import normalize_qkv, normalize_rows

        gen = np.random.default_rng(184)
        for dtype in (st.bfloat16, st.float32):
            x = randn(17, 3, 2304, dtype=dtype, device="cuda", generator=gen)
            inputs = x.unbind(1)
            weights = tuple(randn(2304, generator=gen, device="cuda") for _ in range(3))
            actual = normalize_qkv(inputs, weights, 1.e-6)
            for y, v, w in zip(actual, inputs, weights):
                assert_close(y, normalize_rows(v, 1.e-6, w), atol=0, rtol=0)

    def test_grouped_attention_projection_sources(self):
        from snowllm.models.projection import pack_bf16
        from snowllm.ops.inkling import dense, input_projections

        widths = (3072, 3072, 1024, 1024, 384, 24, 32, 32)
        sources = (0, 0, 1, 2, 0, 0, 1, 2)
        gen = np.random.default_rng(915)
        def matrix(rows):
            return randn(rows, 2304, device="cuda", dtype=st.bfloat16, generator=gen)
        weights = [pack_bf16(matrix(width)) for width in widths]
        for rows, count in ((1, 6), (2, 8)):
            inputs = tuple(matrix(rows) for _ in range(3))
            outputs = input_projections(inputs, [w[0] for w in weights[:count]], widths[:count], False)
            self.assertEqual(len(outputs), count)
            for j, result in enumerate(outputs):
                expected = dense(inputs[sources[j]], *weights[j], False)
                assert_close(result, expected.float() if j == 5 else expected, atol=0, rtol=0)

    def test_mixed_input_metadata(self):
        from snowllm.models.projection import pack_bf16, pack_kquant
        from snowllm.ops.inkling import input_projections

        k = 2304
        widths = (3072, 3072, 1024, 1024, 384, 24)
        inputs = tuple(st.full((2, k), i, device="cuda", dtype=st.bfloat16) for i in (1, 2, 3))
        weights = [pack_bf16(st.ones(n, k, device="cuda", dtype=st.bfloat16))[0] for n in widths]
        expected = input_projections(inputs, weights, widths, False)
        n = widths[4]
        raw = np.ones((n*k//32, 34), dtype=np.uint8)
        raw[:, :2] = [0, 0x3c]  # FP16 scale 1
        weights[4] = pack_kquant(st.from_numpy(raw.flatten()).cuda(), 8, n, k)
        actual = input_projections(inputs, weights, widths, False)
        for a, b in zip(actual, expected):
            assert_close(a, b, atol=0, rtol=0)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF"), "set SNOWLLM_INKLING_GGUF to the Inkling GGUF")
    def test_packed_q8_matches_expanded_weights(self):
        from snowllm.checkpoint.gguf.source import GGUFReader
        from snowllm.models.projection import pack_bf16, pack_kquant
        from snowllm.ops.inkling import input_projections, packed_logits

        generator = np.random.default_rng(493)
        with GGUFReader(Path(os.environ["SNOWLLM_INKLING_GGUF"])) as rd:
            def pack(name):
                weight = rd.tensor(name)
                bf16, n, k, rows = pack_bf16(weight)
                if rd.gguf[name].quant.name == "Q8_0" and rows % 128 == 0:
                    return bf16, pack_kquant(rd.raw(name), 8, n, k), rows
                return bf16, bf16, rows

            if rd.gguf["output.weight"].quant.name != "Q8_0":
                self.skipTest("requires a Q8_0 output head")
            vocab = rd.gguf.need("{arch}.vocab_size_unpadded")
            expanded, n, k, _ = pack_bf16(rd.tensor("output.weight")[:vocab])
            compact = pack_kquant(rd.raw("output.weight"), 8, n, k)
            x = randn(5, k, device="cuda", dtype=st.bfloat16, generator=generator)
            assert_close(packed_logits(x, expanded, n)[:, :vocab],
                                       packed_logits(x, compact, n)[:, :vocab], atol=0, rtol=0)
            del expanded, compact
            names = ("q", "gate", "k", "v", "rel", "sink_proj", "k_conv_proj", "v_conv_proj")
            names = [f"blk.0.attn_{key}.weight" for key in names]
            expanded, mixed, widths = zip(*(pack(name) for name in names if name in rd.gguf))
            for rows, prefill in ((5, False), (256, True)):
                inputs = tuple(randn(rows, k, device="cuda", dtype=st.bfloat16, generator=generator)
                               for _ in range(3))
                expected = input_projections(inputs, expanded, widths, prefill)
                actual = input_projections(inputs, mixed, widths, prefill)
                for result, reference in zip(actual, expected):
                    assert_close(result, reference, atol=0, rtol=0)

    def test_attention_relative_rounding(self):
        from snowllm.ops.inkling import normalize_rows

        pos = st.arange(6900, 6916, dtype=st.int32, device="cuda")
        tau = 1 + .2 * np.log((array(pos).astype(np.float32) + 1) / 128)
        rng = np.random.default_rng(55)
        for width in (16, 128):
            x = rng.integers(-16, 17, size=(16, 24, width)).astype(st.bfloat16)
            weight = rng.integers(-8, 9, size=(24, width)).astype(np.float32) / 8
            values = x.astype(np.float32) * weight
            values *= np.minimum(1, 3.5 / (np.linalg.norm(values, axis=-1, keepdims=True) + 1e-6))
            if width == 16:
                values = values.astype(st.bfloat16).astype(np.float32)
            expected = (values * tau[:, None, None]).astype(st.bfloat16)
            actual = normalize_rows(st.from_numpy(x).cuda(), 3.5, st.from_numpy(weight).cuda(), clip=True,
                                    positions=pos, floor=128, alpha=.2, round_relative=width == 16)
            assert_close(actual, expected, atol=0, rtol=0)

    @unittest.skipUnless(find_spec('torch'), 'optional ATen reduction-order comparison')
    def test_attention_clip_and_norm_rounding(self):
        import torch
        from snowllm.ops.inkling import normalize_rows

        gen = torch.Generator(device="cuda").manual_seed(1846)
        rows, heads = 2048, 24
        pos = torch.arange(6900, 6900 + rows, dtype=torch.int32, device="cuda")
        tau = (((pos.float() + 1) / 128).clamp_min(1).log() * .2 + 1).view(-1, 1, 1)
        for width in (16, 128):
            x = torch.randn(rows, heads, width, device="cuda", generator=gen).bfloat16()
            weight = torch.randn(heads, width, device="cuda", generator=gen)
            values = x.float() * weight
            values *= (3.5 / (values.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(1)
            if width == 16:
                values = values.bfloat16().float()
            expected = (values * tau).bfloat16()
            actual = normalize_rows(st.from_dlpack(x), 3.5, st.from_dlpack(weight), clip=True,
                                    positions=st.from_dlpack(pos), floor=128, alpha=.2,
                                    round_relative=width == 16)
            torch.testing.assert_close(torch.from_dlpack(actual), expected, atol=0, rtol=0)
        x = torch.randn(rows, 2, 2304, device="cuda", generator=gen)[:, 1]
        weight = torch.randn(2304, device="cuda", generator=gen)
        expected = torch.nn.functional.rms_norm(x, (2304,), weight, 1e-5).bfloat16()
        actual = normalize_rows(st.from_dlpack(x), 1e-5, st.from_dlpack(weight))
        torch.testing.assert_close(torch.from_dlpack(actual), expected, atol=0, rtol=0)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF"), "set SNOWLLM_INKLING_GGUF to the Inkling GGUF")
    def test_chunked_prefill_and_greedy_decode(self):
        path = Path(os.environ["SNOWLLM_INKLING_GGUF"])
        tokenizer, _ = load_tokenizer(path.parent)
        messages = [{"role": "user", "content": "What is 2 + 2? Answer with a single number."}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               reasoning_effort="none")
        ids = st.tensor(tokenizer.encode(prompt, add_special_tokens=False), device="cuda")
        model = InklingTextModel.from_gguf(path)
        gguf = GGUF(path)
        rows = [0, 127, model.geo.vocab_size - 1]
        width = model.geo.hidden
        weight = []
        quant = gguf["output.weight"].quant
        stride = quant.nbytes(width)
        for row in rows:
            raw = st.frombuffer(bytearray(gguf.read("output.weight", row * stride, stride)), dtype=st.uint8)
            weight.append(dequantize(raw, quant.name, width))
        weight = st.stack(weight).cuda().double()
        gen = np.random.default_rng(19)
        hidden = randn(33, width, device="cuda", generator=gen).bfloat16()
        cap = model.config["final_logit_softcapping"]
        for count in (1, 32, 33):
            projected = model.logits(hidden[:count])
            self.assertEqual(projected.dtype, st.float32)
            self.assertEqual(projected.shape, (count, model.geo.vocab_size))
            reference = np.tanh(array(hidden[:count]).astype(np.float64) @ array(weight).T / cap) * cap
            assert_close(array(projected)[:, rows], reference.astype(np.float32), rtol=1e-5, atol=1e-5)
        cache = model.cache(capacity=64, chunk_size=32)
        logits = model.forward(ids, cache)
        split = model.cache(capacity=64, chunk_size=32)
        chunked = st.cat((model.forward(ids[:5], split), model.forward(ids[5:], split)))
        data = array(logits)
        self.assertLess(np.linalg.norm(array(chunked) - data) / np.linalg.norm(data), .02)
        self.assertEqual(array(chunked[-1]).argmax(), data[-1].argmax())
        # llama.cpp b12648, Unsloth UD-Q4_K_M and UD-Q8_K_XL, greedy decoding.
        expected = [200001, 200008, 371, 150409, 171960, 149878, 150744, 169292]
        verify_cache = model.cache(capacity=64, chunk_size=32)
        model.forward(ids, verify_cache)
        block = st.tensor(expected[:4], device="cuda")
        verified = model.forward(block, verify_cache, prefill=False)
        for i, token in enumerate(expected):
            predicted = st.tensor([int(array(logits[-1]).argmax())], device="cuda")
            self.assertEqual(predicted.item(), token, f"greedy token {i}")
            if i + 1 < len(expected):
                logits = model.forward(predicted, cache)
                if i < len(block):
                    assert_close(verified[i], logits[0], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
