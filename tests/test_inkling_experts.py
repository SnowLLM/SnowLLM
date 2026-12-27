# SPDX-License-Identifier: Apache-2.0
import os
import pathlib
import unittest

import numpy as np

from snowllm import tensor as st

from _tensor_reference import array, assert_close, randn, sigmoid, softmax

from snowllm.checkpoint.gguf.inkling2 import config
from snowllm.checkpoint.gguf.source import GGUFReader
from snowllm.models.inkling2.experts import InklingMoE

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit', 'numerical')


def dense_expert(projection, expert, gguf, name):
    if projection.meta is not None:
        from snowllm.checkpoint.gguf.dequant import dequantize

        t = gguf[name]
        _, n, k = t.shape
        size = t.quant.nbytes(n * k)
        raw = st.frombuffer(bytearray(gguf.read(name, expert * size, size)), dtype=st.uint8)
        return dequantize(raw, t.quant.name, n * k).view(n, k).float().numpy()
    weight = projection.weight[expert].cpu()
    if projection.scale is None:
        return weight.float().numpy()
    row_tiles, k_blocks, _, _ = weight.shape
    n = row_tiles * 16
    raw = st.empty(row_tiles, 16, k_blocks, 36, dtype=st.uint8)
    raw[..., :4] = weight[..., :16].permute(0, 3, 1, 2)
    raw[..., 4:] = weight[..., 16:].reshape(row_tiles, k_blocks, 4, 16, 8).permute(0, 3, 1, 2, 4).flatten(3)
    blocks = raw.reshape(-1, 36)
    scales = blocks[:, :4].contiguous().view(st.float8_e4m3fn).float()
    packed = blocks[:, 4:].reshape(-1, 4, 8)
    codes = st.cat((packed & 15, packed >> 4), dim=-1)
    levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    codes = codes.numpy()
    decoded = levels[codes & 7] * np.where(codes < 8, 1, -1).astype(np.float32)
    return (decoded * scales.numpy()[..., None]).reshape(n, -1) * projection.scale[expert].item()


def _bf16(x):
    return x.astype(st.bfloat16).astype(np.float32)


def _rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def _route(x, weight, bias, count, scale):
    dots = array(x).astype(np.float64) @ array(weight).astype(np.float64).T
    scores = sigmoid(dots.astype(np.float32))
    ranked = scores if bias is None else scores + array(bias)
    ids = np.argsort(-ranked, axis=1, kind='stable')[:, :count].astype(np.int32)
    prob = np.take_along_axis(scores, ids, 1)
    return ids, prob / prob.sum(1, keepdims=True) * scale


class InklingExpertsTest(unittest.TestCase):
    def setUp(self):
        from snowllm import _capi, ops
        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_INKLING2_MINI)

    def test_controller_fallback_and_replay(self):
        from snowllm.ops.inkling import controller_tanh_table, pack_controller, packed_loop_control, qkv_loop_control

        gen = np.random.default_rng(705)
        def random(*shape):
            return randn(shape, device="cuda", generator=gen)

        width = 2304
        table = controller_tanh_table('cuda')
        downs, gates = zip(*(pack_controller((random(64, width*2) * .01).bfloat16(),
                                             (random(width, 64) * .125).bfloat16(),
                                             (random(width, 64) * .125).bfloat16()) for _ in range(3)))
        for rows, prefill, same_stride in ((3, False, False), (9, False, True), (3, True, True), (3, False, True)):
            with self.subTest(rows=rows, prefill=prefill, same_stride=same_stride):
                x = random(rows, 3, width).unbind(1)
                msg = list(random(rows, 3, width).unbind(1))
                if not same_stride:
                    msg[1] = msg[1].contiguous()
                args = (x, msg, downs, gates, table, 1e-5, prefill)
                eager = qkv_loop_control(*args)
                self.assertEqual(len(eager), len(x))
                for i, value in enumerate(eager):
                    expected = packed_loop_control(x[i], msg[i], downs[i], gates[i], table, 1e-5, prefill)
                    assert_close(value, expected, rtol=0, atol=0)
                graph = st.cuda.CUDAGraph()
                with st.cuda.graph(graph):
                    result = qkv_loop_control(*args)
                msg[0].copy_(random(rows, width))
                graph.replay()
                for i in range(3):
                    expected = packed_loop_control(x[i], msg[i], downs[i], gates[i], table, 1e-5, prefill)
                    assert_close(result[i], expected, rtol=0, atol=0)

    def test_dense_projection_and_logits(self):
        from snowllm import ops
        from snowllm.ops.inkling import dense, packed_logits

        n, k = 128, 2304
        matrix = st.from_numpy(np.repeat(np.arange(n, dtype=st.bfloat16)[:, None], k, axis=1)).cuda()
        packed = ops.gemm_bf16_shuffle_b(matrix, n, k)
        for rows, prefill in ((2, False), (17, True)):
            x = st.ones(rows, k, device='cuda', dtype=st.bfloat16)
            expected = np.broadcast_to(np.arange(n, dtype=np.float32) * k, (rows, n))
            actual = dense(x, packed, n, k, n-1, prefill)
            np.testing.assert_array_equal(array(actual), expected[:, :-1].astype(st.bfloat16))
            np.testing.assert_array_equal(array(packed_logits(x, packed, n)), expected)

    def test_float_projections_and_packed_router(self):
        from snowllm.ops.gemm import gemm_bf16_shuffle_b
        from snowllm.ops.inkling import float_projection, relative_projection, route

        gen = np.random.default_rng(758)
        for k, n in ((16, 1024), (7, 141)):
            x = randn(11, 3, k, generator=gen, device="cuda")
            w = randn(k, n, generator=gen, device="cuda")
            actual = float_projection(x, w)
            assert_close(actual, (array(x).astype(np.float64) @ array(w).astype(np.float64)).astype(np.float32), rtol=2e-6, atol=3e-6)

        for n in (137, 1024):
            x = randn(5, 7, 16, generator=gen, device="cuda").bfloat16()
            w = randn(n, 16, generator=gen, device="cuda").bfloat16()
            y = relative_projection(x, w)
            expected = array(x).astype(np.float64) @ array(w).astype(np.float64).T
            self.assertEqual(y.dtype, st.bfloat16)
            assert_close(y.float(), _bf16(expected), rtol=.008, atol=1e-6)

        x = randn(65, 256, generator=gen, device="cuda").bfloat16()
        w = randn(128, 256, generator=gen, device="cuda").mul_(.03).bfloat16()
        bias = randn(128, generator=gen, device="cuda").mul_(.03)
        packed = gemm_bf16_shuffle_b(w, 128, 256)
        for weight, layout in ((w.float(), packed), (w.float() + .00017, None)):
            selected, weights = route(x, weight, bias, 8, 1.25, True, packed=layout)
            ids, prob = _route(x, weight, bias, 8, 1.25)
            assert_close(selected, ids)
            assert_close(weights, prob)

    def test_packed_decode_router_preserves_ranking_and_weights(self):
        from snowllm.models.projection import pack_bf16
        from snowllm.ops.inkling import packed_logits, route, lib, check, _p, _stream

        gen = np.random.default_rng(781)
        matrix = randn(128, 2304, generator=gen, device="cuda").mul_(.02).bfloat16()
        packed = pack_bf16(matrix)[0]
        bias = randn(128, generator=gen, device="cuda")
        for rows in (1, 2, 11):
            x = randn(rows, 2304, generator=gen, device="cuda").bfloat16()
            for b in (bias, None):
                if b is None:
                    x.zero_()
                logits = packed_logits(x, packed, 128)
                ids = st.empty(rows, 8, dtype=st.int32, device="cuda")
                weights = st.empty_like(ids, dtype=st.float32)
                check(lib.snowllm_inkling_select(_p(logits), _p(b), _p(ids), _p(weights), rows,
                      128, 8, 1, 0, 1.25, _stream()), "inkling_select")
                selected, probs = route(x, matrix.float(), b, 8, 1.25, packed=packed)
                assert_close(selected, ids, rtol=0, atol=0)
                assert_close(probs, weights, rtol=0, atol=0)

    def test_decode_routing_and_residuals(self):
        from snowllm.ops.inkling import combine, residual_mix, route, softcapped_swiglu

        gen = np.random.default_rng(311)
        def random(*shape):
            return randn(shape, device="cuda", generator=gen)

        x = random(2, 256).bfloat16()
        router = random(128, 256) * .05
        for bias in (None, random(128) * .125):
            selected, weights = route(x, router, bias, 8, 1.25)
            ids, prob = _route(x, router, bias, 8, 1.25)
            assert_close(selected, ids)
            assert_close(weights, prob)
        gate_up = random(2, 8, 128).bfloat16()
        gate, up = np.split(array(gate_up).astype(np.float32), 2, axis=-1)
        values = softcapped_swiglu(gate_up, 4., 25.)
        expected = np.tanh(gate / 4) * 4 * sigmoid(gate) * np.tanh(up / 25) * 25
        assert_close(values, expected.astype(st.bfloat16))
        mixed = (array(values).astype(np.float32) * array(weights)[..., None]).sum(1)
        assert_close(combine(values, weights), mixed.astype(st.bfloat16))
        for count, dtype in ((4, st.bfloat16), (33, st.float32)):
            states = random(2, count, 128).to(dtype)
            q = random(3, 128)
            decoded = residual_mix(states, q, 1e-5, False)
            ref = residual_mix(states, q, 1e-5, True)
            assert_close(decoded, ref, rtol=1e-5, atol=2e-5)

    def test_grouped_decode_controller_with_strided_messages(self):
        from snowllm.ops.inkling import (controller_tanh_table, pack_controller, packed_loop_control,
                                        qkv_loop_control, residual_mix_blocks)

        gen = np.random.default_rng(622)
        def random(*shape):
            return randn(shape, device="cuda", generator=gen)
        width, eps = 2304, 1e-5
        queries = random(3, 4, width)
        table = controller_tanh_table("cuda")
        downs, gates = zip(*(pack_controller((random(64, 2*width) * .01).bfloat16(),
                                             (random(width, 64) * .125).bfloat16(),
                                             (random(width, 64) * .125).bfloat16())
                             for _ in range(3)))
        for rows in (1, 2, 4, 5, 8):
            history, current = (random(rows, width).bfloat16() for _ in range(2))
            messages = residual_mix_blocks([history], current, queries.flatten(0, 1), eps, False)
            inputs = random(rows, 3, width).unbind(1)
            for query, messages_for_layer in zip(queries, messages.view(rows, 3, 4, width).unbind(1)):
                separate = residual_mix_blocks([history], current, query, eps, False)
                assert_close(messages_for_layer, separate, rtol=0, atol=0)
                msg = messages_for_layer.unbind(1)[:3]
                grouped = qkv_loop_control(inputs, msg, downs, gates, table, eps, False)
                for result, x, m, down, gate in zip(grouped, inputs, msg, downs, gates):
                    assert_close(result, packed_loop_control(x, m, down, gate, table, eps, False), rtol=0, atol=0)
                    serial = st.cat([packed_loop_control(x[i:i+1], m[i:i+1], down, gate, table, eps, False)
                                        for i in range(rows)])
                    assert_close(result, serial, rtol=0, atol=0)

    def test_prefill_residual_blocks_and_controller(self):
        from snowllm._capi import ABI_VERSION, check, lib
        from snowllm.ops._common import _p, _stream
        from snowllm.ops.inkling import controller_tanh_table, pack_controller, packed_loop_control, residual_mix_blocks

        gen = np.random.default_rng(29)
        def random(*shape):
            return randn(shape, generator=gen, device="cuda")

        rows, width = 17, 2304
        for count, heads, dtype in ((2, 4, st.bfloat16), (3, 1, st.bfloat16),
                                    (4, 3, st.bfloat16), (5, 1, st.float32)):
            with self.subTest(count=count, heads=heads):
                blocks = [random(rows, width).bfloat16() for _ in range(count - 1)]
                current = random(rows, width).to(dtype)
                query = random(heads, width)
                values = _rms(np.stack([array(t) for t in (*blocks, current)], axis=1).astype(np.float32))
                scores = (values @ array(query).T).swapaxes(1, 2) * width**-.5
                expected = softmax(scores) @ values
                actual = residual_mix_blocks(blocks, current, query, 1e-5, True)
                assert_close(actual, expected, atol=2e-5, rtol=1e-5)

        x, msg = random(rows, 3, width)[:, 1], random(rows, 4, width)[:, 2]
        down = (random(64, width * 2) / (width * 2)**.5).bfloat16()
        forget, gain = [(random(width, 64) / 8).bfloat16() for _ in range(2)]
        source = _bf16(np.concatenate([_rms(array(v).astype(np.float64)) for v in (x, msg)], axis=-1))
        z = _bf16(source @ array(down).astype(np.float32).T)
        f, g = [np.tanh(_bf16(z @ array(w).astype(np.float32).T)) for w in (forget, gain)]
        expected = array(x) * (1 - f) + array(msg) * g
        down_w, gates = pack_controller(down, forget, gain)
        table = controller_tanh_table(x.device)
        actual = packed_loop_control(x, msg, down_w, gates, table, 1e-5, True)
        self.assertLess(np.linalg.norm(array(actual) - expected) / np.linalg.norm(expected), 1e-3)

        hidden = st.empty(z.shape, dtype=st.bfloat16, device=x.device)
        output = st.empty_like(actual)
        if ABI_VERSION >= 102:
            import ctypes
            from snowllm.ops.inkling import _Controller
            job = _Controller(x, msg, down_w, gates)
            check(lib.snowllm_inkling_controller(ctypes.byref(job), 1, _p(table), _p(hidden),
                  _p(output), rows, width, 1e-5, True, _stream()), "inkling_controller")
        else:
            packed = st.empty(source.shape, dtype=st.bfloat16, device=x.device)
            check(lib.snowllm_inkling_controller_gemm(_p(packed), _p(down_w), _p(gates), _p(table),
                  _p(x), _p(msg), _p(hidden), _p(output), rows, width, x.stride(0), msg.stride(0),
                  1e-5, True, _stream()), "inkling_controller_gemm")
            assert_close(packed, source.astype(st.bfloat16), atol=0, rtol=0)
        assert_close(output, actual, atol=0, rtol=0)

        def rounded_bounds(a, w):
            a, w = array(a).astype(np.float64), array(w).astype(np.float64)
            exact = a @ w.T
            # FP32 dot products can straddle a BF16 midpoint when their reduction order differs.
            error = (np.abs(a) @ np.abs(w).T) * (a.shape[1] * np.finfo(np.float32).eps)
            return _bf16(exact - error), _bf16(exact + error)

        z_lo, z_hi = rounded_bounds(source, down)
        self.assertTrue(np.all((array(hidden) >= z_lo) & (array(hidden) <= z_hi)))
        f_lo, f_hi = rounded_bounds(hidden, forget)
        g_lo, g_hi = rounded_bounds(hidden, gain)
        a, b = array(x) * (1 - np.tanh(f_lo)), array(x) * (1 - np.tanh(f_hi))
        c, d = array(msg) * np.tanh(g_lo), array(msg) * np.tanh(g_hi)
        lower, upper = np.minimum(a, b) + np.minimum(c, d), np.maximum(a, b) + np.maximum(c, d)
        assert_close(actual, np.clip(array(actual), lower, upper), rtol=1e-5, atol=2e-5)

    def test_prefill_postprocessing_rounding(self):
        from snowllm.ops.inkling import combine, softcapped_swiglu

        gen = np.random.default_rng(17)
        gu = randn(96, 8, 2304, device="cuda", dtype=st.bfloat16, generator=gen)
        weights = st.from_numpy(gen.random((96, 8), dtype=np.float32)).cuda()
        g, u = gu.float().chunk(2, dim=-1)
        expected = ((g * .25).tanh() * 4 * (1 + (-g).exp()).reciprocal()) * ((u * .04).tanh() * 25)
        assert_close(softcapped_swiglu(gu, 4., 25., True), expected.bfloat16(), atol=0, rtol=0)
        terms = array(gu).astype(np.float64) * array(weights)[..., None]
        exact = terms.sum(axis=1)
        # Bound FP32 dot-product error before the final BF16 rounding.
        nu = terms.shape[1] * np.finfo(np.float32).eps / 2
        error = np.abs(terms).sum(axis=1) * (nu / (1 - nu))
        result = combine(gu, weights, True)
        self.assertEqual(result.dtype, st.bfloat16)
        values = array(result).astype(np.float32)
        self.assertEqual(values.shape, exact.shape)
        lower, upper = _bf16(exact - error), _bf16(exact + error)
        np.testing.assert_array_equal((values >= lower) & (values <= upper), True)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF"), "set SNOWLLM_INKLING_GGUF to the model file")
    def test_grouped_prefill(self):
        self.check_grouped_projections((769, 2049), prefill=True)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF"), "set SNOWLLM_INKLING_GGUF to the model file")
    def test_grouped_verification(self):
        self.check_grouped_projections((1, 2, 3, 4, 5, 8), prefill=False)

    def check_grouped_projections(self, row_counts, *, prefill):
        from snowllm.ops.inkling import expert_plan

        generator = np.random.default_rng(31)
        for layer in (0, 20):
            with GGUFReader(pathlib.Path(os.environ["SNOWLLM_INKLING_GGUF"])) as reader:
                moe = InklingMoE(reader, config(reader.gguf), layer)
            for rows in row_counts:
                with self.subTest(rows=rows, layer=layer):
                    ids = st.from_numpy(generator.integers(128, size=(rows, 8), dtype=np.int32)).cuda()
                    ids[:min(17, rows // 2)] = 0
                    ids[-1, :2] = -1
                    ids[-1, 2] = 128
                    packed = moe.gate_up.scale is not None
                    plan = expert_plan(ids, 128, 2304, 1152, prefill, packed=packed)
                    if prefill:
                        self.assertIsNotNone(plan)
                        self.assertIsNone(expert_plan(ids, 128, 2304, 1152, False, packed=packed))
                    for proj, groups, k in ((moe.gate_up, 1, 2304), (moe.down, 8, 1152)):
                        x = randn(rows, groups, k, device="cuda", dtype=st.bfloat16, generator=generator)
                        expected = proj(x, ids, True)
                        actual = proj(x, ids, prefill, plan)
                        assert_close(actual, expected, atol=0, rtol=0)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF"), "set SNOWLLM_INKLING_GGUF to the model file")
    def test_real_experts(self):
        generator = np.random.default_rng(31)
        with GGUFReader(pathlib.Path(os.environ["SNOWLLM_INKLING_GGUF"])) as reader:
            cfg = config(reader.gguf)
            for layer in (0, 20):
                with self.subTest(layer=layer):
                    moe = InklingMoE(reader, cfg, layer)
                    x = randn(2, cfg["hidden_size"], generator=generator).bfloat16()
                    got = array(moe(x.cuda())).astype(np.float32)
                    ids, probs = _route(x, moe.router, moe.bias, moe.topk, cfg["route_scale"])
                    gate_name, down_name = (f"blk.{layer}.ffn_{p}_exps.weight" for p in ("gate_up", "down"))
                    want = np.zeros_like(got)
                    for token, experts in enumerate(ids.tolist()):
                        for slot, expert in enumerate(experts):
                            fused = dense_expert(moe.gate_up, expert, reader.gguf, gate_name) @ array(x[token]).astype(np.float32)
                            gate, up = np.split(_bf16(fused), 2)
                            act = 4 * np.tanh(gate / 4) * sigmoid(gate) * 25 * np.tanh(up / 25)
                            down = dense_expert(moe.down, expert, reader.gguf, down_name) @ _bf16(act)
                            want[token] += probs[token, slot] * _bf16(down)
                    error = np.linalg.norm(got - _bf16(want)) / np.linalg.norm(want)
                    print(f"Inkling layer {layer} MoE relative L2 {error:.6g}", flush=True)
                    self.assertLess(error, .005)
                    # Cross a WMMA routing segment with repeated and invalid expert IDs.
                    rows = 131
                    ids = st.from_numpy(generator.integers(cfg["num_experts"], size=(rows, moe.topk), dtype=np.int32))
                    ids[:, :2] = 0
                    ids[-1, -1] = -1
                    ids = ids.cuda()
                    for proj, groups, size in ((moe.gate_up, 1, cfg["hidden_size"]),
                                               (moe.down, moe.topk, cfg["moe_intermediate_size"])):
                        inputs = randn(rows, groups, size, generator=generator).bfloat16().cuda()
                        result = proj(inputs, ids)
                        for row in (0, 127, 128, 130):
                            ref = proj(inputs[row:row+1], ids[row:row+1])[0].float()
                            rel = np.linalg.norm(array(result[row].float() - ref)) / np.linalg.norm(array(ref))
                            self.assertLess(rel.item(), .002)
                        self.assertEqual(np.count_nonzero(array(result[-1, -1])), 0)
                    del moe


if __name__ == "__main__":
    unittest.main()
