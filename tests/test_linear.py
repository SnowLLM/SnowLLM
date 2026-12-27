# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import _tensor_reference as ref
from snowllm import _capi, ops, tensor as st
from snowllm.models.deepseek_v4.v41 import V41Projection
from snowllm.models.projection import Linear
from snowllm.ops import deepseek41


TEST_TAGS = ('gpu', 'unit', 'numerical')


class LinearTest(unittest.TestCase):
    def test_both_dimensions_padded_and_plan_replayed(self):
        normal = ref.normal_factory(901)
        weight, x = (normal(*shape, device="cuda", dtype=st.bfloat16) for shape in ((193, 253), (5, 253)))
        layer = Linear.from_bf16(weight)
        self.assertEqual((layer.n, layer.k, layer.rows, layer.columns), (256, 256, 193, 253))
        self.assertIs(layer.dense, layer.weight)
        self.assertIsNone(layer.quant)
        packed = ops.gemm_bf16_shuffle_b(st.nn.pad(weight, (0, 3, 0, 63)), 256, 256)
        ctx = SimpleNamespace(arena=ops.Arena())
        for m in (5, 1):
            expected = ops.project_packed(st.nn.pad(x[:m], (0, 3)), packed, n=256, k=256)[:, :193]
            result = ctx.arena.execute(("linear",), m, lambda: layer(ctx, x[:m]))
            self.assertEqual(result.stride(0), layer.n)
            self.assertTrue(ref.equal(result, expected))
            out = st.empty(m, 193, device="cuda", dtype=st.bfloat16)
            self.assertIs(layer(None, x[:m], out=out), out)
            self.assertTrue(ref.equal(out, expected))
        self.assertFalse(ctx.arena.planner.missed)

    def test_fp8_does_not_modify_shared_input(self):
        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        normal = ref.normal_factory(118)
        weight = normal(128, 256, device="cuda", dtype=st.bfloat16)
        x = normal(4, 256, device="cuda", dtype=st.bfloat16)
        before = x.clone()
        layer = V41Projection.from_bf16(weight, fp8=True, dtype=st.float32)
        ctx = SimpleNamespace(arena=ops.Arena(), path=ops.Path.PREFILL)
        q = deepseek41.fp8_quant(x.clone())
        expected = ops.project_packed(q, layer.weight, n=128, k=256, dtype=st.float32)
        actual = ctx.arena.execute(("fp8",), len(x), lambda: layer(ctx, x))
        self.assertTrue(ref.equal(actual, expected))
        self.assertTrue(ref.equal(x, before))
        self.assertFalse(ref.equal(x, q))

    def test_caller_output_shape_and_precision(self):
        x = st.ones(2, 256, dtype=st.bfloat16, device="cuda")
        layer = Linear.from_bf16(st.ones(128, 256, dtype=st.bfloat16, device="cuda"))
        with self.assertRaisesRegex(ops.SnowLLMError, "linear input"):
            layer(None, x[:, :-1])
        fp32 = st.empty(2, 128, device="cuda", dtype=st.float32)
        for out in (x, fp32):
            with self.assertRaisesRegex(ops.SnowLLMError, "linear output"):
                layer(None, x, out=out)
        self.assertIs(layer(None, x, out=fp32, dtype=st.float32), fp32)
        self.assertTrue(ref.equal(fp32, st.ones_like(fp32) * 256))
