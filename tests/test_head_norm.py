# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

import _tensor_reference as ref
from snowllm import ops, tensor as st
from snowllm._capi import GEO_DEEPSEEK_V4_FLASH
from snowllm.models.head import LMHead
from snowllm.models.norm import RMSNormRows


TEST_TAGS = ('gpu', 'unit', 'numerical')


class HeadNormTests(unittest.TestCase):
    def test_row_norm_reuses_only_contiguous_bf16(self):
        ops.select_geometry(GEO_DEEPSEEK_V4_FLASH)
        normal = ref.normal_factory(512)
        ctx = SimpleNamespace(eps=1e-6, arena=ops.Arena())
        norm = RMSNormRows(normal(256, dtype=st.bfloat16, device='cuda'))
        for dtype, width in ((st.bfloat16, 256), (st.bfloat16, 264), (st.float32, 256)):
            x = normal(3, width, dtype=dtype, device='cuda')[:, :256]
            expected = ops.dsv4_rmsnorm(x, norm.gamma, eps=ctx.eps)
            out = st.empty_like(expected)
            self.assertIs(norm(ctx, x, out=out), out)
            ref.assert_close(out, expected, atol=0, rtol=0)
            actual = norm(ctx, x)
            self.assertEqual(actual.data_ptr() == x.data_ptr(), width == 256 and dtype == st.bfloat16)
            ref.assert_close(actual, expected, atol=0, rtol=0)

    def test_kquant_head_uses_explicit_or_retained_arena(self):
        ops.select_geometry(GEO_DEEPSEEK_V4_FLASH)
        geo = ops.geo()
        rows, fmt = 64, 4
        raw = ops.kquant_bytes(fmt, geo.vocab_size, geo.hidden)[2]
        weight = ops.lm_head_kquant_shuffle_weight(st.ones(raw, dtype=st.uint8, device='cuda'), fmt)
        head = LMHead(weight, geo.vocab_size)
        x = ref.normal_factory(41)(rows, geo.hidden, dtype=st.bfloat16, device='cuda')
        expected = st.empty(rows, geo.vocab_size, dtype=st.float32, device='cuda')
        buf = st.full((rows + 1, geo.vocab_size), 42., dtype=st.float32, device='cuda')
        size = ops.lm_head_scratch_bytes(rows)
        ops.lm_head_kquant(x, weight, expected, st.empty(size, dtype=st.uint8, device='cuda'))
        arena = ops.Arena()
        arena.tail_high = arena.ALIGN
        arena.freeze(expected.nbytes + size)
        before = st.cuda.allocation_count()
        actual = head(x, arena=arena)
        self.assertEqual(st.cuda.allocation_count(), before)
        self.assertEqual(actual.data_ptr(), arena.buf.data_ptr())
        np.testing.assert_array_equal(ref.array(actual), ref.array(expected))
        for retained in (False, True):
            arena.reset()
            arena.buf.fill_(7)
            buf.fill_(42.)
            head.arena = arena if retained else None
            before = st.cuda.allocation_count()
            actual = head(x, buf, arena=None if retained else arena)
            self.assertEqual(st.cuda.allocation_count(), before)
            self.assertEqual(actual.data_ptr(), buf.data_ptr())
            np.testing.assert_array_equal(ref.array(actual), ref.array(expected))
            np.testing.assert_array_equal(ref.array(buf[-1]), 42.)
            if retained:
                self.assertEqual(arena.at, 0)
                np.testing.assert_array_equal(ref.array(arena.buf[:arena.tail_high]), 7)
