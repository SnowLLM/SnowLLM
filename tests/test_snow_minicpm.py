# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from snowllm import _capi, ops, snow, tensor as st
from snowllm.engine.runner import Runner
from snowllm.engine.forward_context import ForwardContext
from snowllm.engine.inputs import synthetic_batch
from snowllm.engine.paged import PagedRuntime
from snowllm.models.minicpm5.layers import Attention
from snowllm.models.minicpmv.weights import _Head, _Weights

TEST_TAGS = ('gpu', 'unit', 'numerical')


class SnowMiniCPMTests(unittest.TestCase):
    def test_minicpm5_gated_attention_prefill_and_decode(self):
        if _capi.geometry_id() >= 0:
            self.addCleanup(ops.select_geometry, _capi.geometry_id())
        ops.select_geometry(_capi.GEO_MINICPM5_MOE)
        g = ops.geo()
        geo = SimpleNamespace(num_heads=g.num_heads, num_kv_heads=g.num_kv_heads,
                              head_size=g.head_size, hidden=g.num_heads*g.head_size, q_dim=g.num_heads*g.head_size,
                              kv_dim=g.num_kv_heads*g.head_size)

        def zeros(width):
            def project(ctx, x):
                return ctx.arena.new(ctx.M, width).zero_()
            return project

        def project_value(ctx, x, out=None):
            if out is None:
                return x
            return out.copy_(x)

        # Zero queries and keys give the causal mean. The zero gate halves that mean.
        attn = Attention(zeros(geo.q_dim), zeros(geo.kv_dim), project_value, zeros(geo.q_dim), project_value, geo)
        attn.kv = tuple(snow.zeros(size//2, dtype=st.bfloat16, device='cuda')
                        for size in ops.kv_pool_bytes(1, False, g.block_size))
        slots = ops.paged_decode_num_slots(1)
        plan = snow.empty(ops.paged_decode_plan_elems(1, slots, reserve=True),
                          dtype=st.int32, device='cuda')
        runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        for prefill, first, count in [(True, 0, 3), (False, 3, 1)]:
            end = first + count
            blocks, qmap = ops.prefill_q_plan([count])
            b = synthetic_batch([count], 1, is_prefill=prefill, slot_mapping=list(range(first, end)),
                                seq_lens=[end], host_seq_lens=[end], total_q_blocks=blocks, q_block_map=qmap)
            key = ('mini', prefill)
            arena = ops.Arena()
            ctx = ForwardContext(b, count, 1e-5, None, arena, key, block_size=g.block_size, num_slots=slots,
                                 decode_plan=plan, decode_ws_bytes=ops.paged_decode_workspace_size(slots, 1, reserve=True))
            cos = snow.ones(count, 64, device='cuda')
            rope = cos, snow.zeros_like(cos)
            x = snow.arange(first+1, end+1, dtype=st.float32, device='cuda').bfloat16()
            x = x.view(count, 1).expand(count, geo.kv_dim).contiguous()

            def forward():
                runner.runtime._plan_attn(runner, ctx)
                return attn(ctx, x, rope)

            actual = arena.execute(key, count, forward)
            expected = np.arange(first+2, end+2)[:, None] / 4
            np.testing.assert_array_equal(actual.float().cpu().numpy(), np.broadcast_to(expected, actual.shape))
            self.assertGreater(arena.planner.served, 0)
            self.assertFalse(arena.planner.missed)

    def test_minicpmv_vocab_padding_and_strided_logits_mask(self):
        w = snow.arange(12, dtype=st.float32, device='cuda').view(3, 4)
        src = SimpleNamespace(read=lambda key, out: w, blocks=lambda key: [w.view(st.uint8)],
                              rows=lambda key: len(w))
        weights = _Weights(src, 7)
        a = weights.read('lm_head.weight')
        b, = weights.blocks('lm_head.weight')
        expected = np.pad(w.cpu().numpy(), ((0, 4), (0, 0)))
        np.testing.assert_array_equal(a.cpu().numpy(), expected)
        np.testing.assert_array_equal(b.cpu().numpy(), expected.view(np.uint8).ravel())
        head = _Head(SimpleNamespace(w=a), 3)
        logits = snow.full((4, 7), 11., dtype=st.float32, device='cuda')
        with patch.object(ops, 'inference_head', side_effect=lambda x, w, out, scratch: out.fill_(2.)):
            result = head(w, logits, scratch=0)
        self.assertEqual(result.data_ptr(), logits.data_ptr())
        np.testing.assert_array_equal(logits.cpu().numpy(), [[2.]*3 + [-np.inf]*4]*3 + [[11.]*7])
