# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from snowllm import tensor as st

from snowllm import ops, snow
from snowllm.engine.runner import Runner
from snowllm._capi import GEO_LFM25_8B_A1B, GEO_MINICPM5_MOE, geometry_id
from snowllm.engine.forward_context import PLAN_DECODE, PLAN_MAIN, ForwardContext
from snowllm.engine.inputs import synthetic_batch
from snowllm.engine.runner import runtime_for
from snowllm.engine.paged import PagedRuntime
from snowllm.models.embedding import VocabEmbedding
from snowllm.models.lfm2.layers import DenseMLP, Layer, ShortConv
from snowllm.models.lfm2.model import Lfm2MoeForCausalLM
from snowllm.models.lfm2.weights import _dense
from snowllm.models.minicpm5.model import MiniCPM5MoEForCausalLM
from snowllm.models.head import LMHead

TEST_TAGS = ('gpu', 'unit', 'numerical')


class SnowLfm2Tests(unittest.TestCase):
    def test_residual_taps(self):
        if geometry_id() >= 0:
            self.addCleanup(ops.select_geometry, geometry_id())
        for geometry, model_type in ((GEO_LFM25_8B_A1B, Lfm2MoeForCausalLM),
                                     (GEO_MINICPM5_MOE, MiniCPM5MoEForCausalLM)):
            ops.select_geometry(geometry)
            geo = ops.geo()
            h = geo.hidden
            values = np.arange(3 * h, dtype=np.float32).reshape(3, h) % 13
            table = snow.tensor(values, dtype=st.bfloat16, device="cuda")
            gamma = snow.ones(h, dtype=st.bfloat16, device="cuda")
            delta = snow.ones(3, h, dtype=st.bfloat16, device="cuda")

            def add_one(ctx, x, *args):
                return delta[:ctx.M]

            layers = [Layer(add_one, add_one, gamma, gamma) for _ in range(4)]
            model = model_type(dict(norm_eps=1e-5, rope_theta=5000000.), geo, layers,
                               VocabEmbedding(table), gamma, None)
            for rows, key in ((3, PLAN_MAIN), (1, PLAN_DECODE)):
                with self.subTest(model=model_type.__name__, rows=rows):
                    batch = synthetic_batch([rows], 1, input_ids=list(range(rows)), is_prefill=rows > 1)
                    ctx = ForwardContext(batch, rows, model.eps, None, ops.Arena(), key)
                    expected = model(ctx).cpu().numpy()
                    arena = ctx.arena = ops.Arena()
                    ctx.tap_at = {0: 1, 1: 2, 3: 0}
                    ctx.taps = snow.zeros(rows, 3 * h, dtype=st.bfloat16, device="cuda")
                    with patch.object(ops, 'copy_rows', side_effect=AssertionError("unexpected tap copy")):
                        arena.plan(key, rows, lambda: model(ctx), lifetimes='uses')
                        arena.freeze(arena.planner.high)
                        arena.planner.buf = arena.buf
                        before = st.cuda.allocation_count()
                        hidden = model(ctx)
                        self.assertEqual(st.cuda.allocation_count(), before)
                    self.assertFalse(arena.planner.missed)
                    np.testing.assert_array_equal(hidden.cpu().numpy(), expected)
                    taps = ctx.taps.cpu().numpy()
                    for layer, j in ctx.tap_at.items():
                        np.testing.assert_array_equal(taps[:, j * h:(j + 1) * h], values[:rows] + 2 * (layer + 1))

    def test_planned_short_conv_prefill_and_decode(self):
        ops.select_geometry(GEO_LFM25_8B_A1B)
        geo = ops.geo()
        h = geo.hidden
        def weights(*shape):
            return snow.rand(*shape, dtype=st.float32, device='cuda').sub_(0.5).mul_(.035).bfloat16()

        def proj(n, k):
            return _dense(weights(n, k))

        conv = ShortConv(proj(3*h, h), weights(h, 3), proj(h, h))
        state = weights(2, 2, h)
        conv.state = (state,)
        mlp = DenseMLP(proj(512, h), proj(512, h), proj(h, 512))
        gamma = snow.ones(h, device='cuda', dtype=st.bfloat16)
        layer = Layer(conv, mlp, gamma, gamma)
        table = weights(geo.vocab_size, h)
        head = LMHead(ops.lm_head_shuffle_weight(table))
        runner = object.__new__(Runner)
        runner.draft_geo = None
        runner.model = Lfm2MoeForCausalLM(dict(model_type='lfm2_moe', norm_eps=1e-5, rope_theta=5000000.), geo,
            [layer], VocabEmbedding(table), gamma, head)
        runner.runtime = runtime_for(runner.model)
        self.assertIs(type(runner.runtime), PagedRuntime)
        runner.geo, runner.max_num_seqs = geo, 2
        runner.n_eager_forwards, runner._plan_short_drafts = 0, False
        runner.kv_int8, runner.block_size = False, geo.block_size
        runner.taps = runner.d_mscale = runner.decode_plan = None
        runner.decode_ws_bytes = 0
        runner.x = weights(7, h)
        runner.logits = snow.empty(2, geo.vocab_size, device="cuda", dtype=st.float32)
        # This fixture has no attention layer or KV cache.
        runner.runtime._plan_attn = lambda r, ctx: None

        def batch(lengths, prefill, logits):
            return synthetic_batch(lengths, 1, is_prefill=prefill, need_logits=logits,
                state_indices=list(range(len(lengths))), has_state=[int(not prefill)]*len(lengths),
                last_row=[sum(lengths[:i+1])-1 for i in range(len(lengths))] if prefill else None)

        arena = runner.arena = ops.Arena()
        for key, b in [(PLAN_MAIN, batch([7], True, False)), (PLAN_DECODE, batch([1,1], False, False))]:
            arena.plan(key, b.num_tokens, lambda: runner._forward_eager(b), lifetimes='uses')
            self.assertFalse(arena.planner.plans[key].overlaps())
        arena.freeze(arena.planner.high)
        arena.planner.buf = arena.buf
        batches = [batch([3], True, False), batch([2, 3], True, True),
                   batch([1, 1], False, True), batch([1], False, False)]

        def run(workspace):
            runner.arena = workspace
            state.zero_()
            outputs = []
            for b in batches:
                before = st.cuda.allocation_count()
                out = runner._forward_eager(b)
                self.assertEqual(runner.last_hidden.data_ptr(), runner.x.data_ptr())
                if workspace is arena:
                    self.assertEqual(st.cuda.allocation_count(), before)
                outputs.append((runner.last_hidden.clone(), state.clone(),
                                out.clone() if b.need_logits else None))
            return outputs

        expected = run(ops.Arena())
        for got, reference in zip(run(arena), expected, strict=True):
            for x, y in zip(got, reference, strict=True):
                if y is None:
                    self.assertIsNone(x)
                else:
                    np.testing.assert_array_equal(x.cpu().numpy(), y.cpu().numpy())
        self.assertFalse(arena.planner.missed)
        self.assertGreater(arena.planner.served, 0)

        # A direct call owns its result in the arena, with no runner-provided output.
        local = runner.arena = ops.Arena()
        ctx = runner.runtime.context(runner, batches[0])
        local.plan(ctx.plan_key, ctx.M, lambda: runner.model(ctx), lifetimes='uses')
        local.freeze(local.planner.high)
        local.planner.buf = local.buf
        for _ in range(2):
            state.zero_()
            before = st.cuda.allocation_count()
            hidden = runner.model(ctx)
            self.assertEqual(st.cuda.allocation_count(), before)
            self.assertEqual(hidden.untyped_storage().data_ptr(), local.buf.data_ptr())
            self.assertTrue({'x', 'residual', 'blk', 'cos', 'sin'}.isdisjoint(vars(ctx)))
            np.testing.assert_array_equal(hidden.cpu().numpy(), expected[0][0].cpu().numpy())
        self.assertFalse(local.planner.missed)
