# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

import _tensor_reference as ref
from snowllm import ops, tensor as st
from snowllm._capi import GEO_DEEPSEEK_V4_FLASH, GEO_DEEPSEEK_V41_FLASH
from snowllm.engine.forward_context import Dsv4Walker
from snowllm.engine.inputs import synthetic_batch
from snowllm.models.deepseek_v4.model import DeepSeekV4Model
from snowllm.models.deepseek_v4.layers import NormProjection, Rope
from snowllm.models.norm import RMSNormRows
from snowllm.models.deepseek_v4.v41 import DeepSeekV41ForCausalLM

TEST_TAGS = ('gpu', 'unit', 'numerical')


class DeepSeekForwardTests(unittest.TestCase):
    def test_plain_and_compressed_rope_tables(self):
        ops.select_geometry(GEO_DEEPSEEK_V41_FLASH)
        params = dict(rope_theta=10000., factor=16, original_max_position_embeddings=8192,
                      beta_fast=32, beta_slow=1)
        geo = SimpleNamespace(qk_rope_head_dim=64, rope=params, compress_rope_theta=160000.)
        positions = st.tensor([0, 1, 8192, 131071], dtype=st.int64, device='cuda')
        j = np.arange(32, dtype=np.float64)
        for kind in ('default', 'yarn'):
            params['rope_type'] = kind
            rope = Rope(geo)
            for compressed in (False, True):
                with self.subTest(kind=kind, compressed=compressed):
                    inv = (160000. if compressed else 10000.) ** (-j / 32)
                    if compressed and kind == 'yarn':
                        ramp = np.clip((j - 9) / 11, 0, 1)
                        inv *= 1 - ramp + ramp / 16
                    angles = ref.array(positions).astype(np.float32)[:, None] * inv.astype(np.float32)
                    cos, sin = rope(SimpleNamespace(arena=None), positions, compressed)
                    ref.assert_close(cos, np.cos(angles), atol=2e-7, rtol=0)
                    ref.assert_close(sin, np.sin(angles), atol=2e-7, rtol=0)

    def test_embedding_hyperconnection_and_norm(self):
        for v41 in (False, True):
            ops.select_geometry(GEO_DEEPSEEK_V41_FLASH if v41 else GEO_DEEPSEEK_V4_FLASH)
            width = 5120 if v41 else 4096
            geo = SimpleNamespace(hidden=width, qk_rope_head_dim=64, q_dim=32768,
                                  rope=dict(rope_theta=10000., factor=16, rope_type='yarn',
                                            original_max_position_embeddings=8192,
                                            beta_fast=32, beta_slow=1),
                                  compress_rope_theta=160000., hc_mult=4, eps=1e-6, hc_eps=1e-6,
                                  v41=v41, vocab_size=8, kv_source_layers=(), index_topk=16)
            normal = ref.normal_factory(421)
            embed = normal(8, width, dtype=st.bfloat16, device='cuda')
            gamma = normal(width, dtype=st.bfloat16, device='cuda')
            norm = RMSNormRows(gamma)
            if v41:
                model = DeepSeekV41ForCausalLM(geo, [], embed, norm, None, Rope(geo), None)
            else:
                # Zero logits make the four gates equal to sigmoid(0) + hc_eps.
                fn = NormProjection(ops.Dsv4Proj.HC_FN, st.zeros(4, 4 * width))
                model = DeepSeekV4Model(geo, [], embed, norm, fn,
                                        st.ones(1, device='cuda'), st.zeros(4, device='cuda'))
            for prefill in (True, False):
                with self.subTest(v41=v41, prefill=prefill):
                    ids = [3, 4, 1, 7, 5] if prefill else [2]
                    rows = [1, 4] if prefill else [0]
                    batch = synthetic_batch([2, 3] if prefill else [1], 1, plans={},
                                            input_ids=ids, is_prefill=prefill,
                                            last_row=rows if prefill else None)
                    walker = Dsv4Walker()
                    arena = walker.arena
                    cache = SimpleNamespace(plan=SimpleNamespace(slide=lambda plans: None))
                    pre_head = st.empty(len(rows), width, dtype=st.bfloat16, device='cuda')
                    ctx = walker.context(model, batch, cache)
                    arena.plan(ctx.plan_key, len(ids), lambda: model(ctx, pre_head=pre_head), lifetimes='uses')
                    arena.freeze(arena.planner.high)
                    arena.planner.buf = arena.buf
                    before = st.cuda.allocation_count()
                    with arena.activate():
                        out = model(ctx, pre_head=pre_head)
                    self.assertEqual(st.cuda.allocation_count(), before)
                    self.assertFalse(vars(ctx).keys() & {
                        "embedded", "pre_head", "banks", "hidden", "rot", "mixes", "pre_mix", "selection",
                        "selection_counts", "candidates", "engram_rows",
                    })
                    x = ref.array(embed)[ids][rows].astype(np.float32)
                    if not v41:
                        x = (x * (4 * (.5 + geo.hc_eps))).astype(st.bfloat16).astype(np.float32)
                    ref.assert_close(pre_head, x.astype(st.bfloat16), rtol=0, atol=0)
                    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + geo.eps)
                    expected = x * ref.array(gamma).astype(np.float32)
                    ref.assert_close(out, expected.astype(st.bfloat16), rtol=.008, atol=0)
