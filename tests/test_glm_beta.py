# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import numpy as np

import _tensor_reference as ref
from snowllm import ops, tensor as st
from snowllm._capi import GEO_GLM53_FLASH, lib
from snowllm.engine.forward_context import Glm5NextContext
from snowllm.engine.inputs import synthetic_batch
from snowllm.models.glm5_next.layers import Projection
from snowllm.models.glm5_next.model import Glm5NextForConditionalGeneration
from snowllm.models.glm5_next.mtp import Glm5NextMTP
from snowllm.models.glm5_next.weights import projection

TEST_TAGS = ('gpu', 'unit', 'numerical')


class GlmBetaTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_q2"), "requires Q2 MTP kernels")
    def test_shortlist_plans_with_the_packed_target_head(self):
        ops.select_geometry(GEO_GLM53_FLASH)
        n, k = 154880, 4096
        with ops.dry_load():
            info = SimpleNamespace(shape=(n, k), quant=SimpleNamespace(name="Q4_K"))
            raw = ops.empty_bytes(ops.kquant_bytes(4, n, k)[2])
            reader = SimpleNamespace(gguf={"head": info}, raw=lambda _: raw)
            head = projection(reader, "head", shortlist=True)
            hidden = st.empty(2, k, dtype=st.bfloat16, device="meta")
            logits = st.empty(2, n, dtype=st.float32, device="meta")
            ctx = SimpleNamespace(workspace=ops.empty_bytes, arena=None)
            mtp = object.__new__(Glm5NextMTP)
            out = mtp._logits(ctx, SimpleNamespace(lm_head=head), hidden, logits)
            self.assertEqual(out.shape, logits.shape)
            self.assertIs(out.untyped_storage(), logits.untyped_storage())

    def test_decode_and_verification_preserve_prefill_reduction(self):
        ops.select_geometry(GEO_GLM53_FLASH)
        normal = ref.normal_factory(427)
        x = normal(33, 4096, dtype=st.bfloat16, device='cuda')
        weight = normal(64, 4096, dtype=x.dtype, device=x.device)
        beta = Projection.from_bf16(weight)
        expected = beta(None, x)
        reference = ref.array(x).astype(np.float32) @ ref.array(weight).astype(np.float32).T
        ref.assert_close(expected, reference.astype(st.bfloat16), rtol=0.008, atol=0.0001)
        for m in (1, 2, 16, 32):
            with self.subTest(rows=m):
                ref.assert_close(beta(None, x[:m]), expected[:m], rtol=0, atol=0)

    def test_planned_embedding_hidden_and_logits(self):
        ops.select_geometry(GEO_GLM53_FLASH)
        cfg = dict(hidden_size=4096, vocab_size=32, num_hidden_layers=0, layer_types=[],
                   num_attention_heads=64, linear_head_dim=128, kv_lora_rank=512,
                   index_head_dim=128, index_n_heads=32, index_kpool=4, index_topk=2048,
                   hc_mult=4, rms_norm_eps=1e-6, linear_conv_kernel_dim=4)
        normal = ref.normal_factory(287)
        embed = normal(32, 4096, dtype=st.bfloat16, device='cuda')
        gamma = normal(4096, dtype=st.bfloat16, device='cuda')
        weight = normal(32, 4096, device='cuda')
        head = Projection(32, 4096, weight)
        model = Glm5NextForConditionalGeneration(cfg, [], embed, gamma, head)
        for prefill, spec in ((True, 0), (True, 2), (False, 0)):
            ids = [7, 1, 9, 2, 5] if prefill else [2]
            rows = [1, 4] if prefill else [0]
            batch = synthetic_batch([2, 3] if prefill else [1], 1, input_ids=ids,
                                    is_prefill=prefill, last_row=rows if prefill else None)
            arena = ops.Arena()
            key = (prefill, spec)

            def walk():
                ctx = Glm5NextContext(batch, len(ids), model.geo.eps,
                                      ops.Path.PREFILL if prefill else ops.Path.DECODE,
                                      arena, key, num_spec=spec)
                result = model(ctx)
                self.assertTrue({"embedded", "sparse", "ws", "last_hidden"}.isdisjoint(vars(ctx)))
                return result

            arena.plan(key, len(ids), walk, lifetimes='uses')
            arena.freeze(arena.planner.high)
            arena.planner.buf = arena.buf
            x = ref.array(embed)[ids].astype(np.float32)
            x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + model.geo.eps)
            hidden = (x.astype(st.bfloat16) * ref.array(gamma)).astype(st.bfloat16)
            logits = hidden[rows].astype(np.float32) @ ref.array(weight).T
            for need_logits in (False, True):
                with self.subTest(prefill=prefill, spec=spec, logits=need_logits):
                    batch.need_logits = need_logits
                    before = st.cuda.allocation_count()
                    with arena.activate():
                        actual, last = walk()
                    self.assertEqual(st.cuda.allocation_count(), before)
                    ref.assert_close(last, hidden if spec else hidden[rows], rtol=0, atol=0)
                    if need_logits:
                        ref.assert_close(actual, logits, rtol=1e-5, atol=1e-4)
                    else:
                        self.assertIs(actual, last)


if __name__ == '__main__':
    unittest.main()
