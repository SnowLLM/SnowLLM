# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from unittest.mock import patch

import numpy as np

import _tensor_reference as ref
from snowllm import _capi, ops, tensor as st

TEST_TAGS = ('gpu', 'unit', 'numerical')


def quantized(rng, fmt, n, k):
    block, size = {8: (32, 34), 23: (256, 136), 50: (32, 22)}[fmt]
    raw = rng.integers(256, size=(n*k//block, size), dtype=np.uint8)
    raw[:, :2] = (0, 28)
    return st.from_numpy(raw.ravel()).cuda()


class HcMoeInputTests(unittest.TestCase):
    def test_moe_consumes_the_native_plan_in_place(self):
        from snowllm.models.moe import StandardMoE
        from snowllm.ops import inference

        storage = st.empty((32, 64), device='cuda', dtype=st.bfloat16)
        activation = ops.HcActivation(storage, 17)
        moe = StandardMoE(storage, storage, storage, None, None)
        out = st.empty_like(storage[:13])
        with patch.object(inference, 'lib') as native:
            native.snowllm_hc_moe_activation_plan.return_value = 29
            native.snowllm_inference_hc_moe.return_value = 0
            with patch.object(inference, 'inference_moe_workspace_bytes', return_value=0):
                x = moe.hc_input(activation, 13)
                moe.backend.forward(x, storage, None, None, out, None)
            self.assertEqual(native.snowllm_hc_moe_activation_plan.call_args.args[1:], (13, 17))
            args = native.snowllm_inference_hc_moe.call_args.args
            self.assertEqual(args[1], storage.data_ptr())
            self.assertEqual(args[6:8], (13, 29))
            native.snowllm_inference_moe.assert_not_called()
        with patch.object(inference, 'lib', object()):
            x = moe.hc_input(activation, 13)
            self.assertEqual(x.shape, out.shape)
            self.assertEqual(x.data_ptr(), storage.data_ptr())


class HcPreparedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        rng = np.random.default_rng(73)
        cls.normal = staticmethod(ref.normal_factory(73))
        cls.weights = []
        for down_fmt, up_fmt in ((8, 8), (23, 50)):
            raw = quantized(rng, down_fmt, 384, 10240)
            raw[324 * raw.numel() // 384:] = 0
            dq, dm = ops.gemm_kquant_shuffle_b(down_fmt, raw, 384, 10240)
            dq, dm, df = ops.flash_prepare_weight(0, dq, dm, down_fmt, 384, 10240)
            uq, um = ops.qwen4exp_hc_up_prepare(quantized(rng, up_fmt, 10240, 320), 4, 2560, 320, up_fmt)
            uq, um, uf = ops.flash_prepare_weight(2, uq, um, up_fmt, 10240, 320)
            cls.weights.append(ops.HcMixWeights(st.ones(10240, device='cuda', dtype=st.bfloat16),
                                               dq, dm, uq, um, df, 384, 320, 1e-6, uf))
        weight = cls.normal(13312, 2560, device='cuda', dtype=st.bfloat16) * .01
        cls.qkv = ops.qkv_proj_shuffle_w(weight)

    def check_chain(self, rows, hc, pipeline, phase=ops.Path.PREFILL):
        with patch.dict(os.environ, SNOWLLM_HC_PREFILL=str(int(pipeline))):
            entry = self.normal(rows, 4, 2560, device='cuda', dtype=st.bfloat16) * .1
            block = self.normal(rows, 2560, device='cuda', dtype=st.bfloat16) * .1
            inject = self.normal(rows, 384, device='cuda', dtype=st.bfloat16)[:, 320:324]
            residual = entry.clone()
            lo = st.empty(rows, 384, device='cuda', dtype=st.bfloat16)
            dense = st.empty_like(block)
            scratch = ops.empty_bytes(ops.hc_combine_mix_workspace_bytes(rows, hc, 4, 2560))
            projection = st.empty(rows, 13312, device='cuda', dtype=st.bfloat16)
            proj_ws = ops.empty_bytes(ops.qkv_proj_scratch_bytes(rows))
            ops.hc_combine_mix(residual, block, inject, hc, lo, dense, scratch)
            ops.inference_qkv(dense, self.qkv, None, None, None, proj_ws, projection, phase)
            expected_residual, expected_lo, expected_projection = residual.clone(), lo.clone(), projection.clone()

            activation = ops.HcActivation.allocate(ops.Arena(), rows, block.shape[1], phase)
            size = activation.storage.nbytes
            storage = st.full((size + 512,), 173, device='cuda', dtype=st.uint8)
            activation = activation._replace(storage=storage[256:-256].view(st.bfloat16).view_as(activation.storage))

            def run():
                residual.copy_(entry)
                ops.hc_combine_mix(residual, block, inject, hc, lo, activation, scratch)
                ops.hc_mixed_qkv(activation, self.qkv, None, None, None, proj_ws, projection)

            run()
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph):
                run()
            for _ in range(2):
                graph.replay()
                self.assertTrue(ref.equal(residual, expected_residual))
                self.assertTrue(ref.equal(lo, expected_lo))
                self.assertTrue(ref.equal(projection, expected_projection))
                for guard in (storage[:256], storage[-256:]):
                    self.assertTrue(np.all(ref.array(guard) == 173))

    def test_consumers_tails_aliasing_and_graph(self):
        for hc in self.weights:
            for rows in (1, 17, 127, 128, 129, 2048, 2051, 8192):
                with self.subTest(format=hc.args[5], rows=rows):
                    self.check_chain(rows, hc, True)
            with self.subTest(format=hc.args[5], fallback=True):
                self.check_chain(2051, hc, False)

    def test_dense_attention_inputs(self):
        self.check_chain(1, self.weights[0], True, ops.Path.DECODE)
        with patch.dict(os.environ, SNOWLLM_HC_PREPARED="0"):
            self.check_chain(129, self.weights[0], True)

    def test_linear_attention_reuses_activation_for_post_mix(self):
        g = _capi.build_geometry()
        hc = self.weights[0]

        def bf16(*shape):
            return self.normal(*shape, device="cuda", dtype=st.bfloat16) * .05

        w = ops.LinearAttnWeights(
            ops.linear_in_proj_shuffle_w(bf16(g.lin_in_proj_n_pad, g.hidden)),
            bf16(g.lin_conv_dim, g.lin_conv_k), st.zeros(g.lin_num_v_heads, device="cuda"),
            st.zeros(g.lin_num_v_heads, device="cuda"), bf16(g.lin_head_v),
            ops.linear_out_proj_shuffle_w(bf16(g.hidden, g.lin_value_dim)))
        for rows, phase in ((129, ops.Path.PREFILL), (1, ops.Path.DECODE)):
            with self.subTest(rows=rows, phase=phase):
                activation = ops.HcActivation.allocate(ops.Arena(), rows, g.hidden, phase)
                entry = bf16(rows, 4, g.hidden)
                block = bf16(rows, g.hidden)
                inject = bf16(rows, 4)
                cu = st.tensor([0, rows], device="cuda", dtype=st.int32)
                slot = st.zeros(1, device="cuda", dtype=st.int32)
                combine_ws = ops.empty_bytes(ops.hc_combine_mix_workspace_bytes(rows, hc, 4, g.hidden))

                def run(fused):
                    residual, out = entry.clone(), block.clone()
                    lo, post_lo = bf16(rows, hc.down_n), bf16(rows, hc.down_n)
                    buf = activation.storage if fused else st.empty_like(out)
                    ops.hc_combine_mix(residual, out, inject, hc, lo, activation if fused else buf, combine_ws)
                    conv = st.zeros(1, g.lin_conv_state, g.lin_conv_dim, device="cuda", dtype=st.bfloat16)
                    state = st.zeros(1, g.lin_num_v_heads, g.lin_head_k, g.lin_head_v, device="cuda")
                    mixed = buf[:rows]
                    if fused:
                        size = ops.hc_linear_step_workspace_bytes(rows, hc, hc, 4, g.hidden, activation, phase)
                        storage = st.full((size + 512,), 173, device='cuda', dtype=st.uint8)
                        ops.hc_linear_step(residual, hc, lo, activation, hc, post_lo, mixed, None, w,
                                           cu, slot, slot, conv, state, storage[256:-256], out, 1, phase)
                        for guard in (storage[:256], storage[-256:]):
                            self.assertTrue(np.all(ref.array(guard) == 173))
                    else:
                        scratch = ops.empty_bytes(ops.fused_linear_attn_workspace_bytes(rows, phase))
                        ops.fused_linear_attn(mixed, w, cu, slot, slot, conv, state, scratch, out, 1, phase)
                        ops.hc_combine_mix(residual, out, lo[:, hc.lr:hc.lr+4], hc, post_lo, mixed, combine_ws)
                    return out, residual, post_lo, mixed, conv, state

                expected, actual = run(False), run(True)
                for got, want in zip(actual, expected):
                    ref.assert_close(got, want, rtol=0, atol=0)

    def test_staged_prefill_tiles_and_tails(self):
        for rows in (2047, 2049, 4095, 4096, 4097, 8191):
            with self.subTest(rows=rows):
                self.check_chain(rows, self.weights[0], True)

    def test_group_selection_boundary(self):
        cus = int(os.environ.get('SNOWLLM_NUM_CUS') or
                  st.cuda.get_device_properties(0).multi_processor_count * 2)
        boundary = (cus - 1) * 128
        for rows in (boundary - 1, boundary, boundary + 1):
            if 2048 <= rows <= 8192:
                with self.subTest(rows=rows):
                    self.check_chain(rows, self.weights[0], True)


if __name__ == '__main__':
    unittest.main()
