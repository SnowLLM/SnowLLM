# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import Mock, patch

import numpy as np

from snowllm import _capi, ops, tensor as st
from snowllm.errors import SnowLLMError

TEST_TAGS = ('gpu', 'unit')


class BindingCompatibilityTests(unittest.TestCase):
    def test_abi_accepts_supported_older_libraries(self):
        with patch.object(_capi, 'lib') as lib:
            for expected in range(95, 104):
                for actual in range(95, expected + 1):
                    lib.snowllm_abi_version.return_value = actual
                    self.assertEqual(_capi._check_abi(expected), actual)
            for expected, actual in ((96, 94), (96, 97), (95, 96), (97, 94),
                                     (97, 98), (98, 94), (98, 99), (99, 94), (99, 100),
                                     (100, 94), (100, 101), (101, 94), (101, 102), (102, 94), (102, 103),
                                     (103, 94), (103, 104)):
                lib.snowllm_abi_version.return_value = actual
                with self.assertRaisesRegex(SnowLLMError, 'ABI mismatch'):
                    _capi._check_abi(expected)
        with patch.object(_capi, 'lib', Mock(spec=[])):
            with self.assertRaisesRegex(SnowLLMError, 'no version'):
                _capi._check_abi(96)

    def test_trace_uses_replacement_entries_even_on_abi_95(self):
        for old, new in (
            ('mlp_geglu', 'mlp_geglu_rows'),
            ('fused_mlp', 'inference_mlp'),
            ('lm_head', 'inference_head'),
            ('attn_oproj_shuffled_a', 'attn_output_project'),
            ('vision_layernorm', 'layernorm_rows'),
            ('paged_window_view', 'paged_window_view_shifted'),
            ('mtp_norm_project', 'mtp_norm_project_step'),
            ('glm_proj', 'glm_projection'),
            ('draft_proj', 'draft_projection'),
        ):
            with self.subTest(old=old):
                self.assertNotIn('snowllm_' + old, _capi.LAUNCHES)
                self.assertIn('snowllm_' + new, _capi.LAUNCHES)
        self.assertEqual(_capi.ABI_VERSION, _capi.lib.snowllm_abi_version())

    def test_launch_signatures_follow_loaded_abi(self):
        merged = _capi.ABI_VERSION >= 101
        for name, old, new in (('qsa_metadata', 19, 21), ('rope_cos_sin', 6, 8),
                               ('reshape_and_cache', 10, 13), ('vq_moe', 12, 13)):
            symbol = 'snowllm_' + name
            with self.subTest(symbol=symbol):
                self.assertIn(symbol, _capi.LAUNCHES)
                self.assertEqual(len(getattr(_capi.lib, symbol).argtypes), new if merged else old)
        for name in ('rope_cos_sin_mrope', 'reshape_and_cache_int8', 'moe_cache_execute',
                     'vq_moe_normalized', 'paged_attn_decode_int8', 'paged_attn_prefill_int8'):
            self.assertEqual('snowllm_' + name in _capi.LAUNCHES, not merged)

    @unittest.skipUnless(_capi.ABI_VERSION >= 101, 'requires unified launch modes')
    def test_inconsistent_modes_are_rejected_before_launch(self):
        lib = _capi.lib
        self.assertNotEqual(lib.snowllm_moe_cache_execute_phase(*([None]*5), 1, 1, 4, None), 0)
        self.assertNotEqual(lib.snowllm_lfm2_short_conv(*([None]*10), 1, 1, 1, 0, 0, None, 3, None), 0)
        self.assertNotEqual(lib.snowllm_rope_cos_sin(*([None]*5), 1, 2, None), 0)
        for fmt in (1, 2, 3):
            self.assertNotEqual(lib.snowllm_reshape_and_cache(
                None, None, 1, 1, None, None, None, None, None, 1, 1, fmt, None), 0)
        for prefill, cu, job in ((1, 1, None), (1, None, 1), (0, 1, 1)):
            self.assertNotEqual(lib.snowllm_qsa_metadata(
                *([None]*9), *([1]*7), 1., prefill, cu, job, None), 0)

    def test_controller_and_projection_bindings(self):
        current = _capi.ABI_VERSION >= 102
        for name in ('inkling_controller', 'dsv4_project'):
            self.assertEqual('snowllm_' + name in _capi.LAUNCHES, current)
        for name in ('inkling_qkv_controller', 'inkling_qkv_controller_supported',
                     'vision_gemm_bias_act', 'auxiliary_gemm_half',
                     'inkling_grouped_project', 'inkling_kquant_project',
                     'glm_projection_fanout', 'glm_hc_projection',
                     'glm_projection_fanout_workspace_bytes', 'glm_hc_projection_workspace_bytes',
                     'inkling_controller_gemm', 'inkling_dense', 'inkling_logits', 'inkling_q8_logits',
                     'dsv4_proj_bf16', 'dsv4_proj_kquant', 'dsv4_norm_proj_bf16',
                     'dsv4_norm_proj_kquant', 'dsv4_narrow_proj_bf16'):
            symbol = 'snowllm_' + name
            self.assertEqual(symbol in _capi.LAUNCHES, not current and hasattr(_capi.lib, symbol)
                             and not name.endswith(('_supported', '_workspace_bytes')))
            if current:
                self.assertFalse(hasattr(_capi.lib, symbol))

    @unittest.skipUnless(_capi.ABI_VERSION >= 102, 'requires projection modes')
    def test_invalid_projection_modes(self):
        import ctypes
        from snowllm.ops import gemm, glm5_next, inkling

        lib = _capi.lib
        data = st.ones(1, 64, device='cuda', dtype=st.float32)
        ptr = data.data_ptr()
        job = inkling._Controller(data, data, data, data)
        self.assertNotEqual(lib.snowllm_inkling_controller(
            ctypes.byref(job), 2, ptr, ptr, ptr, 1, 64, 1e-5, 0, None), 0)
        self.assertNotEqual(lib.snowllm_inkling_expert_linear(
            ptr, ptr, ptr, ptr, None, ptr, 1, 1, 8, 128, 2304, 2304, -1, 0, None), 0)
        self.assertNotEqual(lib.snowllm_dsv4_project(
            0, 2, 8, ptr, ptr, ptr, None, None, 0., ptr, None, 0, 1, ops.Path.DECODE, None), 0)
        self.assertNotEqual(lib.snowllm_vision_projection(
            ptr, ptr, None, ptr, ptr, None, 0, 1, 512, 512, 2, 0, None), 0)
        q8 = gemm._physical(data, data, 128, 8, data)
        self.assertEqual(lib.snowllm_dense_project_workspace(ctypes.byref(q8), 1, 1, 2304, 4), -1)
        self.assertEqual(lib.snowllm_dense_project_workspace(ctypes.byref(q8), 1, 1, 2304, 5), -1)
        jobs = (glm5_next._ProjectionJob * 1)()
        with self.assertRaises(SnowLLMError):
            glm5_next._job_plan(jobs, 1, 4096, 2, 3)

    def test_layout_sensitive_bindings_follow_loaded_abi(self):
        signatures = {name for name, _, _ in _capi._SIGS}
        current = _capi.ABI_VERSION >= 97
        self.assertEqual('snowllm_dense_project' in _capi.LAUNCHES, current)
        self.assertEqual('snowllm_dense_project_workspace' in signatures, current)
        for name in ('gemm_bf16_a', 'gemm_kquant_a', 'qkv_proj', 'fused_moe'):
            self.assertEqual('snowllm_' + name in signatures, not current)

    @unittest.skipUnless(_capi.ABI_VERSION >= 97, 'requires explicit layouts')
    def test_legacy_projection_and_expert_modes(self):
        from snowllm.ops import attention_full, moe

        x = st.empty((2, 128), dtype=st.bfloat16, device='cuda')
        out = st.empty_like(x)
        scratch = st.empty(256, dtype=st.uint8, device=x.device)
        with patch.object(_capi.lib, 'snowllm_inference_qkv', return_value=0) as call:
            ops.qkv_proj(x, x, scratch, out, ops.Path.DECODE, index_w=x, index_out=out)
            args = call.call_args.args
            self.assertEqual(len(args), 15 if _capi.ABI_VERSION >= 103 else 12)
            self.assertEqual(args[-4:-1], (256 | int(ops.Path.DECODE), x.data_ptr(), out.data_ptr()))
        with patch.object(_capi.lib, 'snowllm_attn_output_project', return_value=0) as call:
            attention_full.attn_out_scale_oproj(x, x, x, scratch, out, False)
            self.assertEqual(call.call_args.args[11:13], (1, 2))
            attention_full.attn_oproj_shuffled_a(x, x, out, 2)
            self.assertEqual(call.call_args.args[1:3], (0, 0))
            self.assertEqual(call.call_args.args[11:13], (1, 0))
        with patch.object(_capi.lib, 'snowllm_inference_moe', return_value=0) as call:
            moe.fused_moe(x, x, x, x, out, scratch)
            args = call.call_args.args
            self.assertEqual([w.kind for w in args[0]], [0, 0, -1, -1])
            self.assertEqual(args[7:10], (scratch.nbytes, 2, -1))

    @unittest.skipUnless(_capi.ABI_VERSION >= 100, 'requires native workspace bounds')
    def test_workspace_bounds_are_incremental(self):
        from snowllm.ops import _workspace, operation

        query = _workspace.gemm_kquant_a
        exact = [query(m, 4096) for m in range(1, 259)]
        with patch.object(operation, '_workspace_bounds', {}), \
             patch.object(_capi.lib, 'snowllm_workspace_bytes', wraps=_capi.lib.snowllm_workspace_bytes) as call:
            for rows in (128, 257, 4, 256, 258):
                peak = operation.workspace_capacity('gemm', rows, query, 4096, reserve=True)
                self.assertEqual(peak, max(exact[:rows]))
            self.assertEqual([(args[1], args[-1]) for args, _ in call.call_args_list],
                             [(128, 0), (257, 128), (258, 257)])
            self.assertEqual(operation.workspace_capacity('gemm', 4, query, 4096), exact[3])

    @unittest.skipUnless(_capi.ABI_VERSION >= 100, 'requires native workspace bounds')
    def test_workspace_cache_separates_geometry_draft_and_mode(self):
        from snowllm.ops import _workspace, operation

        query = _workspace.Query(1, (0,))
        quant = _workspace.Query(1, (1,))
        with patch.object(_capi.lib, 'snowllm_active_geometry', return_value=0) as geo, \
             patch.object(_capi.lib, 'snowllm_active_draft', return_value=0) as draft, \
             patch.object(_capi.lib, 'snowllm_workspace_bytes', side_effect=range(10, 15)):
            self.assertEqual(query(7, 64), 10)
            self.assertEqual(query(7, 64), 10)
            self.assertEqual(query(7, 128), 11)
            self.assertEqual(quant(7, 64), 12)
            geo.return_value = 1
            self.assertEqual(query(7, 64), 13)
            draft.return_value = 1
            self.assertEqual(query(7, 64), 14)

        with patch.object(operation, '_workspace_bounds', {}) as bounds:
            with self.assertRaises(SnowLLMError):
                operation.workspace_capacity('bad', 4, query, reserve=True)
            self.assertEqual(list(next(iter(bounds.values()))), [0])
            for fn in (query, quant):
                peak = operation.workspace_capacity('gemm', 4, fn, 4096, reserve=True)
                self.assertEqual(peak, max(fn(m, 4096) for m in range(1, 5)))
            self.assertEqual(len(bounds), 3)

    def test_prefill_host_map(self):
        from snowllm.ops.attention_full import prefill_q_host_map

        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        for lengths, tile, expected in [([], None, []), ([1, 0, 1], None, [0, 0, 2, 0]),
                                        ([9, 0, 8], 8, [0, 0, 0, 1, 2, 0])]:
            count, buf = prefill_q_host_map(lengths, tile)
            self.assertEqual(count * 2, len(expected))
            self.assertEqual(list(buf), expected)
        for lengths, tile in [([1], 0), ([1], -1), ([-1, 1], None)]:
            with self.assertRaises(ValueError):
                prefill_q_host_map(lengths, tile)

    def test_physical_weight_sizes(self):
        from snowllm.ops import expert_cache, moe

        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        for name in ("snowllm_kquant_weight_sizes", "snowllm_expert_weight_sizes"):
            self.assertEqual(hasattr(_capi.lib, name), _capi.ABI_VERSION >= 99)
        codes, meta, raw = ops.kquant_bytes(8, 128, 256)
        self.assertEqual((codes, raw), (128 * 256 + 4, 128 * 8 * 34))
        self.assertGreater(meta, 0)
        self.assertEqual(ops.kquant_bytes(8, 1, 256)[2], 8 * 34)
        g = _capi.build_geometry()
        for role, rows, k in (("gate_up", 2 * g.moe_inter, g.hidden), ("down", g.hidden, g.moe_inter)):
            with self.subTest(role=role):
                sizes, stride = moe._expert_sizes("kquant", 8, 3, role)
                self.assertEqual(sizes, ops.kquant_bytes(8, 3 * rows, k)[:2])
                self.assertEqual(stride, 0)
                fmt = ("lowbit", moe.MXFP4)
                sizes, stride = moe._expert_sizes(*fmt, 3, role)
                self.assertEqual(sizes[2], 0)
                self.assertGreaterEqual(stride, 3 * rows)
                with ops.dry_load():
                    weight = expert_cache.allocate_weight(fmt, 3, role)
                    self.assertEqual((weight.p0.nbytes, weight.p1.nbytes), sizes[:2])
                    self.assertIsNone(weight.p2)
                    self.assertEqual(weight.stride, stride)

    def test_pack_bindings_follow_loaded_abi(self):
        current = _capi.ABI_VERSION >= 98
        for suffix in ('weight', 'expert_weight', 'router', 'proxy_weight'):
            self.assertEqual('snowllm_pack_' + suffix in _capi.LAUNCHES, current)
        for name in ('gemm_bf16_shuffle_b', 'qkv_proj_shuffle_w', 'moe_shuffle_down',
                     'moe_shuffle_router', 'lm_head_kquant_shuffle_weight'):
            self.assertEqual('snowllm_' + name in _capi.LAUNCHES, not current)

    def test_weight_layout_matches_matrix_and_draft_consumers(self):
        from snowllm.ops import dspark, gemm

        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        n, k = 128, 256
        source = np.random.default_rng(7).integers(-8, 9, (n, k), dtype=np.int8)
        weight = st.from_numpy(source).cuda().to(st.bfloat16)
        packed = gemm.gemm_bf16_shuffle_b(weight, n, k)
        draft = dspark.dspark_pack_weight(weight)
        np.testing.assert_array_equal(packed.view(st.uint8).cpu().numpy(),
                                      draft.view(st.uint8).flatten().cpu().numpy())
        x = st.full((1, k), 1., dtype=st.bfloat16, device='cuda')
        out = st.empty((1, n), dtype=st.float32, device=x.device)
        scratch = st.empty(gemm.gemm_bf16_a_ws_bytes(1, k), dtype=st.uint8, device=x.device)
        gemm.gemm_bf16_a(x, packed, out, 1, n, k, scratch)
        np.testing.assert_allclose(out.cpu().numpy()[0], source.sum(axis=1), rtol=0, atol=5e-5)

    def test_vision_layernorm_uses_row_kernel(self):
        x = st.tensor([[-1., 1.] * 64, [3., 3.] * 64], dtype=st.bfloat16, device='cuda')
        gamma = st.full((128,), 2., dtype=x.dtype, device=x.device)
        bias = st.full((128,), 1., dtype=x.dtype, device=x.device)
        out = st.empty_like(x)
        ops.vision_layernorm(x, gamma, bias, out, 1e-5)
        np.testing.assert_array_equal(out.cpu().numpy(), [[-1., 3.] * 64, [1., 1.] * 64])

    def test_sampling_uses_combined_entry(self):
        logits = st.tensor([[0., 3., 1.], [0., 3., 1.]], dtype=st.float32, device='cuda')
        k = st.tensor([1, 2], dtype=st.int32, device='cuda')
        ones = st.full((2,), 1., dtype=st.float32, device='cuda')
        uniform = st.tensor([0.99, 0.99], dtype=st.float32, device='cuda')
        tokens = ops.sample(logits, k, ones, ones, 2, uniform=uniform)
        np.testing.assert_array_equal(tokens.cpu().numpy(), [1, 2])
