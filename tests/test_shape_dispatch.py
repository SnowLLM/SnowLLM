# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from snowllm import tensor as st
from snowllm.ops import _workspace
from _tensor_reference import assert_close, normal_factory

from snowllm import _capi, ops
from snowllm.engine.forward_context import Dsv4Walker
from snowllm.models.deepseek_v4.v41 import V41Projection, output_projection_plan
from snowllm.models.projection import pack_kquant
from snowllm.models.qwen4exp import mtp_tail
from snowllm.ops import deepseek41
from snowllm.ops.vq_moe import normalized_supported

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit')


class ShapeDispatchTests(unittest.TestCase):
    def setUp(self):
        self.randn = normal_factory(184)

    @tags('hip_shim')
    def test_mtp_tail_requires_a_complete_single_request(self):
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        model = SimpleNamespace(layer=SimpleNamespace(is_full=True, ple=None))
        rows = mtp_tail.supported_rows(model, 1, False)
        self.assertEqual(rows, 8192)
        batch = SimpleNamespace(is_prefill=True, need_logits=True, last_row=st.tensor([rows-1]),
                                host_seq_lens=[rows], host_cu_seqlens=[0, rows], batch_size=1)
        with mtp_tail.planning():
            self.assertTrue(mtp_tail.enabled(model, batch, rows, False))
            self.assertFalse(mtp_tail.enabled(model, batch, rows-1, False))
            self.assertFalse(mtp_tail.enabled(model, batch, rows, True))
            batch.host_seq_lens = [rows+1]
            self.assertFalse(mtp_tail.enabled(model, batch, rows, False))
        self.assertEqual(mtp_tail.supported_rows(model, 2, False), 0)

    @tags('hip_shim')
    def test_mtp_suffix_preserves_whole_qsa_jobs(self):
        _capi.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        model = SimpleNamespace(layer=SimpleNamespace(is_full=True, ple=None))
        rows = mtp_tail.supported_rows(model, 1, False)
        batch = SimpleNamespace(is_prefill=True, need_logits=True, greedy_draft=True, batch_size=1,
                                last_row=st.tensor([rows - 1]), host_cu_seqlens=[0, rows],
                                host_seq_lens=[2 * rows])
        with patch.dict(os.environ, {"SNOWLLM_MTP_PREFILL_TAIL": "1"}):
            use = mtp_tail.use_suffix
            self.assertFalse(use(model, batch, rows, False, 1))
            self.assertFalse(use(model, batch, rows, True, 0))
            self.assertFalse(use(model, batch, rows - 1, False, 0))
            with patch.object(_capi.lib, "snowllm_mtp_prefill_suffix_rows", None, create=True):
                self.assertFalse(use(model, batch, rows, False, 0))
            n = mtp_tail.suffix_rows(1, False, 0)
            self.assertEqual(use(model, batch, rows, False, 0), n > 0)
            if n:
                self.assertLess(n, rows)
                jobs = ops.qsa_job_plan([0, rows], [2 * rows])
                self.assertIn(rows - n, [job[0] for job in jobs])
            for field, value in (("need_logits", False), ("batch_size", 2),
                                 ("host_seq_lens", [rows]), ("is_prefill", False),
                                 ("greedy_draft", False), ("last_row", None)):
                with self.subTest(field=field), patch.object(batch, field, value):
                    self.assertFalse(use(model, batch, rows, False, 0))
            with patch.dict(os.environ, {"SNOWLLM_MTP_PREFILL_TAIL": "0"}):
                self.assertFalse(use(model, batch, rows, False, 0))
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        self.assertEqual(mtp_tail.suffix_rows(1, False, 0), 0)

    @tags('hip_shim')
    def test_mtp_intermediate_chunk_only_publishes_cache(self):
        _capi.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        layer = SimpleNamespace(is_full=True, ple=None)
        model = SimpleNamespace(layer=layer)
        rows = mtp_tail.supported_rows(model, 1, False)
        batch = SimpleNamespace(is_prefill=True, need_logits=False, greedy_draft=True, batch_size=1,
                                last_row=st.tensor([rows - 1]), host_cu_seqlens=[0, rows],
                                host_seq_lens=[rows])
        with patch.dict(os.environ, {"SNOWLLM_MTP_PREFILL_TAIL": "1"}):
            self.assertTrue(mtp_tail.enabled(model, batch, rows, False))
            batch.host_seq_lens = [2 * rows]
            self.assertTrue(mtp_tail.enabled(model, batch, rows, False))
            self.assertFalse(mtp_tail.enabled(model, batch, rows, True))
            with ops.dummy_run():
                self.assertFalse(mtp_tail.enabled(model, batch, rows, False))
            with mtp_tail.planning():
                self.assertFalse(mtp_tail.enabled(model, batch, rows, False))
            for field, value in (("is_prefill", False), ("need_logits", True), ("last_row", None),
                                 ("greedy_draft", False), ("batch_size", 2),
                                 ("host_cu_seqlens", [0, rows - 1])):
                with self.subTest(field=field), patch.object(batch, field, value):
                    self.assertFalse(mtp_tail.enabled(model, batch, rows, False))
            with patch.object(layer, "ple", object()):
                self.assertFalse(mtp_tail.enabled(model, batch, rows, False))
        with patch.dict(os.environ, {"SNOWLLM_MTP_PREFILL_TAIL": "0"}):
            self.assertFalse(mtp_tail.enabled(model, batch, rows, False))

    @tags('hip_shim')
    def test_hc_activation_uses_one_bf16_buffer(self):
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        for enabled in (False, True):
            for phase in (ops.Path.PREFILL, ops.Path.DECODE):
                for rows in (1, 127, 128, 129):
                    with self.subTest(enabled=enabled, phase=phase, rows=rows), patch.dict(
                            os.environ, SNOWLLM_HC_PREPARED=str(int(enabled))):
                        arena = ops.Arena()
                        with patch.object(arena, "new", wraps=arena.new) as allocate:
                            activation = ops.HcActivation.allocate(arena, rows, 2560, phase)
                        allocate.assert_called_once()
                        storage, path = activation
                        self.assertEqual(storage.dtype, st.bfloat16)
                        if enabled and phase == ops.Path.PREFILL and rows >= 128:
                            self.assertNotEqual(path, phase)
                            self.assertGreaterEqual(storage.shape[0], rows)
                            if rows == 129:
                                self.assertGreater(storage.shape[0], rows)
                        else:
                            self.assertEqual(path, phase)
                            self.assertEqual(storage.shape, (rows, 2560))
                        self.assertEqual(storage[:rows].data_ptr(), storage.data_ptr())

    def test_deepseek_named_projection_modes(self):
        from _tensor_reference import array

        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        which, n, k = ops.Dsv4Proj.INDEX_PROJ, 128, 5120
        cols = ops.dsv4_narrow_proj_rows(which)
        w = st.ones(n, k, dtype=st.bfloat16, device='cuda')
        dense = ops.gemm_bf16_shuffle_b(w, n, k)
        raw = np.ones((n*k//32, 34), dtype=np.uint8)
        raw[:, :2] = [0, 60]
        quant = pack_kquant(st.from_numpy(raw.ravel()).cuda(), 8, n, k)
        gamma = st.full((k,), .5, dtype=st.bfloat16, device='cuda')
        for rows, path in ((2, ops.Path.DECODE), (17, ops.Path.PREFILL)):
            x = st.ones(rows, k, device='cuda', dtype=st.bfloat16)
            out = st.empty(rows, n, dtype=st.bfloat16, device='cuda')
            scratch = ops.empty_bytes(ops.dsv4_proj_scratch_bytes(which, rows))
            for fn, weight in ((ops.dsv4_proj_bf16, dense), (ops.dsv4_proj_kquant, quant)):
                out.zero_()
                fn(which, x, weight, scratch, out, path)
                np.testing.assert_array_equal(array(out).astype(np.float32), k)
            dtype = st.bfloat16 if path == ops.Path.DECODE else st.float32
            out = st.empty(rows, n, dtype=dtype, device='cuda')
            ws = ops.empty_bytes(ops.dsv4_norm_proj_scratch_bytes(which, rows, path))
            ops.dsv4_norm_proj_bf16(which, x, None, 1e-5, dense, None, out, ws, path)
            np.testing.assert_array_equal(array(out).astype(np.float32), k)
            ws_q = ops.empty_bytes(ops.dsv4_norm_proj_kquant_scratch_bytes(which, rows, path))
            ops.dsv4_norm_proj_kquant(which, x, gamma, 1e-5, quant, out, ws_q, path)
            np.testing.assert_array_equal(array(out).astype(np.float32), k / 2)
            if path == ops.Path.DECODE:
                narrow = st.empty(rows, cols, dtype=dtype, device='cuda')
                partials = ops.empty_bytes(ops.dsv4_narrow_proj_partials_bytes(which, rows))
                ops.dsv4_narrow_proj_bf16(which, x, w[:cols], partials, narrow)
                np.testing.assert_array_equal(array(narrow).astype(np.float32), k)
                ops.dsv4_norm_proj_bf16(which, x, gamma, 1e-5, dense, w[:cols], narrow, ws, path)
                np.testing.assert_array_equal(array(narrow).astype(np.float32), k / 2)

    def test_deepseek_decode_boundary(self):
        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        which, n, k = ops.Dsv4Proj.INDEX_PROJ, 128, 5120
        walker = Dsv4Walker(decode_max_m=32)
        self.assertEqual(walker.plan_widths(32, v41=True), (1, 16, 32))
        weight = self.randn(n, k, device='cuda', dtype=st.bfloat16) * .01
        dense = ops.gemm_bf16_shuffle_b(weight, n, k)
        raw = st.from_numpy(np.random.default_rng(184).integers(256, size=(n*k//256, 144), dtype=np.uint8)).cuda()
        raw[:, :4] = st.tensor([0, 20, 0, 20], device='cuda', dtype=st.uint8)
        quant = pack_kquant(raw.flatten(), 4, n, k)
        for rows, path in ((16, ops.Path.DECODE), (17, ops.Path.DECODE), (16, ops.Path.PREFILL)):
            ctx = SimpleNamespace(arena=ops.Arena(), path=path)
            x = self.randn(rows, k, device='cuda', dtype=st.bfloat16)
            expected_path = ops.Path.DECODE if rows == 16 and path == ops.Path.DECODE else ops.Path.PREFILL
            self.assertEqual(deepseek41.projection_path(rows, path), expected_path)
            capacity = rows * 64 * 512 * 2
            output_path, size, reuse = output_projection_plan(rows, path, capacity)
            self.assertEqual(output_path, expected_path)
            self.assertEqual(size, ops.dsv4_o_proj_scratch_bytes(rows, expected_path, capacity))
            self.assertEqual(reuse, size < ops.dsv4_o_proj_scratch_bytes(rows, expected_path))
            for q in (None, quant):
                actual = V41Projection(n, k, dense if q is None else q, which=which)(ctx, x)
                expected = st.empty_like(actual)
                if expected_path == ops.Path.DECODE:
                    scratch = ctx.arena.flat(ops.dsv4_proj_scratch_bytes(which, rows), st.uint8)
                    if q is None:
                        ops.dsv4_proj_bf16(which, x, dense, scratch, expected, expected_path)
                    else:
                        ops.dsv4_proj_kquant(which, x, q, scratch, expected, expected_path)
                else:
                    ops.project_packed(x, dense if q is None else q, out=expected, n=n, k=k, arena=ctx.arena)
                assert_close(actual, expected, rtol=0, atol=0)

    def test_vision_projection_paths(self):
        from snowllm.models.mineru.qwen2_vl import BiasedProjection

        ops.select_geometry(_capi.GEO_MINERU_12B)
        n, k = 1280, 896
        w = self.randn(n, k, device='cuda', dtype=st.bfloat16)
        packed = ops.gemm_bf16_shuffle_b(w, n, k)
        bias = self.randn(n, device='cuda', dtype=w.dtype)
        for rows, b in ((128, None), (129, None), (129, bias)):
            ctx = SimpleNamespace(M=rows, arena=ops.Arena())
            x = self.randn(rows, k, device='cuda', dtype=w.dtype)
            actual = st.empty(rows, n, device='cuda', dtype=w.dtype)
            expected = st.empty_like(actual)
            BiasedProjection(n, k, packed, b)(ctx, x, actual)
            if rows == 129 and b is None:
                size = ops.gemm_bf16_a_ws_bytes(rows, k)
                ops.gemm_bf16_a(x, packed, expected, rows, n, k, ctx.arena.workspace(size))
            else:
                size = ops.vision_gemm_workspace_bytes(rows, n, k)
                ops.vision_gemm_bias_act(x, packed, ctx.arena.workspace(size), expected, b, None, rows, n, k, 0)
            self.assertEqual(_workspace.vision_projection(rows,n,k,b is not None), size)
            assert_close(actual, expected, rtol=0, atol=0)

    def test_mineru_packed_half_loading(self):
        from snowllm.ops import image

        ops.select_geometry(_capi.GEO_MINERU_12B)
        for n, limit in ((512, 8), (1536, 32)):
            weight = st.empty(n, 512, device='meta', dtype=st.float16)
            self.assertTrue(image.prefer_packed_linear_half(limit, weight))
            self.assertFalse(image.prefer_packed_linear_half(limit+1, weight))

    def test_vq_loading(self):
        ops.select_geometry(_capi.GEO_MINERU_12B)
        layout = SimpleNamespace(hidden=5120, intermediate=2304, matrices=[SimpleNamespace(codewords=8192)])
        self.assertFalse(normalized_supported(layout))
        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        self.assertTrue(normalized_supported(layout))
        layout.matrices[0].codewords //= 2
        self.assertFalse(normalized_supported(layout))

    def test_copy_layout_and_aliasing(self):
        src = st.arange(120, device='cuda', dtype=st.float32).view(4, 5, 6)
        for view in (src[:, :3], src.transpose(1, 2), src[:, :, 0], src[0, 0, 0], src[:0],
                     src[:1].expand(4, -1, -1)):
            dst = st.empty_like(view, dtype=st.bfloat16)
            ops.copy_tensor(dst, view)
            assert_close(dst, view.bfloat16(), rtol=0, atol=0)
        dst = st.zeros_like(src)[:, ::2]
        ops.copy_tensor(dst, src[:, ::2])
        assert_close(dst, src[:, ::2], rtol=0, atol=0)
        self.assertIs(ops.copy_tensor(src, src), src)
        with self.assertRaisesRegex(ops.SnowLLMError, "aliased"):
            ops.copy_tensor(src[1:], src[:-1])


if __name__ == '__main__':
    unittest.main()
