# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from snowllm import _capi, ops, tensor as st
from snowllm.models.glm5_next.layers import Projection
from snowllm.ops import glm5_next, inkling
from snowllm.ops.arena import Arena

from _tensor_reference import array

TEST_TAGS = ('gpu', 'unit', 'numerical')


def i32(values):
    return st.tensor(values, device='cuda', dtype=st.int32)


class LaunchVariantTests(unittest.TestCase):
    def setUp(self):
        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)

    def test_glm_projection_jobs(self):
        ops.select_geometry(_capi.GEO_GLM53_FLASH)
        m, k = 3, 4096

        def dense(n, dtype, value):
            return Projection(n, k, st.full((n, k), value, dtype=dtype, device='cuda'), dtype=dtype)

        x = st.ones(m, k, dtype=st.bfloat16, device='cuda')
        projections = [dense(64, st.bfloat16, 1.), dense(64, st.bfloat16, -2.)]
        for p in [*projections, dense(32, st.float32, 3.)]:
            out = st.empty(m, p.n, dtype=p.dense.dtype, device='cuda')
            n, width, need, _ = glm5_next.projection_plan(p, m, out.dtype)
            self.assertEqual((n, width), (p.n, k))
            glm5_next.projection(p, x, out, ops.empty_bytes(need))
            np.testing.assert_array_equal(array(out), array(p.dense)[:, 0][None, :].repeat(m, 0) * k)

        out = st.zeros(m, 144, dtype=st.bfloat16, device='cuda')
        outputs = [(out, 8), (out, 72)]
        jobs, need = glm5_next.projection_fanout_prepare(x, projections, outputs)
        self.assertGreater(need, 0)
        with self.assertRaises(_capi.SnowLLMError):
            glm5_next.projection_fanout(x, jobs, ops.empty_bytes(need - 1))
        glm5_next.projection_fanout(x, jobs, ops.empty_bytes(need))
        expected = np.zeros((m, 144), dtype=np.float32)
        expected[:, 8:72], expected[:, 72:136] = k, -2*k
        np.testing.assert_array_equal(array(out), expected)

        streams = st.ones(m, 4, k, dtype=x.dtype, device='cuda')
        weights = st.full((m, 24), .25, dtype=st.float32, device='cuda')
        gamma = st.full((k,), .5, dtype=x.dtype, device='cuda')
        hidden = st.empty_like(x)
        ref = st.empty_like(x)
        glm5_next.hc_weighted_norm(streams, weights, gamma, ref, 1e-6)
        jobs, need = glm5_next.hc_projection_prepare(streams, projections, outputs)
        glm5_next.hc_projection(streams, weights, gamma, 1e-6, hidden, jobs, ops.empty_bytes(need))
        np.testing.assert_array_equal(array(hidden), array(ref))
        np.testing.assert_array_equal(array(out), expected * .5)

    def test_glm_quantized_hc_projection(self):
        ops.select_geometry(_capi.GEO_GLM53_FLASH)
        n, k = 128, 4096
        projections = []
        for value in (1, 2):
            raw = np.full((n*k//32, 34), value, dtype=np.uint8)
            raw[:, :2] = [0, 60]
            projections.append(Projection.from_kquant(st.from_numpy(raw.ravel()).cuda(), 8, n, k))
        gamma = st.full((k,), .5, dtype=st.bfloat16, device='cuda')
        for m in (2, 33, 129):
            with self.subTest(rows=m):
                streams = st.ones(m, 4, k, dtype=gamma.dtype, device='cuda')
                weights = st.full((m, 24), .25, dtype=st.float32, device='cuda')
                hidden = st.empty(m, k, dtype=gamma.dtype, device='cuda')
                out = st.empty(m, 2*n, dtype=gamma.dtype, device='cuda')
                jobs, need = glm5_next.hc_projection_prepare(streams, projections, [(out, 0), (out, n)])
                glm5_next.hc_projection(streams, weights, gamma, 1e-6, hidden, jobs, ops.empty_bytes(need))
                np.testing.assert_array_equal(array(hidden), .5)
                expected = np.repeat([k/2, k], n)
                np.testing.assert_array_equal(array(out), np.broadcast_to(expected, (m, 2*n)))
                single = projections[0](None, hidden)
                np.testing.assert_array_equal(array(single), array(out[:, :n]))

    def test_sparse_carry_is_limited_per_request(self):
        ops.select_geometry(_capi.GEO_GLM53_FLASH)
        key = st.from_numpy(np.repeat(np.arange(1, 9, dtype=np.float32)[:, None], 128, axis=1)).to(
            device='cuda', dtype=st.bfloat16)
        gate = st.zeros_like(key)
        ape = st.zeros(4, 128, device='cuda', dtype=st.float32)
        lengths, cu = i32([4, 4]), i32([0, 4, 8])
        slots, mapping = i32([0, 1]), i32(list(range(8)))
        for accepted in (None, [0, 2], [4, 4]):
            carry = st.zeros(2, 4, 128, device='cuda', dtype=st.bfloat16)
            pool = st.zeros(4, 128, device='cuda', dtype=st.bfloat16)
            limit = None if accepted is None else st.tensor(accepted, device='cuda', dtype=st.int64)
            glm5_next.sparse_produce(key, gate, ape, carry, st.zeros_like(carry), cu, lengths,
                                     slots, mapping, None, pool, st.zeros_like(pool), 16, accepted=limit)
            expected = np.zeros((2, 4, 128), dtype=np.float32)
            if accepted == [0, 2]:
                expected[1, :2] = array(key)[4:6]
                np.testing.assert_array_equal(array(pool), 0)
            else:
                np.testing.assert_array_equal(array(pool)[:2, 0], [2.5, 6.5])
            np.testing.assert_array_equal(array(carry).astype(np.float32), expected)

    def test_qsa_metadata_modes(self):
        ops.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        pos = st.arange(6, dtype=st.int64, device='cuda').view(1, 6)
        for prefill, cuts, expected in [(False, None, [1, 2, 3, 6, 7, 8]),
                                        (True, None, [0] * 6),
                                        (True, [0, 2, 6], [2, 3, 5, 6, 7, 8])]:
            cu = i32(cuts) if cuts else None
            jobs = i32([-1] * 6) if cuts else None
            result = ops.qsa_metadata(i32([3, 5]), pos, i32([4, 9]), 6, 4, 2, 1., prefill,
                                      Arena(), cu=cu, job_row=jobs)
            np.testing.assert_array_equal(array(result[-1]), expected)
            np.testing.assert_array_equal(array(result[0]), [3, 5])
            if jobs is not None:
                np.testing.assert_array_equal(array(jobs), 0)

    def test_inkling_expert_phase_and_weight_layout(self):
        ops.select_geometry(_capi.GEO_INKLING2_MINI)
        ids = i32([[1, 0], [0, 1]])
        x = st.ones(2, 1, 64, dtype=st.bfloat16, device='cuda')
        scales = st.tensor([1., 2.], dtype=st.float32, device='cuda')
        dense = st.ones(2, 64, 64, dtype=st.bfloat16, device='cuda')
        # UE4M3 scale 1 and E2M1 code 2 encode a matrix of ones in both layouts.
        packed = np.full((2, 64, 36), 0x22, np.uint8)
        packed[..., :4] = 0x38
        tiled = np.full((2, 4, 1, 4, 144), 0x22, np.uint8)
        tiled[..., :16] = 0x38
        for weight in (dense, st.from_numpy(packed).cuda(), st.from_numpy(tiled).cuda()):
            scale = None if weight is dense else scales
            expected = np.full((2, 2, 64), 64., dtype=np.float32)
            if scale is not None:
                expected *= array(scales)[array(ids), None]
            for prefill in (False, True):
                out = inkling.expert_linear(x, weight, scale, ids, prefill)
                np.testing.assert_array_equal(array(out).astype(np.float32), expected)

    def test_paged_prefill_and_decode_share_cache_format(self):
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        g = ops.geo()
        block, width = g.block_size, g.num_kv_heads * g.head_size
        table, lengths, cu = i32([[1], [0]]), i32([3, 2]), i32([0, 3, 5])
        slots = i32([block, block+1, block+2, 0, 1])
        blocks, qmap = ops.prefill_q_plan([3, 2])
        k = st.ones(5, width, dtype=st.bfloat16, device='cuda')
        v = st.from_numpy(np.repeat(np.arange(1, 6, dtype=st.bfloat16)[:, None], width, axis=1)).cuda()
        q = st.zeros(5, g.num_heads, g.head_size, dtype=st.bfloat16, device='cuda')
        count = ops.paged_decode_num_slots(2)
        plan = st.empty(ops.paged_decode_plan_elems(2, count), device='cuda', dtype=st.int32)
        workspace = ops.empty_bytes(ops.paged_decode_workspace_size(count))
        ops.paged_attn_decode_plan(lengths, plan, count, block)
        for quant in (False, True):
            dtype = st.int8 if quant else st.bfloat16
            buffers = [st.zeros(2*block*width, dtype=dtype, device='cuda') for _ in range(2)]
            if quant:
                buffers += [st.zeros(size//2, device='cuda', dtype=st.bfloat16)
                            for size in ops.kv_scale_bytes(2, block)]
            store = ops.reshape_and_cache_int8 if quant else ops.reshape_and_cache
            prefill = ops.paged_attn_prefill_int8 if quant else ops.paged_attn_prefill
            decode = ops.paged_attn_decode_int8 if quant else ops.paged_attn_decode
            store(k, v, *buffers, slots, width, width, block)
            out = st.empty_like(q)
            prefill(q, *buffers, out, cu, table, lengths, blocks, 1., qmap, block)
            for row, expected in enumerate([1., 1.5, 2., 4., 4.5]):
                np.testing.assert_allclose(array(out[row]).astype(np.float32), expected, atol=.04)
            decode(q[:2], lengths, *buffers, out[:2], table, plan, workspace, 2, count, 1., block)
            for row, expected in enumerate([2., 4.5]):
                np.testing.assert_allclose(array(out[row]).astype(np.float32), expected, atol=.04)

    def test_rope_axes_and_scaling(self):
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        axes = np.arange(21, dtype=np.int64).reshape(3, 7)
        inv = st.full((32,), .125, dtype=st.float32, device='cuda')
        for mrope in (False, True):
            positions = st.from_numpy(axes if mrope else axes[0]).cuda()
            for scaled in (False, True):
                scale = st.full((1,), 2., device='cuda', dtype=st.float32) if scaled else None
                cos, sin = [st.empty(7, 64, dtype=st.float32, device='cuda') for _ in range(2)]
                ops.rope_cos_sin(positions, inv, cos, sin, mrope, scale)
                auto = ops.rope_cos_sin(positions, inv, mrope=mrope, mscale=scale)
                for result, expected in zip(auto, (cos, sin), strict=True):
                    np.testing.assert_array_equal(array(result), array(expected))
                axis = np.zeros(32, dtype=np.int64)
                if mrope:
                    axis[1::3], axis[2:30:3] = 1, 2
                angles = np.tile(axes[axis].T, (1, 2)) * .125
                for actual, fn in ((cos, np.cos), (sin, np.sin)):
                    np.testing.assert_allclose(array(actual), fn(angles) * (2 if scaled else 1), atol=1e-6)

    def test_resident_vq_normalized_codebook(self):
        import struct
        from snowllm.checkpoint.vq import VQBlob
        from snowllm.ops.vq_moe import VQExpertWeight, fused_moe_vq, vq_moe_workspace_bytes

        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        h, intermediate = 5120, 2304
        book_offset = 16 + 3 * 8
        payload = bytearray(book_offset) + bytes([0x28]) * (8192 * 8)
        struct.pack_into('<4sIII', payload, 0, b'DQVL', 3, 0, 1)
        for index in range(3):
            n, k = (h, intermediate) if index == 2 else (intermediate, h)
            struct.pack_into('<Q', payload, 16 + 8 * index, len(payload))
            payload.extend(struct.pack('<4sHHIIIIQ', b'DQV3', 8, 8192, n, k, 3, 12, book_offset))
            payload.extend(struct.pack('<e', 1 / 1024) * n)
            payload.extend(bytes(n * k // 64 * 13 + 8))

        layout = VQBlob.from_bytes(payload)
        normalized = layout.normalized_codebook(lambda offset, size: payload[offset:offset+size])
        book = st.frombuffer(bytearray(normalized), dtype=st.uint8).cuda()
        blob = st.frombuffer(payload, dtype=st.uint8).cuda()
        x = st.ones(1, h, device='cuda', dtype=st.bfloat16)
        shared = st.zeros(intermediate, h, device='cuda', dtype=st.bfloat16)
        results, sizes = [], []
        for table in (None, book):
            weight = VQExpertWeight(blob, layout, table)
            sizes.append(vq_moe_workspace_bytes(1, weight, 1))
            out = st.empty_like(x)
            fused_moe_vq(x, x, None, weight, shared, shared, shared.view(h, intermediate),
                         out, ops.empty_bytes(sizes[-1]), topk=1)
            results.append(array(out).astype(np.float32))
        self.assertLess(sizes[1], sizes[0])
        self.assertTrue(np.all(np.isfinite(results[0])) and np.all(results[0] > 0))
        np.testing.assert_array_equal(*results)
