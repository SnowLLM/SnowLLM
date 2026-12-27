# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

import _tensor_reference as ref
from snowllm import _capi, ops, tensor as st
from snowllm.checkpoint.gguf.dequant import dequantize

TEST_TAGS = ('gpu', 'unit', 'numerical')


def quantized_weight(rng, fmt, rows):
    name, block, size = {6: ('Q6_K', 256, 210), 21: ('IQ3_S', 256, 110), 23: ('IQ4_XS', 256, 136),
                          50: ('Q5_0', 32, 22), 8: ('Q8_0', 32, 34)}[fmt]
    data = rng.integers(256, size=(rows * 2560 // block, size), dtype=np.uint8)
    scale = rng.uniform(-.003, .003, size=(data.shape[0], 1)).astype(np.float16)
    offset = size - 2 if fmt == 6 else 0
    data[:, offset:offset+2] = scale.view(np.uint8)
    raw = st.from_numpy(data).cuda()
    dense = dequantize(raw.flatten(), name, rows * 2560, st.bfloat16).view(rows, 2560)
    return raw.flatten(), ref.array(dense).astype(np.float32)


class FullQkvDecodeLdsTests(unittest.TestCase):
    def test_quantized_projection_index_and_graph(self):
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        rng = np.random.default_rng(6137)
        normal = ref.normal_factory(6137)
        for fmt, n0, tail_fmt in ((23, 13312, 0), (21, 12288, 0),
                                  (23, 12288, 0), (23, 12800, 50), (8, 13312, 0), (6, 13312, 0)):
            raw, dense = quantized_weight(rng, fmt, n0)
            tail, dense_tail = None, None
            if n0 == 13312:
                main = ops.qkv_proj_shuffle_w_kquant(raw, fmt)
            elif n0 == 12800:
                main = ops.qkv_proj_qk_shuffle_w_kquant(raw, fmt)
                tail_raw, dense_tail = quantized_weight(rng, tail_fmt, 512)
                tail = ops.qkv_proj_v_shuffle_w_kquant(tail_raw, tail_fmt)
            else:
                main = ops.qkv_proj_q_shuffle_w_kquant(raw, fmt)
                dense_tail = normal(1024, 2560, device='cuda', dtype=st.bfloat16) * .01
                tail = ops.qkv_proj_kv_shuffle_w(dense_tail)
                dense_tail = ref.array(dense_tail).astype(np.float32)
            index_dense = normal(640, 2560, device='cuda', dtype=st.bfloat16) * .01
            index = ops.qkv_proj_index_shuffle_w(index_dense)
            index_dense = ref.array(index_dense).astype(np.float32)
            for rows, path in ((1, ops.Path.DECODE), (3, ops.Path.DECODE),
                               (4, ops.Path.DECODE), (8, ops.Path.DECODE), (7, ops.Path.DECODE),
                               (16, ops.Path.DECODE), (17, ops.Path.DECODE),
                               (17, ops.Path.PREFILL)):
                x = normal(rows, 2560, device='cuda', dtype=st.bfloat16) * .1
                source = ref.array(x).astype(np.float32)
                want = (source @ dense.T).ravel()
                if dense_tail is not None:
                    want = np.concatenate((want, (source @ dense_tail.T).ravel()))
                want_index = source @ index_dense.T
                for with_index in (False, True):
                    with self.subTest(fmt=fmt, n0=n0, rows=rows, path=path, index=with_index):
                        out = st.empty(rows, 13312, device='cuda', dtype=st.bfloat16)
                        ix = st.empty(rows, 640, device='cuda', dtype=st.bfloat16)
                        need = ops.qkv_proj_scratch_bytes(rows)
                        guard = st.full((need + 256,), 165, device='cuda', dtype=st.uint8)
                        ws = guard[:need]

                        def run():
                            ops.inference_qkv(x, main, None, tail if tail_fmt else None,
                                tail if n0 == 12288 else None, ws, out, path,
                                index_w=index if with_index else None,
                                index_out=ix if with_index else None)

                        run()
                        relative = np.linalg.norm(ref.array(out).ravel() - want) / np.linalg.norm(want)
                        self.assertLess(relative, .004)
                        if with_index:
                            relative = np.linalg.norm(ref.array(ix) - want_index) / np.linalg.norm(want_index)
                            self.assertLess(relative, .004)
                        self.assertTrue(np.all(ref.array(guard[need:]) == 165))
                        if rows in (1, 16):
                            saved, saved_ix = out.clone(), ix.clone()
                            graph = st.cuda.CUDAGraph()
                            with st.cuda.graph(graph):
                                run()
                            for _ in range(3):
                                out.fill_(float('nan')); ix.fill_(float('nan'))
                                graph.replay()
                                self.assertTrue(ref.equal(saved, out))
                                if with_index:
                                    self.assertTrue(ref.equal(saved_ix, ix))
                            del graph


if __name__ == '__main__':
    unittest.main()
