# SPDX-License-Identifier: Apache-2.0
import pathlib
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from snowllm import ops, tensor as st
from snowllm.checkpoint.gguf import GGUF, TYPES
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.checkpoint.gguf.source import GGUFWeightSource
from snowllm.errors import SnowLLMError
from _tensor_reference import array, assert_close, randn
from test_qwen4exp_fused_gguf import checkpoint

TEST_TAGS = ('gpu', 'unit', 'numerical')


def blocks(rows, k, rng, device='cpu'):
    codes = rng.integers(0, 4, size=(rows * k // 64, 64), dtype=np.uint8)
    scales = np.linspace(-.03, .03, len(codes), dtype=np.float16)[:, None]
    packed = sum(codes[:, shift::4] << (2 * shift) for shift in range(4))
    raw = np.concatenate((scales.copy().view(np.uint8), packed), axis=1).ravel()
    reference = (codes.astype(np.float32) - 1) * scales.astype(np.float32)
    return st.from_numpy(raw).to(device), reference


class Q20Tests(unittest.TestCase):
    def test_old_native_library_is_rejected_before_allocation(self):
        tensor = SimpleNamespace(quant=SimpleNamespace(name='Q2_0'))
        rd = SimpleNamespace(gguf=SimpleNamespace(tensors={'weight': tensor},
                                                 path=pathlib.Path('model.gguf')))
        for library in (SimpleNamespace(), SimpleNamespace(snowllm_kquant_supported=lambda _: 0)):
            with self.subTest(library=library), \
                 patch('snowllm.checkpoint.gguf.source.lib', library), \
                 self.assertRaisesRegex(SnowLLMError, 'upgrade or rebuild'):
                GGUFWeightSource._check_formats(rd)

    def test_dequantization_matches_independent_scalar_reference(self):
        raw = b''.join(struct.pack('<e', scale) + bytes([0xe4, 0x1b] * 8)
                       for scale in (0., 1., -1., 2 ** -24, 65504.))
        expected = [((byte >> shift) & 3) - 1
                    for byte in [0xe4, 0x1b] * 8 for shift in (0, 2, 4, 6)]
        expected = st.tensor([value * scale
                                for scale in (0., 1., -1., 2 ** -24, 65504.)
                                for value in expected], dtype=st.float32)
        actual = dequantize(st.tensor(list(raw), dtype=st.uint8), 'Q2_0', len(expected),
                            st.float32)
        assert_close(actual, expected, rtol=0, atol=0)

    def test_standard_type_42_and_legacy_vq_blob_remain_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'model.gguf'
            raw, _ = blocks(2, 64, np.random.default_rng(1))
            blob = b'DQVL' + bytes(60)
            checkpoint(path, [('blk.8.ffn_down_exps.weight', (64, 2), 42, bytes(raw.tolist())),
                              ('blk.0.ffn_exps_vq.blob', (len(blob),), 42, blob)])
            g = GGUF(path)
            weight = g['blk.8.ffn_down_exps.weight']
            self.assertEqual(weight.quant.name, 'Q2_0')
            self.assertEqual(weight.nbytes, 36)
            self.assertEqual(g['blk.0.ffn_exps_vq.blob'].quant.name, 'VQ')
            self.assertEqual(g.read('blk.0.ffn_exps_vq.blob'), blob)
            self.assertEqual(TYPES[42].block, 64)


class Q20GPUTests(unittest.TestCase):
    def test_native_packed_gemm_matches_reference_and_planned_sizes(self):
        rng = np.random.default_rng(7)
        fmt = ops.KQUANT_FORMATS['Q2_0']
        for k in (64, 320, 640, 1024):
            with self.subTest(k=k):
                n = 384
                raw, values = blocks(n, k, rng, 'cuda')
                self.assertEqual(ops.kquant_gguf_bytes(fmt, n, k), raw.numel())
                with ops.dry_load():
                    planned = ops.gemm_kquant_shuffle_b(fmt, raw, n, k)
                quant, meta = ops.gemm_kquant_shuffle_b(fmt, raw, n, k)
                self.assertEqual([t.numel() for t in planned], [quant.numel(), meta.numel()])
                ref = values.reshape(n, k).astype(st.bfloat16).astype(np.float32)
                for m in (1, 17, 257):
                    x = randn(m, k, generator=rng, dtype=st.bfloat16, device='cuda')
                    out = st.empty(m, n, dtype=st.float32, device='cuda')
                    ws = ops.empty_bytes(ops.gemm_kquant_a_ws_bytes(m, k))
                    ops.gemm_kquant_a(fmt, x, quant, meta, out, m, n, k, ws)
                    expected = array(x).astype(np.float32) @ ref.T
                    relative = np.linalg.norm(array(out) - expected) / np.linalg.norm(expected)
                    self.assertLess(relative, .003)


if __name__ == '__main__':
    unittest.main()
