# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from snowllm import ops, snow, tensor as st
from snowllm.checkpoint.gguf import dequant
from snowllm.checkpoint.gguf.names import unpermute
from snowllm.checkpoint.loader import block_dequant
from snowllm.errors import SnowLLMError

TEST_TAGS = ('gpu', 'unit', 'planner')


class SnowWeightBufferTests(unittest.TestCase):
    def test_yarn_scale_is_independent_of_frequency_interpolation(self):
        args = dict(factor=4., original_context=16384, beta_fast=16., beta_slow=2.)
        table = ops.rope_table(10000., 64, **args)
        unit = ops.rope_table(10000., 64, mscale=1., **args)
        self.assertAlmostEqual(table.mscale, 1 + .1 * np.log(4))
        self.assertEqual(unit.mscale, 1.)
        np.testing.assert_array_equal(table.inv_freq.numpy(), unit.inv_freq.numpy())
        base = ops.base_inv_freq(10000., 64).numpy()
        self.assertEqual(table.inv_freq.numpy()[0], base[0])
        self.assertEqual(table.inv_freq.numpy()[-1], base[-1] / 4)
        with self.assertRaises(ValueError):
            ops.rope_table(10000., 64, factor=4.)

    def test_target_rope_reciprocal_and_power_rounding(self):
        from snowllm.checkpoint.loader import yarn_rope_table

        table = ops.base_inv_freq(5e6, 128).numpy()
        self.assertEqual(table.dtype, np.float32)
        # These entries distinguished the original MiniCPM5 table from NumPy's FP32 power.
        indices = [6, 15, 16, 19, 32, 33, 38, 41, 44, 47, 50, 55, 56]
        np.testing.assert_array_equal(table.view(np.uint32)[indices], [
            1047602217, 1021080662, 1017986398, 1009263377, 971667455, 968376488,
            953998356, 945183413, 936381026, 927590827, 918812458, 904586837, 901289821])
        for theta, dim in [(1e4, 32), (1e6, 64), (5e6, 128), (1e7, 256)]:
            ref = theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
            np.testing.assert_allclose(ops.base_inv_freq(theta, dim).numpy(), ref, rtol=1.3e-7)
        cfg = dict(head_dim=256, max_position_embeddings=262144,
                   rope_parameters=dict(partial_rotary_factor=.25, rope_theta=1e7))
        base, scale = yarn_rope_table(cfg, 1.)
        self.assertEqual(scale, 1.)
        np.testing.assert_array_equal(base.numpy(), ops.base_inv_freq(1e7, 64).numpy())
        # The first request replaces the Qwen4 loader's table, even at factor 1.
        indices = [2, 5, 17, 18, 21]
        np.testing.assert_array_equal(base.numpy().view(np.uint32)[indices],
            [1052440603, 1034226006, 961044673, 955395298, 936756289])
        scaled, _ = yarn_rope_table(cfg, 2.)
        np.testing.assert_array_equal(scaled.numpy().view(np.uint32)[indices],
            [1052440603, 1034226006, 958582429, 951427498, 930118857])

    def test_all_quant_tiles_replay_without_allocations(self):
        rng = np.random.default_rng(416)
        for name, (width, stride, _) in dequant._BLOCK.items():
            with self.subTest(name=name):
                count = 7 * width
                with ops.dry_load() as dry:
                    raw = snow.empty(7 * stride, dtype=st.uint8, device='cuda')
                    out = snow.empty(count, dtype=st.bfloat16, device='cuda')
                    tile = dequant.DequantTile.quant(name, width * 3, 'cuda', out.dtype)
                    planned = dry.device
                    self.assertIs(dequant.dequantize(raw, name, count, out=out, tile=tile), out)
                    self.assertEqual(dry.peak_device, planned)
                host = st.from_numpy(rng.integers(0, 256, 7 * stride, dtype=np.uint8))
                with np.errstate(invalid='ignore'):
                    expected = dequant.dequantize(host, name, count, st.float32).numpy()
                raw = host.cuda()
                tile = dequant.DequantTile.quant(name, width * 3, 'cuda', st.bfloat16)
                self.assertEqual(tile.capacity, 3)
                for dtype in (st.float32, st.bfloat16):
                    out = snow.empty(count, dtype=dtype, device='cuda')
                    with patch.object(st.cuda, 'malloc', side_effect=AssertionError('tile replay grew')):
                        self.assertIs(dequant.dequantize(raw, name, count, dtype, out=out, tile=tile), out)
                    np.testing.assert_array_equal(out.cpu().numpy().astype(np.float32),
                                                  expected.astype(dtype).astype(np.float32))

    def test_q8_packing_preserves_both_rounding_modes_and_tails(self):
        weights = np.random.default_rng(721).normal(size=(7, 32)).astype(st.bfloat16)
        weights[0] = 0
        weights[1, :6] = [127, .5, -.5, 1.5, -1.5, 126.5]
        x = weights.astype(np.float32)
        maxima = np.abs(x).max(axis=1, keepdims=True)
        for ggml in (False, True):
            with self.subTest(ggml=ggml), patch.object(dequant, 'CHUNK_BLOCKS', 3):
                if ggml:
                    scale = (maxima.astype(np.float64) / 127).astype(np.float32)
                    inverse = np.divide(1., scale.astype(np.float64), out=np.zeros_like(scale), where=scale != 0)
                    magnitude = np.abs(x) * inverse
                    whole = np.floor(magnitude)
                    codes = np.copysign(whole + (magnitude - whole >= .5), x)
                else:
                    scale = maxima / 127.0
                    codes = np.clip(np.rint(x / np.maximum(scale, 1e-30)), -127, 127)
                out = snow.empty(7 * 34, dtype=st.uint8, device='cuda')
                self.assertIs(dequant.pack_q8(st.from_numpy(weights), ggml=ggml, out=out), out)
                stored_scale = scale.astype(np.float16)
                expected = np.concatenate((stored_scale.view(np.uint8), codes.astype(np.int8).view(np.uint8)), 1)
                np.testing.assert_array_equal(out.cpu().numpy().reshape(-1, 34), expected)
                decoded = dequant.dequantize(out, 'Q8_0', x.size, st.float32)
                np.testing.assert_array_equal(decoded.cpu().numpy().reshape(x.shape), codes * stored_scale)

    def test_fp8_partial_scale_tiles_write_to_destination(self):
        raw = (np.arange(37 * 71) % 120).astype(np.uint8).reshape(37, 71)
        scales = np.array([[1., .5, 2.], [4., 8., 16.]], np.float32)
        expected = raw.view(st.float8_e4m3fn).astype(np.float32)
        expected *= scales.repeat(32, axis=0).repeat(32, axis=1)[:37, :71]
        expected = expected.astype(st.bfloat16)
        exponents = (127 + np.log2(scales)).astype(np.uint8)
        payload = st.from_numpy(np.concatenate((raw.ravel(), exponents.ravel()))).cuda()
        out = snow.empty(raw.shape, dtype=st.bfloat16, device='cuda')
        self.assertIs(dequant.fp8_32x32(payload, raw.shape, out.dtype, out=out), out)
        np.testing.assert_array_equal(out.cpu().numpy(), expected)
        out.zero_()
        self.assertIs(block_dequant(st.from_numpy(raw).cuda(), st.from_numpy(scales).cuda(), 32, 32, out=out), out)
        np.testing.assert_array_equal(out.cpu().numpy(), expected)

    def test_unaligned_blocks_and_bad_destinations(self):
        storage = st.zeros(128, dtype=st.uint8)
        raw = storage[1:35]
        raw[:2] = st.tensor([.5], dtype=st.float16).view(st.uint8)
        raw[2:] = 8
        out = dequant.dequantize(raw, 'Q8_0', 32)
        self.assertTrue(np.all(out.numpy() == 4))
        for bad in (storage[:64].view(st.bfloat16), st.empty(32), out[::2]):
            with self.assertRaises(SnowLLMError):
                dequant.dequantize(raw, 'Q8_0', 32, out=bad)

    def test_unpermute_writes_to_strided_axis(self):
        x = st.arange(96).view(2, 24, 2)
        expected = x.numpy().reshape(2, 3, 4, 2, 2).swapaxes(1, 2).reshape(x.shape)
        out = st.empty_like(x)
        self.assertIs(unpermute(x, 4, 12, dim=1, out=out), out)
        np.testing.assert_array_equal(out.numpy(), expected)


if __name__ == '__main__':
    unittest.main()
