# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from snowllm import tensor as st
from snowllm.errors import SnowLLMError

TEST_TAGS = ('gpu', 'unit')


class NativeTensorTests(unittest.TestCase):
    def test_rank_limit(self):
        x = st.empty((1,) * 9, device='cuda')
        with self.assertRaisesRegex(ValueError, 'at most 8 dimensions'):
            x.fill_(1)

    def test_layouts_and_inplace(self):
        shape = (2, 3, 2, 4, 2, 3, 2, 5)
        a = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        b = np.arange(30, dtype=np.float32).reshape(3, 2, 5)
        src = st.from_numpy(a).cuda().transpose(0, 1)
        scale = st.from_numpy(b).cuda()[:, :1, :]
        dst = st.full((*src.shape[:-1], 10), -1., device='cuda')
        out = dst[..., ::2]
        self.assertIs(st.addcmul(src, scale, src, value=.5, out=out), out)
        out.mul_(2).add_(3)
        want = a.swapaxes(0, 1)
        expected = np.full(dst.shape, -1., dtype=np.float32)
        expected[..., ::2] = (want + .5 * b[:, :1, :] * want) * 2 + 3
        np.testing.assert_array_equal(dst.cpu().numpy(), expected)
        with self.assertRaises(SnowLLMError):
            st.add(src, 1, out=src[:1].expand(src.shape))
        row = st.arange(9, device='cuda')
        with self.assertRaises(SnowLLMError):
            st.add(row[:-1], 1, out=row[1:])
        st.add(row[1::2], 2, out=row[:8:2])
        np.testing.assert_array_equal(row.cpu().numpy(), [3, 1, 5, 3, 7, 5, 9, 7, 8])

    def test_scalar_and_empty(self):
        value = st.tensor(2**58+1, dtype=st.int64, device='cuda')
        self.assertEqual((value + 3).item(), 2**58+4)
        a = st.arange(0, 18, 3, device='cuda')
        np.testing.assert_array_equal((a + value).cpu().numpy(), np.arange(0, 18, 3) + 2**58+1)
        empty = st.empty(3, 0, 2, device='cuda')
        self.assertEqual((empty + 1).numel(), 0)
        self.assertTrue(np.isnan(empty.mean(dim=1).cpu().numpy()).all())
        np.testing.assert_array_equal(empty.sum(dim=1).cpu().numpy(), np.zeros((3, 2)))
        with self.assertRaisesRegex(ValueError, 'empty extrema'):
            empty.amax(dim=1)

    def test_division_and_bitwise(self):
        a = np.array([-17, -7, 0, 11, 21], dtype=np.int64)
        a[-1] += 2**56
        x = st.from_numpy(a).cuda()
        for b in (-4, 3):
            np.testing.assert_array_equal((x // b).cpu().numpy(), a // b)
            np.testing.assert_array_equal((x % b).cpu().numpy(), a % b)
        np.testing.assert_array_equal((~((x << 1) ^ 7) | 5).cpu().numpy(), ~((a << 1) ^ 7) | 5)
        np.testing.assert_array_equal((~(x < 0)).cpu().numpy(), a >= 0)
        b = np.array([-2.1, 1., 0., 3.5], dtype=np.float64)
        y = st.from_numpy(b).cuda()
        np.testing.assert_array_equal((y // .1).cpu().numpy(), b // .1)
        np.testing.assert_allclose((y % -.3).cpu().numpy(), b % -.3)

    def test_math_and_masks(self):
        a = np.linspace(.01, 2., 257, dtype=np.float32)
        x = st.from_numpy(a).cuda()
        for op in ('abs', 'floor', 'square', 'reciprocal', 'sqrt', 'log', 'exp', 'tanh', 'sin', 'cos'):
            with self.subTest(op=op):
                np.testing.assert_allclose(getattr(x, op)().cpu().numpy(), getattr(np, op)(a), rtol=1e-6)
        x.masked_fill_(x > 1., -1.)
        expected = np.where(a > 1., -1., a)
        np.testing.assert_array_equal(x.clamp(min=0.).cpu().numpy(), np.maximum(expected, 0.))
        np.testing.assert_array_equal(x.clamp(max=.5).cpu().numpy(), np.minimum(expected, .5))
        np.testing.assert_array_equal(x.clamp(-.5, .5).cpu().numpy(), expected.clip(-.5, .5))

    def test_fp8_codes(self):
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
        a = codes.view(st.float8_e4m3fn)
        x = st.from_numpy(a).cuda().transpose(0, 1)
        np.testing.assert_array_equal(x.contiguous().cpu().numpy().view(np.uint8), codes.T)
        np.testing.assert_array_equal(x.float().cpu().numpy(), a.T.astype(np.float32))
        values = np.linspace(-464., 464., 4097, dtype=np.float32)
        y = st.from_numpy(values).cuda().to(dtype=st.float8_e4m3fn)
        np.testing.assert_array_equal(y.cpu().numpy().view(np.uint8), values.astype(st.float8_e4m3fn).view(np.uint8))

    def test_index_and_reduction(self):
        a = np.arange(7*5*3, dtype=np.float32).reshape(7, 5, 3)
        a[1, 3, 0] = np.nan
        x = st.from_numpy(a).cuda().transpose(0, 2)
        ids = st.tensor([3, 0, 1, 0, 4], dtype=st.int32, device='cuda')[::2]
        dst = st.zeros(3, 3, 14, device='cuda')[:, :, ::2]
        st.index_select(x, 1, ids, out=dst)
        expected = a.transpose(2, 1, 0)[:, [3, 1, 4]]
        np.testing.assert_array_equal(dst.cpu().numpy(), expected)
        for keep in (False, True):
            for op in ('amax', 'amin', 'sum', 'mean'):
                y = getattr(dst, op)(dim=(0, -1), keepdim=keep)
                want = getattr(np, op)(expected, (0, 2), keepdims=keep)
                np.testing.assert_array_equal(y.cpu().numpy(), want)
        y = st.vector_norm(dst, dim=(0, -1))
        np.testing.assert_allclose(y.cpu().numpy(), np.sqrt(np.sum(expected**2, axis=(0, 2))), rtol=1e-6)
        ints = st.tensor([2**57, 3, -2**57], dtype=st.int64, device='cuda')
        self.assertEqual(ints.sum().item(), 3)
        self.assertEqual(ints.amin().item(), -2**57)

    def test_gather_and_writeback(self):
        a = np.arange(30, dtype=np.int16).reshape(5, 6)
        x = st.from_numpy(a).cuda().transpose(0, 1)
        ids = st.tensor([1, 4, 0], dtype=st.int64, device='cuda')
        index = ids[None, :].expand(4, 3)
        y = st.gather(x, -1, index)
        np.testing.assert_array_equal(y.cpu().numpy(), a.T[:4, [1, 4, 0]])
        saved = x.index_select(1, ids)
        x.index_fill_(1, ids, -23)
        expected = a.T.copy()
        expected[:, [1, 4, 0]] = -23
        np.testing.assert_array_equal(x.cpu().numpy(), expected)
        x.index_copy_(1, ids, saved)
        np.testing.assert_array_equal(x.cpu().numpy(), a.T)

    def test_graph_on_nondefault_stream(self):
        stream = st.cuda.Stream()
        with st.cuda.stream(stream):
            x = st.arange(35, dtype=st.float32, device='cuda').view(5, 7)
            out = st.empty_like(x)
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph, stream=stream):
                st.mul(x, x[:1], out=out)
            x.fill_(3.)
            graph.replay()
            np.testing.assert_array_equal(out.cpu().numpy(), np.full((5, 7), 9.))


class NativeRowTests(unittest.TestCase):
    def test_random_counter_and_strided_output(self):
        # Reference bits for a 64-bit counter across the 32-bit and signed boundaries.
        for seed, offset, bits in (
            (0xdeadbeef12345678, 2**32 - 2, [1007664503, 1049370234, 1043572900, 1057009648]),
            (0xc0ffee, 2**63 + 77, [1058378215, 1062068819, 1062075533, 1029272387]),
        ):
            gen = st.Generator('cuda').manual_seed(seed)
            gen.set_offset(offset)
            buf = st.full((2, 4), -1., device='cuda')
            st.rand(out=buf[:, 1::2], generator=gen)
            host = buf.cpu().numpy()
            np.testing.assert_array_equal(host[:, ::2], -1.)
            np.testing.assert_array_equal(host[:, 1::2].view(np.uint32).ravel(), bits)
            self.assertEqual(gen.get_offset(), offset + 4)
        gen.set_offset(2**64 - 1)
        with self.assertRaisesRegex(ValueError, 'offset'):
            st.rand(2, device='cuda', generator=gen)
        self.assertEqual(gen.get_offset(), 2**64 - 1)

    def test_rms_norm(self):
        a = np.linspace(-3., 4., 3 * 513).reshape(513, 3)
        a[:, 0] = 0.
        weight = np.linspace(.25, 1.25, 1026)
        for dtype, tol in ((st.float64, 1e-12), (st.float32, 2e-6), (st.bfloat16, .01)):
            x = st.from_numpy(a.astype(dtype)).cuda().transpose(0, 1)
            w = st.from_numpy(weight.astype(dtype)).cuda()[::2]
            ref = a.astype(dtype).astype(np.float64).T
            ref /= np.sqrt(np.mean(ref**2, axis=1, keepdims=True) + .125)
            for scale in (None, w):
                y = st.nn.rms_norm(x, (513,), scale, eps=.125)
                want = ref if scale is None else ref * weight.astype(dtype).astype(np.float64)[::2]
                np.testing.assert_allclose(y.cpu().numpy().astype(np.float64), want, rtol=tol, atol=1e-12)

    def test_scan_and_softmax(self):
        a = np.arange(3 * 2051, dtype=np.int64).reshape(2051, 3) % 13 - 6
        a[0] += 2**56
        x = st.from_numpy(a).cuda()
        self.assertIs(st.cumsum(x, 0, out=x), x)
        np.testing.assert_array_equal(x.cpu().numpy(), a.cumsum(axis=0))
        b = np.linspace(-1100., 1100., 3 * 2051).reshape(2051, 3)
        p = st.from_numpy(b).cuda()
        st.softmax(p, 0, out=p)
        want = np.exp(b - b.max(axis=0))
        want /= want.sum(axis=0)
        np.testing.assert_allclose(p.cpu().numpy(), want, atol=1e-13)
        np.testing.assert_allclose(st.cumsum(p, 0).cpu().numpy(), want.cumsum(axis=0), atol=1e-13)

    def test_sorted_topk_strided_output(self):
        a = np.random.default_rng(29).integers(-30, 30, size=(1307, 3)).astype(np.float32)
        a[::97] = np.nan
        a[4] = [np.inf, -np.inf, -0.]
        x = st.from_numpy(a).cuda()
        for largest in (True, False):
            order = np.lexsort(((-a if largest else a),
                                (~np.isnan(a) if largest else np.isnan(a))), axis=0)
            for k in (7, 1025):
                dst = st.empty(3, k, device='cuda').transpose(0, 1)
                ids = st.full((k, 6), -1, dtype=st.int64, device='cuda')
                st.topk(x, k, 0, largest=largest, out=(dst, ids[:, 1::2]))
                np.testing.assert_array_equal(ids.cpu().numpy()[:, 1::2], order[:k])
                np.testing.assert_array_equal(ids.cpu().numpy()[:, ::2], -1)
                np.testing.assert_array_equal(dst.cpu().numpy(), np.take_along_axis(a, order[:k], axis=0))

    def test_sampling_graph(self):
        stream = st.cuda.Stream()
        with st.cuda.stream(stream):
            scores = st.zeros(2, 65, device='cuda')
            values = st.empty(2, 5, device='cuda')
            ids = st.empty_like(values, dtype=st.int64)
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph, stream=stream):
                st.topk(scores, 5, out=(values, ids))
                st.softmax(values, -1, out=values)
                st.cumsum(values, -1, out=values)
            scores[:, -5:].fill_(1.)
            graph.replay()
            np.testing.assert_array_equal(ids.cpu().numpy(), np.tile(np.arange(60, 65), (2, 1)))
            np.testing.assert_allclose(values.cpu().numpy(), np.tile(np.arange(1, 6) / 5, (2, 1)))


if __name__ == '__main__':
    unittest.main()
