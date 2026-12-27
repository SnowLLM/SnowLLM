# SPDX-License-Identifier: Apache-2.0
import math
from types import SimpleNamespace
import unittest

import numpy as np

from snowllm import tensor as st

TEST_TAGS = ('gpu', 'unit')


def _gpu(a):
    return st.from_numpy(a).cuda()


class TensorOpsTests(unittest.TestCase):
    def test_strided_copy_and_bit_planes(self):
        data = np.arange(280, dtype=np.uint8).reshape(7, 40)
        source = _gpu(data)[:, 1:33:2]
        bits = st.arange(8, device='cuda', dtype=st.uint8)
        out = st.full((7, 8, 18), 12, device='cuda', dtype=st.uint8)
        view = out[:, :, 1:-1].transpose(1, 2)
        st.bitwise_right_shift(source[:, :, None], bits, out=view)
        view.bitwise_and_(1).mul_(2).neg_().add_(1)
        expected = np.full((7, 8, 18), 12, np.uint8)
        expected[:, :, 1:-1] = 1 - 2 * ((data[:, None, 1:33:2] >> np.arange(8)[:, None]) & 1)
        np.testing.assert_array_equal(out.cpu().numpy(), expected)
        storage = st.zeros(8, 14, dtype=st.float32, device='cuda')
        storage[:, 1::2].copy_(source[:, :8].transpose(0, 1))
        np.testing.assert_array_equal(storage.cpu().numpy()[:, 1::2], data[:, 1:17:2].T)

    def test_casts_and_quantization_rounding(self):
        codes = np.arange(256, dtype=np.uint8)
        fp8 = _gpu(codes).view(st.float8_e4m3fn)
        expected = codes.view(st.float8_e4m3fn).astype(np.float32)
        np.testing.assert_array_equal(fp8.float().cpu().numpy(), expected)
        a = np.array([[-2.5, -1.5, -.5, 0, .5, 1.5, 2.5, 127.0]], np.float32)
        x = _gpu(a)
        scale = x.abs().amax(dim=1, keepdim=True).double().div_(127).float()
        quantized = x.div(scale).round_().clamp_(-127, 127).to(st.int8)
        np.testing.assert_array_equal(quantized.cpu().numpy(), np.rint(a).astype(np.int8))
        powers = st.arange(-10, 10, dtype=st.int32, device='cuda')
        scales = st.ones(20, dtype=st.float32, device='cuda')
        st.ldexp(scales, powers, out=scales)
        np.testing.assert_array_equal(scales.cpu().numpy(), np.exp2(np.arange(-10, 10)))

    def test_float64_pow_preserves_tensor_and_scalar_precision(self):
        theta = 10_000_000.125
        freq = st.arange(0, 256, 2, dtype=st.float64, device='cuda').div_(256)
        st.pow(theta, freq, out=freq)
        expected = np.power(theta, np.arange(0, 256, 2, dtype=np.float64) / 256)
        np.testing.assert_allclose(freq.cpu().numpy(), expected, rtol=2e-15, atol=0)

        bases = np.array([1e-100, 1. + 2.**-35, 3.125, 1e100], np.float64)
        exponent = 1. + 2.**-30
        actual = _gpu(bases) ** exponent
        np.testing.assert_allclose(actual.cpu().numpy(), bases ** exponent, rtol=2e-15, atol=0)
        powers = np.array([[0.5], [-0.25]], np.float64)
        actual = st.pow(_gpu(bases), _gpu(powers))
        np.testing.assert_allclose(actual.cpu().numpy(), bases ** powers, rtol=2e-15, atol=0)

    def test_group_selection_and_sampling(self):
        rng = np.random.default_rng(402)
        data = rng.normal(size=(2, 6252)).astype(np.float32)
        data[:, [4, 10]] = 8.5
        scores = _gpu(data)
        values, ids = st.topk(scores, 384, dim=-1)
        expected = np.argsort(-data, axis=-1, kind='stable')[:, :384]
        np.testing.assert_array_equal(ids.cpu().numpy(), expected)
        selected = np.take_along_axis(data, expected, axis=1)
        np.testing.assert_array_equal(values.cpu().numpy(), selected)
        unsorted, groups = st.topk(scores, 384, sorted=False)
        chosen = groups.cpu().numpy()
        np.testing.assert_array_equal(np.sort(chosen), np.sort(expected))
        np.testing.assert_array_equal(unsorted.cpu().numpy(), np.take_along_axis(data, chosen, axis=1))
        p = st.softmax(values - values[:, :1], -1)
        cdf = st.cumsum(p, -1)
        ref = np.exp(selected - selected[:, :1])
        ref = np.cumsum(ref / ref.sum(axis=1, keepdims=True), axis=1)
        np.testing.assert_allclose(cdf.cpu().numpy(), ref, atol=2e-6)
        threshold = _gpu(np.array([[.217], [.762]], np.float32))
        idx = (cdf < threshold).sum(dim=1, keepdim=True)
        token = st.gather(ids, 1, idx)
        idx_ref = (ref < np.array([[.217], [.762]])).sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(token.cpu().numpy(), np.take_along_axis(expected, idx_ref, 1))

    def test_index_writeback(self):
        a = st.arange(72, device='cuda', dtype=st.float32).view(6, 12)
        idx = st.tensor([2, 5, 1], dtype=st.int64, device='cuda')
        before = a.cpu().numpy()
        saved = st.index_select(a, 0, idx)
        a.index_fill_(0, idx, -math.inf)
        self.assertTrue(np.isneginf(a.cpu().numpy()[[2, 5, 1]]).all())
        a.index_copy_(0, idx, saved)
        np.testing.assert_array_equal(a.cpu().numpy(), before)

    def test_reject_invalid_shapes_and_mask_out_of_bounds_indices(self):
        a = st.arange(12, device='cuda', dtype=st.float32).view(3, 4)
        idx = st.tensor([0, 2], dtype=st.int64, device='cuda')
        with self.assertRaises(ValueError):
            a.index_copy_(0, idx, a[:1])
        with self.assertRaises(ValueError):
            st.softmax(a, 1, out=a[:, :1])
        with self.assertRaises(ValueError):
            st.sum(a, dim=(1, -1))
        with self.assertRaises(ValueError):
            st.topk(a, 2, out=(a[:, :2], st.empty(3, 2, dtype=st.int64)))
        with self.assertRaises(ValueError):
            st.topk(a, 2, out=(a[:, :2], st.empty(3, 2, dtype=st.int64, device='cuda')))
        a[1:2].index_fill_(0, st.tensor([-1, 1], device='cuda'), 100)
        np.testing.assert_array_equal(a.cpu().numpy(), np.arange(12).reshape(3, 4))

    def test_unsorted_topk_strides_and_boundary_ties(self):
        scores = np.zeros((2, 2079, 3), np.float32)
        scores[:, ::2, :] = -0.
        scores[:, 2048:, :] = [math.nan, math.inf, -math.inf]
        scores[0, 1023:1027, :] = [4., -3., math.nan]
        scores[1, 1024:1030, :] = [-2., 8., 5.]
        for dtype in (st.float32, st.float16, st.bfloat16):
            x = _gpu(scores.astype(dtype))
            for largest in (False, True):
                order = np.lexsort(((-scores if largest else scores),
                                    (~np.isnan(scores) if largest else np.isnan(scores))), axis=1)
                for k in (0, 3, 1057, scores.shape[1]):
                    values = st.empty(2, 3, k, device='cuda', dtype=dtype).transpose(1, 2)
                    ids = st.full((2, k, 6), -1, device='cuda', dtype=st.int64)
                    result = st.topk(x, k, dim=1, largest=largest, sorted=False,
                                     out=(values, ids[:, :, 1::2]))
                    chosen = result[1].cpu().numpy()
                    np.testing.assert_array_equal(np.sort(chosen, axis=1), np.sort(order[:, :k], axis=1))
                    np.testing.assert_array_equal(ids.cpu().numpy()[:, :, ::2], -1)
                    actual = values.cpu().numpy().astype(np.float32)
                    expected = np.take_along_axis(scores, chosen, axis=1)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))

    def test_empty_signed_and_nonfinite(self):
        empty = st.empty(2, 0, device='cuda')
        self.assertEqual(empty.sum(1).tolist(), [0., 0.])
        with self.assertRaises(ValueError):
            empty.amax(1)
        x = np.arange(-7, 9, dtype=np.int32)
        np.testing.assert_array_equal((_gpu(x) // 3).cpu().numpy(), x // 3)
        np.testing.assert_array_equal((_gpu(x) % -3).cpu().numpy(), x % -3)
        scores = st.tensor([-math.inf, 0., -0., math.inf, math.nan], device='cuda')
        self.assertTrue(math.isnan(scores.amax().item()))
        self.assertEqual(st.topk(scores, 5)[1].tolist(), [4, 3, 1, 2, 0])
        self.assertEqual(st.topk(scores, 5, largest=False)[1].tolist(), [0, 1, 2, 3, 4])

    def test_visual_reductions_and_gelu(self):
        x = np.random.default_rng(47).normal(size=(3, 3, 5, 3, 97)).astype(np.float32)
        y = st.mean(_gpu(x), dim=(1, 3))
        ref = x.mean(axis=(1, 3))
        np.testing.assert_allclose(y.cpu().numpy(), ref, atol=2e-6)
        work = y.view(-1, 97)
        ref = ref.reshape(-1, 97)
        norm = st.vector_norm(work, dim=1, keepdim=True)
        np.testing.assert_allclose(norm.cpu().numpy(), np.linalg.norm(ref, axis=1, keepdims=True), rtol=2e-6)
        packed = work.bfloat16()
        st.gelu(packed, out=work)
        a = ref.astype(st.bfloat16).astype(np.float32)
        expected = .5 * a * (1.0 + np.vectorize(math.erf)(a / math.sqrt(2)))
        np.testing.assert_allclose(work.cpu().numpy(), expected, atol=2e-6)

    def test_seeded_random_and_graph_replay(self):
        gen = st.Generator(device='cuda').manual_seed(0xdeadbeef12345678)
        first = st.rand(11, device='cuda', generator=gen)
        second = st.rand(281, device='cuda', generator=gen)
        gen.set_offset(0)
        both = st.rand(292, device='cuda', generator=gen)
        np.testing.assert_array_equal(st.cat([first, second]).cpu().numpy(), both.cpu().numpy())
        stream = st.cuda.Stream()
        out = st.empty_like(both)
        st.add(both, 3, out=out)
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph, stream=stream):
            st.add(both, 3, out=out)
        with st.cuda.stream(stream):
            both.fill_(9.0)
            graph.replay()
        stream.synchronize()
        np.testing.assert_array_equal(out.cpu().numpy(), np.full(292, 12.0))

    def test_draft_and_verifier_share_the_native_random_stream(self):
        from snowllm.engine.dflash_sampling import DFlashSampling
        from snowllm.engine.request import Request, SamplingParams
        from snowllm.engine.sampler import Sampler

        sampler = Sampler((), seed=73, native_rng=True)
        draft = DFlashSampling(sampler, SimpleNamespace(inkling=True), 4, 8, 37)
        batch = [Request([1], SamplingParams(temperature=.8), slot=i) for i in range(4)]
        reference = Sampler((), seed=73, native_rng=True)
        for count in range(1, 5):
            sampler.rng.manual_seed(73)
            reference.rng.manual_seed(73)
            draft.draw_uniforms(batch[:count])
            proposals = reference._uniform(7 * count)
            np.testing.assert_array_equal(draft.uniform[:count].view(-1).cpu().numpy(), proposals.cpu().numpy())
            self.assertEqual(sampler.rng.get_offset(), 4)
            expected = reference._uniform(8 * count)
            actual = sampler._uniform(8 * count)
            np.testing.assert_array_equal(actual.cpu().numpy(), expected.cpu().numpy())
            self.assertEqual(sampler.rng.get_offset(), 8)

    def test_native_uniform_after_partial_tensor_draw(self):
        from snowllm.engine.sampler import Sampler

        sampler = Sampler((), seed=73, native_rng=True)
        st.rand(7, device='cuda', generator=sampler.rng)
        self.assertEqual(sampler.rng.get_offset(), 7)
        sampler._uniform(8)
        self.assertEqual(sampler.rng.get_offset(), 12)

        for offset in (-1, 2**64 - 1):
            sampler.rng.set_offset(offset)
            with self.assertRaisesRegex(ValueError, 'offset'):
                sampler._uniform(1)
            self.assertEqual(sampler.rng.get_offset(), offset)

    def test_draft_uniforms_refresh_outside_graph_capture(self):
        from snowllm.engine.dflash_sampling import DFlashSampling
        from snowllm.engine.request import Request, SamplingParams
        from snowllm.engine.sampler import Sampler

        sampler = Sampler((), seed=73)
        draft = DFlashSampling(sampler, SimpleNamespace(inkling=True), 3, 4, 37)
        batch = [Request([1], SamplingParams(temperature=t), slot=i) for i, t in ((2, 0.), (0, .8))]
        draft.draw_uniforms(batch[:1])
        self.assertEqual(sampler.rng.get_offset(), 0)
        target = st.empty_like(draft.uniform)
        st.add(draft.uniform, 0., out=target)
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            st.add(draft.uniform, 0., out=target)
            with self.assertRaisesRegex(RuntimeError, 'before graph capture'):
                draft.draw_uniforms(batch)
        expected = st.rand(2, 2, 3, generator=st.Generator('cuda').manual_seed(73), device='cuda')
        for i in range(2):
            draft.stage(batch)
            graph.replay()
            np.testing.assert_array_equal(target[:2].cpu().numpy(), expected[i].cpu().numpy())
            self.assertEqual(target[2].tolist(), [0., 0., 0.])
            self.assertEqual(sampler.rng.get_offset(), 6 * (i + 1))


if __name__ == '__main__':
    unittest.main()
