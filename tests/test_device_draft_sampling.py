# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from snowllm import ops, tensor as st
from snowllm.engine.dflash_sampling import DFlashSampling
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.sampler import Sampler
from snowllm.engine.speculative.device_draft_sampling import DeviceDraftSampling

TEST_TAGS = ('gpu', 'unit', 'numerical')


class DeviceDraftSamplingTests(unittest.TestCase):
    def setUp(self):
        if not st.cuda.gpu_scheduler_enabled():
            self.skipTest('requires the HIP scheduler or SnowRT bridge')
        self.vocab, self.block = 67, 5
        self.sampler = Sampler((), seed=(1 << 62) + 123)
        self.sampler.reserve(self.block, self.vocab)
        geo = SimpleNamespace(inkling=False, selector_top_k=2)
        self.sampling = DFlashSampling(self.sampler, geo, 3, self.block, self.vocab)
        self.sampling.reserve_width(2)
        self.device = DeviceDraftSampling(self.vocab, self.block)
        self.request = Request([1], SamplingParams(temperature=.8, top_k=20, top_p=.9),
                               slot=2, drafts=[5] * (self.block - 1))
        self.lookup = st.zeros(1, dtype=st.int32, device='cuda')
        for ids, q in self.sampling.pools.values():
            ids[:, :, 0], ids[:, :, 1] = 5, 7
            q[:, :, 0], q[:, :, 1] = 1., 0.
            q[2, :, 0], q[2, :, 1] = .05, .95
        self.sampler.rng.set_offset((1 << 32) - 2)
        # Some eligibility checks stop before the first replay fences the setup writes.
        self.addCleanup(st.cuda.synchronize)

    def compare(self, width, *, reject=True, adaptive=False, rounds=(False,), valid=True, ties=False):
        sampler, r = self.sampler, self.request
        sampling = self.sampling if reject else None
        if adaptive:
            r.drafts = r.drafts[:width-1]
            self.sampling.q.fill_(float('nan'))
        sampled = r.params.temperature > 0
        logits = st.full((width, self.vocab), -100., dtype=st.float32, device='cuda')
        logits[:, 5], logits[:, 7] = (0., 1e-9) if ties else (.03, 0.)
        drafts = st.tensor([r.drafts[:width-1]], dtype=st.int64, device='cuda') if width > 1 else None

        def proposal(ok):
            if sampling is not None:
                if ok:
                    sampling.remember([r], [r.drafts])
                else:
                    sampling.release(r)

        def outputs(tokens, kept):
            return (tokens.tolist(), kept.tolist(), sampler.uniforms[:width].tolist() if sampled else None,
                    sampling.uniform[0].tolist() if sampled and sampling is not None else None)

        initial = sampler.rng.get_state()
        expected = []
        for i, lookup in enumerate(rounds):
            proposal((i > 0 or valid) and not lookup)
            if reject and width > 1:
                tv, n = sampling.verify(logits, [r], drafts)
            else:
                tv = sampler.sample(logits, [r] * width).view(1, width)
                n = ops.spec_accept(tv, drafts) if width > 1 else st.ones(1, dtype=st.int64, device='cuda')
            if reject:
                sampling.draw_uniforms([r])
            expected.append(outputs(tv, n))
        final = sampler.rng.get_state()
        sampler.rng.set_state(initial)
        proposal(valid)
        self.assertTrue(self.device.eligible(sampler, sampling, r, width, adaptive_block=adaptive))
        graph = st.cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        st.cuda.synchronize()
        with st.cuda.graph(graph):
            result = self.device.verify(sampler, sampling, logits, drafts, sampled=sampled,
                                        lookup=self.lookup, adaptive_block=adaptive)
        self.assertEqual(sampler.rng.get_state(), initial)
        self.device.seed(sampler, sampling, r)
        for lookup, want in zip(rounds, expected):
            self.lookup.fill_(int(lookup))
            graph.replay()
            st.cuda.synchronize()
            self.assertEqual(outputs(*result), want)
            if reject:
                self.assertEqual(sampling.slots[0].item(), r.slot)
                self.assertAlmostEqual(sampling.temperature[0].item(), r.params.temperature)
        self.device.finish(sampler)
        self.assertEqual(sampler.rng.get_state(), final)
        return expected

    def test_full_rejection_and_current_lookup_only(self):
        results = self.compare(5, rounds=(False, True, False, True))
        self.assertEqual([results[i][1] for i in (0, 2)], [[5], [5]])
        self.assertTrue(any(results[i][1][0] < 5 for i in (1, 3)))

    def test_rebatch_with_invalid_initial_q(self):
        results = self.compare(5, valid=False, rounds=(False, False))
        self.assertEqual(results[-1][1], [5])

    def test_short_prefix_from_nonzero_slot(self):
        for scratch, target in zip(self.sampling.short, (self.sampling.p_ids, self.sampling.p)):
            self.assertEqual(scratch.data_ptr() + scratch.nbytes, target.data_ptr() + target.nbytes)
        self.compare(3, rounds=(False, True, False))

    def test_short_storage_when_one_target_row_is_too_small(self):
        geo = SimpleNamespace(inkling=False, selector_top_k=32)
        sampling = DFlashSampling(self.sampler, geo, 1, self.block, self.vocab)
        self.assertEqual(sampling.short[1].numel(), (self.block - 2) * geo.selector_top_k)
        self.assertGreater(sampling.short[1].numel(), self.vocab)
        with patch.object(st.cuda, 'gpu_scheduler_enabled', return_value=False):
            self.assertIsNone(DFlashSampling(self.sampler, geo, 1, self.block, self.vocab).short)
        self.sampler.native_rng = True
        self.assertIsNone(DFlashSampling(self.sampler, geo, 1, self.block, self.vocab).short)

    def test_adaptive_uses_compact_pool_but_full_rng_stride(self):
        self.compare(3, adaptive=True, rounds=(True, False))

    def test_lone_target_token_still_draws_next_block(self):
        self.compare(1, rounds=(False, False))

    def test_mixed_widths_use_one_continuous_random_stream(self):
        r, sampler, sampling = self.request, self.sampler, self.sampling
        sampling.remember([r], [r.drafts])
        draws = st.Generator('cuda').manual_seed(987)
        logits = st.rand(self.block, self.vocab, device='cuda', generator=draws)
        drafts = st.tensor([r.drafts], dtype=st.int64, device='cuda')
        widths = (3, 5, 2, 1, 4)
        expected, graphs = [], []
        initial = sampler.rng.get_state()
        for width in widths:
            prefix = drafts[:, :width-1]
            if width > 1:
                tokens, kept = sampling.verify(logits[:width], [r], prefix)
                expected.append((tokens.tolist(), kept.tolist()))
            else:
                expected.append(([sampler.sample(logits[:1], [r]).tolist()], [1]))
            sampling.draw_uniforms([r])
            graph = st.cuda.CUDAGraph()
            self.addCleanup(graph.reset)
            st.cuda.synchronize()
            with st.cuda.graph(graph):
                result = self.device.verify(sampler, sampling, logits[:width], prefix, sampled=True)
            graphs.append((graph, result))
        final = sampler.rng.get_state()
        sampler.rng.set_state(initial)
        self.device.seed(sampler, sampling, r)
        for (graph, (tokens, kept)), want in zip(graphs, expected):
            graph.replay()
            self.assertEqual((tokens.tolist(), kept.tolist()), want)
        self.device.finish(sampler)
        self.assertEqual(sampler.rng.get_state(), final)

    def test_top_one_uses_logits_before_softmax(self):
        self.request.params.top_k = 1
        result = self.compare(5, ties=True)
        self.assertEqual(result[0][0][0][0], 7)

    def test_direct_sampling_without_rejection(self):
        self.sampler.rng.set_offset((1 << 64) - 1000)
        self.compare(3, reject=False, rounds=(False, False))
        self.request.params.top_k = 1
        self.compare(1, reject=False, ties=True)

    def test_greedy_refreshes_slot_without_rng_draws(self):
        self.request.params.temperature = 0
        self.compare(5, rounds=(False, False))

    def test_ineligible_paths(self):
        self.sampling.remember([self.request], [self.request.drafts])
        self.assertFalse(self.device.eligible(self.sampler, self.sampling, self.request, 3, adaptive_block=True))
        for offset in (-1, (1 << 64) - 1):
            self.sampler.rng.set_offset(offset)
            self.assertFalse(self.device.eligible(self.sampler, self.sampling, self.request, 5))
        self.sampler.rng.set_offset(0)
        self.sampler.native_rng = True
        self.assertFalse(self.device.eligible(self.sampler, self.sampling, self.request, 5))
        self.assertFalse(self.device.eligible(self.sampler, None, self.request, 5))
