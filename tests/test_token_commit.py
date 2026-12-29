# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

from snowllm import capacity, tensor as st
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.sampler import Sampler
from snowllm.errors import SnowLLMError

TEST_TAGS = ('gpu', 'unit')


class TokenCommitTests(unittest.TestCase):
    def setUp(self):
        if not st.cuda.gpu_scheduler_enabled():
            self.skipTest('requires the HIP scheduler or SnowRT bridge')
        self.sampler = Sampler((31,), seed=13)
        self.sampler.reserve(7, 65, max_requests=3)
        self.batch = [Request([0], SamplingParams(temperature=0, max_new_tokens=n, stop_token_ids=stop))
                      for n, stop in ((2, (64,)), (2, ()), (8, ()))]
        self.commit = self.sampler.commit

    def test_prefill_and_eager_stop_without_host_decisions(self):
        logits = st.zeros(3, 65, device='cuda')
        for i, token in enumerate((64, 5, 31)):
            logits[i, token] = 1.
        self.batch[0].out.append(5)
        self.batch[1].out.append(6)
        with patch.object(self.sampler, 'append', side_effect=AssertionError):
            self.sampler.emit(logits, self.batch)
        self.assertEqual([(r.out, r.finish_reason) for r in self.batch],
                         [([5, 64], 'stop'), ([6, 5], 'length'), ([31], 'stop')])

    def test_ragged_matches_and_correction(self):
        inputs = st.tensor([0, 1, 64, 0, 4, 0, 5], dtype=st.int64, device='cuda')
        tokens = st.tensor([1, 64, 9, 4, 3, 6, 31], dtype=st.int64, device='cuda')
        before = capacity._host_reserved, st.cuda.allocation_count()
        for _ in range(2):
            self.commit.submit(self.batch, (31,), tokens, [3, 2, 2], inputs=inputs)
            self.assertEqual(self.commit.read(), [([1, 64], 3, 1), ([4, 3], 2, 2), ([6], 1, 0)])
        self.assertEqual(before, (capacity._host_reserved, st.cuda.allocation_count()))

    def test_accepted_prefix_ignores_rejected_rows_and_resets_stops(self):
        tokens = st.tensor([64, 2, 3, 4, 32, 6], dtype=st.int64, device='cuda')
        accepted = st.tensor([2, 1, 2], dtype=st.int64, device='cuda')
        self.commit.submit(self.batch, (32,), tokens, [2]*3, accepted=accepted)
        self.assertEqual(self.commit.read(), [([64], 2, 1), ([3], 1, 0), ([32], 2, 1)])
        self.batch[0].params.stop_token_ids = ()
        self.commit.submit(self.batch, (), tokens, [2]*3, accepted=accepted)
        self.assertEqual(self.commit.read(), [([64, 2], 2, 2), ([3], 1, 0), ([32, 6], 2, 0)])

    def test_constraints_and_pending_results(self):
        self.batch[0].params.constraint = object()
        self.assertIsNone(self.sampler.commit_for(self.batch))
        self.assertIs(self.sampler.commit_for(self.batch[1:]), self.commit)
        tokens = st.tensor([1, 2], dtype=st.int64, device='cuda')
        self.commit.submit(self.batch[1:], (), tokens, [1, 1])
        with self.assertRaisesRegex(SnowLLMError, 'idle buffer'):
            self.commit.submit(self.batch[1:], (), tokens, [1, 1])
        self.assertEqual(self.commit.read(), [([1], 1, 0), ([2], 1, 0)])
        with self.assertRaisesRegex(SnowLLMError, 'no pending'):
            self.commit.read()

    def test_reject_invalid_results_before_mutating_requests(self):
        for token, length in ((-1, 1), (65, 1), (1, 0), (1, 2)):
            tokens = st.tensor([token], dtype=st.int64, device='cuda')
            accepted = st.tensor([length], dtype=st.int64, device='cuda')
            self.commit.submit(self.batch[:1], (), tokens, [1], accepted=accepted)
            with self.assertRaisesRegex(SnowLLMError, 'invalid GPU token commit'):
                self.commit.read()
        self.assertFalse(any(r.out for r in self.batch))
