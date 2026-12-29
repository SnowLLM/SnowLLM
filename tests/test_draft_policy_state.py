# SPDX-License-Identifier: Apache-2.0
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from snowllm.engine.dspark_schedule import InklingVerifyPolicy, StepCost
from snowllm.engine.host_io import HostArena
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.speculative import device_draft_policy as policy
from snowllm.engine.speculative.dflash import DFlashDecoder
from snowllm.errors import SnowLLMError

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class DraftPolicyStateTest(unittest.TestCase):
    def setUp(self):
        self.dev = policy.DeviceDraftPolicy(HostArena(fixed=True))
        self.req = Request([1, 2], SamplingParams(max_new_tokens=128, temperature=0), out=[3],
                           slot=0, drafts=[4, 5, 6])
        self.spec = object.__new__(DFlashDecoder)
        self.spec.width, self.spec.block, self.spec.p_min = 4, 3, 0.
        self.spec.init_adaptive(False, 0., True)

    def test_fixed_width_bounds(self):
        s, r = self.spec, self.req
        self.assertEqual(self.dev.prepare(s, r, 128), 4)
        self.assertEqual(self.dev.count, len(r.drafts))
        self.assertEqual(self.dev.prepare(s, r, r.num_cached + 2), 2)
        s.uniform_verification = True
        r.params.max_new_tokens = len(r.out) + 1
        self.assertEqual(self.dev.prepare(s, r, 128), 1)
        r.drafts.append(7)
        self.assertFalse(self.dev.eligible(s, r))

    def test_yield_does_not_commit_pending_confidence_twice(self):
        s, r = self.spec, self.req
        s.init_adaptive(True, 0., True)
        self.assertFalse(self.dev.eligible(s, r))
        s.costs[1] = StepCost({1: 1., 4: 2.}, {}, 0.)
        self.assertTrue(self.dev.eligible(s, r))
        for row in ([1., .75, .5], [.25, .5, 1.]):
            s.confidence[r] = row
            s.select_lengths([r], 128)
        history = list(s.scheduler.history)
        scores = s.confidence[r] = [.5, 1., .75]
        expected, = s.select_lengths([r], 128, remember=False)
        self.assertEqual(self.dev.prepare(s, r, 128), expected)
        s.scheduler.reset()
        s.confidence.clear()
        self.dev.restore(s, r)
        self.assertEqual(list(s.scheduler.history), history)
        self.assertEqual(s.confidence[r], scores)
        self.assertEqual(s.select_lengths([r], 128), [expected])

    def test_block_history_round_trip(self):
        s, r = self.spec, self.req
        history = deque([(3, 2), (2, 1)], maxlen=8)
        s.block_history = {r: history}
        s.sampling = SimpleNamespace(proposals=[tuple(r.drafts)])
        self.dev.prepare(s, r, 128)
        s.block_history.clear()
        self.dev.restore(s, r)
        self.assertEqual(s.block_history[r], history)
        self.assertEqual(s.block_history[r].maxlen, history.maxlen)

    @patch.object(policy, '_seconds_per_tick', return_value=1.e-8)
    def test_inkling_calibration_round_trip(self, _):
        import numpy as np
        s, r = self.spec, self.req
        s.prefix_feedback, s.short_width = {r: 1}, 2
        s.d_conf = np.array([[.75, .25, .5]], dtype=np.float32)
        ref = s.inkling_policy = InklingVerifyPolicy(s.width)
        ref.times[2].extend([.75, .5])
        ref.by_confidence[2] = [7, 3]
        ref.by_depth[1][2] = [2, 1]
        self.dev.prepare(s, r, 128)
        s.inkling_policy = InklingVerifyPolicy(s.width)
        s.prefix_feedback.clear()
        self.dev.restore(s, r)
        self.assertEqual(s.inkling_policy.times, ref.times)
        self.assertEqual(s.inkling_policy.by_confidence, ref.by_confidence)
        self.assertEqual(s.inkling_policy.by_depth, ref.by_depth)
        self.assertEqual(s.prefix_feedback[r], 1)

    def test_invalid_state_is_rejected_before_restoring(self):
        for code, message in ((1, 'proposal width'), (2, 'confidence')):
            self.dev._state.error = code
            with self.assertRaisesRegex(SnowLLMError, message):
                self.dev.restore(self.spec, self.req)


if __name__ == '__main__':
    unittest.main()
