# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import hashlib
import os
import unittest
from unittest.mock import MagicMock, Mock, patch

from snowllm import tensor as st

from snowllm import ops
from snowllm._capi import GEO_QWEN4_35B_A3B
from snowllm.benchmark import context as bc
from snowllm.cli import build
from snowllm.engine import SamplingParams
from snowllm.engine.mtp_lookup import MtpLookup
from snowllm.engine.request import Request
from snowllm.engine.speculative.adaptive import MtpDepth
from snowllm.engine.speculative.mtp import MtpDecoder

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit')


def adaptive_decoder(*, probe_margin=True):
    decoder = object.__new__(MtpDecoder)
    decoder.adaptive = MtpDepth()
    decoder.adaptive_sources = True
    decoder.probe_margin = probe_margin
    decoder.max_native_depth = None
    decoder.tool_states = {}
    decoder.lookups = None
    return decoder


@tags('hip_shim')
class MtpDepthTests(unittest.TestCase):
    def test_greedy_graph_requires_the_captured_sampling_and_draft_policy(self):
        decoder = adaptive_decoder()
        decoder.use_graphs = True
        decoder.greedy_io = object()
        decoder.presence_capacity = 12
        decoder.state = Mock(graph_presence=1.5)
        decoder.sampler = Mock()
        decoder.sampler.is_stop.return_value = False
        record = object()
        decoder.runner = Mock(graphs={('mtp-greedy', 1, 3): record})
        p = SamplingParams(temperature=0, max_new_tokens=64, presence_penalty=1.5)
        r = Request([1], p, out=[3], drafts=[2, 4])
        for penalty in (0., 1.5):
            r.params = replace(p, presence_penalty=penalty)
            self.assertIs(decoder._greedy_graph([r], 3, 7), record)
        for changes in (dict(presence_penalty=1.), dict(temperature=.1), dict(repetition_penalty=1.2),
                        dict(frequency_penalty=.5), dict(constraint=Mock()), dict(no_repeat_ngram_size=2),
                        dict(max_new_tokens=4)):
            r.params = replace(p, **changes)
            self.assertIsNone(decoder._greedy_graph([r], 3, 7))
        r.params = p
        for batch, width, cap in (([r, r], 3, 7), ([r], 4, 7), ([r], 3, 2), ([r], 3, None)):
            self.assertIsNone(decoder._greedy_graph(batch, width, cap))
        decoder.lookups = {r: Mock(guard=r.drafts)}
        self.assertIsNone(decoder._greedy_graph([r], 3, 7))
        decoder.lookups = None
        decoder.tool_states = {r: Mock(suffix=r.drafts)}
        self.assertIsNone(decoder._greedy_graph([r], 3, 7))
        decoder.tool_states.clear()
        r.out *= 11
        self.assertIsNone(decoder._greedy_graph([r], 3, 7))

    def test_adaptive_caps_outside_legacy_range(self):
        self.assertEqual(MtpDepth.extend(1, 1, (), 1., 1), 1)
        self.assertEqual(MtpDepth.extend(4, 4, (), 6., 10), 10)
        self.assertEqual(MtpDepth._sampled([(2, 2)] * 6, 2, 10, 24), 10)

    @staticmethod
    def sampled_request(limit=128):
        return Request(prompt=[0] * 21 + [1, 2] + [3] * 5,
                       params=SamplingParams(temperature=.7, max_new_tokens=limit),
                       out=[0] * 21, drafts=[1, 2])

    def test_greedy_margin_requires_verified_prefix(self):
        history = [(4, 4), (2, 2)]
        for k, kept, previous, gap, cap, expected in (
                (2, 1, history, 9., 7, 2), (2, 2, history, 2.9, 7, 2),
                (2, 2, history, float('nan'), 7, 2), (2, 2, [], 6., 7, 4),
                (2, 2, history, 3., 7, 4), (2, 2, history, 6., 7, 7),
                (4, 4, [], 6., 7, 7), (4, 4, [], 6., 5, 5)):
            with self.subTest(k=k, kept=kept, gap=gap, cap=cap):
                self.assertEqual(MtpDepth.extend(k, kept, previous, gap, cap), expected)

    def test_greedy_probes_after_six_accepted_rounds_with_output_budget(self):
        full = [(2, 2)] * 6
        rejected = [(2, 1)]
        cases = [
            (2, full[:5], 128, 7, False, 2),
            (2, full, 128, 7, True, 2),
            (2, rejected + full[:5], 128, 7, False, 2),
            (2, rejected + full, 128, 7, True, 2),
            (2, full, 15, 7, False, 2),
            (2, full, 16, 7, True, 2),
            (2, full, 7, 3, False, 2),
            (2, full, 8, 3, True, 2),
            (4, [(2, 2)], 4, 7, True, 2),
            (7, [(7, 6)], 4, 7, True, 2),
            (7, [(7, 7), (7, 7)], 4, 7, False, 7),
        ]
        for k, history, remaining, cap, should_read, first_depth in cases:
            with self.subTest(k=k, history=history, remaining=remaining, cap=cap):
                request = Request(prompt=[], out=[0] * 12,
                                  params=SamplingParams(temperature=0, max_new_tokens=remaining + 12))
                decoder = adaptive_decoder()
                for width, kept in history:
                    decoder.adaptive.observe([request], width, [kept + 1])
                accepted = Mock()
                accepted.tolist.return_value = [3]
                with (patch.object(decoder, 'propose_first') as propose,
                      patch.object(decoder, '_second_draft_margin', return_value=(3, 0.)) as margin):
                    result = decoder._guarded_proposals([request], None, None, None, k, None,
                                                        accepted, None, None, cap)
                self.assertEqual(margin.call_count, int(should_read))
                self.assertEqual(propose.call_count, 1)
                self.assertEqual(propose.call_args.args[-1], first_depth)
                self.assertEqual(result, (first_depth, [3]))

    def test_greedy_history_only_increases_depth_without_margin(self):
        decoder = adaptive_decoder(probe_margin=False)
        request = Request([1], SamplingParams(temperature=0, max_new_tokens=100),
                          out=[5], drafts=[1, 2])
        for _ in range(6):
            decoder.adaptive.observe([request], 2, [3])
        decoder.verify_hist = [0] * 8
        with (patch.object(decoder, 'propose_first') as propose,
              patch.object(decoder, '_second_draft_margin') as margin):
            result = decoder._propose_verified([request], None, None, 0, 2, None,
                                               st.tensor([3]), None, None, 7)
        self.assertEqual(result, (3, [3]))
        self.assertEqual(propose.call_args.args[-1], 3)
        margin.assert_not_called()

    def test_greedy_copied_passage_can_jump_early(self):
        accepted = Mock()
        accepted.tolist.return_value = [3]
        for count, gap, cap, expected in ((3, 2.9, 7, 2), (2, 9., 7, 2),
                                           (3, 3., 7, 4), (3, 6., 7, 7),
                                           (3, float('nan'), 7, 2), (3, 7., 5, 5)):
            request = Request(prompt=list(range(11)), out=list(range(4)), drafts=[4, 5],
                              params=SamplingParams(temperature=0, max_new_tokens=96))
            decoder = adaptive_decoder()
            decoder.adaptive.observe([request], 2, [3])
            decoder.runner = MagicMock()
            decoder.tables = Mock()
            decoder.state = Mock()
            scratch, hidden = object(), object()
            decoder.state.resume.return_value = scratch, hidden
            decoder.d_accept = [3]
            with (self.subTest(count=count, gap=gap, cap=cap),
                  patch.object(decoder, 'propose_first') as first,
                  patch.object(decoder, '_second_draft_margin', return_value=(count, gap)) as margin,
                  patch.object(decoder, '_propose_rest_dev') as extend):
                self.assertEqual(decoder._guarded_proposals([request], None, None, None, 2, None,
                                                            accepted, None, None, cap),
                                 (expected, [count]))
                margin.assert_called_once()
                self.assertEqual(first.call_args.args[-1], 2)
                self.assertEqual(extend.call_count, int(expected > 2))
                self.assertEqual(decoder.state.resume.call_count, int(expected > 2))
                if expected > 2:
                    self.assertIs(decoder._scratch, scratch)
                    extend.assert_called_once_with(1, hidden, expected, [3], start=2)
                self.assertEqual(request.drafts, [4, 5])

    def test_lookup_precedes_native_extension_after_commit(self):
        for first, limit, done, expected in (
                (12, 31, False, list(range(12, 43))),
                (12, 3, False, [12, 13, 14]),
                (12, 2, False, [12, 91, 92, 93, 94, 95, 96]),
                (80, 31, False, [80, 91, 92, 93, 94, 95, 96]),
                (12, 31, True, [])):
            with self.subTest(first=first, limit=limit, done=done):
                request = Request(list(range(60)), SamplingParams(temperature=0, max_new_tokens=13 + limit),
                                  out=list(range(9)), drafts=[9, 10, 99, 99])
                decoder = adaptive_decoder()
                decoder.max_native_depth = 7
                decoder.adaptive.observe([request], 4, [5])
                decoder.verify_hist = [0] * 32
                lookup = MtpLookup(request, 100)
                decoder.lookups = {request: lookup}
                decoder.propose_first = Mock()
                decoder._second_draft_margin = Mock(return_value=(3, 7.))
                decoder._extend_drafts = Mock()
                decoder.d_drafts = st.tensor([[first, 91, 92, 93, 94, 95, 96]])

                def verify(spec, batch, width, cap):
                    depth, counts = spec._propose_verified(batch, None, None, 0, width - 1,
                                                           None, None, None, None, cap)
                    self.assertEqual((depth, counts), (2, [3]))
                    spec._extend_drafts.assert_not_called()
                    request.out.extend([9, 10, 11])
                    request.done = done
                    request.drafts = [] if done else spec.d_drafts[0, :depth].tolist()

                with patch.object(MtpDecoder, '_verify_step', verify):
                    decoder.verify_step([request], 5, 31)
                self.assertEqual(request.drafts, expected)
                if done:
                    self.assertNotIn(request, decoder.lookups)
                    decoder._extend_drafts.assert_not_called()
                else:
                    self.assertEqual(lookup.native_depth, 7)
                    if first == 12 and limit >= 3:
                        self.assertIs(lookup.suffix, request.drafts)
                        decoder._extend_drafts.assert_not_called()
                    else:
                        self.assertIsNone(lookup.suffix)
                        decoder._extend_drafts.assert_called_once_with(request, 7)

    def test_first_greedy_pair_checks_new_prefix_only_after_lookup(self):
        for count, gap, remaining, first, start, expected in (
                (3, 6., 16, 4, 1, 7),
                (3, 5.99, 16, 4, 1, 2),
                (3, float('nan'), 16, 4, 1, 2),
                (2, 8., 17, 4, 2, 2),
                (3, 8., 15, 4, 1, 2),
                (3, 8., 16, 80, 1, 2),
                (3, 8., 32, 12, 9, 31)):
            with self.subTest(count=count, gap=gap, remaining=remaining, first=first):
                limit = start + count + remaining
                request = Request(list(range(60)), SamplingParams(temperature=0, max_new_tokens=limit),
                                  out=list(range(start)), drafts=[start, start + 1])
                decoder = adaptive_decoder()
                decoder.max_native_depth = 7
                decoder.verify_hist = [0] * 32
                decoder.lookups = {}
                decoder.runner = Mock()
                decoder.runner.geo.vocab_size = 100
                decoder.propose_first = Mock()
                decoder._second_draft_margin = Mock(return_value=(count, gap))
                decoder._extend_drafts = Mock()
                decoder.d_drafts = st.arange(first, first + 7).view(1, 7)
                decoder.d_drafts[0, 2:] = 99

                def verify(spec, batch, width, cap):
                    depth, counts = spec._propose_verified(batch, None, None, 0, width - 1, None,
                                                           st.tensor([count]), None, None, cap)
                    self.assertEqual((depth, counts), (2, [count]))
                    spec._extend_drafts.assert_not_called()
                    request.out.extend(range(start, start + count))
                    request.drafts = spec.d_drafts[0, :depth].tolist()

                with patch.object(MtpDecoder, '_verify_step', verify):
                    decoder.verify_step([request], 3, 31)
                self.assertEqual(request.drafts, list(range(first, first + expected)))
                lookup = decoder.lookups[request]
                self.assertEqual(lookup.native_depth, 2)
                self.assertEqual(decoder._second_draft_margin.call_count, int(remaining >= 16))
                decoder._extend_drafts.assert_not_called()
                if expected > 2:
                    self.assertIs(lookup.suffix, request.drafts)
                    depth, counts = decoder._propose_verified([request], None, None, 0, expected,
                                                              None, st.tensor([2]), None, None, 31)
                    self.assertEqual((depth, counts), (1, [2]))
                    self.assertNotIn(request, decoder.adaptive.samples)
                else:
                    self.assertIsNone(lookup.suffix)

    def test_short_copy_requires_unique_match_and_complete_tail(self):
        passage = list(range(11))
        for prompt, expected in (
                (passage, [4, 5, 6, 7, 8, 9, 10]),
                (passage[:-1], [4, 5]),
                (passage + passage[:6], [4, 5, 90, 91, 92, 93, 94]),
                (passage + passage[:6] + [80] * 5, [4, 5, 90, 91, 92, 93, 94])):
            with self.subTest(prompt=prompt):
                request = Request(prompt, SamplingParams(temperature=0, max_new_tokens=64),
                                  out=[0, 1, 2, 3], drafts=[4, 5])
                decoder = adaptive_decoder()
                lookup = MtpLookup(request, 100)
                decoder.lookups = {request: lookup}
                decoder._extend_drafts = Mock()
                decoder.d_drafts = st.tensor([[4, 5, 90, 91, 92, 93, 94]])

                def verify(spec, batch, width, cap):
                    spec._prompt_probe_depth = 7

                with patch.object(MtpDecoder, '_verify_step', verify):
                    decoder.verify_step([request], 3, 31)
                self.assertEqual(request.drafts, expected)
                if 90 in expected:
                    decoder._extend_drafts.assert_called_once_with(request, 7)
                    self.assertEqual(lookup.native_depth, 7)
                    self.assertIsNone(lookup.suffix)
                else:
                    decoder._extend_drafts.assert_not_called()
                    self.assertEqual(lookup.suffix is request.drafts, len(expected) == 7)

    def test_first_pair_does_not_probe_other_paths(self):
        request = Request(list(range(60)), SamplingParams(temperature=0, max_new_tokens=64),
                          out=[0], drafts=[1, 2])
        decoder = adaptive_decoder()
        decoder.propose_first = Mock()
        decoder._second_draft_margin = Mock()
        for native_cap, cap, lookups, tool in ((7, 7, None, None), (7, 7, {}, Mock()),
                                               (7, 4, {}, None), (None, 7, {}, None)):
            decoder.max_native_depth = native_cap
            decoder.lookups = lookups
            request.tool_draft = tool
            result = decoder._guarded_proposals([request], None, None, 0, 2, None,
                                                st.tensor([3]), None, None, cap)
            self.assertEqual(result, (2, [3]))
        decoder._second_draft_margin.assert_not_called()

    def test_tool_draft_keeps_full_native_proposal_before_lookup(self):
        request = Request(list(range(60)), SamplingParams(temperature=0, max_new_tokens=64),
                          out=list(range(9)), drafts=[9, 10, 11, 12], tool_draft=Mock())
        decoder = adaptive_decoder()
        decoder.adaptive.observe([request], 4, [5])
        decoder.lookups = {request: MtpLookup(request, 100)}
        decoder.propose_first = Mock()
        decoder._second_draft_margin = Mock(return_value=(5, 7.))
        decoder._extend_drafts = Mock()
        result = decoder._guarded_proposals([request], None, None, 0, 4, None, None, None, None, 7)
        self.assertEqual(result, (7, [5]))
        decoder._extend_drafts.assert_called_once_with(request, 7)

    def test_greedy_prompt_match_needs_room_after_both_drafts(self):
        request = Request(prompt=[], params=SamplingParams(temperature=0),
                          out=[0, 1, 2, 3], drafts=[4, 5])
        source = list(range(11))
        for prompt, expected in ((source, True), (source[:-1], False),
                                 ([0, 1, 2, 3, 4, 9] + source[6:], False),
                                 (source + [99] * 4085, True), (source + [99] * 4086, False)):
            request.prompt = prompt
            with self.subTest(prompt_length=len(prompt)):
                self.assertEqual(MtpDecoder._greedy_prompt_match(request, 7), expected)
        request.prompt = []
        request.out = source + request.out
        self.assertFalse(MtpDecoder._greedy_prompt_match(request, 7))
        request.prompt = source
        request.out = request.out[-3:]
        self.assertFalse(MtpDecoder._greedy_prompt_match(request, 7))
        request.out = source[:4]
        request.drafts = [4]
        self.assertFalse(MtpDecoder._greedy_prompt_match(request, 7))

    def test_feedback_reaches_cap_and_shrinks_on_rejections(self):
        policy = MtpDepth()
        batch = [self.sampled_request()]
        k = 2
        for _ in range(20):
            policy.observe(batch, k, [k + 1])
            k = policy.select(batch, k, 7)
        self.assertEqual(k, 7)
        for _ in range(8):
            policy.observe(batch, k, [1])
            k = policy.select(batch, k, 7)
        self.assertLess(k, 7)
        self.assertLessEqual(policy.select(batch, k, 2), 2)

    def test_short_streak_and_new_request_do_not_raise_depth(self):
        policy = MtpDepth()
        request = self.sampled_request()
        for count in (3, 3, 3, 1, 2, 1, 2, 1):
            policy.observe([request], 2, [count])
            self.assertLessEqual(policy.select([request], 2, 7), 2)
        for _ in range(8):
            policy.observe([request], 2, [3])
        self.assertEqual(policy.select([request], 2, 7), 7)
        new_request = self.sampled_request()
        self.assertEqual(policy.select([new_request], 2, 7), 2)

    def test_sampled_probe_requires_fresh_evidence_after_unproductive_tail(self):
        policy = MtpDepth()
        batch = [self.sampled_request()]
        for _ in range(6):
            policy.observe(batch, 2, [3])
        self.assertEqual(policy.select(batch, 2, 7), 7)
        for _ in range(2):
            policy.observe(batch, 7, [3])
        self.assertEqual(policy.select(batch, 7, 7), 2)
        for _ in range(5):
            policy.observe(batch, 2, [3])
            self.assertEqual(policy.select(batch, 2, 7), 2)
        policy.observe(batch, 2, [3])
        self.assertEqual(policy.select(batch, 2, 7), 7)

    def test_sampled_width_respects_available_capacity(self):
        policy = MtpDepth()
        batch = [self.sampled_request()]
        for _ in range(8):
            policy.observe(batch, 2, [3])
        for cap in range(8):
            self.assertEqual(policy.select(batch, 2, cap), cap)

    def test_sampled_early_exit_and_remaining_output(self):
        policy = MtpDepth()
        request = self.sampled_request(limit=48)
        batch = [request]
        for _ in range(6):
            policy.observe(batch, 2, [3])
        request.out = [0] * 33
        self.assertEqual(policy.select(batch, 2, 7), 2)
        request.out.pop()
        self.assertEqual(policy.select(batch, 2, 7), 7)
        for _ in range(3):
            policy.observe(batch, 7, [8])
        policy.observe(batch, 7, [2])
        self.assertEqual(policy.select(batch, 7, 7), 2)

    def test_sampled_probe_requires_both_native_drafts_in_a_recent_repeat(self):
        request = self.sampled_request()
        policy = MtpDepth()
        for _ in range(20):
            policy.observe([request], 2, [3])
        source = request.prompt
        for prompt, expected in (([], 2), (source[:22] + [7] + source[23:], 2),
                                 (source[:21] + [7] + source[22:], 2),
                                 (source[:-1], 2), (source, 7),
                                 (source + [9] * 4068, 7), (source + [9] * 4069, 2)):
            request.prompt = prompt
            with self.subTest(prompt_length=len(prompt), expected=expected):
                self.assertEqual(policy.select([request], 2, 7), expected)
        request.prompt = []
        for gap, expected in ((0, True), (996, True), (997, False)):
            request.out = source + [9] * gap + source[:21]
            self.assertEqual(policy._repeated_prefix(request, 7), expected)
        request.out = source[:20]
        self.assertFalse(policy._repeated_prefix(request, 7))
        request.out = source + source[:21]
        request.drafts = [1]
        self.assertFalse(policy._repeated_prefix(request, 7))

    def test_repeat_only_selects_width_and_preserves_native_proposals(self):
        request = self.sampled_request()
        drafts = request.drafts
        policy = MtpDepth()
        for _ in range(6):
            policy.observe([request], 2, [3])
        self.assertEqual(policy.select([request], 2, 7), 7)
        self.assertIs(request.drafts, drafts)
        self.assertEqual(request.drafts, [1, 2])


MTP_MODEL = os.getenv('SNOWLLM_QWEN4_MTP_MODEL') or os.getenv('SNOWLLM_QWEN38_FLASH_NEXT_MTP_MODEL')


@tags('e2e', 'checkpoint', 'slow')
@unittest.skipUnless(MTP_MODEL, 'set SNOWLLM_QWEN4_MTP_MODEL or SNOWLLM_QWEN38_FLASH_NEXT_MTP_MODEL')
class Qwen4ExpMtpGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = int(os.environ.get('SNOWLLM_TEST_NUM_SPEC', '2'))
        cls.adaptive = os.environ.get('SNOWLLM_TEST_MTP_ADAPTIVE') == '1'
        model = MTP_MODEL
        with patch.dict(os.environ, SNOWLLM_MTP_DRAFT_GRAPH='1'):
            cls.state = build(model_path=model, max_num_seqs=4, max_model_len=409600,
                num_kv_blocks=None, default_max_tokens=32, seed=73, profile_dir=None,
                num_spec=cls.k, mtp_adaptive=cls.adaptive, prefill_chunk=8192, prefix_memory_ratio=.08,
                mtp_prompt_lookup=os.environ.get('SNOWLLM_TEST_MTP_PROMPT_LOOKUP') == '1',
                exact_stats=True, max_gpu_mem_util=.9)
        cls.engine = cls.state.engine.engine
        cls.prompts = []
        for rep in range(4):
            text = bc.prompt_of(1024, rep, model, thinking=False)
            ids = cls.state.tokenizer.apply_chat_template(bc._messages(text), tokenize=True,
                add_generation_prompt=True, thinking=False, enable_thinking=False, tools=None)
            cls.prompts.append(ids['input_ids'] if hasattr(ids, 'keys') else ids)

    def setUp(self):
        # These cases observe Python callbacks between individual proposal graphs.
        patcher = patch.object(self.engine, 'device_decode', None)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def digest(value):
        bits = value.contiguous().view(st.int16).cpu().numpy().tobytes()
        return hashlib.sha256(bits).hexdigest()

    def compare(self, count, prefix, sampling=False, graph_available=True, force_depth=False, presence=0.):
        engine, k = self.engine, self.k
        spec = engine.spec
        records, arms = [], []
        original = spec.propose_first
        joint = spec._replay_greedy

        def record(batch, pos, cu, total, tokens, accepted, seq, states, draft_k):
            kept = accepted.tolist()
            original(batch, pos, cu, total, tokens, accepted, seq, states, draft_k)
            save(batch, kept, draft_k)

        def record_joint(batch, width, graph):
            b, states, values = joint(batch, width, graph)
            save(batch, values[:1], 2)
            return b, states, values

        def save(batch, kept, draft_k):
            valid = slice(len(batch))
            records.append((kept, spec.d_drafts[:len(batch), :draft_k].cpu().tolist(),
                self.digest(engine.runner.mtp_streams[valid]) if draft_k > 1 else None,
                self.digest(engine.runner.draft_logits[valid])))

        rng = engine.sampler.rng.get_state()
        for graph in (False, True):
            if self.adaptive:
                spec.adaptive.samples.clear()
            while engine.cache.evict():
                pass
            spec.use_graphs = False
            if prefix:
                for ids in self.prompts[:count]:
                    engine.add(ids, SamplingParams(temperature=0, max_new_tokens=8))
                engine.run()
            spec.use_graphs = graph
            spec.accept_hist = []
            records.clear()
            old = engine.runner.n_draft_replays
            engine.sampler.rng.set_state(rng)
            params = (SamplingParams(temperature=.7, top_k=20, top_p=.9,
                        repetition_penalty=1.05, no_repeat_ngram_size=3, max_new_tokens=32)
                      if sampling else SamplingParams(temperature=0, max_new_tokens=32, presence_penalty=presence))
            requests = [engine.add(ids, params) for ids in self.prompts[:count]]
            with (patch.object(spec, 'propose_first', record),
                  patch.object(spec, '_replay_greedy', record_joint)):
                if force_depth:
                    with patch.object(spec.adaptive, 'select', side_effect=lambda batch, previous, cap: cap):
                        engine.run()
                    native_depth = spec._native_limit(k)
                    self.assertTrue(any(len(row) == native_depth for _, drafts, _, _ in records for row in drafts))
                else:
                    engine.run()
            st.cuda.synchronize()
            replays = engine.runner.n_draft_replays - old
            self.assertEqual(replays > 0, graph and graph_available)
            if prefix:
                self.assertTrue(any(r.cached_tokens for r in requests))
            arms.append(([r.out for r in requests], [r.cached_tokens for r in requests],
                         list(spec.accept_hist), list(records)))
        self.assertEqual(arms[0], arms[1], (k, count, prefix, sampling))

    def test_joint_greedy_presence(self):
        spec = self.engine.spec
        if spec.greedy_io is None:
            self.skipTest("requires adaptive scheduled graphs and at least three drafts")
        self.assertIn(('mtp-greedy', 1, 3), self.engine.runner.graphs)
        with patch.object(spec, '_replay_greedy', wraps=spec._replay_greedy) as replay:
            self.compare(1, False, presence=spec.state.graph_presence)
            self.assertTrue(replay.called)

    def test_full_proposal_graph(self):
        # Prompt lookup can extend verification beyond the native draft depth.
        spec = self.engine.spec
        width = spec._native_limit(self.k) + 1
        for count in (1, 2, 3, 4):
            self.assertIn(spec.graph_key(count, width), set(self.engine.runner.graphs))
        for count in (1, 2, 4):
            for prefix in (False, True):
                with self.subTest(batch=count, prefix=prefix):
                    self.compare(count, prefix)
        self.compare(2, True, sampling=True)

    def test_adaptive_enters_full_width_for_sampled_requests(self):
        if not self.adaptive:
            self.skipTest('set SNOWLLM_TEST_MTP_ADAPTIVE=1')
        self.compare(2, True, sampling=True, force_depth=True)

    def test_adaptive_restarts_from_a_single_verify_row(self):
        if not self.adaptive:
            self.skipTest('set SNOWLLM_TEST_MTP_ADAPTIVE=1')
        engine = self.engine
        ids = self.prompts[0]
        with patch.object(engine, 'max_model_len', len(ids) + 8):
            request = engine.add(ids, SamplingParams(temperature=0, max_new_tokens=8))
            self.assertEqual(engine.step(), 'prefill')
            request.drafts.clear()
            with patch.object(engine.spec, 'verify_step', wraps=engine.spec.verify_step) as verify:
                engine.run()
            self.assertEqual(verify.call_args_list[0].args[1], 1)
            self.assertTrue(any(call.args[1] > 1 for call in verify.call_args_list))
        self.assertTrue(request.done)

    def test_missing_graph_falls_back(self):
        graphs = {key: value for key, value in self.engine.runner.graphs.items()
                  if key[0] not in ('mtp-proposals', 'mtp-greedy')}
        with patch.object(self.engine.runner, 'graphs', graphs):
            self.compare(1, False, graph_available=False)

    def test_selected_draft_matches_full_rows(self):
        engine = self.engine
        spec = engine.spec

        draft = engine.runner.mtp_draft

        def run(count, *, select_first):
            while engine.cache.evict():
                pass
            spec.accept_hist = []
            selected_states = []
            requests = [engine.add(ids, SamplingParams(temperature=0, max_new_tokens=32))
                        for ids in self.prompts[:count]]

            def record(source, ids, batch):
                rows = batch.last_row
                if batch.is_prefill or rows is None:
                    return draft(source, ids, batch)
                mlp = engine.runner.model.mtp.layer.mlp
                with patch.object(mlp, 'forward', wraps=mlp.forward) as forward:
                    logits, hidden = draft(source, ids, batch if select_first else replace(batch, last_row=None))
                if ops.geometry_id() == GEO_QWEN4_35B_A3B:
                    expected = rows.numel() if select_first else batch.num_tokens
                    self.assertEqual([call.args[1].shape[0] for call in forward.call_args_list], [expected])
                if not select_first:
                    logits = ops.gather_rows(logits, rows)
                    hidden = ops.gather_rows(hidden, rows, out=engine.runner.mtp_h[:len(rows)])
                if batch.tokens_per_req > 2:
                    selected_states.append(self.digest(hidden))
                return logits, hidden

            with patch.object(engine.runner, 'mtp_draft', record):
                engine.run()
            self.assertTrue(selected_states)
            return [r.out for r in requests], list(spec.accept_hist), selected_states

        with patch.object(spec, 'use_graphs', False):
            for count in (1, 2, 4):
                with self.subTest(batch=count):
                    self.assertEqual(run(count, select_first=False), run(count, select_first=True))


if __name__ == '__main__':
    unittest.main()
