# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from snowllm import ops
from snowllm.engine import Engine
from snowllm.engine.dflash_sampling import DFlashSampling
from snowllm.engine.dspark_decode import DSparkDecoder
from snowllm.engine.qwen4exp_spec import Qwen4ExpSpecDecoder
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.sampler import Sampler
from snowllm.engine.spec_decode import DFlashDecoder, SpecDecoder, spec_capture_shapes

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit')


class SpecTerminalTests(unittest.TestCase):
    @tags('hip_shim')
    def test_batched_spec_graph_depth(self):
        from snowllm.engine.gemma4_spec import Gemma4SpecDecoder
        from snowllm.engine.glm5_next_spec import Glm5NextSpecDecoder

        for kind in (SpecDecoder, Glm5NextSpecDecoder, Gemma4SpecDecoder, Qwen4ExpSpecDecoder,
                     DFlashDecoder, DSparkDecoder):
            decoder = object.__new__(kind)
            decoder.adaptive = True
            if isinstance(decoder, SpecDecoder):
                decoder.num_spec = 31
            elif isinstance(decoder, DFlashDecoder):
                decoder.uniform_verification = True
                decoder.width = 32
            else:
                decoder.block = 31
            with self.subTest(kind=kind.__name__):
                shapes = spec_capture_shapes(decoder, 4)
                for batch in range(1, 5):
                    widths = {s.T for s in shapes if s.B == batch}
                    self.assertEqual(widths, set(range(1, 33 if batch == 1 else 9)))
                self.assertTrue(any(s.B == 4 and s.T == 32 for s in decoder.decode_shapes(4)))

        decoder = object.__new__(SpecDecoder)
        decoder.adaptive = False
        for depth in (7, 8, 31):
            decoder.num_spec = depth
            self.assertEqual([s.T for s in spec_capture_shapes(decoder, 2)],
                             [depth + 1, depth + 1 if depth <= 7 else 1])
            self.assertEqual(decoder.verify_rows(2), depth + 1)

    @tags('hip_shim')
    def test_draft_capture_depth_counts_only_proposed_tokens(self):
        decoder = object.__new__(DFlashDecoder)
        decoder.runner = SimpleNamespace(max_num_seqs=2)
        decoder.geo = SimpleNamespace(inkling=False)
        decoder.dspark, decoder.block, decoder.block_history = False, 16, {}
        shapes = list(decoder._draft_shapes(capture=True))
        self.assertIn((1, False, 16), shapes)
        self.assertEqual({w for b, _, w in shapes if b == 2}, set(range(2, 9)))
        self.assertIn((2, False, 16), decoder._draft_shapes())

        decoder.dspark, decoder.block_history = True, None
        for depth in (7, 8):
            decoder.block = depth
            shapes = list(decoder._draft_shapes(capture=True))
            self.assertIn((1, False, depth), shapes)
            self.assertEqual((2, False, depth) in shapes, depth == 7)
            self.assertIn((2, False, depth), decoder._draft_shapes())

    @tags('hip_shim')
    def test_qwen_state_only_mtp_skips_vocab_projection(self):
        from snowllm.engine.qwen_runner import QwenRunner

        runner = Mock()
        runner.model.mtp = SimpleNamespace(shortlist_head=None, shortlist_q2=None)
        head, state = runner._draft_hidden.return_value = (object(), object())
        for need, tracing in ((False, None), (True, None), (False, object())):
            with self.subTest(need=need, tracing=tracing is not None):
                runner.reset_mock()
                ctx = SimpleNamespace(batch=SimpleNamespace(need_logits=need, greedy_draft=True))
                hidden, ids = object(), object()
                with patch.object(ops, 'tracing', return_value=tracing):
                    logits, updated = QwenRunner._execute_draft(runner, ctx, hidden, ids)
                runner._draft_hidden.assert_called_once_with(ctx, hidden, ids)
                self.assertIs(updated, state)
                if need or tracing is not None:
                    runner.model.lm_head.assert_called_once_with(head, runner.draft_logits)
                    self.assertIs(logits, runner.model.lm_head.return_value)
                else:
                    runner.model.lm_head.assert_not_called()
                    self.assertIsNone(logits)

    @tags('hip_shim')
    def test_sampled_qwen_draft_uses_full_head_even_with_q2(self):
        from snowllm.engine.qwen_runner import QwenRunner

        runner = Mock()
        runner.model.mtp = SimpleNamespace(shortlist_head=None, shortlist_q2=object())
        head, state = runner._draft_hidden.return_value = (object(), object())
        ctx = SimpleNamespace(batch=SimpleNamespace(need_logits=True, greedy_draft=False))
        with patch.object(ops, 'mtp_head_q2') as screen:
            logits, updated = QwenRunner._execute_draft(runner, ctx, object(), object())
        screen.assert_not_called()
        runner.model.lm_head.assert_called_once_with(head, runner.draft_logits)
        self.assertIs(logits, runner.model.lm_head.return_value)
        self.assertIs(updated, state)

    def test_plain_decode_fallback_writes_shifted_mtp_cache_for_surviving_request(self):
        from snowllm.engine.block_manager import Staging, StateSlots, TableMirror
        from snowllm.engine.glm5_next_spec import Glm5NextSpecDecoder

        for cls in (SpecDecoder, Qwen4ExpSpecDecoder, Glm5NextSpecDecoder):
            with self.subTest(decoder=cls.__name__):
                engine = Engine.__new__(Engine)
                engine.max_model_len = 8
                engine.mtp_adaptive = False
                engine.dflash = None
                engine.slots = StateSlots(2, 3, 6)
                engine.stage, engine.tables = Staging(), TableMirror(2, 2)
                runner = engine.runner = SimpleNamespace(
                    block_size=4, prev_context=0, max_num_seqs=2, max_prefill_tokens=8,
                    dummy_slot=6, geo=SimpleNamespace(hidden=16), model=Mock())
                runner.gather_hidden = lambda hidden, rows: hidden[rows]
                engine.sampler = Sampler((), seed=31)
                engine.sampler.reserve(2, 16)
                engine.spec = cls(runner, engine.sampler, engine.slots, engine.tables, engine.stage, num_spec=2)
                near = Request([1] * 6, SamplingParams(max_new_tokens=2, temperature=0),
                               out=[2], blocks=[2, 3], num_prefilled=6)
                live = Request([1, 2], SamplingParams(max_new_tokens=5, temperature=0),
                               out=[3], blocks=[1], num_prefilled=2)
                for r in (near, live):
                    engine.slots.take(r)
                engine.running = [near, live]
                engine._decodable_batch = lambda rows: list(engine.running)
                engine._retire_finished = lambda: engine.running.remove(near)
                cache = torch.full((16, 2), -1, device="cuda", dtype=torch.long)

                def forward(b):
                    runner.last_hidden = b.input_ids.clone()
                    return torch.nn.functional.one_hot(b.input_ids + 1, 16).float()

                def mtp(hidden, next_ids, b):
                    cache[b.slot_mapping.long()] = torch.stack((hidden, next_ids), dim=1)
                    if cls is Glm5NextSpecDecoder:
                        self.assertEqual(b.positions[0].tolist(), [2])
                        self.assertEqual(b.state_indices.tolist(), [live.slot])
                    else:
                        self.assertEqual(b.positions[0].tolist(), [6, 2])
                        self.assertEqual(b.state_indices.tolist(), [near.state_head, live.state_head])

                runner.forward, runner.mtp_draft = forward, mtp
                self.assertEqual(engine._decode_or_verify(2), (2, 2))
                self.assertEqual(engine.running, [live])
                self.assertEqual(live.out, [3, 4])
                self.assertEqual(cache[6].tolist(), [3, 4])

    def test_single_row_dflash_uses_committed_recurrent_state(self):
        from snowllm.engine.block_manager import Staging, StateSlots, TableMirror

        decoder = DFlashDecoder.__new__(DFlashDecoder)
        decoder.adaptive = decoder.uniform_verification = False
        decoder.block = decoder.width = 1
        decoder.verify_hist = [0]
        decoder.runner = Mock(block_size=4, prev_context=0, roll_forward=True, plan_query_tiles=False)
        decoder.sampler = Sampler((), seed=7)
        decoder.sampler.reserve(1, 16)
        decoder.sampling = None
        decoder.propose = Mock()
        decoder.stage, decoder.tables = Staging(), TableMirror(1, 1)
        decoder.slots = StateSlots(1, 1, 1)
        req = Request([1], SamplingParams(temperature=0), out=[2], blocks=[0])
        decoder.slots.take(req)
        decoder.runner.forward.return_value = torch.arange(16, device="cuda").float().view(1, -1)
        decoder.verify_step([req], 1)
        batch = decoder.runner.forward.call_args.args[0]
        self.assertFalse(batch.roll_forward)
        self.assertFalse(batch.chunk_decode)
        self.assertIsNone(batch.num_accepted)
        decoder.runner.linear_advance.assert_not_called()
        self.assertEqual(req.out, [2, 15])

    def test_dflash_verification_width_is_shared_and_uses_prior_acceptance(self):
        decoder = object.__new__(DFlashDecoder)
        decoder.width, decoder.short_width = 4, 3
        a, b = (Request([1], SamplingParams(max_new_tokens=32)) for _ in range(2))
        decoder.prefix_feedback = {a: 4, b: 3}
        self.assertEqual(decoder.step_rows(2), (3, 4))
        self.assertEqual(decoder.select_verify_rows([a, b]), 4)
        self.assertEqual(decoder.select_verify_rows([a]), 3)
        b.params.max_new_tokens = 3
        self.assertEqual(decoder.select_verify_rows([a, b]), 3)
        decoder.width = 8
        decoder.prefix_feedback[a] = 2
        self.assertEqual(decoder.select_verify_rows([a]), 3)
        decoder.prefix_feedback[a] = 0
        self.assertEqual(decoder.select_verify_rows([a]), 8)
        decoder.prefix_feedback = None
        self.assertEqual(decoder.step_rows(2), (8,))

    def test_dynamic_dflash_drafts_at_selected_width_and_verifies_common_prefix(self):
        decoder = object.__new__(DFlashDecoder)
        decoder.block = decoder.width = 8
        a, b = (Request([1], SamplingParams(max_new_tokens=32)) for _ in range(2))
        decoder.block_history = {}
        self.assertEqual(decoder.step_rows(2), tuple(range(1, 9)))
        self.assertEqual(decoder._next_block([a]), 3)
        for depth in range(2, 7):
            decoder.block_history[a] = [(depth, depth)] * 8
            self.assertEqual(decoder._next_block([a]), depth + 2)
        decoder.block_history[a] = [(7, 0)] * 8
        self.assertEqual(decoder._next_block([a]), 2)
        decoder.block_history[a] = [(7, 7)] * 8
        b.params.max_new_tokens = 5
        decoder.runner = Mock(n_draft_replays=0)
        decoder._draft_table = decoder._stage_rows = decoder._proposals = Mock()
        decoder.geo = Mock(inkling=False)
        graph = Mock()
        decoder.graphs = {(2, False, 5): graph}
        decoder._ctx_dev = Mock()
        for adaptive in (False, True):
            decoder.adaptive = adaptive
            graph.replay.side_effect = lambda: self.assertEqual(decoder._ctx_dev.call_count, int(adaptive))
            decoder.propose([a, b], [4, 1])
        decoder._ctx_dev.assert_called_once_with(2)
        self.assertEqual(graph.replay.call_count, 2)
        decoder._proposals.assert_called_with([a, b], 5)
        a.drafts, b.drafts = [1]*7, [2]*4
        self.assertEqual(decoder.select_verify_rows([a]), 8)
        self.assertEqual(decoder.select_verify_rows([a, b]), 5)
        b.drafts.clear()
        self.assertEqual(decoder.select_verify_rows([a, b]), 1)

    def test_flash_next_dspark_truncates_proposals_and_keeps_snapshot_per_row(self):
        decoder = object.__new__(DFlashDecoder)
        decoder.uniform_verification = decoder.adaptive = True
        decoder.width, decoder.block = 5, 4
        decoder.verify_hist = [0] * decoder.width
        a, b = (Request([4, 8], SamplingParams(), out=[12], blocks=[0],
                        drafts=drafts, slot=i) for i, drafts in enumerate(([13], [23, 24, 25])))
        decoder.scheduler = Mock()
        decoder.scheduler.choose.return_value = [1, 3]
        decoder.costs, decoder.confidence = {2: object()}, {a: [.9], b: [.9]*3}
        lengths = decoder.select_lengths([a, b], 64)
        self.assertEqual(lengths, [2, 2])
        self.assertTrue(all(not shape.lengths for shape in decoder.decode_shapes(2)))
        decoder.runner = Mock(block_size=16, prev_context=2, roll_forward=False,
                              plan_query_tiles=False, taps=torch.arange(10))
        decoder.slots = Mock()
        decoder.slots.name.side_effect = lambda r, n: [r.slot*5+j for j in range(n)]
        decoder.tables = Mock()
        decoder.stage = lambda a, b: [torch.tensor(v, dtype=torch.int64) for v in (*a, *b)]
        decoder.sampling = None
        decoder.sampler = object.__new__(Sampler)
        decoder.sampler.stop_token_ids = set()
        decoder.sampler.sample = Mock(return_value=torch.tensor([13, 30, 77, 80]))
        decoder.propose = Mock()
        decoder.d_accept = torch.empty(2, dtype=torch.int64)
        with patch.object(ops, 'spec_accept', side_effect=lambda *a, out: out.copy_(torch.tensor([2, 1]))):
            decoder.verify_step([a, b], lengths)
        batch, = decoder.runner.forward.call_args.args
        self.assertEqual(batch.host_ids, [12, 13, 12, 23])
        self.assertEqual(batch.prev_ids, [[4, 8], [8, 12], [4, 8], [8, 12]])
        self.assertEqual(batch.host_cu_seqlens, [0, 2, 4])
        self.assertEqual(batch.state_indices.tolist(), [0, 1, 5, 6])
        self.assertEqual((a.state_head, b.state_head), (1, 5))
        self.assertEqual(decoder.runner.taps[5].item(), 2)
        decoder.propose.assert_called_once_with([a, b], [2, 1])

    def test_target_commit_controls_next_mtp_graph(self):
        # The target may stop at an accepted draft, a correction, or a bonus token.
        cases = [
            ([8, 9, 10], [8, 9], 8, {9}, (), None, 3, [8, 9], 'stop', False),
            ([8, 7, 10], [8, 9], 8, set(), (7,), 8, 2, [8, 7], 'stop', False),
            ([8, 9, 7], [8, 9], 8, {7}, (), 1, 3, [8, 9, 7], 'stop', False),
            ([8, 9, 7], [8, 9], 8, {7}, (), None, 3, [8, 9, 7], 'stop', True),
            ([8, 9, 10], [8, 9], 3, set(), (), None, 3, [8, 9], 'length', False),
            ([6, 9, 10], [8, 9], 3, {9}, (), None, 1, [6], None, True),
            ([8, 9, 10], [8, 9], 8, set(), (), None, 3, [8, 9, 10], None, True),
        ]
        for tokens, drafts, cap, eos, stops, closing, accepted, output, reason, propose in cases:
            for kind, limit in ((SpecDecoder, None), (Qwen4ExpSpecDecoder, None), (Qwen4ExpSpecDecoder, 2)):
                with self.subTest(kind=kind, tokens=tokens, cap=cap, eos=eos, stops=stops):
                    decoder = object.__new__(kind)
                    decoder.runner = Mock(block_size=16, prev_context=0)
                    decoder.slots = Mock()
                    decoder.slots.name.return_value = [12, 13, 14]
                    def prepare(b):
                        self.assertTrue(b.verify)
                        if kind is Qwen4ExpSpecDecoder:
                            b.linear_table = decoder.runner.linear_table
                    decoder.runner.forward.side_effect = prepare
                    decoder.tables = Mock()
                    decoder.messages = Mock()
                    decoder.messages.q_plan.return_value = (1, None)
                    decoder.stage = lambda groups, others: [torch.tensor(row) for row in (*groups, *others)]
                    decoder.sampler = object.__new__(Sampler)
                    decoder.sampler.stop_token_ids = eos
                    reads = []
                    target = Mock()
                    def read_target():
                        reads.append(decoder.propose_first.call_count)
                        return [tokens]
                    target.tolist.side_effect = read_target
                    decoder.sampler.sample = Mock()
                    decoder.sampler.sample.return_value.view.return_value = target
                    decoder.d_drafts = torch.empty(1, 2, dtype=torch.int64)
                    decoder.d_c, decoder.d_pd, decoder.d_accept = torch.zeros(3, 1, dtype=torch.int64)
                    decoder.d_tokens = torch.empty(3, dtype=torch.int64)
                    decoder.propose_first = Mock(side_effect=lambda *args: decoder.d_drafts.fill_(6))
                    decoder.accept_hist = []
                    decoder.verify_hist = [0] * 3
                    decoder.tool_states, decoder.lookups = {}, None
                    decoder.adaptive = Mock()
                    decoder.adaptive.select.return_value = 2
                    req = Request([0], SamplingParams(max_new_tokens=cap, stop_token_ids=stops),
                                  out=[1], blocks=[0], drafts=drafts.copy())
                    if closing is not None:
                        req.tool_draft = Mock(closing=closing)
                    with (patch.object(ops, 'copy_rows', lambda dest, src: dest.copy_(src)),
                          patch.object(ops, 'linear_commit') as commit,
                          patch.object(ops, 'spec_accept', side_effect=lambda *a, out: out.fill_(accepted))):
                        SpecDecoder.verify_step(decoder, [req], 3, limit)
                    if kind is Qwen4ExpSpecDecoder:
                        commit.assert_called_once()
                        table, slots, kept, width = commit.call_args.args
                        self.assertIs(table, decoder.runner.linear_table)
                        self.assertEqual((slots.tolist(), kept.tolist(), width), ([12, 13, 14], [len(output)], 3))
                        self.assertTrue(commit.call_args.kwargs['per_token'])
                    else:
                        commit.assert_not_called()
                    self.assertEqual((req.out, req.n_accepted, req.state_head, req.finish_reason),
                                     ([1] + output, len(output), 11 + len(output), reason))
                    self.assertEqual(decoder.accept_hist[accepted - 1], 1)
                    self.assertEqual(decoder.propose_first.call_count, int(propose))
                    hinted = (cap <= 4 or closing is not None or any(t in eos or t in stops for t in drafts))
                    self.assertEqual(reads, [0 if hinted else 1])
                    self.assertEqual(req.drafts, [6, 6] if reason is None else [])
                    if kind is Qwen4ExpSpecDecoder:
                        self.assertEqual(decoder.verify_hist[2], 1)
                    if limit:
                        decoder.adaptive.observe.assert_called_once_with([req], 2, [accepted])

    def test_ragged_verification_counts_offered_drafts_per_request(self):
        from snowllm import _capi
        from snowllm.engine.async_engine import AsyncEngine
        from snowllm.engine.block_manager import Staging, StateSlots, TableMirror

        _capi.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        decoder = DSparkDecoder.__new__(DSparkDecoder)
        decoder.block = 3
        decoder.init_adaptive(True, 0, True)
        decoder.stage, decoder.tables = Staging(), TableMirror(2, 1)
        decoder.slots = StateSlots(2, 1, 2)
        decoder.sampler = Sampler((), seed=7)
        decoder.sampler.reserve(6, 16)
        requests = [Request([1], SamplingParams(temperature=0), out=[2], blocks=[i],
                            drafts=drafts) for i, drafts in enumerate(([3], [5, 6, 7]))]
        for req in requests:
            decoder.slots.take(req)
        target = torch.tensor([3, 4, 5, 9, 8, 8], device="cuda")
        decoder.runner = SimpleNamespace(block_size=16, roll_forward=False,
                                         forward=lambda b: torch.nn.functional.one_hot(target, 16).float())
        _, kept = decoder.verify_prefixes(requests, [2, 4])
        self.assertEqual(kept, [2, 2])
        with patch("builtins.print") as log:
            AsyncEngine._accept_line(SimpleNamespace(engine=SimpleNamespace(spec=decoder)))
        self.assertIn("accepted 2/4 drafts (50.0%)", log.call_args.args[0])

    def test_uncalibrated_dspark_batch_uses_target_decode(self):
        engine = Engine.__new__(Engine)
        engine.mtp_adaptive = False
        engine.spec = object.__new__(DSparkDecoder)
        engine.spec.adaptive, engine.spec.costs = True, {1: object()}
        engine._decode, engine._retire_finished = Mock(return_value=2), Mock()
        self.assertEqual(engine._decode_or_verify(2), (2, 2))
        engine._decode.assert_called_once_with()
        engine._retire_finished.assert_called_once_with()

    def test_confidence_cutoff_verifies_only_retained_drafts(self):
        from snowllm import _capi
        from snowllm.engine.block_manager import Staging, StateSlots, TableMirror

        _capi.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        for kind in (DFlashDecoder, DSparkDecoder):
            with self.subTest(decoder=kind.__name__):
                engine = Engine.__new__(Engine)
                engine.max_model_len = 32
                engine.mtp_adaptive = engine._adaptive_sources = False
                engine.mtp_prompt_lookup = engine.mtp_tool_draft = False
                decoder = engine.spec = engine.dflash = object.__new__(kind)
                decoder.p_min, decoder.block, decoder.width = .5, 3, 4
                decoder.init_adaptive(False, decoder.p_min, True)
                decoder.runner = engine.runner = Mock(block_size=16, prev_context=0, roll_forward=kind is DFlashDecoder)
                decoder.stage, decoder.tables = Staging(), TableMirror(2, 1)
                decoder.context_stage = Staging()
                decoder.slots = StateSlots(2, 1, 2)
                decoder.sampler = Sampler((), seed=7)
                decoder.sampler.reserve(8, 16)
                decoder.propose = decoder._propose_prefixes = Mock()
                requests = engine.running = [
                    Request([1], SamplingParams(temperature=0), out=[t], blocks=[i], num_prefilled=1)
                    for i, t in enumerate((3, 5))]
                for r in requests:
                    decoder.slots.take(r)
                decoder._store_proposals(requests, [[3]*3, [5]*3], [[.4]*3, [.9, .9, .4]])
                self.assertEqual([r.drafts for r in requests], [[], [5, 5]])
                engine._decodable_batch = lambda rows: requests
                engine._retire_finished = Mock()
                decoder.runner.forward.side_effect = lambda b: torch.nn.functional.one_hot(b.input_ids, 16).float()
                self.assertEqual(engine._decode_or_verify(2), (4, 2))
                batch = decoder.runner.forward.call_args.args[0]
                self.assertEqual(batch.host_cu_seqlens, [0, 1, 4])
                self.assertEqual([r.out for r in requests], [[3, 3], [5]*4])
                self.assertEqual(decoder.verify_hist, [1, 0, 1, 0])

    def test_native_adaptive_depth_uses_accepted_rows_and_context_limit(self):
        from snowllm.engine.glm5_next_spec import Glm5NextSpecDecoder
        for cls in (SpecDecoder, Glm5NextSpecDecoder):
            decoder = object.__new__(cls)
            decoder.adaptive, decoder.num_spec = True, 4
            decoder.verify_hist = [0] * 5
            decoder.propose_first = Mock()
            self.assertEqual(decoder.step_rows(2), (1, 2, 3, 4, 5))
            for k, kept, cap, expected in ((1, [2, 2], 4, 2), (2, [3, 1], 4, 1),
                                           (2, [3, 3], 2, 2), (1, [2, 2], 0, 0)):
                tokens = torch.zeros(2, k + 1, dtype=torch.int64)
                depth, actual = decoder._propose_verified([None, None], None, None, 0, k,
                    tokens, torch.tensor(kept), None, None, cap)
                self.assertEqual((depth, actual), (expected, kept))
                self.assertEqual(decoder.propose_first.call_args.args[4], expected)
            self.assertEqual(decoder.verify_hist, [0, 4, 4, 0, 0])

    def test_ragged_draft_uses_live_taps_and_compact_block_table(self):
        for kind in (DFlashDecoder, DSparkDecoder):
            decoder = object.__new__(kind)
            batch = [Request([0] * 5, SamplingParams(), out=[1, 2], done=done)
                     for done in (True, False, True, False)]
            decoder._draft_table = Mock(return_value='table')
            decoder._write_ctx = Mock()
            decoder._draft_blocks = decoder._block = Mock()
            propose = decoder._propose_prefixes if kind is DFlashDecoder else decoder.propose
            propose(batch, [1, 2, 1, 1], [3, 3, 2, 1])
            live = [batch[1], batch[3]]
            decoder._draft_table.assert_called_once_with(live)
            decoder._write_ctx.assert_called_once_with([3, 4, 8], [0, 0, 1], [4, 5, 5], [4, 5, 5], 'table')
            if kind is DFlashDecoder:
                decoder._draft_blocks.assert_called_once_with(live)
            else:
                decoder._block.assert_called_once_with(live, 'table')
            decoder._draft_blocks.reset_mock()
            for r in live:
                r.done = True
            propose(batch, [1] * 4, [1] * 4)
            decoder._draft_blocks.assert_not_called()
            self.assertEqual(decoder._draft_table.call_count, 1)

    def test_final_dflash2_skips_forward_and_preserves_generator_position(self):
        decoder = object.__new__(DFlashDecoder)
        decoder.sampling = object.__new__(DFlashSampling)
        decoder.sampling.uniform = torch.empty(2, 3)
        decoder.sampling.sampler = Mock(rng=torch.Generator())
        ref = torch.Generator()
        batch = [Request([1], SamplingParams(temperature=t), done=True) for t in (0, .7)]
        decoder.propose(batch, [1, 2])
        torch.rand(2, 3, generator=ref)
        self.assertTrue(decoder.sampling.sampler.rng.get_state().equal(ref.get_state()))
        batch[1].params.temperature = 0
        decoder.propose(batch, [1, 2])
        self.assertTrue(decoder.sampling.sampler.rng.get_state().equal(ref.get_state()))

    def test_mixed_fixed_dflash_keeps_graph_shape_and_only_publishes_live_drafts(self):
        decoder = object.__new__(DFlashDecoder)
        decoder.adaptive = False
        decoder._draft_table = Mock()
        decoder._stage_rows = Mock()
        decoder.runner = Mock(n_draft_replays=0)
        graph = Mock()
        decoder.geo = Mock(inkling=False)
        decoder.block = 2
        decoder.graphs = {(2, False, 2): graph}
        decoder._proposals = lambda batch, short: decoder._store_proposals(batch, [[10], [20]], None)
        done, live = (Request([1], SamplingParams(), done=finished) for finished in (True, False))
        decoder.propose([done, live], [1, 2])
        graph.replay.assert_called_once()
        self.assertEqual((done.drafts, live.drafts), ([], [20]))

    def test_terminal_prefill_writes_shared_draft_pages_before_publication(self):
        for cache_on in (False, True):
            engine = object.__new__(Engine)
            req = Request([1, 2], SamplingParams(max_new_tokens=1))
            engine.running = [req]
            engine.cache = Mock() if cache_on else None
            if cache_on:
                engine.cache.store.marks.return_value = [2]
                engine.cache.pages.align = 2
                engine.cache.reserve.side_effect = [[0], []]
            engine.dflash = Mock()
            engine._reserve_draft = Mock(return_value=True)
            engine._system_cache_end = Mock(return_value=0)
            engine._prefill_ends = Mock(return_value=(2, 2))
            engine._prefill = Mock(return_value=Mock(need_logits=True, input_ids=torch.tensor([1, 2])))
            engine.runner = Mock()
            engine.slots = Mock()
            engine.slots.name.return_value = [0]
            engine._retire_finished = Mock()
            engine.sampler = object.__new__(Sampler)
            engine.sampler.stop_token_ids = set()
            engine.sampler.emit = lambda _, rows: engine.sampler.append(rows[0], 3)
            if cache_on:
                engine.cache.store.took.side_effect = lambda *args: engine.dflash.after_prefill.assert_called_once_with(
                    req, 0, 2, 2, propose=False)
            engine._prefill_chunk(req)
            self.assertEqual(req.finish_reason, 'length')
            if cache_on:
                engine.cache.insert.assert_called_once()
            else:
                engine.dflash.after_prefill.assert_not_called()


if __name__ == '__main__':
    unittest.main()
