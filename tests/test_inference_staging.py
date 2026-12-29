# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from _test_tags import tags
from snowllm import tensor as st
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.runner import Runner
from snowllm.engine.speculative.dflash import DFlashDecoder

TEST_TAGS = ('hip_shim', 'unit')


class InferenceStagingTests(unittest.TestCase):
    def test_deepseek_history_is_bound_only_during_forward(self):
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime

        for mapped in (False, True):
            runner = Runner.__new__(Runner)
            runner.runtime = DeepSeekRuntime()
            plan = Mock(messages=None)
            runner.cache = SimpleNamespace(plan=plan)
            messages = plan.create_inputs.return_value
            messages.reading.return_value = nullcontext()
            runner.inputs = Mock() if mapped else None
            if mapped:
                runner.inputs.reading.return_value = nullcontext()
            runner.runtime.reserve_inputs(runner, 16)
            plan.create_inputs.assert_called_once_with(16)
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                with runner.runtime.batch_scope(runner, None):
                    self.assertIs(plan.messages, messages)
                    raise RuntimeError('stop')
            self.assertIsNone(plan.messages)
            messages.reading.assert_called_once_with(reuse=True)
            if mapped:
                runner.inputs.reading.assert_called_once_with()

    def test_gemma_draft_fences_the_prefill_query_messages(self):
        from snowllm.models.gemma4.runtime import GemmaRuntime

        for mapped in (False, True):
            runner = Runner.__new__(Runner)
            runner.runtime = GemmaRuntime()
            runner.model = SimpleNamespace(kv_geometry={True: (1, 256)})
            runner.max_num_seqs, runner.max_prefill_tokens = 2, 16
            runner.inputs = Mock() if mapped else None
            with patch('snowllm.models.gemma4.runtime.HostArena') as host, \
                 patch('snowllm.models.gemma4.runtime.layout', return_value=(4,)):
                runner.runtime.reserve_inputs(runner, 16)
            messages = runner.inputs if mapped else host.return_value
            messages.reading.return_value = nullcontext()
            messages.reserve.assert_called_once_with(('gemma4_queries', 256), 10, st.int32)
            with runner._input_scope():
                pass
            messages.reading.assert_called_once_with()

    @tags('gpu')
    def test_checkpoint_indices_share_the_prefill_message(self):
        for mapped in (False, True):
            runner = Runner.__new__(Runner)
            runner.runtime = PagedRuntime()
            runner.host_messages = mapped
            runner.max_num_seqs, runner.max_prefill_tokens, runner.T = 1, 16, 1
            runner.max_blocks_per_seq, runner.block_size = 4, 16
            runner.prev_context, runner.plan_query_tiles = 0, False
            runner.create_inputs()
            slots = SimpleNamespace(name=lambda *_: [0])
            request = Request(list(range(32)), SamplingParams(), blocks=[0, 1])
            count = st.cuda.allocation_count()
            for n in (1, 16, 3):
                marks, indices = list(range(1, n+1)), list(reversed(range(n)))
                b = runner.prefill_batch([(request, 16, 16+n)], slots, checkpoints=(marks, indices))
                self.assertIs(b.ckpt_at.untyped_storage(), b.slot_mapping.untyped_storage())
                self.assertIs(b.ckpt_slots.untyped_storage(), b.slot_mapping.untyped_storage())
                self.assertEqual(b.slot_mapping.tolist(), list(range(16, 16+n)))
                self.assertEqual(b.ckpt_n, n)
                self.assertEqual(b.ckpt_at.tolist(), [marks])
                self.assertEqual(b.ckpt_slots.tolist(), [indices])
            self.assertEqual(st.cuda.allocation_count(), count)

    def test_verify_single_uniform_and_ragged_prefixes(self):
        decoder = DFlashDecoder.__new__(DFlashDecoder)
        decoder.accept_hist = []
        decoder.runner = SimpleNamespace(block_size=16, roll_forward=True, forward=lambda b: b)
        decoder.slots = SimpleNamespace(name=lambda *_: [0])
        decoder.tables = lambda blocks: None
        decoder.sampler = Mock()
        decoder.sampler.commit_for.return_value = None
        decoder.sampler.append.side_effect = lambda r, token: r.out.append(token)
        decoder.verify_hist = [0]*4

        def stage(i64s, i32s):
            self.assertEqual(len(i64s), 2)
            return [st.tensor(v) for v in (*i64s, *i32s)]

        decoder.stage = stage
        for lengths, expected in (([1], [1]), ([3, 3], [3, 1]), ([3, 2, 1], [3, 1, 1])):
            batch = [Request([5], SamplingParams(), out=[6], drafts=[7, 8], blocks=[0])
                     for _ in lengths]
            decoder.sampler.sample_list.return_value = [7, 8, 9, 1, 2, 3][:sum(lengths)]
            with patch('snowllm.engine.speculative.decoder.prefill_q_host_map', return_value=(1, [0, 0])):
                _, kept = decoder.verify_prefixes(batch, lengths)
            self.assertEqual(kept, expected)
            self.assertTrue(all(not r.drafts for r in batch))
            self.assertEqual(batch[0].out, [6, 7, 8, 9][:1+expected[0]])
            decoder._draft_table = Mock()
            decoder._write_ctx = Mock()
            decoder._write_prefixes(batch, kept, lengths)
            rows = decoder._write_ctx.call_args.args[0]
            self.assertEqual(rows, 1 if len(batch) == 1 else [0, 1, 2, 3, *([5] if len(batch) == 3 else [])])

    def test_only_context_free_graph_replays_after_prefill(self):
        for adaptive, captured in ((True, True), (True, False), (False, True)):
            decoder = DFlashDecoder.__new__(DFlashDecoder)
            decoder.runner = SimpleNamespace(n_draft_replays=0, n_draft_eager=0)
            decoder.geo = SimpleNamespace(inkling=False)
            decoder.adaptive, decoder.block = adaptive, 4
            graph = Mock()
            decoder.graphs = {(1, False, 4): graph} if captured else {}
            decoder._draft_table = Mock()
            decoder._write_ctx = Mock()
            decoder._stage_rows = Mock()
            decoder._blocks_dev = Mock()
            decoder._proposals = Mock()
            decoder.after_prefill(Request([1], SamplingParams()), 0, 1, 1, propose=True)
            decoder._write_ctx.assert_called_once()
            self.assertEqual(graph.replay.call_count, int(adaptive and captured))
            self.assertEqual(decoder._blocks_dev.call_count, int(not (adaptive and captured)))
            decoder._proposals.assert_called_once()
