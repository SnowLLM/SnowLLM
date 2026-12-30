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

    @tags('gpu')
    def test_model_specific_query_maps_skip_scheduler_plan(self):
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
        from snowllm.models.glm5_next.runtime import GlmRuntime

        for runtime in (GlmRuntime(), DeepSeekRuntime()):
            runner = Runner.__new__(Runner)
            runner.runtime = runtime
            runner.plan_query_tiles = runtime.plan_query_tiles
            runner.max_num_seqs, runner.max_prefill_tokens, runner.T = 2, 16, 1
            runner.max_blocks_per_seq, runner.block_size = 4, 16
            runner.geo = SimpleNamespace(v41=False)
            runner.cache = Mock()
            runner.prev_context = 0
            runner.create_inputs()
            slots = SimpleNamespace(name=lambda r, _: [r.slot])
            requests = [Request(list(range(32)), SamplingParams(), blocks=[i, i+2], slot=i) for i in range(2)]
            with patch('snowllm.ops.attention_full.prefill_q_host_map', side_effect=AssertionError):
                b = runner.prefill_batch([(requests[0], 0, 5), (requests[1], 16, 23)], slots)
            self.assertIsNone(b.q_block_map)
            self.assertEqual(b.total_q_blocks, 0)
            self.assertEqual(b.cu_seqlens.tolist(), [0, 5, 12])
            self.assertEqual(b.seq_lens.tolist(), [5, 23])

    @tags('gpu')
    def test_decode_graph_reads_single_scheduler_buffer(self):
        from dataclasses import replace

        from snowllm import ops
        from snowllm.engine.block_manager import StateSlots
        from snowllm.engine.cache_resources import allocate_messages
        from snowllm.engine.forward_context import DecodeShape
        from snowllm.engine.graphs import GraphBlockTable
        from snowllm.engine.speculative.decoder import Decoder
        from snowllm.models.glm5_next.runtime import GlmRuntime

        for runtime, width, roll in ((PagedRuntime, 1, False), (PagedRuntime, 3, False),
                                     (PagedRuntime, 3, True), (GlmRuntime, 1, False)):
            with self.subTest(runtime=runtime, width=width, roll=roll):
                runner = object.__new__(Runner)
                runner.runtime = runtime()
                runner.num_spec = width - 1
                runner._init_graphs()
                runner._init_stats()
                runner.max_num_seqs, runner.max_prefill_tokens, runner.T = 2, 8, width
                runner.max_blocks_per_seq, runner.block_size = 4, 16
                runner.host_messages, runner.roll_forward = width == 1, roll
                runner.decode_rows, runner.plan_query_tiles = 2 * width, False
                runner.model = SimpleNamespace()
                allocate_messages(runner, None)
                tables, stage = runner.create_inputs()
                slots = StateSlots(2, width)
                decoder = Decoder(runner, None, slots, tables, stage)
                decoder.uniform_verification = False
                runner._try_capture = runner._capture
                runner._report = lambda: None
                outputs = {}

                def consume(b):
                    tensors = {name: getattr(b, name) for name in runner.runtime.GRAPH_FIELDS
                               if name != 'cu_seqlens' and isinstance(getattr(b, name), st.Tensor)}
                    if b.batch_size not in outputs:
                        outputs[b.batch_size] = {k: st.empty_like(v) for k, v in tensors.items()}
                    out = outputs[b.batch_size]
                    ops.copy_batch(list(out.values()), list(tensors.values()))
                    return out

                runner._forward_eager = consume
                shapes = [DecodeShape(n, width, width > 1) for n in (1, 2)]
                runner.capture(shapes, stage=stage)
                self.assertEqual(len(runner.graphs), 2)
                provider = stage if runner.host_messages else tables
                GraphBlockTable.bind(runner.graphs.values(), provider.updates)
                prompt_len = runner.block_size - 2 if width == 1 else 4
                requests = [Request([1] * (prompt_len + i), SamplingParams(),
                                    blocks=[i], slot=i, state_head=0, pos_delta=-i)
                            for i in range(2)]
                saved = tuple(st.empty(2, dtype=st.int64, device='cuda') for _ in range(2))
                for step, n in enumerate((1, 2, 1, 2)):
                    if width == 1 and step == 2:
                        requests.reverse()
                    for i, r in enumerate(requests):
                        r.out = [step + 2 + i] * (step + 1)
                        r.drafts = [11 + step + i] * (width - 1)
                        if r.num_cached == runner.block_size:
                            r.blocks.append(r.slot + 2)
                    save = (saved[0][:n], saved[1][:n]) if width > 1 and not roll else None
                    inputs = decoder._verification_batch(requests[:n], width, 1 if roll else width,
                                                        roll_forward=roll, save_positions=save)
                    b = inputs.batch
                    graph_inputs = runner.graphs[runner.runtime._graph_key(runner, b)].inputs
                    if width == 1:
                        self.assertIs(graph_inputs.scheduler_table, b.block_tables)
                        self.assertIsNone(graph_inputs.block_table)
                        self.assertNotEqual(b.block_tables.data_ptr(), runner.d_bt.data_ptr())
                    else:
                        self.assertIsNone(graph_inputs.scheduler_table)
                        self.assertIsNotNone(graph_inputs.block_table)
                    with (patch.object(ops, 'copy_batch', side_effect=AssertionError('input copy')),
                          patch('snowllm.engine.graphs.copy_message', side_effect=AssertionError('host copy')),
                          patch.object(st.cuda, 'memcpy', side_effect=AssertionError('HIP memcpy')),
                          patch.object(ops, 'copy_rows', side_effect=AssertionError('row copy'))):
                        values = runner.forward(b)
                    for i, r in enumerate(requests[:n]):
                        self.assertEqual(values['block_tables'][i, :len(r.blocks)].tolist(), r.blocks)
                    if save is not None:
                        verified = st.tensor([[r.drafts[0], -1 if i else r.drafts[1], 7]
                                              for i, r in enumerate(requests[:n])], dtype=st.int64, device='cuda')
                        accepted = ops.spec_accept(verified, inputs.drafts.view(n, width - 1))
                        self.assertEqual(accepted.tolist(), [3, 2][:n])
                        self.assertEqual(save[0].tolist(), [r.num_cached for r in requests[:n]])
                        self.assertEqual(save[1].tolist(), [0, -1][:n])
                        self.assertEqual(inputs.offsets.tolist(), list(range(0, n * width + 1, width)))
                    for name, v in values.items():
                        self.assertEqual(v.tolist(), getattr(b, name).tolist())
                        if name != 'block_tables':
                            target = graph_inputs.tensors[name]
                            self.assertEqual(target.data_ptr(), getattr(b, name).data_ptr())
                self.assertEqual(runner.n_graph_replays, 4)
                if width == 1:
                    original = b.block_tables.tolist()
                    external = st.full(b.block_tables.shape, 7, dtype=st.int32, device='cuda')
                    with self.assertRaisesRegex(ops.SnowLLMError, 'scheduler block table'):
                        graph_inputs.replay(Mock(), {'block_tables': external})
                    result = runner.forward(replace(b, block_tables=external))
                    self.assertEqual(result['block_tables'].tolist(), external.tolist())
                    self.assertEqual(runner.n_graph_replays, 4)
                    self.assertEqual(runner.forward(b)['block_tables'].tolist(), original)
                    self.assertEqual(runner.n_graph_replays, 5)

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
