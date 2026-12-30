# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import nullcontext
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

from snowllm import tensor as st

from snowllm import _capi, ops
from snowllm.engine.cache import CheckpointLayout, PageWindow
from snowllm.engine.cache_resources import allocate_messages
from snowllm.models.glm5_next.runtime import GlmRuntime
from snowllm.models.gemma4.runtime import GemmaRuntime
from snowllm.engine.forward_context import DecodeShape, with_forward_context
from snowllm.engine.graphs import CapturedGraph, capture_graph
from snowllm.engine.host_io import host_view
from snowllm.engine.inputs import synthetic_batch
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.runner import Runner
from snowllm.engine.speculative.mtp import MtpDecoder
from snowllm.models.glm5_next.layers import Projection
from snowllm.models.glm5_next.mtp import Glm5NextMTP
from snowllm.models.glm5_next.model import Glm5NextForConditionalGeneration
from snowllm.ops.attention_full import prefill_q_host_map

TEST_TAGS = ('gpu', 'unit', 'planner')


class EngineBufferTests(unittest.TestCase):
    def setUp(self):
        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)

    @staticmethod
    def _allocations():
        return st.cuda.allocation_count()

    def test_qsa_prefill_reuses_mapped_jobs_across_decode_replay(self):
        runner = object.__new__(Runner)
        runner.runtime = Qwen4ExpRuntime()
        runner.geo = SimpleNamespace(index_topk=512)
        attention = SimpleNamespace(cache_role='kv', indexer=object())
        runner.model = SimpleNamespace(layers=(), modules=lambda: (attention,), lm_head=SimpleNamespace())
        runner.max_num_seqs, runner.decode_rows, runner.max_prefill_tokens = 4, 20, 8192
        runner.T, runner.roll_forward, runner._variable_decode = 5, False, False
        runner.runtime.setup_resources(runner)
        self.addCleanup(runner.resources.close)
        resource = runner.resources.support[-1]
        resource.allocate()
        metadata = runner._qsa_metadata
        self.assertEqual(resource.bytes_for(), metadata.decode.nbytes)
        self.assertGreaterEqual(resource.host_bytes_for(), metadata.prefill.host.nbytes)
        base = metadata.prefill.device.data_ptr()
        self.assertEqual(host_view(metadata.prefill.device).data_ptr(), metadata.prefill.host.data_ptr())
        self.assertEqual(metadata.decode.numel(), 25)
        self.assertIsNone(host_view(metadata.decode))
        tokens = st.empty(20, dtype=st.int64, device='cuda')
        before = self._allocations()
        for lengths in ([8192], [1, 1, 1, 8189], [129, 200, 1, 63]):
            cu = list(accumulate(lengths, initial=0))
            seq = [n + 4096 * i for i, n in enumerate(lengths)]
            batch = SimpleNamespace(is_prefill=True, host_cu_seqlens=cu, host_seq_lens=seq)
            with patch.object(ops, 'copy_from_host', side_effect=AssertionError('QSA upload')), \
                 patch.object(st.cuda, 'memcpy', side_effect=AssertionError('QSA memcpy')):
                jobs = runner.runtime._qsa_jobs(runner, batch)
            self.assertEqual(sum(job[1] for job in jobs), sum(lengths))
            for at, n, req, first, offsets, end, count, qmap in jobs:
                self.assertEqual(first, at - cu[req] + seq[req] - lengths[req])
                self.assertEqual(offsets.tolist(), [0, n])
                self.assertEqual(end.item(), first + n)
                total, expected = prefill_q_host_map([n])
                self.assertEqual((count, qmap.tolist()), (total, list(expected)))
                self.assertEqual(qmap.untyped_storage().data_ptr(), base)
            for b, t in ((1, 1), (4, 5), (3, 2)):
                rows, offsets = runner.runtime._qsa_shape(runner, SimpleNamespace(batch_size=b, input_ids=tokens[:b*t]))
                self.assertEqual(rows.tolist(), [i for i in range(b) for _ in range(t)])
                self.assertEqual(offsets.tolist(), [i*t for i in range(b+1)])
                self.assertEqual(rows.data_ptr(), metadata.decode.data_ptr())
        self.assertEqual(self._allocations(), before)
        graph = st.cuda.CUDAGraph()
        with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
            rows, offsets = runner.runtime._qsa_shape(runner, SimpleNamespace(batch_size=4, input_ids=tokens))
        expected = [job[-1].tolist() for job in jobs]
        graph.replay()
        self.assertEqual(rows.tolist(), [i for i in range(4) for _ in range(5)])
        self.assertEqual(offsets.tolist(), [0, 5, 10, 15, 20])
        with patch.object(ops, 'qsa_job_plan', side_effect=AssertionError('duplicate plan')):
            self.assertIs(runner.runtime._qsa_jobs(runner, batch), jobs)
        self.assertEqual([job[-1].tolist() for job in jobs], expected)

    def test_qsa_prefill_fences_changes_to_offsets_and_history(self):
        rt = Qwen4ExpRuntime()
        model = SimpleNamespace(eps=1e-5, model=SimpleNamespace(inv_freq=None))
        runner = SimpleNamespace(
            geo=SimpleNamespace(index_topk=512, index_ratio=4), full_mods=[object()], model=model,
            max_num_seqs=2, decode_rows=4, ctx_cap=8192, ple_emb=st.empty(256, 0),
            ple_fresh=st.empty(2), arena=ops.Arena(), block_size=16, d_mscale=None,
            decode_plan=None, kv_int8=False, qsa_format=0, tap_at=None, taps=None)
        metadata = runner._qsa_metadata = rt._allocate_qsa_metadata(runner, 256)
        batch = synthetic_batch([128, 128], 16, is_prefill=True, host_seq_lens=[128, 256])
        with patch.object(rt, '_ple_layout', return_value=(False, 0, 0)):
            ctx = rt.context(runner, batch)
        first = ctx.qsa_lens

        @with_forward_context
        def fail(model, ctx):
            raise RuntimeError('injected failure')

        with patch.object(metadata.inputs.done, 'synchronize', wraps=metadata.inputs.done.synchronize) as wait:
            with patch.object(ctx, 'open'), self.assertRaisesRegex(RuntimeError, 'injected failure'):
                fail(None, ctx)
            self.assertTrue(metadata.inputs.pending)
            self.assertIs(rt._qsa_jobs(runner, batch), first)
            wait.assert_not_called()
            ctx.close()
            batch.host_seq_lens[1] += 32
            second = rt._qsa_jobs(runner, batch)
            self.assertEqual(second[-1][3], 160)
            wait.assert_called_once()
            ctx.close()
            batch.host_cu_seqlens[1] = 64
            third = rt._qsa_jobs(runner, batch)
            self.assertEqual(third[-1][3], 96)
            self.assertEqual(wait.call_count, 2)

    def test_checkpoint_window_shares_indices_across_layers(self):
        slabs = ops.Slabs()
        self.addCleanup(slabs.release)
        pages = st.arange(48, device='cuda', dtype=st.int32).view(2, 6, 4)
        snapshots = CheckpointLayout([PageWindow(t, 2, 16) for t in pages], slabs=slabs)
        self.assertEqual(slabs.committed(), 2 * st.int64.itemsize)
        data = snapshots.allocate(1, slabs, packed=True)[0]
        expected = pages[:, 2:4].tolist()
        before = self._allocations()
        self.assertTrue(snapshots.save(0, data, blocks=[0, 2, 3], position=48))
        snapshots.load(0, data, blocks=[0, 1, 4], position=48)
        self.assertEqual(self._allocations(), before)
        self.assertEqual(pages[:, 1].tolist(), [e[0] for e in expected])
        self.assertEqual(pages[:, 4].tolist(), [e[1] for e in expected])

    def test_graph_inputs_share_maximum_batch_storage(self):
        runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        runner.max_num_seqs, runner.max_blocks_per_seq = 4, 2
        runner.T, runner.decode_rows = 5, 20
        runner.num_spec, runner.num_taps = runner.T - 1, 0
        runner.roll_forward, runner.plan_query_tiles = False, True
        allocate_messages(runner, None)
        runner.runtime._pad_batch(runner, 1, 2)
        before = self._allocations()
        for b, t in ((4, 2), (1, 1), (3, 5)):
            batch = runner.runtime._pad_batch(runner, b, t)
            self.assertEqual(batch.positions.shape, (3, b*t))
            self.assertEqual(batch.positions.data_ptr(), runner.d_pos.data_ptr())
            if t > 1:
                self.assertEqual(batch.cu_seqlens.tolist(), [i*t for i in range(b+1)])
                self.assertEqual(batch.cu_seqlens.data_ptr(), runner.d_cu[t].data_ptr())
        self.assertEqual(self._allocations(), before)

    def _glm_runner(self, *, planned):
        ops.select_geometry(_capi.GEO_GLM53_FLASH)

        class PassThrough(st.nn.Module):
            def forward(self, ctx, x, sparse=None):
                if not ctx.plan_workspace:
                    ctx.workspace(2048)
                return x[:, :4096]

            def allocate(self, *args):
                pass

        runner = object.__new__(Runner)
        runner.runtime = GlmRuntime()
        model = runner.model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
        st.nn.Module.__init__(model)
        model.geo = runner.geo = SimpleNamespace(hidden=4096, hc_mult=4, vocab_size=32, index_ratio=4, eps=1e-6)
        model.layers = st.nn.ModuleList()
        model.embed = st.ones(32, 4096, dtype=st.bfloat16, device='cuda')
        model.output_norm = gamma = st.ones(4096, dtype=st.bfloat16, device='cuda')
        model.lm_head = Projection(32, 4096, st.ones(32, 4096, dtype=st.float32, device='cuda'))
        model.mtp = Glm5NextMTP(PassThrough(), PassThrough(), PassThrough(), *(gamma,)*5, runner.geo.eps)
        runner.plan_activations = planned
        runner.num_spec, runner.T, runner.slots_per_request, runner.max_num_seqs = 2, 3, 3, 2
        runner.ctx_cap, runner.max_prefill_tokens = 128, 8
        runner.max_blocks_per_seq, runner.block_size, runner._want_blocks = 8, 16, 8
        runner._init_stats()
        runner._setup_resources()
        self.addCleanup(runner.resources.close)
        runner.draft_workspace, runner._act = None, {}
        runner.resources.prepare(8)
        return runner

    def test_glm_graph_variants_reuse_reserved_messages(self):
        runner = object.__new__(Runner)
        runner.runtime = GlmRuntime()
        runner.max_num_seqs, runner.max_blocks_per_seq, runner.num_spec = 2, 32, 3
        runner.draft_graph_input = st.empty(8, 4, dtype=st.bfloat16, device='cuda')
        shapes = [DecodeShape(2, 4), DecodeShape(2, 1)]
        runner.runtime.reserve_graph_inputs(runner, shapes)
        count = self._allocations()
        with patch('snowllm.engine.host_io.pinned_tensor', side_effect=AssertionError('late allocation')):
            cases = [case for shape in shapes for case in runner._graph_cases(shape)]
        self.assertEqual(len({case.key for case in cases}), len(runner._graph_messages))
        self.assertEqual(self._allocations(), count)

    def test_glm_unplanned_target_and_mtp(self):
        runner = self._glm_runner(planned=False)
        budget = runner.act_bytes_for(8)
        runner.resources.allocate_pools(1, 0)
        self.assertEqual(runner.act_bytes, budget)
        self.assertGreaterEqual(runner.resources.ws.nbytes, 2048)
        self.assertEqual(runner.resources.future_workspace + runner.resources.ws.nbytes, budget)
        self.assertIsNone(runner.arena)
        self.assertIsNone(runner.hidden)
        batch = synthetic_batch([8], 8, is_prefill=True, last_row=[7], need_logits=True)
        target = runner._forward_eager(batch)
        draft, hidden = runner._draft_eager(runner.last_hidden, batch.input_ids, batch)
        self.assertEqual(target[0, 0].item(), 4096.)
        self.assertEqual(draft[0, 0].item(), 4096.)
        self.assertEqual(len(hidden), 1)

    def test_glm_target_and_mtp_logit_branches(self):
        runner = self._glm_runner(planned=True)
        runner._reserve_activations(8)
        arena = runner.arena
        outputs = (runner.hidden, runner.logits, runner.mtp_h, runner.draft_graph_input, runner.head_hidden)
        self.assertEqual(runner.act_bytes, runner.arena_bytes + sum(t.nbytes for t in outputs))
        for lengths, prefill, select in (([8], True, False), ([1, 4], True, True),
                                         ([1], True, False), ([1], False, False), ([3, 3], False, True)):
            batch = synthetic_batch(lengths, 8, is_prefill=prefill,
                                    last_row=[0]*len(lengths) if select else None)
            for batch.need_logits in (False, True):
                if batch.need_logits and not select and sum(lengths) > len(runner.logits):
                    with self.assertRaises(ops.SnowLLMError):
                        runner._forward_eager(batch)
                    continue
                before = self._allocations()
                target = runner._forward_eager(batch)
                draft, hidden = runner._draft_eager(runner.last_hidden, batch.input_ids, batch)
                self.assertEqual(self._allocations(), before)
                self.assertEqual(len(runner.last_hidden), sum(lengths))
                self.assertEqual(len(hidden), len(lengths) if select else sum(lengths))
                self.assertEqual(target.data_ptr(), (runner.logits if batch.need_logits else runner.hidden).data_ptr())
                self.assertEqual(draft is not None, batch.need_logits)
                if draft is not None:
                    self.assertEqual(draft[0, 0].item(), 4096.)
        self.assertFalse(arena.planner.missed)

        records = []
        for case in runner._graph_cases(SimpleNamespace(B=2, T=3)):
            if case.draft:
                self.assertEqual(case.inputs.tensors['draft_hidden'].data_ptr(), runner.draft_graph_input.data_ptr())
                case.run()
                graph = st.cuda.CUDAGraph()
                with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
                    logits, hidden = case.run()
                records.append((case.inputs, graph, logits, hidden))
        self.assertEqual({logits is None for _, _, logits, _ in records}, {True, False})
        for _, graph, logits, hidden in records:
            hidden.fill_(3.)
            runner.draft_graph_input.fill_(1.)
            graph.replay()
            self.assertEqual(hidden[0, 0].item(), 1.)
            if logits is not None:
                self.assertEqual(logits[0, 0].item(), 4096.)

    def test_mtp_chunk_boundary_uses_prompt_then_sampled_token(self):
        request = Request([1, 2, 3, 4], SamplingParams(), slot=1, pos_delta=5)
        for runtime in (PagedRuntime(), GlmRuntime(), Qwen4ExpRuntime(), GemmaRuntime()):
            with self.subTest(runtime=type(runtime).__name__):
                model = SimpleNamespace(mtp=SimpleNamespace(layer=SimpleNamespace(
                    attn=SimpleNamespace(indexer=None))))
                runner = SimpleNamespace(model=model, runtime=runtime, max_num_seqs=2, T=3,
                    max_prefill_tokens=4, dummy_slot=6, block_size=16, geo=SimpleNamespace(hidden=8),
                    last_hidden=st.zeros(1, 8, dtype=st.bfloat16, device='cuda'))
                runner.mtp_h = st.empty_like(runner.last_hidden)
                decoder = MtpDecoder(runner, None, None, None, None, num_spec=2)
                calls = []

                def draft(hidden, ids, b):
                    calls.append((ids.tolist(), b.need_logits, b.state_indices.tolist(),
                                  b.last_row.tolist() if b.last_row is not None else None))
                    return None, hidden

                runner.mtp_draft = draft
                b = synthetic_batch([2], 1, state_indices=[3], is_prefill=True, need_logits=False)
                decoder.propose_after_prefill(request, b, 0, 2, 2)
                b.need_logits = True
                decoder.propose_after_prefill(request, b, 2, 4, 2, sampled=9)
                if isinstance(runtime, GemmaRuntime):
                    self.assertEqual(calls, [([9], True, [3], None)])
                    self.assertEqual(decoder.anchor.positions.tolist(), [[9]] * 3)
                else:
                    state = ([1], [1]) if isinstance(runtime, GlmRuntime) else ([3], None)
                    self.assertEqual(calls, [([2, 3], False, *state), ([4, 9], True, *state)])
                self.assertEqual(b.state_indices.tolist(), [3])

    def test_mtp_proposals_use_the_accepted_rows_and_isolate_scratch(self):
        def tensor(values, dtype=st.int64):
            return st.tensor(values, device='cuda', dtype=dtype)

        tokens, accepted = tensor([[7, 8, 9], [10, 11, 12]]), tensor([2, 1])
        seq, cu = tensor([7, 7], st.int32), tensor([0, 3, 6], st.int32)
        states = tensor([3, 2, 1, 5, 4, 0], st.int32)
        pos = tensor([[4, 5, 6] * 2] * 3)
        table = tensor([[0], [1]], st.int32)
        requests = [SimpleNamespace(slot=i, blocks=[i]) for i in (0, 1)]
        logits = tensor([[0, 1, 2, 0], [1, 4, 3, 0]], st.float32)
        target = tensor([[i] * 8 for i in range(6)], st.bfloat16)
        streams = tensor([[10 + i] * 8 for i in range(6)], st.bfloat16)

        for runtime in (PagedRuntime(), GemmaRuntime(), GlmRuntime(), Qwen4ExpRuntime()):
            with self.subTest(runtime=type(runtime).__name__):
                indexer = SimpleNamespace(carry=tensor([[i] * 4 for i in range(9)], st.float32),
                                          carry_pos=tensor([[i + 10] for i in range(9)], st.int32))
                model = SimpleNamespace(mtp=SimpleNamespace(layer=SimpleNamespace(
                    attn=SimpleNamespace(indexer=indexer))))
                calls = []

                def draft(hidden, ids, b):
                    calls.append((ids.tolist(), b.state_indices.tolist(), b.carry_source_offset,
                                  b.seq_lens.tolist(), hidden[:, 0].tolist()))
                    return logits, hidden[:2]

                runner = SimpleNamespace(model=model, runtime=runtime, max_num_seqs=2, T=4,
                    max_prefill_tokens=8, dummy_slot=6, block_size=16, geo=SimpleNamespace(hidden=8),
                    last_hidden=target, trunk_streams=streams, mtp_h=st.empty_like(target[:2]),
                    mtp_draft=draft, graphs={}, _input_scope=nullcontext, n_draft_replays=0,
                    d_bt=st.zeros_like(table))
                def build():
                    return MtpDecoder(runner, None, None, lambda blocks: table, None, num_spec=3)
                with ops.dry_load():
                    planned = build()
                self.assertFalse(hasattr(runner, 'mtp_proposer'))
                decoder = build()
                for dry, real in ((planned, decoder), (planned.state, decoder.state)):
                    def layout(obj):
                        return {k: (v.shape, v.dtype) for k, v in vars(obj).items() if isinstance(v, st.Tensor)}
                    self.assertEqual(layout(dry), layout(real))
                decoder.d_c.fill_(4)
                decoder.propose_first(requests, pos, cu, 2, tokens, accepted, seq, states, 3)
                self.assertEqual(decoder.d_drafts.tolist(), [[2, 2, 2], [1, 1, 1]])
                self.assertEqual([c[0] for c in calls[1:]], [[2, 1], [2, 1]])
                if isinstance(runtime, GemmaRuntime):
                    self.assertEqual(calls[0][0], [8, 10])
                    self.assertEqual(calls[0][-1], [1, 3])
                    self.assertEqual([c[3] for c in calls], [[6, 5]] * 3)
                    continue
                self.assertEqual(calls[0][0], [7, 8, 8, 10, 10, 10])
                self.assertEqual([c[3] for c in calls[1:]], [[7, 6], [8, 7]])
                if isinstance(runtime, GlmRuntime):
                    self.assertEqual([c[1] for c in calls], [[0, 1], [2, 3], [2, 3]])
                    self.assertEqual([c[2] for c in calls], [0, -2, 0])
                elif isinstance(runtime, Qwen4ExpRuntime):
                    self.assertEqual(calls[0][-1], [10, 11, 12, 13, 14, 15])
                    self.assertEqual([c[1] for c in calls], [states.tolist(), [7, 8], [7, 8]])
                    self.assertEqual(indexer.carry[7:, 0].tolist(), [2, 5])
                    self.assertEqual(indexer.carry_pos[7:, 0].tolist(), [12, 15])
                else:
                    self.assertEqual([c[1] for c in calls], [[6] * 6, [6, 6], [6, 6]])

    @patch.dict('os.environ', SNOWLLM_MTP_DRAFT_GRAPH='1')
    def test_mtp_graph_reselects_indexer_state_on_every_replay(self):
        runner = object.__new__(Runner)
        runner.runtime = Qwen4ExpRuntime()
        runner.runtime._graph_cases = lambda runner, shape: ()
        runner.max_num_seqs, runner.max_prefill_tokens, runner.T = 1, 8, 3
        runner.block_size, runner.dummy_slot = 16, 3
        runner.geo = SimpleNamespace(hidden=8)
        runner.graphs, runner.n_draft_replays = {}, 0
        runner.trunk_streams = st.zeros(3, 8, dtype=st.bfloat16, device='cuda')
        runner.d_bt = st.zeros(1, 1, device='cuda', dtype=st.int32)
        indexer = SimpleNamespace(carry=st.arange(20, device='cuda', dtype=st.float32).view(5, 4),
                                  carry_pos=st.arange(5, device='cuda', dtype=st.int32).view(5, 1))
        runner.model = SimpleNamespace(mtp=SimpleNamespace(layer=SimpleNamespace(
            attn=SimpleNamespace(indexer=indexer))))
        logits = st.tensor([[1., 4., 3., 2.]], dtype=st.float32, device='cuda')
        runner.mtp_draft = lambda hidden, ids, batch: (logits, hidden[:1])
        table = st.zeros_like(runner.d_bt)
        decoder = MtpDecoder(runner, None, None, lambda blocks: table, None, num_spec=2)
        case, = runner._graph_cases(DecodeShape(1, 3, True))
        case.run()
        graph = st.cuda.CUDAGraph()
        with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
            case.run()
        runner.graphs[case.key] = CapturedGraph(graph, case.inputs, None)
        request = SimpleNamespace(blocks=[0])
        pos = st.zeros(3, 3, dtype=st.int64, device='cuda')
        cu = st.tensor([0, 3], dtype=st.int32, device='cuda')
        seq = st.tensor([3], dtype=st.int32, device='cuda')
        states = st.tensor([2, 0, 1], dtype=st.int32, device='cuda')
        tokens = st.tensor([[5, 6, 7]], dtype=st.int64, device='cuda')
        for count, expected in ((3, 1), (1, 2), (2, 0)):
            accepted = st.tensor([count], dtype=st.int64, device='cuda')
            decoder.d_drafts.zero_()
            decoder.propose_first([request], pos, cu, 1, tokens, accepted, seq, states, 2)
            self.assertEqual(decoder.d_drafts.tolist(), [[1, 1]])
            self.assertEqual(indexer.carry_pos[4].item(), expected)
            self.assertEqual(indexer.carry[4].tolist(), indexer.carry[expected].tolist())
        self.assertEqual(runner.n_draft_replays, 3)

    def test_speculative_window_and_dummy_states_reuse(self):
        runner = SimpleNamespace(max_num_seqs=3, max_prefill_tokens=32, block_size=16, dummy_slot=12,
                                 T=4, runtime=PagedRuntime())
        decoder = MtpDecoder(runner, None, None, None, None, num_spec=3, window=32, sinks=0)
        blocks = st.arange(24, dtype=st.int32, device='cuda').view(3, 8)
        lengths = st.tensor([64, 80, 96], dtype=st.int32, device='cuda')
        expected = ops.paged_window_view(blocks, lengths, 0, 32, 16, end_offset=-1)
        before = self._allocations()
        for b in (3, 1, 2):
            table, lens = decoder._window(blocks[:b], lengths[:b])
            self.assertEqual(table.data_ptr(), decoder.d_step_table.data_ptr())
            self.assertEqual(lens.data_ptr(), decoder.d_step_lens.data_ptr())
            self.assertEqual(table.tolist(), expected[0][:b].tolist())
            self.assertEqual(lens.tolist(), expected[1][:b].tolist())
            self.assertEqual(decoder.state.scratch([None]*b).tolist(), [runner.dummy_slot]*b)
        self.assertEqual(self._allocations(), before)
        with self.assertRaises(ops.SnowLLMError):
            ops.paged_window_view(blocks, lengths, 0, 32, 16, out=(expected[0], lengths))

    def test_unsorted_visual_rows_copy_selected_runs_into_batch(self):
        visual = SimpleNamespace(max_images=1, max_tokens=4, out_hidden=16, reserve_workspace=None)
        runner = SimpleNamespace(max_num_seqs=2, max_prefill_tokens=8, T=1, host_messages=True,
                                 max_blocks_per_seq=4, block_size=16, prev_context=0,
                                 plan_query_tiles=True, batch_prefill=True,
                                 model=SimpleNamespace(visual=visual))
        runner.runtime = PagedRuntime()
        Runner.create_inputs(runner)
        embeds = st.arange(64, device='cuda', dtype=st.bfloat16).view(4, 16)
        request = Request([1]*6, SamplingParams(), blocks=[0], embed_rows=[2, 5, 1, 3], embeds=embeds)
        before = self._allocations()
        batch = Runner.prefill_batch(runner, [(request, 1, 4)], SimpleNamespace(name=lambda *_: [0]))
        self.assertEqual(self._allocations(), before)
        self.assertEqual(batch.embed_rows.tolist(), [1, 0, 2])
        self.assertEqual(batch.embeds[:, 0].tolist(), [0, 32, 48])
