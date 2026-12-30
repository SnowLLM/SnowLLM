# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import tensor as st

import _harness
from snowllm import ops
from snowllm.engine.runner import Runner
from snowllm.engine.forward_context import DecodeShape, Dsv4Walker
from snowllm.models.deepseek_v4.dspark import DSparkDraft, Workspace, weight_plan
from snowllm.models.norm import RMSNormRows
from snowllm.models.deepseek_v4.v41 import V41Projection
from snowllm.engine import DraftPlan, Engine
from snowllm.engine.resources import ResourceSet
from snowllm.engine.speculative.dflash import DFlashOptions

import _tensor_reference as reference


TEST_TAGS = ('gpu', 'unit', 'planner')


class DSparkWorkspaceTests(unittest.TestCase):
    def test_draft_load_borrows_only_the_planned_activation_prefix(self):
        from snowllm.checkpoint.weight_pool import plan_weights

        pointers = []
        geo = SimpleNamespace(num_layers=0)

        def load(*args, **kwargs):
            first = ops.empty_bytes(512)
            stage = ops.empty_bytes(1024)
            second = ops.empty_bytes(512)
            if not stage.is_meta:
                pointers.append(stage.data_ptr())
                stage.fill_(7)
            return SimpleNamespace(first=first, second=second, geo=geo)

        with ops.dry_load() as dry:
            _, weights = plan_weights(dry, load)
        self.assertEqual(weights.scratch_bytes, 1024)
        for dspark, size, value in ((True, 1024, 7), (False, 1536, 0), (False, 512, 3)):
            with self.subTest(dspark=dspark, size=size):
                engine = object.__new__(Engine)
                arena = ops.Arena()
                arena.freeze(size)
                arena.buf.fill_(3)
                engine.runner = SimpleNamespace(arena=arena, arena_zero=not dspark, block_size=16,
                                                context_capacity=None, ctx_cap=16, draft_options=DFlashOptions(4),
                                                model=None, walker=None, resources=ResourceSet())
                engine.dflash_geo = geo
                engine.dflash_blocks = 1
                engine.dflash = engine.sampler = engine.slots = engine.tables = engine.stage = None
                if dspark:
                    with patch('snowllm.engine._dspark', return_value=True), \
                         patch('snowllm.engine._draft_gguf', return_value='draft.gguf'), \
                         patch('snowllm.checkpoint.gguf.source.GGUFReader'), \
                         patch('snowllm.models.deepseek_v4.dspark.load', side_effect=load), \
                         patch('snowllm.engine.speculative.dspark.DSparkDecoder'):
                        engine._build_dspark('draft.gguf', 4, 16, weights=weights)
                else:
                    with patch('snowllm.engine._draft_source'), \
                         patch('snowllm.models.qwen3_5.dflash_draft.load', side_effect=load), \
                         patch('snowllm.engine.speculative.dflash.DFlashDecoder'):
                        engine._build_dflash('draft.gguf', weights=weights)
                self.assertEqual(pointers.pop() == arena.buf.data_ptr(), size >= weights.scratch_bytes)
                used = min(size, weights.scratch_bytes)
                self.assertEqual(arena.buf.tolist(), [value] * used + [3] * (size - used))
                self.assertEqual(arena.at, 0)
                engine.runner.resources.close()

    def test_failed_draft_load_restores_zeroed_prefix(self):
        from contextlib import nullcontext

        engine = object.__new__(Engine)
        arena = ops.Arena()
        arena.freeze(1024)
        arena.buf.fill_(3)
        engine.runner = SimpleNamespace(model=SimpleNamespace(), arena=arena, arena_zero=True)

        def materialize(*, workspace, buffer):
            workspace.fill_(7)
            return nullcontext()

        weights = SimpleNamespace(scratch_bytes=512, materialize=materialize)
        with self.assertRaisesRegex(RuntimeError, 'load'), engine._draft_weights(weights):
            raise RuntimeError('load')
        self.assertEqual(arena.buf.tolist(), [0] * 512 + [3] * 512)

    def test_driver_warmup_and_automatic_placement_precede_weight_address_capture(self):
        events = []
        geo = SimpleNamespace(tap_layers=(), block_size=5, stack=SimpleNamespace(v41=False))
        model = SimpleNamespace(config={}, geo=object())
        runner = object.__new__(Runner)
        vars(runner).update(max_prefill_tokens=16, draft_blocks=2, ring_blocks=1,
            allow_device_decode=False, arena=ops.Arena(),
            num_spec=5, slots_per_request=1, dummy_slot=1, max_num_seqs=1, block_size=16,
            geo=SimpleNamespace(vocab_size=8), auto_yarn=False, prefix_slots=0,
            resources=ResourceSet(), inputs=None, graphs={}, create_inputs=lambda: (SimpleNamespace(updates=None), None),
            probe_graph_bytes=lambda shapes: (0, 0), finish_pools=lambda n: 2,
            ensure_capacity=lambda: events.append('placement'),
            capture=lambda shapes, *, require_targets, stage: events.append('capture') or [1],
            _discard_pools=lambda: None)
        draft = SimpleNamespace(decode_shapes=lambda n: [DecodeShape(1, 1)], max_blocks_per_seq=2,
                                capture=lambda r: None, cache_window=0)

        layout = SimpleNamespace(scratch_bytes=0)

        def build(engine, *args, weights):
            self.assertIs(weights, layout)
            engine._draft_pool = SimpleNamespace(release=lambda: None)
            return draft

        def profile(decoder, *, warmup=False):
            events.append('warmup' if warmup else 'profile')

        with patch('snowllm.engine.Runner', return_value=runner), \
             patch('snowllm.engine._dspark', return_value=True), \
             patch('snowllm.engine._check_dflash_target'), \
             patch('snowllm.engine.Sampler', return_value=SimpleNamespace(reserve=lambda *a, **kw: None)), \
             patch.object(Engine, '_build_dspark', build), \
             patch.object(Engine, '_retake_draft'), \
             patch('snowllm.engine.dspark_profile.profile', side_effect=profile):
            Engine(model, max_num_seqs=1, max_model_len=16, prefill_chunk=16,
                   dflash_path='draft', dspark_adaptive=True, draft_plan=DraftPlan(geo, weights=layout))
        self.assertEqual(events, ['warmup', 'placement', 'capture', 'profile'])
        runner.resources.close()

    def test_final_draft_allocator_matches_reallocated_pool(self):
        from snowllm.engine.block_manager import BlockAllocator

        for blocks in (3, 8, 12):
            with self.subTest(blocks=blocks):
                engine = object.__new__(Engine)
                engine.runner = SimpleNamespace(block_size=16)
                engine._draft_pool = Mock()
                engine.dflash = SimpleNamespace(blocks=BlockAllocator(8, 16), draft=SimpleNamespace())
                engine._retake_draft(blocks)
                engine._draft_pool.allocate.assert_called_once_with(blocks)
                self.assertIs(engine.dflash.draft.pools, engine._draft_pool.allocate.return_value)
                allocator = engine.dflash.blocks
                self.assertEqual(allocator.total, blocks)
                self.assertEqual(sorted(allocator.alloc(blocks)), list(range(blocks)))
                self.assertIsNone(allocator.alloc(1))

    def test_profile_drafts_follow_the_committed_anchor_on_owned_pages(self):
        from snowllm.engine.block_manager import BlockAllocator, TableMirror
        from snowllm.engine.dspark_profile import profile
        from snowllm.engine.speculative.dflash import DFlashDecoder
        from snowllm.engine.paged import PagedRuntime

        decoder = object.__new__(DFlashDecoder)
        page, block = 4, 4
        decoder.block = block
        decoder.blocks = BlockAllocator(12, page)
        decoder.draft_tables = TableMirror(2, 3)
        decoder.tables = Mock()
        decoder.confidence, decoder.sampling = {}, None
        decoder.local_table = None
        decoder.scheduler = Mock()
        decoder.decode_shapes = lambda n: []
        runner = decoder.runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        runner.block_size, runner.max_num_seqs = page, 2
        runner.max_blocks_per_seq, runner.T = 3, 5
        runner.host_messages = False
        runner.roll_forward = True
        runner._init_stats()
        decoder._write_ctx = Mock()
        batches = []

        def draft(requests):
            runner.n_draft_replays += 1
            runner.n_draft_eager += 1
            batches.append(len(requests))
            pages = set()
            for i, r in enumerate(requests):
                prefix = prefixes[len(requests) - 1]
                self.assertEqual(r.num_cached, prefix + 1)
                self.assertEqual(r.num_prefilled, prefix)
                n = ops.kv_blocks_for(r.num_cached + decoder.block, page)
                self.assertGreaterEqual(len(r.draft_blocks), n)
                self.assertTrue(pages.isdisjoint(r.draft_blocks))
                self.assertEqual(decoder.draft_tables.dev[i, :n].tolist(), r.draft_blocks[:n])
                pages.update(r.draft_blocks)

        decoder._draft_blocks = draft
        for chunk, raw, draft_pages, width, prefixes in (
            (8, 6, 12, 4, [4, 4]), (2, 6, 12, 4, [2, 2]),
            (8, 2, 3, 2, [4, 1]), (8, 2, 3, 4, [3]),
        ):
            with self.subTest(chunk=chunk, raw=raw, width=width):
                decoder.block = width
                decoder.blocks = BlockAllocator(draft_pages, page)
                decoder.runner.num_kv_blocks = raw
                decoder.runner.max_prefill_tokens = chunk
                runner.create_inputs()
                def forward(b):
                    if b.is_prefill:
                        self.assertLessEqual(b.num_tokens, chunk)
                    self.assertEqual(b.host_seq_lens, b.seq_lens.tolist())
                    first = b.host_seq_lens[0] - b.num_tokens // b.batch_size
                    expected = [int(row[p // page]) * page + p % page
                                for row in b.block_tables.tolist()
                                for p in range(first, b.host_seq_lens[0])]
                    self.assertEqual(b.slot_mapping.tolist(), expected)

                decoder.runner.forward = forward
                batches.clear()
                profile(decoder, warmup=True)
                self.assertEqual(batches, list(range(1, len(prefixes) + 1)))
                self.assertFalse(any(decoder.blocks.ref))
                self.assertEqual((runner.n_draft_replays, runner.n_draft_eager), (0, 0))

    def test_rejects_draft_host_peak_before_allocating_runner(self):
        from snowllm.errors import SnowLLMError
        plan = DraftPlan(None, host_load_peak_bytes=100, host_bytes=40)
        with patch('snowllm.capacity.host_room', return_value=90) as available, \
             patch.object(ops, 'host_pinned_bytes', return_value=30):
            with self.assertRaisesRegex(SnowLLMError, 'needs 100 bytes, but only 90'):
                Engine(None, draft_plan=plan)
        available.assert_called_once_with(30, minimum=100, pageable=0)

    def test_draft_host_plan_tracks_allocation_lifetimes_and_reader_buffers(self):
        from snowllm.ops._common import _host_buffer_size
        geo = SimpleNamespace(tap_layers=())
        reader = SimpleNamespace(_io_bytes=48 << 20)

        def load(*args):
            with ops.host_memory():
                temporary = ops.empty_bytes(8192)
                weight = ops.empty_bytes(4096)
                del temporary
            return SimpleNamespace(weight=weight)

        before = ops.host_pinned_bytes()
        with patch('snowllm.models.deepseek_v4.dspark.load', side_effect=load):
            plan = weight_plan(reader, geo)
        self.assertEqual(plan.device_bytes, 0)
        self.assertEqual(plan.host_bytes, 4096)
        self.assertEqual(plan.pinned_bytes, _host_buffer_size(plan.host_bytes))
        self.assertEqual(plan.host_load_peak_bytes,
                         _host_buffer_size(8192) + _host_buffer_size(plan.host_bytes) + reader._io_bytes)
        self.assertEqual(plan.workspace.draft.weight.numel(), 4096)
        self.assertEqual(ops.host_pinned_bytes(), before)

    def check_stages(self, v41, graph):
        normal = reference.normal_factory(78)
        rows, hidden, width, vocab, rank, block = 17, 256, 512, 512, 64, 5
        arena = ops.Arena()
        stack = SimpleNamespace(hidden=hidden, eps=1e-6, v41=v41)
        draft = object.__new__(DSparkDraft)
        draft.geo = SimpleNamespace(stack=stack, fc_k=width, num_taps=2, markov_rank=rank)
        draft.stack = SimpleNamespace(geo=stack)
        draft.walker = Dsv4Walker(arena)
        fc = normal(hidden, width, dtype=st.bfloat16, device='cuda') * .02
        if v41:
            draft.fc = V41Projection.from_bf16(fc)
        else:
            draft.fc = ops.dspark_pack_weight(fc)
        draft.enc_norm = RMSNormRows(st.ones(hidden, dtype=st.bfloat16, device='cuda'))
        draft.markov_w1 = normal(vocab, rank, dtype=st.bfloat16, device='cuda') * .02
        draft.markov_w2 = ops.dspark_pack_weight(normal(draft.markov_w1.shape, dtype=st.bfloat16, device='cuda') * .02)
        draft.conf_proj = normal(hidden+rank, dtype=st.float32, device='cuda') * .02
        draft.conf_bias = st.zeros(1, dtype=st.float32, device='cuda')
        taps = normal(rows, width, dtype=st.bfloat16, device='cuda')
        base = normal(2*block, vocab, dtype=st.float32, device='cuda')
        anchor = st.tensor([5, 21], dtype=st.int64, device='cuda')
        pre = normal(2*block, hidden, dtype=st.bfloat16, device='cuda')
        confidence = st.empty(2, block, dtype=st.float32, device='cuda')
        expected_confidence = st.empty_like(confidence)
        expected_markov = ops.dspark_markov(base, draft.markov_w1, draft.markov_w2, anchor,
            block, pre_head=pre, conf_weight=draft.conf_proj, conf_bias=draft.conf_bias,
            confidence=expected_confidence, fp32_bias=True)
        arena.plan(('context-test',), rows, lambda: draft.context_feature(taps))
        arena.plan(('markov-test',), 2*block,
                   lambda: draft.markov(base, anchor, block, pre, confidence))
        arena.freeze(arena.bytes_after())
        pointers = arena.buf.data_ptr(), taps.data_ptr(), base.data_ptr(), pre.data_ptr()
        copies = [t.clone() for t in (taps, base, pre)]
        feature = draft.context_feature(taps).clone()
        output = None

        def run():
            nonlocal output
            arena.at = arena.buf.numel()
            context = draft.context_feature(taps)
            reference.assert_close(context, feature, atol=0, rtol=0)
            arena.at = arena.buf.numel()
            output = draft.markov(base, anchor, block, pre, confidence)

        run()
        if graph:
            # Assertions read back tensors, so capture the stage calls directly.
            capture = st.cuda.CUDAGraph()
            with st.cuda.graph(capture):
                draft.context_feature(taps)
                output = draft.markov(base, anchor, block, pre, confidence)
            arena.buf.zero_()
            capture.replay()
        st.cuda.synchronize()
        reference.assert_close(output, expected_markov, atol=0, rtol=0)
        reference.assert_close(confidence, expected_confidence, atol=0, rtol=0)
        for value, expected in zip((taps, base, pre), copies):
            reference.assert_close(value, expected, atol=0, rtol=0)
        self.assertEqual(pointers, (arena.buf.data_ptr(), taps.data_ptr(), base.data_ptr(), pre.data_ptr()))
        self.assertFalse(hasattr(draft, '_context_ws') or hasattr(draft, '_markov_ws'))

    def test_stages_share_the_arena(self):
        for v41 in (False, True):
            for graph in (False, True):
                with self.subTest(v41=v41, graph=graph):
                    self.check_stages(v41, graph)

    def graph_fixture(self, v41, *, context=False):
        from snowllm import _capi
        from snowllm.engine.block_manager import BlockAllocator
        from snowllm.engine.forward_context import PLAN_DRAFT
        from snowllm.engine.speculative.dspark import DSparkDecoder
        from snowllm.models.deepseek_v4.pools import Pool
        from snowllm.models.geometry import DSparkGeometry

        if _capi.geometry_id() >= 0:
            self.addCleanup(ops.select_geometry, _capi.geometry_id())
        block, page, pages, hidden, rank = 5, 16, 8, 512, 64
        normal = reference.normal_factory(31)
        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH if v41 else _capi.GEO_DEEPSEEK_V4_FLASH)
        geo = SimpleNamespace(hidden=hidden, vocab_size=hidden, sliding_window=32, v41=v41, engram_layer_ids=(),
                              eps=1e-6, compress_ratios=())
        arena = ops.Arena()
        pool = Pool(ops.Slabs(), pages, hidden, page)
        query = st.zeros(block, 64, hidden, dtype=st.bfloat16, device='cuda')
        sinks = st.full((64,), -st.inf, device='cuda')
        embed = normal(8, hidden, dtype=st.bfloat16, device='cuda')
        seen = st.empty(block, dtype=st.int64, device='cuda')

        def stack(ctx, *, embedded, pre_head):
            b = ctx.batch
            ops.copy_tensor(seen, b.positions)
            pool.write(embedded, b.slot_mapping)
            h = ops.dsv4_attention(query, pool.k, cu=b.cu_seqlens, table=b.block_tables,
                lens=b.seq_lens, qmap=b.q_block_map, q_blocks=b.total_q_blocks, scale=1.,
                sinks=sinks, window=geo.sliding_window, page=page, block_q=True, arena=arena)
            return h[:, 0] if pre_head is None else ops.copy_tensor(pre_head, h[:, 0])

        stack.geo = geo
        stack.lm_head = lambda hid, dst, *, arena: ops.copy_tensor(dst, hid)
        draft = object.__new__(DSparkDraft)
        # Exercise the production V4 context projection width with a small output.
        taps = tuple(range(12288 // hidden)) if context else (0,)
        draft.geo = DSparkGeometry(geo, block, rank, 7, taps)
        draft.stack, draft.walker, draft.tap_layers, draft.cache = stack, Dsv4Walker(arena, block + 1), taps, None
        draft.markov_w1 = normal(hidden, rank, dtype=st.bfloat16, device='cuda') * .02
        draft.markov_w2 = ops.dspark_pack_weight(normal(hidden, rank, dtype=st.bfloat16, device='cuda') * .02)
        draft.conf_proj = normal(hidden + rank, dtype=st.float32, device='cuda') * .02
        draft.conf_bias = None
        runner = object.__new__(Runner)
        runner._init_graphs()
        runner._init_stats()
        runner.arena, runner.walker = arena, draft.walker
        runner.model = SimpleNamespace(embed=lambda ids, out: ops.gather_rows(embed, ids, out=out))
        runner.max_num_seqs, runner.max_prefill_tokens, runner.block_size = 1, 16, page
        runner.gpu_util, runner.graphs_enabled = 1., True
        decoder = DSparkDecoder(runner, None, None, draft, BlockAllocator(pages, page),
                                None, None, max_blocks_per_seq=pages, adaptive=True)
        runner.T, runner.geo = block + 1, geo
        if context:
            from snowllm.models.deepseek_v4.layers import Attention, Rope
            from snowllm.engine.resources import ProbeGroup, plan_activations
            geo.rope = dict(rope_theta=10000.)
            geo.qk_rope_head_dim, geo.compress_rope_theta = 64, 160000.
            draft.stack.rope = Rope(geo)
            draft.enc_norm = RMSNormRows(st.ones(hidden, dtype=st.bfloat16, device='cuda'))
            attn = SimpleNamespace(kv_norm=draft.enc_norm,
                                   fanout=SimpleNamespace(kv=lambda ctx, x, gamma, eps: x))
            attn.store_kv = Attention.store_kv.__get__(attn)
            draft.stack.layers = [SimpleNamespace(attn=attn)]
            draft.cache = SimpleNamespace(plan=SimpleNamespace(raw_blocks=pages),
                                          layers=[SimpleNamespace(raw=pool)])
            draft.fc = ops.dspark_pack_weight(normal(hidden, draft.geo.fc_k, dtype=st.bfloat16, device='cuda') * .02)
            runner.taps = normal(runner.T, draft.geo.fc_k, dtype=st.bfloat16, device='cuda')
            with ops.dry_load():
                cases = list(Workspace(draft).cases(draft, page, 1, block, page, runner.T))
            plan_activations(arena, [ProbeGroup(cases)])
        else:
            x = decoder.draft_inputs()
            arena.plan((PLAN_DRAFT, 1, block), block, lambda: draft.forward(
                decoder.noise, x['positions'], decoder.context_slots[:block], x['block_tables'],
                x['seq_lens'], pre_head=decoder.pre))
            arena.plan(('dspark_markov', block), block, lambda: draft.markov(
                decoder.dlogits, x['anchor'], block, decoder.pre, decoder.dconf))
        arena.freeze(arena.bytes_after())
        arena.planner.buf = arena.buf
        return decoder, pool, seen

    def test_single_draft_graph_replays_new_pages_anchors_and_positions(self):
        from snowllm.engine.request import Request, SamplingParams
        for v41 in (False, True):
            decoder, pool, seen = self.graph_fixture(v41)
            runner, draft = decoder.runner, decoder.draft
            page, pages, block = runner.block_size, decoder.max_blocks_per_seq, decoder.block
            x = decoder.draft_inputs()
            runner.budget.full = True
            self.assertEqual(decoder.capture(runner), [])
            runner.budget.full = False
            self.assertEqual(decoder.capture(runner), [1])
            graph = decoder.graphs.pop(1)

            def run(count, token, order):
                pool.k.zero_()
                req = Request([1]*count, SamplingParams(), out=[token], pos_delta=3, draft_blocks=order)
                decoder._block([req], decoder.draft_tables([order]))
                self.assertEqual(seen.tolist(), list(range(count + 3, count + 3 + block)))
                expected = [order[(p // page) % pages] * page + p % page for p in range(count, count + block)]
                self.assertEqual(decoder.context_slots[:block].tolist(), expected)
                return req.drafts, decoder.confidence[req]

            cases = [(14, 2, list(range(pages))), (143 if v41 else 95, 4, list(reversed(range(pages))))]
            eager = [run(*case) for case in cases]
            self.assertNotEqual(eager[0], eager[1])
            decoder.graphs[1] = graph
            with patch.object(draft, 'forward', side_effect=AssertionError('unexpected eager draft')):
                self.assertEqual([run(*case) for case in cases], eager)
            self.assertEqual((runner.n_draft_eager, runner.n_draft_replays), (2, 2))
            pool.k.zero_()
            x['input_ids'].fill_(7)
            x['input_ids'][:1].fill_(2)
            x['anchor'].fill_(2)
            x['seq_of_row'].zero_()
            x['seq_lens'].fill_(14 + block)
            st.arange(17, 17 + block, out=x['positions'])
            st.arange(14, 14 + block, out=x['cache_positions'])
            st.arange(pages, out=x['block_tables'][0])
            allocations = st.cuda.allocation_count()
            ids, confidence = graph.replay()
            self.assertEqual(st.cuda.allocation_count(), allocations)
            self.assertEqual((ids[0].tolist(), confidence[0].tolist()), eager[0])
            self.assertEqual(seen.tolist(), list(range(17, 17 + block)))

    @unittest.skipUnless(st.cuda.gpu_scheduler_enabled(), 'set SNOWLLM_GRAPH_BACKEND')
    def test_v4_device_prefix_and_draft_match_host_over_page_boundaries(self):
        from snowllm.engine.request import Request, SamplingParams
        from snowllm.models.deepseek_v4.device_draft import propose, write_prefix

        spec, pool, seen = self.graph_fixture(False, context=True)
        runner, block, pages = spec.runner, spec.block, spec.max_blocks_per_seq
        page = runner.block_size
        metadata = st.zeros(4, 1, dtype=st.int64, device='cuda')
        graph, (drafts, confidence) = runner._try_capture('V4 prefix + draft', lambda: propose(spec, metadata, block))
        for cached, n, last, delta in [(14, 0, 3, 0), (16, 1, 2, -3), (18, 4, 1, 5), (64, runner.T, 5, 2)]:
            order = [(i + last) % pages for i in range(pages)]
            table = spec.draft_tables([order])
            req = Request([1]*cached, SamplingParams(), out=[last], pos_delta=delta, draft_blocks=order)
            metadata[:, 0].copy_(st.tensor([cached, n, last, delta], dtype=st.int64))
            pos = list(range(cached - n, cached))
            pool.k.fill_(.25)
            spec._write_ctx(n, [0]*n, pos, [p + delta for p in pos], table)
            prefix = pool.k.clone()
            spec._block([req], table)
            expected = pool.k.clone()

            pool.k.fill_(.25)
            write_prefix(spec, metadata, block)
            slots = [order[p // page]*page + p % page for p in pos] + [-1]*(runner.T - n)
            self.assertEqual(spec.context_slots[:runner.T].tolist(), slots)
            reference.assert_close(pool.k, prefix, atol=0, rtol=0)
            pool.k.fill_(.25)
            graph.replay()
            runner.arena.buf.zero_()
            self.assertEqual(drafts[0].tolist(), req.drafts)
            self.assertEqual(confidence[0].tolist(), spec.confidence[req])
            self.assertEqual(seen.tolist(), list(range(cached + delta, cached + delta + block)))
            reference.assert_close(pool.k, expected, atol=0, rtol=0)
        self.assertFalse(runner.arena.planner.missed)
        self.assertIsNone(runner.arena.planner.active)

    def test_failed_probe_construction_preserves_the_prototype(self):
        walker, cache = object(), object()
        prototype = SimpleNamespace(geo=SimpleNamespace(stack=SimpleNamespace(v41=False)), walker=walker, cache=cache)
        workspace = Workspace(prototype)
        before = st.cuda.memory_allocated()
        with patch('snowllm.models.deepseek_v4.dspark.create_cache', side_effect=RuntimeError('cache')):
            with self.assertRaisesRegex(RuntimeError, 'cache'):
                list(workspace.probes(ops.Arena(), 512, 1, 5, 16, 6))
        self.assertIs(prototype.walker, walker)
        self.assertIs(prototype.cache, cache)
        self.assertIsNone(ops.drying())
        self.assertEqual(before, st.cuda.memory_allocated())


if __name__ == '__main__':
    unittest.main()
