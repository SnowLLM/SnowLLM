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
            arena=ops.Arena(),
            num_spec=5, slots_per_request=1, dummy_slot=1, max_num_seqs=1, block_size=16,
            geo=SimpleNamespace(vocab_size=8), auto_yarn=False, prefix_slots=0,
            resources=ResourceSet(), inputs=None, graphs={}, create_inputs=lambda: (SimpleNamespace(updates=None), None),
            probe_graph_bytes=lambda shapes: (0, 0), finish_pools=lambda n: 2,
            ensure_capacity=lambda: events.append('placement'),
            capture=lambda shapes: events.append('capture') or [1],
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
