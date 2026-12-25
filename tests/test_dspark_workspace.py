# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import _harness
from snowllm import ops
from snowllm.engine.forward_context import DecodeShape, Dsv4Walker
from snowllm.models.deepseek_v4.dspark import DSparkDraft, Workspace, weight_plan
from snowllm.models.deepseek_v4.layers import RMSNorm
from snowllm.models.deepseek_v4.v41 import Linear
from snowllm.models.projection import pack_bf16
from snowllm.engine import DraftPlan, Engine
from snowllm.engine.resources import ResourceSet

TEST_TAGS = ('gpu', 'unit', 'planner')


class DSparkWorkspaceTests(unittest.TestCase):
    def test_driver_warmup_and_automatic_placement_precede_weight_address_capture(self):
        events = []
        geo = SimpleNamespace(tap_layers=(), block_size=5, stack=SimpleNamespace(v41=False))
        model = SimpleNamespace(config={}, geo=object())
        runner = SimpleNamespace(max_prefill_tokens=16, draft_blocks=2, ring_blocks=1,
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

        def build(engine, *args):
            engine._draft_pool = SimpleNamespace(release=lambda: None)
            return draft

        def profile(decoder, *, warmup=False):
            events.append('warmup' if warmup else 'profile')

        with patch('snowllm.engine._runner_for', return_value=lambda *a, **kw: runner), \
             patch('snowllm.engine._dspark', return_value=True), \
             patch('snowllm.engine._check_dflash_target'), \
             patch('snowllm.engine.Sampler', return_value=SimpleNamespace(reserve=lambda *a, **kw: None)), \
             patch.object(Engine, '_build_dspark', build), \
             patch.object(Engine, '_retake_draft'), \
             patch('snowllm.engine.dspark_profile.profile', side_effect=profile):
            Engine(model, max_num_seqs=1, max_model_len=16, prefill_chunk=16,
                   dflash_path='draft', dspark_adaptive=True, draft_plan=DraftPlan(geo))
        self.assertEqual(events, ['warmup', 'placement', 'capture', 'profile'])
        runner.resources.close()

    def test_final_draft_allocator_matches_reallocated_pool(self):
        from snowllm.engine.block_manager import BlockAllocator

        for blocks in (3, 8, 12):
            with self.subTest(blocks=blocks):
                engine = object.__new__(Engine)
                engine.runner = SimpleNamespace(block_size=16)
                engine._draft_pool = Mock()
                engine.dflash = SimpleNamespace(blocks=BlockAllocator(8, 16))
                engine._retake_draft(blocks)
                engine._draft_pool.allocate.assert_called_once_with(blocks)
                allocator = engine.dflash.blocks
                self.assertEqual(allocator.total, blocks)
                self.assertEqual(sorted(allocator.alloc(blocks)), list(range(blocks)))
                self.assertIsNone(allocator.alloc(1))

    def test_profile_drafts_follow_the_committed_anchor_on_owned_pages(self):
        from snowllm.engine.block_manager import BlockAllocator, TableMirror
        from snowllm.engine.dspark_profile import profile
        from snowllm.engine.spec_decode import DFlashDecoder
        from snowllm.engine.qwen_runner import QwenRunner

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
        runner = decoder.runner = object.__new__(QwenRunner)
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
        torch.manual_seed(78)
        rows, hidden, width, vocab, rank, block = 17, 256, 512, 512, 64, 5
        arena = ops.Arena()
        stack = SimpleNamespace(hidden=hidden, eps=1e-6, v41=v41)
        draft = object.__new__(DSparkDraft)
        draft.geo = SimpleNamespace(stack=stack, fc_k=width, num_taps=2, markov_rank=rank)
        draft.stack = SimpleNamespace(geo=stack)
        draft.walker = Dsv4Walker(arena)
        fc = torch.randn(hidden, width, dtype=torch.bfloat16, device='cuda') * .02
        if v41:
            packed, n, k, live = pack_bf16(fc)
            draft.fc = Linear(packed, n, k, live=live)
        else:
            draft.fc = ops.dspark_pack_weight(fc)
        draft.enc_norm = RMSNorm(torch.ones(hidden, dtype=torch.bfloat16, device='cuda'))
        draft.markov_w1 = torch.randn(vocab, rank, dtype=torch.bfloat16, device='cuda') * .02
        draft.markov_w2 = ops.dspark_pack_weight(torch.randn_like(draft.markov_w1) * .02)
        draft.conf_proj = torch.randn(hidden+rank, dtype=torch.float32, device='cuda') * .02
        draft.conf_bias = torch.zeros(1, dtype=torch.float32, device='cuda')
        taps = torch.randn(rows, width, dtype=torch.bfloat16, device='cuda')
        base = torch.randn(2*block, vocab, dtype=torch.float32, device='cuda')
        anchor = torch.tensor([5, 21], dtype=torch.int64, device='cuda')
        pre = torch.randn(2*block, hidden, dtype=torch.bfloat16, device='cuda')
        confidence = torch.empty(2, block, dtype=torch.float32, device='cuda')
        expected_confidence = torch.empty_like(confidence)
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
            torch.testing.assert_close(context, feature, atol=0, rtol=0)
            arena.at = arena.buf.numel()
            output = draft.markov(base, anchor, block, pre, confidence)

        run()
        if graph:
            # Assertions read back tensors, so capture the stage calls directly.
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                draft.context_feature(taps)
                output = draft.markov(base, anchor, block, pre, confidence)
            arena.buf.zero_()
            capture.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected_markov, atol=0, rtol=0)
        torch.testing.assert_close(confidence, expected_confidence, atol=0, rtol=0)
        for value, expected in zip((taps, base, pre), copies):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)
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
        before = torch.cuda.memory_allocated()
        with patch('snowllm.models.deepseek_v4.dspark.create_cache', side_effect=RuntimeError('cache')):
            with self.assertRaisesRegex(RuntimeError, 'cache'):
                list(workspace.probes(ops.Arena(), 512, 1, 5, 16, 6))
        self.assertIs(prototype.walker, walker)
        self.assertIs(prototype.cache, cache)
        self.assertIsNone(ops.drying())
        self.assertEqual(before, torch.cuda.memory_allocated())


if __name__ == '__main__':
    unittest.main()
