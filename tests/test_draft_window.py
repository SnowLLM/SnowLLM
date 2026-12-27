# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

import _harness
from _tensor_reference import array, assert_close, randn, softmax
from snowllm import ops, tensor as st
from snowllm.defaults import SPEC_MAX_STEP_ROWS
from snowllm.engine import draft_block
from snowllm.engine.block_manager import BlockAllocator, TableMirror
from snowllm.engine.prefix_cache import BlockPages, WindowPages, WithDraft
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.resources import draft_cache_policy, draft_pool_bytes
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.runner import Runner
from snowllm.engine.speculative.dflash import DFlashDecoder

TEST_TAGS = ('gpu', 'unit')


class DraftWindowTests(unittest.TestCase):
    def test_target_and_draft_prefix_ownership(self):
        for window, start in ((0, 0), (32, 2)):
            with self.subTest(window=window):
                target, draft = BlockAllocator(4, 16), BlockAllocator(4, 16)
                pages = WithDraft(BlockPages(target, 16), draft, 16, window)
                source = SimpleNamespace(blocks=target.alloc(4), draft_blocks=draft.alloc(4))
                entry = pages.retain(pages.prefix(pages.at(source, 64, 0), 64))
                target.release(source.blocks)
                draft.release(source.draft_blocks)
                self.assertEqual(len(draft.free), start)
                restored = SimpleNamespace()
                owned = pages.own(target, entry, [], restored)
                pages.release(entry)
                self.assertEqual(owned, source.blocks)
                self.assertEqual(restored.draft_start, start)
                self.assertEqual(restored.draft_blocks, [-1] * start + source.draft_blocks[start:])
                target.release(owned)
                draft.release(restored.draft_blocks[start:])
                for pool in (target, draft):
                    self.assertEqual(sorted(pool.free), list(range(4)))
                    self.assertEqual(pool.ref, [0] * 4)

    def test_dflash_rope_frequency_rounds_after_reciprocal(self):
        from snowllm.models.qwen3_5.dflash_draft import DFlashDraft

        for theta, head_size in ((1e7, 128), (1e6, 256)):
            with self.subTest(theta=theta, head_size=head_size):
                geo = SimpleNamespace(rope_theta=theta, head_size=head_size, eps=1e-6)
                with ops.dry_load() as plan:
                    probe = DFlashDraft({}, [], geo, ops.Arena(), 16)
                    self.assertTrue(probe.inv_freq.is_meta)
                    peak = plan.peak_device
                draft = DFlashDraft({}, [], geo, ops.Arena(), 16)
                reference = [1. / theta ** (i / head_size) for i in range(0, head_size, 2)]
                self.assertTrue(draft.inv_freq.is_cuda)
                self.assertEqual(draft.inv_freq.dtype, st.float32)
                self.assertEqual(peak, draft.inv_freq.nbytes)
                np.testing.assert_array_equal(array(draft.inv_freq), np.asarray(reference, dtype=np.float32))

    def test_dflash_block_width(self):
        geo = SimpleNamespace(dspark=False)
        for width in (0, 1, 4, 6, 7, 8, SPEC_MAX_STEP_ROWS):
            with self.subTest(width=width):
                self.assertEqual(draft_block(geo, width), width or 8)

    def decoder(self, total=32):
        decoder = object.__new__(DFlashDecoder)
        decoder.runner = SimpleNamespace(block_size=16, max_prefill_tokens=64)
        decoder.cache_window, decoder.block = 32, 4
        decoder.blocks = BlockAllocator(total, 16)
        decoder.scheduler, decoder.sampling = Mock(), None
        decoder.confidence = {}
        return decoder

    def test_minicpm_dspark_attention_matches_dense_at_128k(self):
        draft = ops.dflash
        geo = SimpleNamespace(hidden=2048, num_layers=5, num_heads=8, num_kv_heads=2,
                              head_size=256, intermediate=6144, num_taps=5)
        draft.select(geo)
        decoder = self.decoder()
        decoder.block, decoder.sinks = 8, 64
        page, length = 16, 131075
        blocks = (length + page - 1) // page
        device = 'cuda'
        rng = np.random.default_rng(913)
        table = st.from_numpy(rng.permutation(blocks).astype(np.int32)[None]).cuda()
        ends = st.tensor([length], dtype=st.int32, device=device)
        positions = st.arange(length, dtype=st.int32, device=device)
        slots = ops.resolve_slots(table, st.zeros_like(positions), positions, page)
        def inputs(shape):
            return randn(shape, device=device, dtype=st.bfloat16, generator=rng)
        k, v = (inputs((length, 2, 256)) for _ in range(2))
        q = inputs((8, 8, 256))
        pools = [st.empty(blocks * page * 2 * 256, device=device, dtype=k.dtype)
                 for _ in range(2)]
        draft.reshape_and_cache(k.flatten(1), v.flatten(1), *pools, slots, page)
        partitions = draft.paged_attn_num_slots(1)
        scratch = st.empty(draft.paged_attn_workspace_size(partitions, 8),
                              dtype=st.uint8, device=device)
        k_ref, v_ref = array(k), array(v)
        for decoder.window in (0, 2048):
            tables, lens = decoder._window(table, ends)
            start = (blocks - decoder.window // page) * page
            visible = np.arange(length) if decoder.window == 0 else np.r_[:64, start:length]
            self.assertEqual(lens.item(), visible.size)
            out = st.empty_like(q)
            plan = draft.paged_attn_plan(lens, partitions, page)
            draft.paged_attn(q, lens, *pools, out, tables, plan, partitions, scratch,
                             256**-.5, 8, page)
            for head in range(2):
                rows = slice(4*head, 4*head + 4)
                query = array(q)[:, rows].astype(np.float32).reshape(-1, 256)
                scores = (query @ k_ref[visible, head].astype(np.float32).T) * 256**-.5
                expected = softmax(scores) @ v_ref[visible, head].astype(np.float32)
                assert_close(array(out)[:, rows].astype(np.float32), expected.reshape(8, 4, 256),
                             atol=4e-4, rtol=.01)

    def test_compact_dflash2_queries_keep_their_positions_in_the_checkpoint_tile(self):
        from test_dflash_sampling import geometry
        d, geo = ops.dflash, geometry()
        d.select(geo)
        B, trained, width, page = 2, 8, 5, 16
        heads, kv_heads, dim = geo.num_heads, geo.num_kv_heads, geo.head_size
        ends = st.tensor([7, 35], device="cuda", dtype=st.int32)
        tables = st.tensor([[3, 0, 1], [4, 2, 5]], device="cuda", dtype=st.int32)
        partitions = d.paged_attn_num_slots(B)
        plan = d.paged_attn_plan(ends, partitions, page)
        ws = st.empty(d.paged_attn_workspace_size(partitions, trained), device="cuda", dtype=st.uint8)
        generator = np.random.default_rng(73)
        def rand(*shape):
            return randn(shape, device="cuda", dtype=st.bfloat16, generator=generator)
        k, v = rand(6*page, kv_heads, dim), rand(6*page, kv_heads, dim)
        pools = st.empty_like(k), st.empty_like(v)
        slots = st.arange(6*page, device="cuda", dtype=st.int32)
        d.reshape_and_cache(k.flatten(1), v.flatten(1), *pools, slots, page)
        query = rand(B, width, heads, dim)
        tile = rand(B, trained, heads, dim)
        tile[:, -width:].copy_(query)
        out = st.empty_like(tile)
        window = 9
        for causal in (False, True):
            d.paged_attn(tile.flatten(0, 1), ends, *pools, out, tables, plan, partitions, ws,
                         dim**-.5, trained, page, window=window, causal=causal)
            for b, end in enumerate(ends.tolist()):
                pos = np.arange(end)
                physical = array(tables)[b, pos // page] * page + pos % page
                keys, values = (np.repeat(array(x)[physical].astype(np.float32), heads // kv_heads, axis=1)
                                for x in (k, v))
                anchor = pos[-width:, None]
                allow = abs(anchor - pos) < window
                if causal:
                    allow &= pos <= anchor
                scores = np.einsum("qhd,khd->qhk", array(query)[b].astype(np.float32), keys) * dim**-.5
                probs = softmax(np.where(allow[:, None, :], scores, -np.inf))
                expected = np.einsum("qhk,khd->qhd", probs, values)
                assert_close(array(out)[b, -width:].astype(np.float32), expected, atol=.01, rtol=.025)

    def test_window_growth_releases_only_unreferenced_history(self):
        decoder = self.decoder()
        r = Request([0]*300, SamplingParams())
        self.assertTrue(decoder.grow(r, 300))
        self.assertEqual(len(r.draft_blocks), 5)
        r.num_prefilled = 64
        pages = WindowPages(decoder.blocks, 16, 32)
        cached = pages.retain(pages.prefix(r.draft_blocks, 64))
        self.assertTrue(decoder.grow(r, 64))
        self.assertEqual(r.draft_start, 2)
        self.assertEqual(r.draft_blocks[:2], [-1, -1])
        r.num_prefilled = 128
        self.assertTrue(decoder.grow(r, 1))
        self.assertEqual(r.draft_start, 6)
        self.assertTrue(all(decoder.blocks.ref[b] == 1 for b in cached[1]))
        decoder.release(r)
        self.assertEqual(sum(decoder.blocks.ref), 2)
        pages.release(cached)
        self.assertFalse(any(decoder.blocks.ref))

    def test_failed_growth_preserves_pages_and_cached_prefixes(self):
        decoder = self.decoder(5)
        r = Request([0]*300, SamplingParams())
        self.assertTrue(decoder.grow(r, 64))
        r.num_prefilled = 64
        pages = WindowPages(decoder.blocks, 16, 32)
        cached = pages.retain(pages.prefix(r.draft_blocks, 64))
        held, refs = list(r.draft_blocks), list(decoder.blocks.ref)
        self.assertFalse(decoder.grow(r, 64))
        self.assertEqual(r.draft_blocks, held)
        self.assertEqual(r.draft_start, 0)
        self.assertEqual(decoder.blocks.ref, refs)
        pages.release(cached)
        decoder.release(r)

    def test_sink_and_tail_survive_prefill_prefix_restore_and_decode(self):
        decoder = self.decoder(13)
        decoder.cache_window, decoder.sink_blocks = 33, 2
        pages = WindowPages(decoder.blocks, 16, decoder.cache_window, decoder.sink_blocks)
        r = Request([0]*512, SamplingParams())
        for lo in range(0, 320, 64):
            r.num_prefilled = lo
            self.assertTrue(decoder.grow(r, 64))
            if not lo:
                sinks = r.draft_blocks[:2]
            self.assertEqual(r.draft_blocks[:2], sinks)
        cached = pages.retain(pages.prefix(r.draft_blocks, 320))
        self.assertEqual(cached[1], sinks + r.draft_blocks[17:20])
        self.assertEqual(pages.prefix(cached, 32), (0, sinks))
        self.assertIsNone(pages.prefix(cached, 48))
        decoder.release(r)
        branch = Request([0]*320, SamplingParams(), num_prefilled=320, out=[0])
        branch.draft_blocks = pages.own(decoder.blocks, cached, [], branch)
        self.assertEqual(branch.draft_blocks, sinks + [-1]*15 + cached[1][2:])
        self.assertTrue(decoder.grow(branch, 4))
        pages.release(cached)
        self.assertTrue(all(decoder.blocks.ref[b] == 1 for b in sinks))
        decoder.release(branch)
        self.assertFalse(any(decoder.blocks.ref))

    def test_decode_reservation_is_not_capped_by_prefill_chunk(self):
        decoder = self.decoder()
        decoder.runner.max_prefill_tokens = 1
        decoder.block = 16
        r = Request([0]*31, SamplingParams(), num_prefilled=31, out=[0])
        self.assertTrue(decoder.grow(r, 16))
        self.assertEqual(len(r.draft_blocks), 4)
        decoder.release(r)

    def test_completed_chunk_keeps_intermediate_prefixes_until_published(self):
        decoder = self.decoder()
        r = Request([0]*300, SamplingParams())
        self.assertTrue(decoder.grow(r, 64))
        r.num_prefilled = 64
        self.assertTrue(decoder.grow(r, 0))
        pages = WindowPages(decoder.blocks, 16, 32)
        self.assertIsNotNone(pages.prefix(r.draft_blocks, 32))
        self.assertTrue(decoder.grow(r, 64))
        self.assertIsNone(pages.prefix(r.draft_blocks, 32))
        decoder.release(r)

    def test_old_prefix_window_survives_recycling_and_branching(self):
        decoder = self.decoder()
        r = Request([0]*400, SamplingParams())
        pages = WindowPages(decoder.blocks, 16, 32)
        mirror = TableMirror(1, 32, allow_holes=True)
        storage = st.full((decoder.blocks.total*16, 1), -1, dtype=st.int64, device='cuda')
        cached = None
        for lo in range(0, 256, 64):
            self.assertTrue(decoder.grow(r, 64))
            table = mirror([r.draft_blocks])
            positions = st.arange(lo, lo+64, dtype=st.int32, device='cuda')
            slots = ops.resolve_slots(table, st.zeros_like(positions), positions, 16)
            ops.copy_rows(storage, positions.long().view(-1, 1), dst_index=slots)
            r.num_prefilled = lo+64
            if not lo:
                cached = pages.retain(pages.prefix(r.draft_blocks, 48))
            window, lengths = ops.paged_window_view(table, st.tensor([lo+64], device='cuda'), 0, 32, 16,
                                                   end_offset=-1)
            selected = ops.resolve_slots(window, st.zeros(32, dtype=st.int32, device='cuda'),
                                         st.arange(32, dtype=st.int32, device='cuda'), 16)
            np.testing.assert_array_equal(array(storage)[array(selected), 0], np.arange(lo+32, lo+64))
        branch = Request([0]*200, SamplingParams(), num_prefilled=48)
        branch.draft_blocks = pages.own(decoder.blocks, cached, [], branch)
        self.assertEqual(branch.draft_start, 1)
        self.assertTrue(decoder.grow(branch, 1))
        selected = ops.resolve_slots(mirror([branch.draft_blocks]),
            st.zeros(32, dtype=st.int32, device='cuda'), st.arange(16, 48, dtype=st.int32, device='cuda'), 16)
        np.testing.assert_array_equal(array(storage)[array(selected), 0], np.arange(16, 48))
        decoder.release(r)
        decoder.release(branch)
        pages.release(cached)
        self.assertFalse(any(decoder.blocks.ref))

    def test_pool_budget_depends_on_window_prefill_concurrency_and_prefix_slots(self):
        r = object.__new__(Runner)
        r.runtime = PagedRuntime()
        r.draft_geo = SimpleNamespace(num_layers=5, num_sliding_layers=5, sliding_window=2048, kv_dim=1024)
        r.block_size, r.num_spec, r.T = 16, 3, 4
        r.max_num_seqs, r.max_prefill_tokens = 4, 8192
        for context in (409600, 819200):
            r.ctx_cap = context
            r.draft_window, r.draft_sink_blocks = draft_cache_policy(r.draft_geo, 0, 64, 16, context)
            base = r._draft_pool_blocks(context//16)
            self.assertEqual(base, 4*130+512)
            r.prefix_memory_ratio = .1
            r.resources = SimpleNamespace(checkpoint_bytes=lambda count: 0)
            checkpoint = r._checkpoint_bytes(1)
            for slots in (0, 8, 12):
                total = r._draft_pool_blocks(context//16, prefix_slots=slots)
                self.assertEqual(draft_pool_bytes(r.draft_geo, total, 16),
                    draft_pool_bytes(r.draft_geo, base, 16) + slots*checkpoint)
        r.draft_geo.num_sliding_layers = 4
        r.draft_window, r.draft_sink_blocks = draft_cache_policy(r.draft_geo, 0, 64, 16, context)
        self.assertGreaterEqual(r._draft_pool_blocks(context//16), context//16)
        r.draft_geo.dspark, r.draft_geo.num_sliding_layers = True, 0
        r.draft_window, r.draft_sink_blocks = draft_cache_policy(r.draft_geo, 2048, 17, 16, context)
        self.assertEqual((r.draft_window, r.draft_sink_blocks), (2048, 2))
        self.assertEqual(r._draft_pool_blocks(context//16, prefix_slots=8), 4*132+512+8*130)
        self.assertEqual(draft_cache_policy(r.draft_geo, 2048, 17, 16, 2080), (0, 0))


if __name__ == '__main__':
    unittest.main()
