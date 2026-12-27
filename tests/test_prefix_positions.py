# SPDX-License-Identifier: Apache-2.0
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from snowllm import tensor as st

from snowllm.engine import Engine, Request, SamplingParams
from snowllm.engine.block_manager import BlockAllocator, StateSlots
from snowllm.engine.prefix_cache import BlockPages, NoResidue, PrefixCache, PrefixStore

from _test_tags import tags

TEST_TAGS = ('hip_shim', 'unit')


class PrefixPositionTests(unittest.TestCase):
    def test_compressed_history_reservation_commit_and_release(self):
        from snowllm.engine.cache import CacheStorage, PagedHistory, RequestState
        from snowllm.engine.prefix_cache import HistoryPages, WithDraft
        from snowllm.engine.runner import Runner
        from snowllm.models.deepseek_v4.compression import Compression
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime

        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.geo = SimpleNamespace(v41=False, compress_ratios=(2,), is_indexed=lambda i: False)
        runner.block_size, runner.draft_window, runner.draft_sink_blocks = 2, 0, 0
        runner.prefix_slots, runner.checkpoint_buffer = 1, None
        history, state = PagedHistory({2: 2}, 2), RequestState()
        plan = Compression(runner.geo, 8, 2, 1, 3, 16, history, state, {})
        runner.cache = CacheStorage([], 2, slabs=object(), history=history, state=state, plan=plan)
        pages = runner.prefix_store(self.engine.blocks, BlockAllocator(4, 2)).pages
        self.assertIsInstance(pages, WithDraft)
        self.assertIsInstance(pages.inner, HistoryPages)
        self.assertTrue(runner.reserve_history(0, 8, covered=4))
        self.assertEqual(len(history.held[2][0]), 1)
        self.assertTrue(runner.reserve_history(0, 8))
        self.assertFalse(runner.reserve_history(0, 12))
        plan.n_comp[2][0] = 4
        runner.commit([Request([1] * 6, SamplingParams(), slot=0, out=[2])])
        self.assertEqual(plan.n_comp[2][0], 3)
        runner.release(0)
        self.assertEqual(plan.n_comp[2][0], 0)
        self.assertEqual(len(history.blocks[2].free), 2)

    def setUp(self):
        e = self.engine = Engine.__new__(Engine)
        e.runner = SimpleNamespace(block_size=2, prefetch_ple=False, reserve_history=lambda *args: True,
                                   forward=lambda batch: None)
        e.blocks = BlockAllocator(8, 2)
        e.slots = StateSlots(1, 1)
        e.cache = PrefixCache(PrefixStore(BlockPages(e.blocks, 2), NoResidue(), 4))
        e.dflash = e.spec = None
        e.running = []
        e._active_factor = 1.
        e.prefill_chunk = 4
        e._prefill = lambda spans, **kw: SimpleNamespace(input_ids=st.arange(spans[0][1], spans[0][2]),
                                                 need_logits=False)

    def prefill(self, mrope):
        e = self.engine
        r = Request([1, 2, 3, 4, 5], SamplingParams(), mrope=mrope, system_prefix_len=4)
        self.assertTrue(e._admit(r))
        e.running.append(r)
        e._prefill_chunk(r)
        e.blocks.release(r.blocks)
        e.slots.give_back(r)
        e.running.remove(r)
        return r.cached_tokens

    def test_positioned_prompt_does_not_read_or_publish_token_only_state(self):
        positions = st.tensor([[0, 1, 1, 2, 3]]).expand(3, -1)
        self.assertEqual(self.prefill(positions), 0)
        self.assertFalse(self.engine.cache.entries)
        self.assertEqual(self.prefill(None), 0)
        self.assertEqual(self.prefill(positions), 0)
        self.assertEqual(self.prefill(None), 4)

    def batching(self, slots, tokens, *requests):
        e = self.engine
        e.slots = StateSlots(slots, 1)
        e.max_num_seqs, e.runner.max_prefill_tokens = slots, tokens
        e.batch_prefill, e.num_spec, e.n_batched_prefills = True, 0, 0
        e.prefill_chunk = 8
        e.runner.tunable_rope = False
        e.runner.release = lambda slot: None
        e._prefill = lambda spans, **kw: SimpleNamespace(input_ids=st.tensor(
            [t for r, lo, hi in spans for t in r.prompt[lo:hi]]), need_logits=True)
        def emit(logits, batch):
            for r in batch:
                r.out.append(1)
        e.sampler = SimpleNamespace(emit=emit)
        e.waiting = deque(requests)
        return e

    def assert_single_prefill_reuses_cache(self, slots, tokens, factor=1.):
        self.prefill(None)
        first = Request([1, 2, 3, 4, 6], SamplingParams())
        other = Request([6, 7, 8, 9], SamplingParams(), rope_factor=factor)
        e = self.batching(slots, tokens, first, other)
        self.assertEqual(e._step(), ("prefill", 1, 0))
        self.assertEqual((first.cached_tokens, e.cache.hits, e.n_batched_prefills), (4, 1, 0))
        self.assertEqual(list(e.waiting), [other])

    def test_single_slot_prefill_reuses_cached_rows(self):
        self.assert_single_prefill_reuses_cache(slots=1, tokens=16)

    def test_prefill_over_batch_token_budget_reuses_cached_rows(self):
        self.assert_single_prefill_reuses_cache(slots=2, tokens=8)

    def test_incompatible_rope_factors_prefill_reuses_cached_rows(self):
        self.assert_single_prefill_reuses_cache(slots=2, tokens=16, factor=2.)

    def test_second_pool_refusal_preserves_single_prefill_checkpoint(self):
        first = Request([1, 2, 3, 4], SamplingParams())
        other = Request([6, 7, 8, 9], SamplingParams())
        e = self.batching(2, 8, first, other)
        e.runner.reserve_history = lambda slot, length, covered: slot == first.slot
        self.assertEqual(e._step(), ("prefill", 4, 0))
        self.assertEqual(e.n_batched_prefills, 0)
        self.assertEqual(e.cache.lookup(first.prompt + [5], 5).tokens, first.prompt)
        self.assertEqual((e.running, list(e.waiting), len(e.slots.free)), ([first], [other], 1))

    def test_batch_prefill_keeps_cached_candidate_out_of_full_prompt_forward(self):
        self.prefill(None)
        first = Request([7, 7], SamplingParams())
        second = Request([8, 8], SamplingParams())
        warm = Request([1, 2, 3, 4, 6], SamplingParams())
        e = self.batching(3, 16, first, second, warm)
        with patch.object(e, "_prefill", wraps=e._prefill) as forward:
            self.assertEqual(e._step(), ("prefill", 4, 0))
            self.assertEqual(forward.call_args.args[0], [(first, 0, 2), (second, 0, 2)])
        self.assertEqual((warm.num_prefilled, e.n_batched_prefills), (4, 1))
        e._prefill_turn = True
        self.assertEqual(e._step(), ("prefill", 1, 0))

    def test_failed_prefill_releases_unpublished_checkpoints(self):
        e = self.engine
        r = Request([1, 2, 3, 4, 5], SamplingParams())
        self.assertTrue(e._admit(r))
        e.running.append(r)
        for phase in ("forward", "publish"):
            with self.subTest(phase=phase):
                r.num_prefilled = 0
                with patch("snowllm.engine.prefix_cache.CKPT_EVERY", 2):
                    if phase == "forward":
                        failure = patch.object(e.runner, "forward", side_effect=RuntimeError("forward"))
                    else:
                        def save(i, slot, mark, request):
                            if mark == 4:
                                raise RuntimeError("publish")
                            return True
                        failure = patch.object(e.cache.store.residue, "save", save)
                    with failure, self.assertRaisesRegex(RuntimeError, phase):
                        e._step()
                published = [entry.ckpt for entry in e.cache.entries]
                self.assertEqual(sorted(e.cache.store.free + published),
                                 list(range(e.cache.store.capacity)))
                self.assertEqual([entry.tokens for entry in e.cache.entries],
                                 [] if phase == "forward" else [[1, 2]])
        self.assertEqual(e.cache.lookup(r.prompt, len(r.prompt)).tokens, [1, 2])
        r.num_prefilled = 0
        e._step()
        self.assertEqual(e.cache.lookup(r.prompt, len(r.prompt)).tokens, [1, 2, 3, 4])

    def test_failed_restore_releases_the_admission_for_the_next_request(self):
        e = self.engine
        self.prefill(None)
        e.runner.release = lambda slot: None
        available = set(e.blocks.free)
        refs = list(e.blocks.ref)
        r = Request([1, 2, 3, 4, 6], SamplingParams())
        with patch.object(e.cache.store.residue, "load", side_effect=RuntimeError("restore")):
            with self.assertRaisesRegex(RuntimeError, "restore"):
                e._admit(r)
        self.assertEqual((set(e.blocks.free), e.blocks.ref, e.slots.free), (available, refs, [0]))
        self.assertEqual((r.blocks, r.slot, r.state_head, r.num_prefilled), ([], -1, -1, 0))
        self.assertEqual((r.prefill_start, r.cached_tokens, e.cache.hits), (-1, 0, 0))
        self.assertTrue(e._admit(r))
        self.assertEqual((r.cached_tokens, r.slot, e.cache.hits), (4, 0, 1))

    def test_refused_cached_pool_can_retry_cold_in_the_same_slot(self):
        e = self.engine
        self.prefill(None)
        e.runner.reserve_history = lambda slot, length, covered: not covered
        e.runner.release = lambda slot: None
        r = Request([1, 2, 3, 4, 6], SamplingParams())
        self.assertTrue(e._admit(r))
        self.assertEqual((r.slot, r.num_prefilled, r.cached_tokens), (0, 0, 0))
        self.assertEqual((e.cache.hits, sum(e.blocks.ref)), (0, 5))

    def test_draft_pages_are_released_if_admission_raises(self):
        e = self.engine
        draft = BlockAllocator(2, 2)
        def grow(r, rows):
            r.draft_blocks = draft.alloc(1)
            raise RuntimeError("draft")
        def release(r):
            draft.release(r.draft_blocks)
            r.draft_blocks = []
        e.dflash = SimpleNamespace(grow=grow, release=release)
        e.runner.release = lambda slot: None
        r = Request([1, 2, 3], SamplingParams())
        with self.assertRaisesRegex(RuntimeError, "draft"):
            e._admit(r)
        self.assertEqual((sum(e.blocks.ref), sum(draft.ref), e.slots.free), (0, 0, [0]))
        self.assertEqual((r.blocks, r.draft_blocks, r.slot), ([], [], -1))

    def test_preemption_keeps_the_original_prompt_cache_usage(self):
        from snowllm.serve.generation import usage

        e = self.engine
        self.prefill(None)
        e.runner.release = lambda slot: None
        e.mtp_prompt_lookup = False
        e.waiting, e.n_preemptions = deque(), 0
        for prompt, out, initial, restored in (([1, 2], [3, 4, 5, 6], 0, 4),
                                              ([1, 2, 3, 4, 5], [6, 7], 4, 0)):
            with self.subTest(initial=initial, restored=restored):
                r = Request(prompt, SamplingParams())
                self.assertTrue(e._admit(r))
                self.assertEqual(r.cached_tokens, initial)
                r.num_prefilled, r.out = len(prompt), out
                e.running = [Request([9], SamplingParams()), r]
                self.assertIs(e._preempt(), r)
                if restored == 0:
                    while e.cache.evict():
                        pass
                self.assertTrue(e._admit(e.waiting.popleft()))
                self.assertEqual(r.num_prefilled, restored)
                e.blocks.release(r.blocks)
                e.slots.give_back(r)
                self.assertEqual(usage(prompt, r)["prompt_tokens_details"]["cached_tokens"], initial)

    @tags('gpu')
    def test_replay_restores_decode_positions_across_the_prompt_boundary(self):
        from snowllm.engine.inputs import prefill_batch
        from snowllm.engine.host_io import SchedulerInputs

        r = Request([1, 2, 3], SamplingParams(), out=[4, 5, 6, 7], pos_delta=9,
                    blocks=[0, 1, 2], replay=6)
        self.engine.slots.take(r)
        for inputs in (None, SchedulerInputs(1, 3)):
            for lo, hi in ((0, 2), (2, 5), (5, 6)):
                with self.subTest(staged=inputs is not None, lo=lo):
                    b = prefill_batch([(r, lo, hi)], self.engine.slots, 2, inputs,
                                      plan_query_tiles=False)
                    self.assertEqual(b.positions.tolist(), [[0, 1, 2, 12, 13, 14][lo:hi]]*3)
                    self.assertEqual(b.slot_mapping.tolist(), list(range(lo, hi)))


if __name__ == "__main__":
    unittest.main()
