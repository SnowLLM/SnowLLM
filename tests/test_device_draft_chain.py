# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

from snowllm import _capi, ops, tensor as st
from snowllm.engine.block_manager import BlockAllocator, TableMirror
from snowllm.engine.cache import CacheStorage, PagedHistory, RequestState
from snowllm.engine.device_decode import reserve_decode
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.runner import Runner
from snowllm.engine.sampler import Sampler
from snowllm.engine.speculative.dspark import DSparkDecoder
from snowllm.models.deepseek_v4.compression import Compression
from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
from snowllm.models.geometry import DSparkGeometry

TEST_TAGS = ('gpu', 'unit')


class DeviceDraftChainTests(unittest.TestCase):
    def test_deepseek_compressed_chain(self):
        if not st.cuda.gpu_scheduler_enabled():
            self.skipTest('requires a scheduler')
        if ops.geometry_id() >= 0:
            self.addCleanup(ops.select_geometry, ops.geometry_id())
        ops.select_geometry(_capi.GEO_DEEPSEEK_V4_FLASH)
        page, capacity, block, vocab = 16, 256, 4, 64
        pages = capacity // page
        geo = SimpleNamespace(v41=False, engram_layer_ids=(), vocab_size=vocab,
                              compress_ratios=(4, 128), is_indexed=lambda i: i == 0)
        stack = SimpleNamespace(v41=False, vocab_size=vocab, compress_ratios=(), sliding_window=64, hidden=16)
        draft = SimpleNamespace(geo=DSparkGeometry(stack, block, 8, 7, (0,)), tap_layers=(0,), conf_proj=None)
        runner = object.__new__(Runner)
        runner._init_graphs()
        runner._init_stats()
        runner.geo, runner.draft_geo = geo, draft.geo
        runner.model, runner.runtime, runner.walker = SimpleNamespace(), DeepSeekRuntime(), SimpleNamespace()
        runner.max_num_seqs, runner.max_prefill_tokens, runner.max_blocks_per_seq = 1, 32, pages
        runner.block_size, runner.T, runner.num_spec = page, block + 1, block
        runner.graphs_enabled = runner.allow_device_decode = True
        runner.gpu_util, runner.ring_blocks = 1., 4
        runner.taps = st.zeros(runner.T, stack.hidden, device='cuda', dtype=st.bfloat16)
        runner.arena = ops.Arena()
        runner.arena.freeze(1024)
        history = PagedHistory({4: 4, 128: 1}, page)
        state = RequestState()
        plan = Compression(geo, 4, page, 1, runner.T, capacity, history, state, {})
        plan.arm()
        runner.ctx_cap, runner.history_inputs = capacity, plan.create_inputs(32)
        runner.cache = CacheStorage([], page, history=history, state=state, plan=plan)
        sampler = Sampler((), seed=17)
        sampler.reserve(runner.T, vocab)
        spec = DSparkDecoder(runner, sampler, None, draft, BlockAllocator(pages, page), None, None,
                             max_blocks_per_seq=pages)
        engine = SimpleNamespace(runner=runner, spec=spec, sampler=sampler, blocks=BlockAllocator(4, page, 4),
                                 max_model_len=capacity, tables=TableMirror(1, pages), stop_token_ids=(),
                                 mtp_prompt_lookup=True, _prompt_lookups={})
        device = reserve_decode(runner, capacity)
        self.assertIsNotNone(device)
        self.addCleanup(device.reset)

        # Keep the target logits and proposals deterministic while exercising both real KV plans.
        logits = st.zeros(runner.T, vocab, device='cuda', dtype=st.float32)
        logits[:, 3] = 1.
        proposed = st.full((1, block), 3, dtype=st.int64, device='cuda')
        last_positions = st.zeros(runner.T, dtype=st.int64, device='cuda')
        runner._forward_eager = lambda batch: logits[:batch.num_tokens]
        draft.context_feature = lambda rows: rows
        draft.write_context = lambda features, positions, slots: ops.copy_tensor(last_positions, positions)
        spec.draft_device = lambda: (proposed, None)
        device.capture(runner, sampler, spec)
        self.assertIsNotNone(device.plan)
        start = 121
        r = Request([3]*start, SamplingParams(temperature=0, max_new_tokens=24), out=[3],
                    num_prefilled=start, slot=0, state_head=0, drafts=[3]*block)
        for ratio in history.blocks:
            plan.n_comp[ratio][0] = start // ratio
            plan.carry_at[ratio][0] = max(0, start // ratio - (ratio == 4)) * ratio
        self.assertTrue(device.eligible(r))
        held = spec.blocks.alloc(pages)
        self.assertFalse(device.reserve(engine, r, 23))
        self.assertTrue(all(not rows[0] for rows in history.held.values()))
        spec.blocks.release(held)
        self.assertTrue(device.reserve(engine, r, 23))
        self.assertEqual(device.run(engine, r, 23), (23, 5))
        self.assertEqual(r.out, [3]*24)
        self.assertEqual(r.finish_reason, 'length')
        self.assertEqual(last_positions.tolist(), list(range(136, 141)))
        self.assertGreater(device.hits, 0)
        self.assertEqual(spec.verify_hist[block], 5)
        self.assertEqual(spec.accept_hist[block], 5)
        for ratio in history.blocks:
            self.assertEqual(plan.n_comp[ratio][0], r.num_cached // ratio)
