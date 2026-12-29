# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

from snowllm import _capi, ops, tensor as st
from snowllm.engine.cache import PagedHistory, RequestState
from snowllm.engine.graphs import capture_graph
from snowllm.engine.host_io import HostArena
from snowllm.engine.request import Request, SamplingParams
from snowllm.models.deepseek_v4.compression import Compression
from snowllm.models.deepseek_v4.device_target import DeepSeekTarget
from snowllm.models.deepseek_v4.pools import CarryGroup
from snowllm.models.geometry import COFF
from snowllm.ops._common import dry_alloc

TEST_TAGS = ('gpu', 'unit', 'planner')


@unittest.skipUnless(st.cuda.gpu_scheduler_enabled(), 'set SNOWLLM_GRAPH_BACKEND')
class DeepSeekTargetTest(unittest.TestCase):
    def setUp(self):
        old = ops.geometry_id()
        if old >= 0:
            self.addCleanup(ops.select_geometry, old)
        ops.select_geometry(_capi.GEO_DEEPSEEK_V4_FLASH)
        self.geo = SimpleNamespace(v41=False, engram_layer_ids=(), compress_ratios=(0, 4, 128),
                                   is_indexed=lambda index: index == 1)
        self.page = ops.KV_BLOCK_SIZES[0]
        self.rows = 32
        self.context = max(512, 16 * self.page)
        self.runner = SimpleNamespace(geo=self.geo, T=self.rows, ctx_cap=self.context, block_size=self.page,
                                      max_blocks_per_seq=self.context // self.page)

    def make_plan(self):
        history = PagedHistory({4: self.context // (4 * self.page), 128: 1}, self.page, 2)
        carries = {(r, idx): CarryGroup(1, 2, COFF[r]*r, 16, self.rows-1)
                   for r, idx in ((4, False), (4, True), (128, False))}
        plan = Compression(self.geo, 8, self.page, 2, self.rows, self.context, history, RequestState(), carries)
        plan.arm()
        return plan

    def test_static_reservations_and_invalid_requests(self):
        r = self.runner
        with dry_alloc() as dry:
            target = DeepSeekTarget(r, HostArena(fixed=True))
            self.assertEqual(target.table.shape, (1, self.context // self.page))
            self.assertGreater(dry.device, 0)
            self.assertGreater(dry.pinned_host, 0)
        plan = self.make_plan()
        r.cache = SimpleNamespace(plan=plan, history=plan.history)
        req = Request([2] * 108, SamplingParams(), slot=0, out=[5])
        self.assertFalse(target.reserve(req, self.context))
        self.assertEqual(plan.history.held[4][0], [])
        self.geo.v41 = True
        with self.assertRaisesRegex(ops.SnowLLMError, 'without Engram'):
            DeepSeekTarget(r, HostArena(fixed=True))

    def test_fixed_compression_across_rollbacks_and_yields(self):
        runner = self.runner
        target = DeepSeekTarget(runner, HostArena(fixed=True))
        ref, plan = self.make_plan(), self.make_plan()
        runner.cache = SimpleNamespace(plan=plan, history=plan.history)
        runner.history_inputs = plan.create_inputs(self.rows)
        cached = st.zeros(1, dtype=st.int64, device='cuda')
        req = Request([2] * 123, SamplingParams(max_new_tokens=256), slot=1, out=[99])
        values = st.arange(16 * self.rows, dtype=st.float32, device='cuda').view(self.rows, 16)
        graphs, batches = {}, {}

        def carry(compression, batch):
            for (ratio, _), group in compression.carries.items():
                fields = group.kv[0], group.score[0]
                ops.copy_rows(fields, (values[:batch.num_tokens],) * 2,
                              dst_index=batch.plans[ratio].new_dst)
            compression.slide(batch.plans)

        def forward(batch):
            batches[batch.num_tokens] = batch
            carry(plan, batch)

        runner._forward_eager = forward
        for width in (1, 3, 8, 32):
            dst, nacc, run, commit = target.verification(width, None, cached)
            run()
            commit()
            graph = st.cuda.CUDAGraph()
            self.addCleanup(graph.reset)
            with capture_graph(graph):
                run()
                # The draft scheduler may replace the previous input start before commit.
                cached.add_(1)
                commit()
            graphs[width] = graph, dst, nacc

        pos = st.arange(self.context, device='cuda', dtype=st.int64)
        for compression in (ref, plan):
            start = req.num_cached
            compression.batch(pos[:start], pos[:start], [0], [start], [req.slot],
                              target.table, pos[:start].int())
            for group in compression.carries.values():
                group.kv.fill_(-2.)
                group.score.fill_(-3.)
        for rounds in (((32, 1), (3, 3), (32, 1), (1, 1)), ((32, 32), (8, 4), (32, 2), (8, 8))):
            budget = self.context - req.num_cached
            self.assertTrue(target.reserve(req, budget))
            self.assertTrue(ref.history.reserve(req.slot, self.context))
            target.prepare(req)
            for width, accepted in rounds:
                graph, dst, nacc = graphs[width]
                start = req.num_cached
                positions = pos[start:start+width]
                dst['positions'][0].copy_(positions)
                dst['seq_lens'].fill_(start + width)
                nacc.fill_(accepted)
                cached.fill_(start)
                graph.replay()
                actual = batches[width]
                expected = ref.batch(positions, positions, [start], [width], [req.slot], target.table,
                                     positions.int(), spec=width > 1, is_prefill=False)
                carry(ref, expected)
                req.out.extend([99] * accepted)
                ref.commit(req.slot, req.num_cached)
                for key in ('seq_of_row', 'cu_seqlens', 'seq_lens', 'q_block_map'):
                    self.assertEqual(getattr(expected, key).tolist(), getattr(actual, key).tolist())
                for ratio, reference in expected.plans.items():
                    for key, value in vars(reference).items():
                        if isinstance(value, st.Tensor):
                            result = getattr(actual.plans[ratio], key)
                            np.testing.assert_array_equal(value.cpu().numpy(), result.cpu().numpy(),
                                                          err_msg=str((start, width, ratio, key)))
                for key, group in ref.carries.items():
                    for field in ('kv', 'score'):
                        left = getattr(group, field).cpu().numpy()
                        right = getattr(plan.carries[key], field).cpu().numpy()
                        np.testing.assert_array_equal(left, right, err_msg=str((start, width, key, field)))
            target.restore(req)
            self.assertEqual(ref.state.save(req.slot), plan.state.save(req.slot))
            for ratio in ref.ratios:
                keep = ops.kv_blocks_for(req.num_cached // ratio, self.page)
                held = ref.history.held[ratio][req.slot]
                ref.blocks[ratio].release(held[keep:])
                del held[keep:]
                self.assertEqual(plan.history.held[ratio], ref.history.held[ratio])
                self.assertEqual(plan.blocks[ratio].ref, ref.blocks[ratio].ref)


if __name__ == '__main__':
    unittest.main()
