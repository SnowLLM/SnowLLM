# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from snowllm import ops, tensor as st

from snowllm.engine.runner import Runner
from snowllm.engine.forward_context import PLAN_DECODE, PLAN_MAIN, PLAN_MTP, PLAN_MTP_DECODE, PLAN_MTP_SELECTED
from snowllm.engine.paged import PagedRuntime
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime
from snowllm.models.qwen3_5.layers import FullAttention
from snowllm.models.qwen4exp import mtp_tail
from snowllm.models.qwen4exp.layers import Qwen4ExpFullAttention

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class AttentionCapacityTests(unittest.TestCase):
    def test_only_pure_qsa_skips_the_generic_decode_plan(self):
        for trunk, draft in ((True, True), (False, False), (True, False)):
            with self.subTest(trunk=trunk, draft=draft), ops.dry_load():
                self.check_decode_plans(trunk, draft)

    def check_decode_plans(self, trunk, draft):
        geo = SimpleNamespace(index_topk=8 if trunk else 0, index_ratio=4, index_n_heads=2,
            index_head_dim=8, hidden=8, hc_count=2, qkv_proj_n=24, num_heads=1, head_size=8, vocab_size=16)

        def attention(qsa):
            if qsa:
                return Qwen4ExpFullAttention(None, None, None, geo, st.nn.Module())
            return FullAttention(None, None, None, geo)

        target, head = attention(trunk), attention(draft)
        model = SimpleNamespace(layers=(), modules=lambda: (target, head), ple_table=None,
            mtp=SimpleNamespace(modules=lambda: (head,)), lm_head=SimpleNamespace(),
            model=SimpleNamespace(inv_freq=None), eps=1e-5)
        runner = object.__new__(Runner)
        runner.runtime = Qwen4ExpRuntime()
        width = ops.PAGED_DECODE_MAX_Q_TOKENS + 1
        vars(runner).update(model=model, geo=geo, tap_layers=(), draft_geo=None,
            num_spec=width-1, T=width, max_num_seqs=2, block_size=16, max_blocks_per_seq=8,
            ctx_cap=128, kv_int8=False, qsa_format=0, plan_activations=True, taps=None,
            ple_emb=st.empty(2*width, 0), ple_going=st.empty(2*width))
        runner.runtime._qsa_shape = lambda r, b: (None, None)
        runner.runtime._ple_layout = lambda r, rows, prefill: (False, 0, 0)
        qsa_only = trunk and draft
        with (patch.object(ops, 'paged_attention_uses_prepared', side_effect=lambda b,t,v: t == width) as uses,
              patch.object(ops, 'paged_decode_num_slots', return_value=8),
              patch.object(ops, 'paged_decode_plan_elems', return_value=64) as elems,
              patch.object(ops, 'paged_decode_workspace_size', return_value=1024),
              patch.object(ops, 'prefill_q_plan', return_value=(0, None)),
              patch.object(ops, 'qsa_decode_rows', return_value=4),
              patch.object(ops, 'kv_pool_bytes', return_value=(128, 128)),
              patch.object(ops, 'qsa_metadata', return_value=(None,)*6),
              patch.object(ops, 'paged_attention_prepare') as prepare,
              patch.object(ops, 'paged_attn_decode_plan') as plan,
              patch.object(mtp_tail, 'supported_rows', return_value=8),
              patch.object(mtp_tail, 'suffix_rows', return_value=8)):
            runner._configure()
            runner._setup_resources()
            runner.resources.statics.allocate()
            self.assertEqual(elems.call_count, int(not qsa_only))
            self.assertEqual(runner.decode_plan is None, qsa_only)
            self.assertEqual(runner.decode_ws_bytes, 0 if qsa_only else 1024)
            runner.resources.states.allocate()
            if qsa_only:
                self.assertIsNotNone(target.plan)
                self.assertIs(target.plan, head.plan)
                self.assertIsNotNone(head.plan_ws)
            keys = [p.key for p in runner.runtime._activation_cases(runner, 32, runner.decode_rows)]
            expected = [PLAN_MAIN, PLAN_DECODE, PLAN_MTP_DECODE, PLAN_MTP, PLAN_MTP_SELECTED, mtp_tail.PLAN]
            if trunk:
                expected.append(mtp_tail.PREFILL_SUFFIX)
            if not qsa_only:
                expected.extend((*key, 'unprepared') for key in (PLAN_DECODE, PLAN_MTP_DECODE, PLAN_MTP_SELECTED))
            self.assertCountEqual(keys, expected)
            for t in (1, width):
                b = runner.runtime._probe_batch(runner, 2*t, False)
                for key in (PLAN_DECODE, PLAN_MTP_DECODE, PLAN_MTP_SELECTED):
                    if key == PLAN_MTP_SELECTED:
                        b.last_row = st.zeros(2, dtype=st.int64)
                    ctx = runner.runtime.context(runner, b, draft=key != PLAN_DECODE)
                    self.assertEqual(ctx.plan_key, (*key, 'unprepared') if t == 1 and not qsa_only else key)
                    ctx.open()
                    runner.runtime._plan_attn(runner, ctx)
                    ctx.close()
            self.assertEqual(prepare.call_count, 0 if qsa_only else 6)
            self.assertEqual(plan.call_count, 0 if qsa_only else 3)
            if qsa_only:
                uses.assert_not_called()

    def test_work_uses_active_requests_with_capacity_sized_buffers(self):
        for cls in (PagedRuntime, Qwen4ExpRuntime):
            for capacity in (1, 2, 4):
                runner = object.__new__(Runner)
                runner.runtime = cls()
                vars(runner).update(
                    _plan_short_drafts=False,
                    model=SimpleNamespace(eps=1e-5, model=SimpleNamespace(inv_freq=None)),
                    geo=None, arena=ops.Arena(), max_num_seqs=capacity,
                    num_slots=max(12, 8*capacity), decode_plan=object(),
                    decode_ws_bytes=4096, block_size=16, kv_int8=False, qsa_format=0,
                    d_mscale=None, tap_at={}, x=st.empty(40, 8), taps=None,
                    ple_emb=st.empty(40, 0), trunk_streams=None, mtp_streams=None)
                runner.runtime._qsa = lambda r: False
                runner.runtime._qsa_shape = lambda r, b: (None, None)
                runner.runtime._ple_layout = lambda r, rows, prefill: (False, 0, 0)
                runner.runtime._has_state = lambda r, b: None
                runner.runtime._qsa_jobs = lambda r, b: []
                for active in range(1, capacity+1):
                    batch = SimpleNamespace(input_ids=st.zeros(active*10),
                        seq_lens=st.zeros(active), batch_size=active, is_prefill=False)
                    with patch('snowllm.ops.paged_decode_num_slots',
                               side_effect=lambda n: max(12, 8*n)) as slots:
                        ctx = runner.runtime.context(runner, batch)
                    slots.assert_called_once_with(active)
                    self.assertEqual(ctx.num_slots, max(12, 8*active))
                    self.assertLessEqual(ctx.num_slots, runner.num_slots)
                    self.assertIs(ctx.decode_plan, runner.decode_plan)


if __name__ == '__main__':
    unittest.main()
