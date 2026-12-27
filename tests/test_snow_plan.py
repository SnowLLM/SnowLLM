# SPDX-License-Identifier: Apache-2.0
import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from snowllm import tensor as st

from snowllm import ops, snow
from snowllm.engine.forward_context import ForwardContext, with_forward_context
from snowllm.ops._common import dry_alloc
from snowllm.ops.disk_moe import OffloadInklingMoE
from snowllm.snow import layout, storage

TEST_TAGS = ('gpu', 'unit', 'planner')


@snow.plan(stage=snow.PREFILL)
def branching(rows, logits, stage):
    m = snow.rows(rows)
    if snow.static(stage):
        if snow.dynamic(m <= 4):
            x = snow.full((m, 3), 7., device='cuda')
            if snow.dynamic(logits):
                extra = snow.ones_like(x)
                x = ops.allocation.add_into(x, x, extra)
        else:
            x = snow.full((m, 3), 3., device='cuda')
    else:
        x = snow.zeros(m, 3, device='cuda')
    out = snow.empty_like(x)
    ops.copy_tensor(out, x)
    return out


class PlanTest(unittest.TestCase):
    def test_forward_context_covers_rewritten_branches(self):
        class Model(st.nn.Module):
            @with_forward_context
            @snow.rewrite
            def forward(self, ctx):
                rows = ctx.M if snow.constexpr(ctx.batch.is_prefill) else 1
                if snow.dyn_if(ctx.batch.need_logits):
                    out = snow.ones(rows, device="cuda")
                else:
                    out = snow.zeros(rows, device="cuda")
                return out

        model, arena = Model(), ops.Arena()
        batch = SimpleNamespace(is_prefill=True, need_logits=False)
        ctx = ForwardContext(batch, 2, 1e-6, ops.Path.PREFILL, arena, ("branches",))
        arena.plan(ctx.plan_key, ctx.M, lambda: model(ctx))
        arena.freeze(arena.planner.high)
        arena.planner.buf = arena.buf
        with arena.activate():
            for flag in (True, False):
                batch.need_logits = flag
                np.testing.assert_array_equal(model(ctx).cpu().numpy(), int(flag))
                self.assertIsNone(arena.planner.active)
            batch.is_prefill = False
            with self.assertRaisesRegex(snow.PlanError, "static changed"):
                model(ctx)
            self.assertIsNone(arena.planner.active)

    def test_device_copy_dry_run_preserves_existing_storage(self):
        host = st.arange(64, dtype=st.float32)
        with dry_alloc() as dry:
            x = snow.to_device(host, dtype=st.bfloat16)
            size = dry.device
            self.assertGreater(size, 0)
            self.assertIs(snow.to_device(x), x)
            self.assertEqual(dry.peak_device, size)
        actual = snow.to_device(host, dtype=st.bfloat16)
        self.assertIs(snow.to_device(actual), actual)
        np.testing.assert_array_equal(actual.cpu().numpy(), host.bfloat16().numpy())

    def test_mixed_joins_and_dtype_width_in_arena(self):
        def walk():
            a = snow.ones(3, device='cuda', dtype=st.bfloat16)
            b = snow.zeros(3, device='cuda', dtype=st.float32)
            return snow.cat((a, b)), snow.stack((b, a), dim=-1), snow.empty(
                7, device='cuda', dtype=st.float8_e4m3fn)

        arena = ops.Arena()
        flat, rows, raw = arena.execute(('join',), 3, walk)
        np.testing.assert_array_equal(flat.cpu().numpy(), [1., 1., 1., 0., 0., 0.])
        np.testing.assert_array_equal(rows.cpu().numpy(), [[0., 1.]] * 3)
        self.assertEqual(raw.nbytes, 7)
        with self.assertRaises(ValueError):
            arena.workspace(-1)

    def test_trace_and_replay_nested_paths(self):
        arena = ops.Arena()
        key = ('branches',)
        for rows, flag in [(9, False), (1, True), (4, False), (5, True), (3, True)]:
            got = arena.execute(key, rows, lambda: branching(rows, flag, True))
            np.testing.assert_array_equal(got.cpu().numpy(), 7 + int(flag) if rows <= 4 else 3)
        plan = arena.planner.plans[key]
        self.assertEqual(plan.records, tuple(sorted(plan.records)))
        self.assertEqual([v[2] for v in plan.records if v[1] == 0][0], 4*3*4)
        self.assertFalse(plan.overlaps())
        self.assertIsNotNone(plan.report()['solver_reason'])
        with self.assertRaisesRegex(snow.PlanError, 'static changed'):
            arena.execute(key, 2, lambda: branching(2, True, False))

    def test_joined_views_keep_both_inputs_live(self):
        def walk(flag):
            value = snow.cond(flag, lambda: snow.ones(2048, device="cuda"),
                              lambda: snow.full((2048,), 2., device="cuda"))[:16]
            scratch = snow.zeros(2048, device="cuda")
            return value, scratch
        for mode in ('uses', 'references'):
            a = ops.Arena()
            for flag in (True, False):
                v, tmp = a.execute(('alias',), 1, lambda: walk(flag), lifetimes=mode)
                np.testing.assert_array_equal(v.cpu().numpy(), 1 if flag else 2)
                np.testing.assert_array_equal(tmp.cpu().numpy(), 0)

    def test_trace_intervals_and_alignment(self):
        records = [(1, 5, 15, 8), (2, 1, 4, 8), (2, 5, 16, 8), (3, 2, 16, 16)]
        for backend in (layout._backend(), None):
            with patch.object(layout, '_backend', return_value=backend):
                offsets, high = snow.pack(records)
            self.assertGreaterEqual(high, 20)
            self.assertEqual(offsets[2] % 16, 0)
            self.assertTrue(offsets[5]+16 <= offsets[1] or offsets[1]+4 <= offsets[5])
        for record in [(2, 1, 7, 3), (1, 8, -1, 4), (1, 2), (1 << 63, 1, 1, 1)]:
            with self.assertRaises(snow.PlanError):
                snow.pack([record])

    def test_moe_disk_chunk_tail_and_single_walk(self):
        cache = OffloadInklingMoE.__new__(OffloadInklingMoE)
        cache.store = SimpleNamespace(execution=contextlib.nullcontext, mode='all', dry=False)
        cache.rows, cache.full, cache.cache_rows = 4, False, 4
        cache.remap = lambda ids: None
        def activate(x, ids, prefill):
            tmp = snow.empty_like(x)
            return ops.copy_tensor(tmp, x), None
        module = SimpleNamespace(topk=1, activate=activate,
                                 down=lambda x, ids, prefill, plan: x[:, None, :])
        arena = ops.Arena()
        data = snow.arange(11*64, device='cuda', dtype=st.float32).reshape(11, 64)
        ids = snow.zeros(11, 1, dtype=st.int32, device='cuda')
        for count in (11, 3, 8, 5, 1):
            got = arena.execute(('disk',), count,
                                lambda: cache.project(module, data[:count], ids[:count], True))
            np.testing.assert_array_equal(got[:, 0].cpu().numpy(), data[:count].cpu().numpy())
        self.assertFalse(arena.planner.plans[('disk',)].overlaps())

    def test_snow_storage_survives_aliases_and_dlpack(self):
        device = st.cuda.current_device()
        initial = storage.allocated_bytes(device)
        x = snow.full((7, 8), 3., dtype=st.float32, device='cuda')
        self.assertEqual(st.cuda.memory_allocated(), initial + x.nbytes)
        y = snow.from_dlpack(x[1:])
        self.assertEqual(y.data_ptr(), x.data_ptr() + 32)
        del x
        self.assertEqual(storage.allocated_bytes(device), initial + 7*8*4)
        self.assertEqual(y.sum().item(), 144)
        del y
        self.assertEqual(storage.allocated_bytes(device), initial)
