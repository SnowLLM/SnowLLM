# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

from snowllm import ops, snow, tensor as st
from snowllm.ops.trace import PlanMismatch

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class ArenaViewTests(unittest.TestCase):
    def test_cpu_branches_keep_the_upload_in_the_plan(self):
        arena = ops.Arena()

        def walk():
            host = snow.cond(flag, lambda: st.ones(7), lambda: st.zeros(7))
            return snow.to_device(host)

        for flag in (True, False):
            with patch.object(st.cuda, 'memcpy') as transfer:
                out = arena.execute(('cpu_join',), 1, walk)
            transfer.assert_called_once()
            self.assertTrue(out.is_cuda)
            self.assertEqual(out.nbytes, 28)

    def test_same_device_transfers_keep_the_next_allocation_in_sync(self):
        arena = ops.Arena()
        resident = st.empty(7, dtype=st.float32, device='cuda')

        def walk():
            x = arena.new(7, dtype=st.float32)
            self.assertIs(snow.to_device(x), x)
            self.assertIs(snow.to_device(resident), resident)
            self.assertIs(resident.to(x), resident)
            self.assertIs(resident.to(x.device), resident)
            return arena.new(20, dtype=st.int32)

        out = arena.execute(('transfers',), 1, walk)
        self.assertEqual(out.shape, (20,))

    def test_replay_uses_the_current_workspace_slice(self):
        arena = ops.Arena()
        key = ('views',)

        def walk(rows):
            return (arena.new(rows, 3), arena.new(dtype=st.int64), arena.workspace(7),
                    arena.flat(5, st.float32), arena.new(2, 0, 3))

        arena.plan(key, 8, lambda: walk(8))
        plan = arena.planner.plans[key]
        for base, rows in ((16, 8), (32, 2), (64, 0)):
            buf = st.zeros(plan.high + base, dtype=st.uint8)
            arena.planner.buf = buf[base:]
            self.assertTrue(arena.planner.begin(key))
            views = walk(rows)
            arena.end_plan()
            self.assertEqual([v.shape for v in views], [(rows, 3), (), (7,), (5,), (2, 0, 3)])
            for i, view in enumerate(views):
                offset = base + plan.offset[i]
                ref = buf[offset:offset + view.nbytes].view(view.dtype).view(view.shape)
                self.assertIs(view.untyped_storage(), buf.untyped_storage())
                self.assertEqual(view.storage_offset(), ref.storage_offset())
                self.assertEqual(view.stride(), ref.stride())
            views[1].fill_(42)
            self.assertEqual(buf[base + plan.offset[1]:][:8].view(st.int64).item(), 42)

    def test_replay_rejects_invalid_placements(self):
        arena = ops.Arena()
        key = ('views',)
        arena.plan(key, 8, lambda: arena.new(8, dtype=st.float32))
        buf = st.empty(128, dtype=st.uint8)
        for workspace in (buf[32:48], buf[1:], buf[::2]):
            arena.planner.buf = workspace
            arena.planner.begin(key)
            with self.assertRaises(PlanMismatch):
                arena.new(8, dtype=st.float32)
            arena.end_plan()
        arena.planner.buf = buf
        for shape, dtype in (((9,), st.float32), ((8,), st.int32), ((2, 4), st.float32)):
            arena.planner.begin(key)
            with self.assertRaises(PlanMismatch):
                arena.new(*shape, dtype=dtype)
            arena.end_plan()
