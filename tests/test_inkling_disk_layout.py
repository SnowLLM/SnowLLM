# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

from snowllm import _capi, ops, tensor as st
from snowllm.models.inkling2.experts import ExpertProjection, InklingMoE, ResidentInklingMoE
from snowllm.models.placement import DeviceMap
from snowllm.ops import disk_moe
from snowllm.ops._common import dry_alloc


TEST_TAGS = ('gpu', 'unit', 'planner')


def layer(index):
    module = InklingMoE.__new__(InklingMoE)
    module.topk, module.intermediate = 8, 1152
    module.gate_cap = module.up_cap = 7.
    module.router = st.empty((128, 2304), dtype=st.float32, device='meta')
    module.gate_up = ExpertProjection(st.empty((128, 2304, 2304), dtype=st.bfloat16, device='meta'), None)
    module.down = ExpertProjection(st.empty((128, 2304, 1152), dtype=st.bfloat16, device='meta'), None)
    module.backend = disk_moe.bind_inkling(module, index) or ResidentInklingMoE()
    return module


class InklingDiskLayoutTests(unittest.TestCase):
    def setUp(self):
        if (previous := _capi.geometry_id()) >= 0:
            self.addCleanup(_capi.select_geometry, previous)
        ops.select_geometry(_capi.GEO_INKLING2_MINI)
        self.x = st.empty((17, 2304), dtype=st.bfloat16, device='meta')
        self.ids = st.empty((17, 8), dtype=st.int32, device='meta')
        self.catalog = disk_moe.Catalog()
        with ops.dry_load(), disk_moe.building(self.catalog):
            layer(0)
            layer(1)

    def placed(self, mode, slots, limit, *, adaptive=True):
        dmap = DeviceMap(frozenset({'experts'}), {}, {'experts': frozenset({0})})
        with ops.dry_load():
            store = disk_moe.Store(self.catalog, dmap, 8, mode, slots, None, limit,
                                   adaptive_layout=adaptive)
            self.addCleanup(store.close)
            with disk_moe.building(store):
                return store, layer(0), layer(1)

    def project(self, module, n):
        return module.backend.project(module, self.x[:n], self.ids[:n], True)

    def test_one_layout_replays_host_full_and_partial_expert_caches(self):
        store, host, narrow = self.placed('all', 16, 2)
        self.assertIsNone(host.cache)
        self.assertFalse(narrow.cache.full)
        _, _, full = self.placed('all', 16, 17)
        _, _, down = self.placed('down', 24, 3)
        _, _, full_down = self.placed('down', 8, 17)
        self.assertTrue(full.cache.full and full_down.cache.full)
        key = ('inkling',)
        for source in (narrow, host):
            arena = ops.Arena()
            with disk_moe.plan_expert_workspace(store):
                arena.plan(key, 17, lambda: self.project(source, 17), lifetimes='uses')
            plan = arena.planner.plans[key]
            self.assertFalse(plan.overlaps())
            arena.planner.buf = st.empty(plan.high, device='meta', dtype=st.uint8)
            with arena.activate(), dry_alloc(), patch.object(_capi.lib, 'snowllm_tensor_copy', return_value=0):
                for module in (host, narrow, down, full, full_down):
                    for n in (17, 8, 2, 1):
                        with self.subTest(source=source.cache, cache=module.cache, rows=n):
                            self.assertTrue(arena.planner.begin(key))
                            out = self.project(module, n)
                            arena.end_plan()
                            self.assertEqual(tuple(out.shape), (n, 8, 2304))
                            self.assertEqual(arena.planner.seq, plan.control.stop)

    def test_resident_layer_skips_chunk_and_second_sort(self):
        _, fixed_host, _ = self.placed('all', 16, 2, adaptive=False)
        for module in (layer(0), fixed_host):
            self.assertFalse(module.adaptive_layout)
            trace, _ = ops.Arena().trace(lambda: self.project(module, 8), lifetimes='uses')
            self.assertEqual(len(trace.owned), 4)
