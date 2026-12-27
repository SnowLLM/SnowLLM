# SPDX-License-Identifier: Apache-2.0
import unittest
import warnings
import weakref
from unittest.mock import patch

from snowllm import ops, tensor as st
from snowllm.checkpoint.weight_pool import plan_weights
from snowllm.models import placement
from snowllm.ops import _common
from snowllm.ops.trace import PlanMismatch
from snowllm.tensor import core

TEST_TAGS = ('gpu', 'unit', 'planner')


class WeightPoolTests(unittest.TestCase):
    def test_large_weights_keep_wide_alignment_after_small_vectors(self):
        def build():
            return [ops.empty_bytes(n) for n in (20, 128, 65540, 65536)]

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        with plan.materialize() as padding:
            tensors = build()
        start = tensors[0].data_ptr()
        self.assertEqual([t.data_ptr() - start for t in tensors], [0, 512, 65536, 196608])
        self.assertEqual(plan.device, 262144)
        self.assertEqual(sum(t.nbytes for t in tensors) + padding[None], plan.device)

    def test_equal_sized_temporary_alignment_and_peak(self):
        n = 512 + 4

        def build():
            first = ops.zero_bytes(n)
            scratch = ops.empty_bytes(n)
            if not scratch.is_meta:
                self.assertIs(first.untyped_storage().owner, scratch.untyped_storage().owner)
                self.assertEqual(scratch.data_ptr(), first.data_ptr() + 1024)
                scratch.fill_(7)
            del scratch
            second = st.empty(n, dtype=st.uint8, device='cuda')
            return first, first[512:], second

        with ops.dry_load() as dry:
            probe, plan = plan_weights(dry, build)
            self.assertTrue(probe[0].is_meta)
            self.assertEqual((dry.device, dry.peak_device), (2 * n, 2 * n))
        self.assertEqual(plan.device, 1024 + n)
        self.assertEqual(plan.peak_device, plan.device)
        self.assertEqual(plan.scratch_bytes, 0)
        with patch.object(st.cuda, 'malloc', wraps=st.cuda.malloc) as malloc:
            with plan.materialize() as padding:
                first, tail, second = build()
        self.assertEqual([c.args[0] for c in malloc.call_args_list], [plan.device])
        self.assertEqual(padding, {None: 508})
        a, b = first.untyped_storage(), second.untyped_storage()
        self.assertIsNot(a, b)
        self.assertIs(a.owner, b.owner)
        self.assertIs(a, tail.untyped_storage())
        self.assertEqual((a.nbytes(), b.nbytes(), tail.storage_offset()), (n, n, 512))
        self.assertEqual(first.data_ptr() % 512, 0)
        self.assertEqual(second.data_ptr() - first.data_ptr(), 1024)
        tail.copy_(st.arange(4, dtype=st.uint8))
        second.zero_()
        self.assertEqual(first[-4:].cpu().tolist(), [0, 1, 2, 3])

    def test_dry_then_load_overlapping_temporaries(self):
        def build():
            left = ops.empty_bytes(1024)
            right = ops.empty_bytes(512)
            first = ops.empty_bytes(512)
            if not first.is_meta:
                self.assertEqual(left.data_ptr(), first.data_ptr() + 1024)
                self.assertEqual(right.data_ptr(), first.data_ptr() + 512)
            del right
            middle = ops.empty_bytes(512)
            del left
            return first, middle, ops.empty_bytes(1024)

        with patch.object(st.cuda, 'malloc', wraps=st.cuda.malloc) as malloc:
            with ops.dry_load() as dry:
                probe, plan = plan_weights(dry, build)
                self.assertTrue(all(x.is_meta for x in probe))
            malloc.assert_not_called()
            self.assertEqual((plan.device, plan.peak_device), (2048, 2048))
            with plan.materialize():
                result = build()
            self.assertEqual([c.args[0] for c in malloc.call_args_list], [2048])
            self.assertEqual([x.data_ptr() - result[0].data_ptr() for x in result], [0, 512, 1024])

    def test_long_lived_temporary_needs_its_own_bytes(self):
        def build():
            first = ops.empty_bytes(512)
            stage = ops.empty_bytes(1024)
            second = ops.empty_bytes(1024)
            if not stage.is_meta:
                self.assertIsNone(stage.untyped_storage().owner)
            del stage
            return first, second

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual((plan.device, plan.peak_device), (1536, 2560))
        self.assertEqual(plan.scratch_bytes, 1024)
        with plan.materialize():
            first, second = build()
        self.assertEqual(second.data_ptr() - first.data_ptr(), 512)

    def test_workspace_reuses_a_hole_between_equal_size_allocations(self):
        def build():
            first = ops.empty_bytes(512)
            left, right = ops.empty_bytes(512), ops.empty_bytes(512)
            tail = ops.empty_bytes(512)
            if not first.is_meta:
                self.assertEqual(tail.data_ptr(), first.data_ptr() + 512)
                self.assertEqual({left.data_ptr(), right.data_ptr()},
                                 {workspace.data_ptr(), workspace.data_ptr() + 512})
                freed = left.data_ptr()
            del tail
            last = ops.empty_bytes(512)
            del left
            reuse = ops.empty_bytes(512)
            if not first.is_meta:
                self.assertEqual(reuse.data_ptr(), freed)
                self.assertIs(reuse.untyped_storage().owner, workspace)
            return first, last

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual((plan.device, plan.scratch_bytes, plan.peak_device), (1024, 1024, 2048))
        workspace = st.empty(plan.scratch_bytes, dtype=st.uint8, device='cuda').fill_(9)
        with patch.object(st.cuda, 'malloc', wraps=st.cuda.malloc) as malloc:
            with plan.materialize(workspace=workspace):
                first, last = build()
        self.assertEqual([c.args[0] for c in malloc.call_args_list], [1024])
        self.assertEqual(last.data_ptr(), first.data_ptr() + 512)
        self.assertEqual(workspace.cpu().tolist(), [9] * 1024)

    def test_single_weight_can_share_a_size_with_workspace(self):
        def build():
            weight = ops.empty_bytes(64)
            temp = ops.empty_bytes(64)
            if not weight.is_meta:
                self.assertIsNone(weight.untyped_storage().owner)
                self.assertEqual(temp.data_ptr(), workspace.data_ptr())
            return weight

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual((plan.sizes, plan.device, plan.scratch_bytes), ({}, 64, 64))
        workspace = st.empty(64, dtype=st.uint8, device='cuda')
        with plan.materialize(workspace) as padding:
            weight = build()
        self.assertEqual(padding, {})
        self.assertNotEqual(weight.data_ptr(), workspace.data_ptr())

    def test_workspace_is_checked_before_use(self):
        def build():
            ops.empty_bytes(512)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        workspace = st.empty(1024, dtype=st.uint8, device='cuda')
        for invalid, reason in ((workspace[:511], 'needs 512 bytes'),
                                (workspace[1:513], 'aligned'),
                                (workspace[::2], 'contiguous'),
                                (workspace.view(st.int32), 'uint8'),
                                (st.empty(512, dtype=st.uint8), 'GPU')):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                with plan.materialize(invalid):
                    self.fail('invalid workspace accepted')
        with self.assertRaisesRegex(ValueError, 'same GPU'), plan.materialize(workspace):
            st.empty(512, dtype=st.uint8, device=workspace.device.index + 1)

    def test_workspace_view_blocks_overwrite_and_must_not_escape(self):
        def build():
            ops.empty_bytes(512)
            ops.empty_bytes(512)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual(plan.scratch_bytes, 512)
        workspace = st.empty(512, dtype=st.uint8, device='cuda')
        with self.assertRaisesRegex(PlanMismatch, 'escaped'), plan.materialize(workspace):
            view = ops.zero_bytes(512)[8:12]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                other = ops.empty_bytes(512).fill_(7)
            self.assertTrue(any(w.category is RuntimeWarning and 'lifetime differs' in str(w.message)
                                for w in caught))
            self.assertIsNone(other.untyped_storage().owner)
            self.assertEqual(view.cpu().tolist(), [0] * 4)
        del view
        with plan.materialize(workspace):
            build()

    def test_workspace_stream_switch_and_handoff(self):
        def build():
            for _ in range(3):
                ops.empty_bytes(512)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        workspace = st.empty(plan.scratch_bytes, dtype=st.uint8, device='cuda')
        other = st.cuda.Stream()
        with patch.object(st.cuda, 'synchronize', wraps=st.cuda.synchronize) as synchronize:
            with plan.materialize(workspace):
                ops.empty_bytes(512)
                synchronize.assert_not_called()
                with st.cuda.stream(other):
                    ops.empty_bytes(512)
                    ops.empty_bytes(512)
                    self.assertEqual(synchronize.call_count, 1)
            self.assertEqual(synchronize.call_count, 2)

    def test_packing_output_outlives_both_inputs(self):
        def build():
            first = ops.empty_bytes(512)
            a, b = ops.empty_bytes(512), ops.empty_bytes(512)
            raw = ops.empty_bytes(1024)
            del a, b
            packed = ops.empty_bytes(1024)
            del raw
            return first, packed, ops.empty_bytes(1024)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual((plan.device, plan.peak_device), (2560, 2560))
        with patch.object(st.cuda, 'malloc', wraps=st.cuda.malloc) as malloc:
            with plan.materialize():
                result = build()
            self.assertEqual([c.args[0] for c in malloc.call_args_list], [2560])
            self.assertEqual(result[-1].data_ptr() - result[0].data_ptr(), 1536)

    def test_unexpected_live_view_blocks_reuse(self):
        def build(hold):
            first = ops.empty_bytes(512)
            scratch = ops.zero_bytes(1024)
            if hold:
                view = scratch[4:8]
            del scratch
            last = ops.empty_bytes(1024)
            if hold:
                last.fill_(1)
                self.assertIsNone(last.untyped_storage().owner)
                self.assertEqual(view.cpu().tolist(), [0] * 4)
            return first, last

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, lambda: build(False))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with plan.materialize():
                result = build(True)
        self.assertTrue(any(w.category is RuntimeWarning and 'lifetime differs' in str(w.message)
                            for w in caught))
        self.assertIsNotNone(result[0].untyped_storage().owner)

    def test_transient_before_any_weights_does_not_precharge_slab(self):
        def build():
            a = ops.empty_bytes(512)
            b = ops.empty_bytes(2048)
            del a, b
            return ops.empty_bytes(512), ops.empty_bytes(512)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual((plan.device, plan.peak_device), (1024, 2560))

    def test_move_one_layer_with_only_views_alive(self):
        def build():
            layers = []
            for i in range(2):
                with placement.place(None, 'dense', i):
                    base = ops.empty_bytes(64).copy_(st.arange(64, dtype=st.uint8))
                    layers.append([base[5:35:3], base[51:], ops.zero_bytes(64)[8:]])
            return layers

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build, automatic=True)
        self.assertEqual(plan.device, 2 * (512 + 64))
        self.assertEqual(plan.movable_bytes, {('dense', 0): 128, ('dense', 1): 128})
        with placement.capture_allocations() as refs, plan.materialize() as padding:
            layers = build()
        self.assertEqual(padding, {('dense', 0): 448, ('dense', 1): 448})
        old = weakref.ref(layers[0][0].untyped_storage().owner)
        other = layers[1][0].data_ptr()
        self.assertIsNot(old(), layers[1][0].untyped_storage().owner)
        before = st.cuda.memory_allocated()
        mapping = placement.DeviceMap(frozenset({'dense'}), {}, layers={'dense': frozenset({0})})
        with _common.capture_host_mappings() as owned:
            placement.apply_device_map(layers, refs, mapping)
        self.assertIsNone(old())
        self.assertEqual(before - st.cuda.memory_allocated(), 512 + 64)
        self.assertEqual(layers[1][0].data_ptr(), other)
        self.assertFalse(ops.host_mapped(layers[1][0]))
        self.assertTrue(all(ops.host_mapped(t) for t in layers[0]))
        x, y = layers[0][:2]
        self.assertIs(x.untyped_storage(), y.untyped_storage())
        self.assertEqual((x.storage_offset(), x.stride(), y.storage_offset()), (5, (3,), 51))
        self.assertEqual(x.as_strided((64,), (1,), 0).cpu().tolist(), list(range(64)))
        del x, y, layers
        _common.release_unused_host_mappings(owned)
        self.assertFalse(owned)

    def test_projected_storage_ledger_matches_fresh_placements(self):
        def build(dmap):
            small = ops.empty_bytes(20)
            work = ops.empty_bytes(512)
            del work
            with placement.place(dmap, 'dense', 0):
                left = ops.empty_bytes(65540)
            with placement.place(dmap, 'dense', 1):
                right = ops.empty_bytes(65536)
            # This transient mapping has no placement scope. It contributes
            # to peak pinned memory, but not the retained weight mappings.
            with ops.host_memory():
                stage = ops.empty_bytes(128)
            del stage
            return small, left[8:], left[:16], right

        with ops.dry_load() as dry:
            probe, original = plan_weights(dry, lambda: build(None), automatic=True, unified=True)
        del probe
        sizes = {0: 65540, 1: 65536}
        # Removing the last GPU matrix eliminates the tail where work could fit.
        for layers, packed, scratch in (((0,), 131072, 0), ((1,), 131076, 0),
                                        ((0, 1), 20, 512), ((), 262144, 0)):
            dmap = placement.DeviceMap(frozenset({'dense'}), {'dense': sum(sizes.values())},
                                       layers={'dense': frozenset(layers)}, per_layer={'dense': sizes})
            with self.subTest(layers=layers):
                plan, ledger = original.trace.project(dmap, automatic=True, unified=True)
                mapped = sum(_common._host_buffer_size(sizes[i]) for i in layers)
                self.assertEqual(ledger.host, sum(sizes[i] for i in layers))
                self.assertEqual(ledger.device + ledger.host, 20 + sum(sizes.values()))
                self.assertEqual((ledger.pinned_host, ledger.mapped_host_bytes), (mapped, mapped))
                self.assertEqual(ledger.peak_host, mapped + _common._host_buffer_size(128))
                self.assertEqual((plan.device, plan.scratch_bytes, plan.peak_device),
                                 (packed, scratch, packed + scratch))
                with ops.dry_load() as fresh:
                    probe, expected = plan_weights(dry=fresh, build=lambda: build(dmap),
                                                   automatic=True, unified=True)
                    for name in ('device', 'peak_device', 'host', 'pinned_host', 'mapped_host_bytes', 'peak_host'):
                        self.assertEqual(getattr(ledger, name), getattr(fresh, name), name)
                    for name in ('sizes', 'padding', 'device', 'peak_device', 'scratch_bytes'):
                        self.assertEqual(getattr(plan, name), getattr(expected, name), name)
                del probe

    def test_projected_equal_size_storages_follow_the_plan_without_a_layer_map(self):
        def build():
            with placement.place(None, 'experts', 3):
                scratch = ops.empty_bytes(512)
                view = scratch[8:16]
                del scratch
                weight = ops.empty_bytes(512)
                x, y = weight[5:35:3], weight[51:]
                del weight
                fixed = st.empty(512, dtype=st.uint8, device='cuda')
                if not fixed.is_meta:
                    # The scratch view is still live here, even though the
                    # allocating tensor was dropped before the weight.
                    self.assertFalse(ops.host_mapped(view))
                    self.assertNotEqual(fixed.data_ptr(), view.untyped_storage().data_ptr())
                    borrowed = view.untyped_storage().data_ptr()
                del view
                tail = st.empty(512, dtype=st.uint8, device='cuda')
                if not tail.is_meta:
                    self.assertEqual(tail.data_ptr(), borrowed)
                return x, y, fixed, tail

        with ops.dry_load() as dry:
            probe, original = plan_weights(dry, build, automatic=True, unified=True)
        del probe
        self.assertEqual(original.movable_bytes, {('experts', 3): 512})
        dmap = placement.DeviceMap(frozenset({'experts'}), {'experts': 512},
                                   layers={'experts': frozenset({3})}, per_layer={'experts': {3: 512}})
        plan, ledger = original.trace.project(dmap, automatic=True, unified=True)
        self.assertEqual((plan.device, plan.scratch_bytes, ledger.host), (1024, 0, 512))
        self.assertEqual(ledger.mapped_host_bytes, _common._host_buffer_size(512))
        slab = st.empty(plan.device, dtype=st.uint8, device='cuda')
        before = ops.host_pinned_bytes()
        with _common.capture_host_mappings() as owned, plan.materialize(buffer=slab):
            x, y, fixed, tail = build()
        self.assertEqual(ops.host_pinned_bytes() - before, ledger.pinned_host)
        self.assertTrue(ops.host_mapped(x))
        self.assertIs(x.untyped_storage(), y.untyped_storage())
        self.assertEqual((x.storage_offset(), x.stride(), y.storage_offset()), (5, (3,), 51))
        self.assertEqual((fixed.data_ptr(), tail.data_ptr()), (slab.data_ptr(), slab.data_ptr() + 512))
        del x, y
        _common.release_unused_host_mappings(owned)
        self.assertFalse(owned)
        self.assertEqual(ops.host_pinned_bytes(), before)

    def test_host_only_projection_rejects_wrong_placement_size_and_missing_storage(self):
        def build(n):
            with placement.place(None, 'head'):
                return ops.empty_bytes(n)

        with ops.dry_load() as dry:
            probe, original = plan_weights(dry, lambda: build(64), automatic=True, unified=True)
        del probe
        dmap = placement.DeviceMap(frozenset({'head'}), {'head': 64})
        plan, _ = original.trace.project(dmap, automatic=True, unified=True)
        self.assertEqual(plan.device, 0)
        with self.assertRaises(PlanMismatch), plan.materialize():
            pass
        with self.assertRaises(PlanMismatch), plan.materialize():
            weight = build(65)
        # A GPU allocation with the right shape must not pass as mapped host memory.
        wrong = st.empty(64, dtype=st.uint8, device='cuda')
        with (patch.object(_common, '_pinned', return_value=wrong),
              self.assertRaises(PlanMismatch), plan.materialize()):
            weight = build(64)

    def test_fixed_and_movable_swap_cannot_silently_change_devices(self):
        with ops.dry_load() as dry:
            def build():
                with placement.place(None, 'dense', 0):
                    return st.empty(64, dtype=st.uint8, device='cuda'), ops.empty_bytes(64)
            probe, baseline = plan_weights(dry, build, automatic=True, unified=True)
        del probe
        dmap = placement.DeviceMap(frozenset({'dense'}), {'dense': 64})
        plan, _ = baseline.trace.project(dmap, automatic=True, unified=True)
        with (self.assertRaisesRegex(PlanMismatch, 'allocation kind'),
              plan.materialize(), placement.place(None, 'dense', 0)):
            ops.empty_bytes(64)

    def test_mtp_storage_follows_projection_even_when_decoder_omits_map(self):
        from types import SimpleNamespace
        from snowllm.checkpoint import loader
        from snowllm.models.qwen4exp import weights

        class StopAtDecoder(Exception):
            pass

        calls = []
        geo = SimpleNamespace(layer_types=['full_attention'] * 3)

        def decoder(w, i, stg, geometry, **kw):
            self.assertEqual(i, 3)
            # Simulate a special layer that retains the group but loses dmap.
            with placement.place(None, 'experts', i):
                raise StopAtDecoder(ops.empty_bytes(1024))

        def build(dmap):
            calls.append(ops.drying() is not None)
            try:
                weights.load_mtp(None, None, geo, len(geo.layer_types), dmap)
            except StopAtDecoder as captured:
                return SimpleNamespace(weight=captured.args[0], bias=ops.empty_bytes(16))
            self.fail('missing MTP decoder')

        kv = dict(memory_auto=True, host_offload_allowed=True, minimum_host_savings=1024, util=1.)
        with (patch.object(weights, 'load_decoder_layer', decoder),
              patch.object(placement, 'auto_budget', return_value=1 << 24),
              _common.capture_host_mappings() as owned):
            target = loader._place_model(build, {}, kv, 'auto', None, 0, 'all', None)
        self.assertEqual(calls, [True, False])
        self.assertEqual(target.device_map.host_bytes, 1024)
        self.assertTrue(target.device_map.on_host('experts', 3))
        self.assertTrue(ops.host_mapped(target.weight))
        self.assertFalse(ops.host_mapped(target.bias))
        del target
        _common.release_unused_host_mappings(owned)
        self.assertFalse(owned)

    def test_qwen4_mtp_honors_planned_expert_placement(self):
        from types import SimpleNamespace
        from snowllm.models.qwen4exp import weights

        # Stop after the first MTP allocation, before reading actual weights.
        class Captured(Exception):
            pass

        geo = SimpleNamespace(layer_types=['full_attention'] * 3)
        source = SimpleNamespace(has=lambda key: key == 'mtp.fc.weight')
        for selected in (0, 3):
            dmap = placement.DeviceMap(frozenset({'experts'}), {},
                                       layers={'experts': frozenset({selected})})

            def decoder(w, i, stg, geometry, dmap=None, **kw):
                self.assertEqual(i, len(geo.layer_types))
                with placement.place(dmap, 'experts', i):
                    raise Captured(ops.empty_bytes(512))

            def build():
                with self.assertRaises(Captured) as allocation:
                    weights.load_weights(source, {}, range(3), False, True, device_map=dmap)
                return allocation.exception.args[0]

            with (self.subTest(selected=selected), ops.dry_load() as dry,
                  patch.object(weights.Qwen4ExpGeometry, 'from_config', return_value=geo),
                  patch.object(weights, 'Staging'),
                  patch.object(weights, 'load_decoder_layer', side_effect=decoder)):
                tensor, plan = plan_weights(dry, build, automatic=True, unified=True)
                self.assertEqual(plan.device, 0 if selected == 3 else 512)
                self.assertEqual(bool(dry.mapped_host_bytes), selected == 3)

    def test_movable_bytes_count_only_retained_device_storage(self):
        dmap = placement.DeviceMap(frozenset({'dense'}), {}, layers={'dense': frozenset({0})})

        def build():
            with placement.place(dmap, 'dense', 0):
                host = ops.empty_bytes(64)
            with placement.place(dmap, 'dense', 1):
                ops.empty_bytes(128)
                fixed = st.empty(256, dtype=st.uint8, device='cuda')
                weight = ops.empty_bytes(512)
            return host, fixed, weight[8:], weight[:16]

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        self.assertEqual(plan.movable_bytes, {('dense', 1): 512})

    def test_mapped_weight_does_not_consume_device_slot(self):
        def build():
            with ops.host_memory():
                host = ops.empty_bytes(64)
            return host, ops.empty_bytes(64), ops.empty_bytes(64)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
            self.assertEqual((dry.host, plan.device), (64, 576))
        with _common.capture_host_mappings() as owned, plan.materialize():
            host, a, b = build()
        self.assertTrue(ops.host_mapped(host))
        self.assertEqual(b.data_ptr() - a.data_ptr(), 512)
        self.assertIs(a.untyped_storage().owner, b.untyped_storage().owner)
        del host
        _common.release_unused_host_mappings(owned)
        self.assertFalse(owned)

    def test_oom_fallback_and_scope_restoration(self):
        def build():
            return ops.empty_bytes(64), ops.empty_bytes(64)

        with ops.dry_load() as dry:
            _, plan = plan_weights(dry, build)
        calls, malloc = [], st.cuda.malloc

        def constrained(n, *args, **kw):
            calls.append(n)
            if n == 576:
                raise st.OutOfMemoryError('out of memory')
            return malloc(n, *args, **kw)

        outer = []
        with core.device_storage(lambda n, dev: outer.append(n)):
            with patch.object(st.cuda, 'malloc', constrained), plan.materialize() as padding:
                a, b = build()
            self.assertEqual(padding, {})
            self.assertEqual(calls, [576, 64, 64])
            self.assertIsNone(a.untyped_storage().owner)
            self.assertIsNone(b.untyped_storage().owner)
            ops.empty_bytes(17)
            with self.assertRaisesRegex(RuntimeError, 'interrupted'), plan.materialize():
                ops.empty_bytes(64)
                raise RuntimeError('interrupted')
            ops.empty_bytes(18)
        self.assertEqual(outer, [17, 18])
        with plan.materialize():
            a, b = build()
        self.assertEqual(b.data_ptr() - a.data_ptr(), 512)


if __name__ == '__main__':
    unittest.main()
