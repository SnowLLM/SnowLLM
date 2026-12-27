# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import numpy as np

import _tensor_reference as ref
from snowllm import _capi, ops, tensor as st

TEST_TAGS = ('gpu', 'unit', 'numerical')


def i32(values):
    return st.tensor(values, dtype=st.int32, device="cuda")


def random_bf16(rng, *shape):
    return ref.randn(*shape, dtype=st.bfloat16, generator=rng, device="cuda") * 0.0625


def weights(g, rng):
    return ops.LinearAttnWeights(
        ops.linear_in_proj_shuffle_w(random_bf16(rng, g.lin_in_proj_n_pad, g.hidden)),
        random_bf16(rng, g.lin_conv_dim, g.lin_conv_k),
        st.from_numpy(rng.random(g.lin_num_v_heads, dtype=np.float32)).cuda(),
        st.from_numpy(rng.random(g.lin_num_v_heads, dtype=np.float32)).cuda(),
        random_bf16(rng, g.lin_head_v),
        ops.linear_out_proj_shuffle_w(random_bf16(rng, g.hidden, g.lin_value_dim)))


def buffers(g, slots, rng):
    return (random_bf16(rng, slots, g.lin_conv_state, g.lin_conv_dim),
            ref.randn(slots, g.lin_num_v_heads, g.lin_head_k, g.lin_head_v, generator=rng, device="cuda"))


@unittest.skipUnless(hasattr(_capi.lib, 'snowllm_linear_commit') and st.cuda.is_available(),
                     'requires packed linear commit')
class LinearCommitTests(unittest.TestCase):
    def setUp(self):
        self.original = ops.geometry_id()
        self.rng = np.random.default_rng(73)

    def tearDown(self):
        if self.original >= 0:
            ops.select_geometry(self.original)

    def exact(self, x, y):
        self.assertTrue(np.isfinite(ref.array(x)).all())
        self.assertTrue(ref.equal(x.view(st.uint8), y.view(st.uint8)))

    def test_commit_table_follows_moved_weights(self):
        from snowllm.engine.cache_resources import PagedResources
        from snowllm.models import placement
        from snowllm.models.qwen3_5.layers import GatedDeltaNet

        ops.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        g = ops.geo()
        with placement.capture_allocations() as refs, placement.place(None, 'dense', 0):
            scale = ops.empty_shaped((g.lin_num_v_heads,), st.float32)
            bias = ops.empty_shaped(scale.shape, st.float32)
            buf = ops.empty_bytes(128).view(st.bfloat16)
            attn = GatedDeltaNet(ops.LinearAttnWeights(buf, buf, scale, bias, buf, buf))
        model = st.nn.Module()
        model.layers = st.nn.ModuleList([attn])
        model.mtp, model.lm_head = None, st.nn.Module()
        runner = SimpleNamespace(model=model, geo=g, max_num_seqs=1, slots_per_request=2,
                                 T=8, decode_rows=8, roll_forward=True)
        resources = model.runtime_resources = PagedResources(runner)
        resources.states.allocate()
        self.addCleanup(resources.close)
        mapping = placement.DeviceMap(frozenset(('dense',)), {})
        placement.apply_device_map(model, refs, mapping)
        self.assertTrue(all(ops.host_mapped(t) for t in attn.w.t[2:4]))
        expected = [v.data_ptr() for v in (*attn.retain, *attn.w.t[2:4], *attn.state)]
        self.assertEqual(runner.linear_table.cpu().tolist(), [expected])

    def test_only_verified_batches_replay_deferred_graphs(self):
        from snowllm.engine.inputs import synthetic_batch
        from snowllm.engine.paged import PagedRuntime
        from snowllm.engine.runner import Runner

        ops.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        runner.resources = SimpleNamespace(linear_retain_rows=32)
        runner.linear_table, runner.linear_heads = object(), object()
        for width, verify in ((32, True), (32, False), (1, True), (33, True)):
            defer = width <= runner.resources.linear_retain_rows and ops.linear_defer_snapshots(width)
            key = None if defer and not verify else (1, width)
            b = synthetic_batch([width], 4, verify=verify, state_indices=list(range(width)))
            prepared, graph_key = runner.runtime._prepare_batch(runner, b)
            self.assertEqual(graph_key, key)
            self.assertIs(prepared.linear_table, runner.linear_table if verify and defer else None)

    def test_selected_snapshots(self):
        for geometry in (_capi.GEO_QWEN4_35B_A3B, _capi.GEO_QWEN38_FLASH_NEXT,
                         _capi.GEO_QWEN36_35B_A3B, _capi.GEO_QWEN36_27B):
            with self.subTest(geometry=geometry):
                ops.select_geometry(geometry)
                self.snapshots(ops.geo())

    def snapshots(self, g):
        B, T = 2, 32
        rows = B*T
        w = weights(g, self.rng)
        x = random_bf16(self.rng, rows, g.hidden)
        ws = ops.empty_bytes(ops.fused_linear_attn_workspace_bytes(rows, ops.Path.DECODE))
        cu, ones = i32([0, T, rows]), i32([1, 1])
        slots, kept = i32(list(range(rows))), i32([1, T])
        heads = st.empty_like(kept)
        original = buffers(g, rows, self.rng)
        candidate = tuple(v.clone() for v in original)
        retain = tuple(ops.empty_bytes(v) for v in ops.linear_attn_retain_bytes(rows))
        table = st.tensor([[v.data_ptr() for v in (*retain, *w.t[2:4], *candidate)]],
                             dtype=st.int64, device="cuda")
        out, expected = st.empty_like(x), st.empty_like(x)

        def run():
            ops.copy_tensor(heads, slots[::T])
            ops.fused_linear_attn(x, w, cu, None, heads, *candidate, ws, out, B,
                                  ops.Path.DECODE, ones, retain=retain)
            ops.linear_commit(table, slots, kept, T, per_token=True)

        run()
        for src, dst in zip(original, candidate):
            dst.copy_(src)
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            run()
        live = [0, T]
        for count in (1, 2, 3, 17, 31, 32):
            positions = [ops.linear_state_slots(b, live[b], T, T) for b in range(B)]
            slots.copy_(i32(positions).flatten())
            counts = [count, T+1-count]
            kept.copy_(i32(counts))
            x.copy_(random_bf16(self.rng, *x.shape))
            ops.fused_linear_attn(x, w, cu, None, slots, *original, ws, expected, B,
                                  ops.Path.DECODE, ones)
            graph.replay()
            self.exact(expected, out)
            live = [p[k-1] for p, k in zip(positions, counts)]
            for src, dst in zip(original, candidate):
                for index in live:
                    self.exact(src[index], dst[index])

    def test_ragged_advance(self):
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        g = ops.geo()
        w = weights(g, self.rng)
        slots, kept, cu = i32([1, 0]), i32([2, 6]), i32([0, 3, 11])
        layers = []
        for _ in range(2):
            retain = tuple(random_bf16(self.rng, k // 2) for k in ops.linear_attn_retain_bytes(11))
            src = buffers(g, 2, self.rng)
            dst = tuple(v.clone() for v in src)
            ops.linear_attn_advance(retain, w, slots, kept, *src, 2, 8, cu)
            layers.append((retain, src, dst))
        table = st.tensor([[v.data_ptr() for v in (*r, *w.t[2:4], *dst)]
                              for r, _, dst in layers], device="cuda", dtype=st.int64)
        ops.linear_commit(table, slots, kept, 8, per_token=False, cu_seqlens=cu)
        for _, src, dst in layers:
            for a, b in zip(src, dst):
                self.exact(a, b)


if __name__ == '__main__':
    unittest.main()
