# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import torch

from snowllm import _capi, ops

TEST_TAGS = ('gpu', 'unit', 'numerical')


def i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def random_bf16(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.0625


def weights(g):
    return ops.LinearAttnWeights(
        ops.linear_in_proj_shuffle_w(random_bf16(g.lin_in_proj_n_pad, g.hidden)),
        random_bf16(g.lin_conv_dim, g.lin_conv_k),
        torch.rand(g.lin_num_v_heads, device="cuda"),
        torch.rand(g.lin_num_v_heads, device="cuda"),
        random_bf16(g.lin_head_v),
        ops.linear_out_proj_shuffle_w(random_bf16(g.hidden, g.lin_value_dim)))


def buffers(g, slots):
    return (random_bf16(slots, g.lin_conv_state, g.lin_conv_dim),
            torch.randn(slots, g.lin_num_v_heads, g.lin_head_k, g.lin_head_v, device="cuda"))


@unittest.skipUnless(hasattr(_capi.lib, 'snowllm_linear_commit') and torch.cuda.is_available(),
                     'requires packed linear commit')
class LinearCommitTests(unittest.TestCase):
    def setUp(self):
        self.original = ops.geometry_id()
        torch.manual_seed(73)

    def tearDown(self):
        if self.original >= 0:
            ops.select_geometry(self.original)

    def exact(self, x, y):
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)))

    @torch.inference_mode()
    def test_commit_table_follows_moved_weights(self):
        from snowllm.engine.cache_resources import QwenResources
        from snowllm.models import placement
        from snowllm.models.qwen3_5.layers import GatedDeltaNet

        ops.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        g = ops.geo()
        with placement.capture_allocations() as refs, placement.place(None, 'dense', 0):
            scale = ops.empty_shaped((g.lin_num_v_heads,), torch.float32)
            bias = ops.empty_shaped(scale.shape, torch.float32)
            buf = ops.empty_bytes(128).view(torch.bfloat16)
            attn = GatedDeltaNet(ops.LinearAttnWeights(buf, buf, scale, bias, buf, buf))
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([attn])
        model.mtp, model.lm_head = None, torch.nn.Module()
        runner = SimpleNamespace(model=model, geo=g, max_num_seqs=1, slots_per_request=2,
                                 T=8, decode_rows=8, roll_forward=True)
        resources = model.runtime_resources = QwenResources(runner)
        resources.states.allocate()
        self.addCleanup(resources.close)
        mapping = placement.DeviceMap(frozenset(('dense',)), {})
        placement.apply_device_map(model, refs, mapping)
        self.assertTrue(all(ops.host_mapped(t) for t in attn.w.t[2:4]))
        expected = [v.data_ptr() for v in (*attn.retain, *attn.w.t[2:4], *attn.state)]
        self.assertEqual(runner.linear_table.cpu().tolist(), [expected])

    def test_only_verified_batches_replay_deferred_graphs(self):
        from snowllm.engine.inputs import synthetic_batch
        from snowllm.engine.qwen_runner import QwenRunner

        ops.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        runner = object.__new__(QwenRunner)
        runner.resources = SimpleNamespace(linear_retain_rows=32)
        runner.linear_table, runner.linear_heads = object(), object()
        for width, verify in ((32, True), (32, False), (1, True), (33, True)):
            defer = width <= runner.resources.linear_retain_rows and ops.linear_defer_snapshots(width)
            key = None if defer and not verify else (1, width)
            b = synthetic_batch([width], 4, verify=verify, state_indices=list(range(width)))
            prepared, graph_key = runner._prepare_batch(b)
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
        w = weights(g)
        x = random_bf16(rows, g.hidden)
        ws = ops.empty_bytes(ops.fused_linear_attn_workspace_bytes(rows, ops.Path.DECODE))
        cu, ones = i32([0, T, rows]), i32([1, 1])
        slots, kept = i32(list(range(rows))), i32([1, T])
        heads = torch.empty_like(kept)
        original = buffers(g, rows)
        candidate = tuple(v.clone() for v in original)
        retain = tuple(ops.empty_bytes(v) for v in ops.linear_attn_retain_bytes(rows))
        table = torch.tensor([[v.data_ptr() for v in (*retain, *w.t[2:4], *candidate)]],
                             dtype=torch.int64, device="cuda")
        out, expected = torch.empty_like(x), torch.empty_like(x)

        def run():
            ops.copy_tensor(heads, slots[::T])
            ops.fused_linear_attn(x, w, cu, None, heads, *candidate, ws, out, B,
                                  ops.Path.DECODE, ones, retain=retain)
            ops.linear_commit(table, slots, kept, T, per_token=True)

        run()
        for src, dst in zip(original, candidate):
            dst.copy_(src)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        live = [0, T]
        for count in (1, 2, 3, 17, 31, 32):
            positions = [ops.linear_state_slots(b, live[b], T, T) for b in range(B)]
            slots.copy_(i32(positions).flatten())
            counts = [count, T+1-count]
            kept.copy_(i32(counts))
            x.copy_(random_bf16(*x.shape))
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
        w = weights(g)
        slots, kept, cu = i32([1, 0]), i32([2, 6]), i32([0, 3, 11])
        layers = []
        for _ in range(2):
            retain = tuple(random_bf16(k // 2) for k in ops.linear_attn_retain_bytes(11))
            src = buffers(g, 2)
            dst = tuple(v.clone() for v in src)
            ops.linear_attn_advance(retain, w, slots, kept, *src, 2, 8, cu)
            layers.append((retain, src, dst))
        table = torch.tensor([[v.data_ptr() for v in (*r, *w.t[2:4], *dst)]
                              for r, _, dst in layers], device="cuda", dtype=torch.int64)
        ops.linear_commit(table, slots, kept, 8, per_token=False, cu_seqlens=cu)
        for _, src, dst in layers:
            for a, b in zip(src, dst):
                self.exact(a, b)


if __name__ == '__main__':
    unittest.main()
