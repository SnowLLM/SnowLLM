# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from snowllm import tensor as st

from snowllm import _capi, ops
from snowllm.ops.allocation import result_tensor
from snowllm.engine.runner import Runner
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.engine.cache_resources import PagedResources
from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
from snowllm.engine.forward_context import Dsv4Walker
from snowllm.models.gemma4.runtime import GemmaRuntime
from snowllm.engine.inputs import synthetic_batch
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime
from snowllm.engine.resources import ProbeGroup, plan_activations
from snowllm.models.deepseek_v4.dspark import DSparkDraft, Workspace
from snowllm.models.gemma4.model import Gemma4TextModel
from snowllm.models.glm5_next import layers as glm
from snowllm.models.projection import Linear
from snowllm.models.qwen4exp.ple import PleTable
from snowllm.models.vision import VisionGeometry, VisionModel

TEST_TAGS = ('gpu', 'unit', 'planner')


def randn(*shape, dtype=st.float32, device='cpu'):
    a = np.random.default_rng(852).standard_normal(shape, dtype=np.float32)
    return st.from_numpy(a).to(dtype=dtype, device=device)


def equal(a, b):
    return np.array_equal(a.cpu().numpy(), b.cpu().numpy())


class CopyLinear:
    def forward(self, x, out=None, scratch=None, act=0):
        return ops.copy_tensor(result_tensor(out, x), x)


class SnowModelOpsTest(unittest.TestCase):
    def test_returned_outputs_survive_scratch_and_replay_without_device_allocations(self):
        rows, width = 7, 512
        x = randn(rows, width, device='cuda', dtype=st.bfloat16)
        gamma = randn(width, device='cuda', dtype=st.bfloat16)
        w = ops.gemm_bf16_shuffle_b(randn(width, width, device='cuda', dtype=st.bfloat16), width, width)
        gate, up, expected = (st.empty_like(x) for _ in range(3))
        self.assertIs(ops.project_packed(x, w, out=gate), gate)
        self.assertIs(ops.rmsnorm_rows(x, gamma, out=up, eps=1e-5), up)
        self.assertIs(ops.swiglu(gate, up, out=expected), expected)
        arena = ops.Arena()
        key = ('returned_outputs',)

        def forward():
            gate = ops.project_packed(x, w, n=width)
            up = ops.rmsnorm_rows(x, gamma, eps=1e-5)
            return gate, ops.swiglu(gate, up)

        arena.execute(key, rows, forward)
        self.assertFalse(arena.planner.plans[key].overlaps())
        with arena.activate():
            arena.planner.begin(key)
            arena.reset()
            try:
                before = st.cuda.allocation_count()
                actual_gate, actual = forward()
                self.assertEqual(st.cuda.allocation_count(), before)
            finally:
                arena.end_plan()
        self.assertFalse(arena.planner.missed)
        for result, reference in ((actual_gate, gate), (actual, expected)):
            self.assertEqual(result.untyped_storage().data_ptr(), arena.buf.data_ptr())
            self.assertTrue(equal(result, reference))

    def test_deepseek_probes_distinguish_prefill_from_decode(self):
        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.max_num_seqs, runner.plan_activations, runner.model = 1, False, None
        runner.walker = SimpleNamespace(context=lambda model, batch, cache:
                                        SimpleNamespace(plan_key=(batch.ced_stage, batch.is_prefill)))
        def batch(*args, is_prefill=True, **kwargs):
            return SimpleNamespace(is_prefill=is_prefill)
        cache = SimpleNamespace(plan=SimpleNamespace(batch=batch), reset=lambda slot: None)
        with ops.dry_load():
            for v41 in (False, True):
                runner.geo = SimpleNamespace(v41=v41, sliding_window=4)
                groups = runner.runtime._activation_groups(runner, cache, 8, [1, 4])
                keys = [probe.key for group in groups for probe in group.probes]
                self.assertEqual(keys[-2:], [('full', False)] * 2)
                self.assertTrue(all(prefill for _, prefill in keys[:-2]))
                self.assertEqual(keys[0], ('encoder' if v41 else 'full', True))

    def test_dspark_uses_prepared_context_metadata_and_markov_plans(self):
        if _capi.geometry_id() >= 0:
            self.addCleanup(_capi.select_geometry, _capi.geometry_id())
        _capi.select_geometry(_capi.GEO_DEEPSEEK_V4_FLASH)
        arena = ops.Arena()
        block, slots, width, vocab, rank = 5, 3, 512, 512, 64
        geo = SimpleNamespace(hidden=256, hc_mult=4, eps=1e-6, v41=False, vocab_size=vocab)
        def stack(ctx, *, embedded, pre_head):
            ctx.open()
            bank = ctx.arena.new(ctx.M, geo.hc_mult, geo.hidden)[:, 0]
            ops.copy_tensor(bank, embedded)
            batch = ctx.batch
            if not bank.is_meta:
                for t in (batch.input_ids, batch.seq_of_row, batch.q_block_map,
                          batch.cu_seqlens, batch.state_indices):
                    self.assertEqual(t.untyped_storage().data_ptr(), arena.buf.data_ptr())
                self.assertEqual(batch.seq_of_row.tolist(), [i // block for i in range(ctx.M)])
                self.assertEqual(batch.cu_seqlens.tolist(), list(range(0, ctx.M + 1, block)))
            result = arena.copy(bank)
            ctx.close()
            return result
        stack.geo, stack.layers = geo, ()
        stack.rope = lambda ctx, pos, compressed: (arena.new(len(pos), 8), arena.new(len(pos), 8))
        def rand(*shape):
            return randn(*shape, dtype=st.bfloat16, device='cuda').mul_(.02)
        draft = DSparkDraft(Dsv4Walker(arena, 18), stack,
                            SimpleNamespace(stack=geo, fc_k=width, markov_rank=rank), (),
                            rand(geo.hidden, width), None, rand(vocab, rank), rand(vocab, rank))
        draft.cache = SimpleNamespace(plan=SimpleNamespace(raw_blocks=slots))
        with ops.dry_load():
            cases = list(Workspace(draft).cases(draft, 32, slots, block, 16, 18))
        plan_activations(arena, [ProbeGroup(cases)])
        arena.freeze(arena.bytes_after())
        arena.planner.buf = arena.buf
        for count in (1, 2, 3):
            n = count * block
            positions = st.arange(n, device='cuda')
            mapping = positions.int()
            feats = draft.context_feature(rand(n, width))
            draft.write_context(feats, positions, mapping)
            noise = rand(n, geo.hidden)
            table = st.zeros(count, 1, dtype=st.int32, device='cuda')
            lengths = st.full((count,), block, dtype=st.int32, device='cuda')
            result = draft.forward(noise, positions, mapping, table, lengths)
            self.assertTrue(equal(noise, result))
            base = randn(n, vocab, device='cuda')
            anchor = positions[:count]
            expected = ops.dspark_markov(base, draft.markov_w1, draft.markov_w2, anchor,
                                         block, fp32_bias=True)
            self.assertTrue(equal(draft.markov(base, anchor, block), expected))
        self.assertFalse(arena.planner.missed)
        self.assertIsNone(arena.planner.active)

    def test_gemma_logits_branch_replays_prefill_and_decode_at_one_row(self):
        vocab, width = 256, 512
        raw = st.from_numpy(np.random.default_rng(10).integers(256, size=(vocab, width // 32, 34), dtype=np.uint8))
        raw[..., :2].view(st.float16).fill_(.003)
        cfg = dict(hidden_size=width, vocab_size=vocab, head_dim=256, global_head_dim=512,
                   layer_types=[], num_attention_heads=1, num_key_value_heads=1,
                   num_global_key_value_heads=1, num_experts_per_tok=1, rms_norm_eps=1e-6,
                   final_logit_softcapping=30., rope_parameters=dict(
                       sliding_attention=dict(rope_theta=1e4), full_attention=dict(rope_theta=1e6)))

        def build():
            matrix = Linear.from_kquant(raw.flatten().cuda(), 8, vocab, width, dtype=st.float32)
            weights = SimpleNamespace(embed=matrix, head=matrix, norm=st.ones(width, device='cuda'),
                                      layers=[], rope_freqs=st.ones(256, device='cuda'))
            return Gemma4TextModel(cfg, weights)

        runner = object.__new__(Runner)
        runner.runtime = GemmaRuntime()
        runner.model = build()
        runner.arena = arena = ops.Arena()
        runner.n_eager_forwards, runner.drafting = 0, True
        runner.runtime._attention_caches = lambda r, batch: None
        with ops.dry_load():
            runner.model.planning_model = build()
            for prefill, lengths in ((True, [3, 2]), (False, [1, 1])):
                probe = synthetic_batch(lengths, 1, last_row=[0, 1], is_prefill=prefill, need_logits=False)
                key = runner.runtime.context(runner, probe).plan_key
                arena.plan(key, probe.num_tokens, lambda: runner._forward_eager(probe), lifetimes='uses')
        arena.freeze(arena.planner.high)
        arena.planner.buf = arena.buf
        for prefill, n in ((True, 3), (True, 1), (False, 1)):
            batch = synthetic_batch([n], 1, input_ids=list(range(n)), last_row=[n-1], is_prefill=prefill)
            expected = runner.model.normalize(runner.model.embed_tokens(batch.input_ids[-1:]))
            logits = runner.model.logits_from_normalized(expected)
            for need in (False, True, False):
                batch.need_logits = need
                result = runner._forward_eager(batch)
                if need:
                    self.assertTrue(equal(result, logits))
                    self.assertTrue(equal(runner.last_hidden, expected))
                else:
                    self.assertIsNone(result)
                    self.assertIsNone(runner.last_hidden)
        self.assertFalse(arena.planner.missed)

    def test_glm_projection_does_not_cache_a_nested_workspace(self):
        projection = glm.Projection(16, 16, st.empty(16, 16, dtype=st.bfloat16, device='cuda'))
        arena = ops.Arena()
        x = randn(3, 32, device='cuda', dtype=st.bfloat16)[:, ::2]
        out = st.empty(3, 16, device='cuda', dtype=x.dtype)

        def project(layer, source, destination, workspace):
            self.assertTrue(source.is_contiguous())
            self.assertEqual(workspace.numel(), 128)
            ops.copy_tensor(destination, source)
            return destination

        with patch.object(glm, 'projection_plan', return_value=(16, 16, 128, True)), \
                patch.object(glm, 'projection', project):
            arena.execute(('glm_projection',), len(x), lambda: projection(None, x, out=out))
        self.assertIsNone(projection._decode_ws)
        self.assertTrue(equal(x, out))

    def test_vision_replays_staged_inputs_and_keeps_outputs(self):
        g = VisionGeometry(depth=0, hidden=128, num_heads=2, intermediate=128, spatial_merge=1,
                           out_hidden=128, num_pos=16, in_channels=2, patch_size=8, temporal_patch_size=1)
        grid = st.tensor([[1, 2, 2], [1, 2, 2]])
        pixels = randn(8, g.patch_in)
        table = randn(g.num_pos, g.hidden, device='cuda', dtype=st.bfloat16)
        merger = dict(norm_w=st.ones_like(table[0]), norm_b=st.zeros_like(table[0]),
                      fc1=CopyLinear(), fc2=CopyLinear())
        model = VisionModel(CopyLinear(), table, [], merger, g)
        first = model.forward(pixels, grid)
        keep = first.clone()
        other = model.forward(-pixels, grid)
        self.assertFalse(equal(first, other))
        self.assertTrue(equal(first, keep))
        self.assertTrue(equal(first, model.forward(pixels.cuda(), grid)))
        self.assertTrue(equal(first, model.forward(pixels.bfloat16().cuda(), grid)))
        self.assertEqual(len(model._plans), 2)

    def test_ple_reuses_buffers_for_dense_and_unaligned_packed_rows(self):
        from snowllm import capacity
        if _capi.geometry_id() >= 0:
            self.addCleanup(_capi.select_geometry, _capi.geometry_id())
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        n = 65
        geo = SimpleNamespace(ple_head_dim=160, ple_heads=16, ple_embed_dim=2560, hidden=2560,
                              index_topk=0)
        rows = np.tile(np.arange(geo.ple_heads, dtype=np.int64), (n, 1))
        rng = np.random.default_rng(5)
        for quant in ('F8_E4M3', 'IQ4_NL'):
            with self.subTest(quant=quant), patch(
                    'snowllm.models.qwen4exp.runtime.IQ4ReadStream.create', return_value=None):
                table = PleTable.__new__(PleTable)
                table.geo, table.quant, table.rows = geo, quant, geo.ple_heads
                table.reader = Mock()
                table.reader.workspace_bytes.return_value = 0
                table._copied, table.file_stream = st.cuda.Event(), None
                if quant == 'F8_E4M3':
                    table.scale, table.row_bytes = 0.031, geo.ple_head_dim
                    raw = randn(n, geo.ple_embed_dim).to(st.float8_e4m3fn)
                    expected = raw.float().mul_(table.scale).cuda()
                    raw = raw.view(st.uint8).numpy()
                else:
                    table.row_bytes = geo.ple_head_dim // 32 * 18
                    raw = rng.integers(256, size=(rows.size * 5, 18), dtype=np.uint8)
                    raw[:, :2] = rng.normal(size=(len(raw), 1)).astype(np.float16).view(np.uint8)
                    raw = raw.reshape(n, -1)
                    expected = dequantize(st.from_numpy(raw).flatten().cuda(), quant,
                                          n * geo.ple_embed_dim, st.float32).view(n, -1)
                runner = object.__new__(Runner)
                runner.runtime = Qwen4ExpRuntime()
                runner.allow_device_decode = False
                runner.ple_table, runner.geo = table, geo
                runner.num_taps, runner.num_spec, runner.decode_rows = 0, 0, 1
                runner.draft_geo, runner.roll_forward = None, False
                runner.model = SimpleNamespace(ple_table=table, mtp=None, layers=[], modules=lambda: [],
                                               lm_head=SimpleNamespace())
                resources = PagedResources(runner)
                self.addCleanup(resources.close)
                before = capacity._host_reserved
                planned = resources.outputs.host_bytes_for(n)
                self.assertGreater(planned, 0)
                resources.prepare(n)
                table.reader.prepare_rows.assert_called_once_with(n * geo.ple_heads)
                self.assertEqual(table.pageable_bytes, raw.nbytes)
                self.assertEqual(capacity._host_reserved - before, planned + table.pageable_bytes)
                size = ops.ple_prepared_bytes(n)
                self.assertGreater(size, 0)
                packed = st.empty(size, dtype=st.uint8, device='cuda')
                ops.ple_pack_fp32(expected, packed, 0, n)
                staging = table._staging.host
                scratch = runner.ple_gather_buffer
                for lo, hi in ((0, 33), (33, n)):
                    runner.runtime._gather(runner, rows[lo:hi], lo, hi, n, raw[lo:hi])
                actual = runner.ple_emb.view(st.uint8).view(-1)[:size]
                self.assertTrue(equal(actual, packed))
                runner.runtime._gather(runner, rows[:3], 0, 3, raw=raw[:3])
                self.assertTrue(equal(runner.ple_emb[:3], expected[:3].bfloat16()))
                self.assertIs(table._staging.host, staging)
                self.assertIs(runner.ple_gather_buffer, scratch)
                resources.release()
                self.assertIsNone(table._tile)
                self.assertIsNone(table._staging)


if __name__ == '__main__':
    unittest.main()
