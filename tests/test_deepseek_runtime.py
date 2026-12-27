# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import _capi, ops
from snowllm.engine.runner import Runner
from snowllm.engine.block_manager import BlockAllocator
from snowllm.engine.speculative.dspark import DSparkDecoder
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.speculative.dflash import DFlashDecoder
from snowllm.models.deepseek_v4 import weights

import _tensor_reference as reference


TEST_TAGS = ('gpu', 'unit')


class DeepSeekRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = ops.geometry_id()
        if previous >= 0:
            cls.addClassCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_DEEPSEEK_V4_FLASH)

    def test_shared_draft_pages_grow_atomically_and_release(self):
        for kind, windowed in ((DSparkDecoder, False), (DSparkDecoder, True),
                               (DFlashDecoder, False)):
            with self.subTest(kind=kind.__name__, windowed=windowed):
                decoder = object.__new__(kind)
                decoder.windowed, decoder.max_blocks_per_seq, decoder.block = windowed, 3, 5
                decoder.runner = SimpleNamespace(block_size=16)
                decoder.blocks = BlockAllocator(4, 16)
                decoder.scheduler, decoder.sampling = Mock(), Mock()
                request = Request([0] * 100, SamplingParams(), num_prefilled=24)
                decoder.confidence = {request: [.9]}
                self.assertTrue(decoder.grow(request, 16))
                self.assertEqual(len(request.draft_blocks), 3)
                held, free = list(request.draft_blocks), list(decoder.blocks.free)
                self.assertEqual(decoder.grow(request, 64), windowed)
                self.assertEqual(request.draft_blocks, held)
                self.assertEqual(decoder.blocks.free, free)
                decoder.release(request)
                self.assertFalse(request.draft_blocks)
                self.assertFalse(decoder.confidence)
                self.assertFalse(any(decoder.blocks.ref))
                decoder.scheduler.reset.assert_called_once_with()
                if kind is DFlashDecoder:
                    decoder.sampling.release.assert_called_once_with(request)

    def test_ragged_decode_preserves_sequence_boundaries_with_either_offset_source(self):
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
        from snowllm.engine.inputs import synthetic_batch

        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.max_num_seqs = 2
        batch = synthetic_batch([1, 3], 1, seq_lens=[17, 35], host_seq_lens=[17, 35],
                                state_indices=[1, 0])
        device_offsets = batch.cu_seqlens
        for host, device in (([0, 1, 4], None), (None, device_offsets),
                             ([0, 1, 4], device_offsets)):
            with self.subTest(host=host, device=device is not None):
                batch.host_cu_seqlens, batch.cu_seqlens = host, device
                self.assertEqual(runner.runtime._spans(runner, batch), ([16, 32], [1, 3], [1, 0]))

    def test_decode_graph_warmup_respects_a_subpage_prefill_chunk(self):
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
        from snowllm.engine.forward_context import DecodeShape

        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.max_prefill_tokens, runner.block_size, runner.ring_blocks = 3, 16, 2
        runner.geo = SimpleNamespace(v41=False)
        runner.cache = Mock()
        runner.cache.plan.raw_blocks = 4
        runner.runtime._prepare_batch = lambda r, batch: (batch, 'decode')
        runner.runtime._graph_values = lambda r, batch: {}
        runner.forward = Mock()
        cases = list(runner._graph_cases(DecodeShape(2, 2)))
        self.assertEqual(len(cases), 1)
        batches = [c.args[0] for c in runner.forward.call_args_list]
        self.assertEqual([b.num_tokens for b in batches], [3, 3])
        self.assertEqual([b.slot_mapping.tolist() for b in batches], [[0, 1, 2], [16, 17, 18]])
        self.assertEqual([b.state_indices.item() for b in batches], [0, 1])

    def test_wide_verification_preserves_the_first_queries_sliding_window(self):
        from snowllm import tensor as st
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
        from snowllm.engine.forward_context import i32
        from snowllm.models.deepseek_v4.pools import Pool

        window, page, history, width = 128, 16, 512, 161
        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.geo = SimpleNamespace(sliding_window=window)
        runner.block_size, runner.T = page, width
        pages = runner.runtime._ring_blocks(runner, 1)
        end = history + width
        blocks = BlockAllocator(pages, page, ring=pages).alloc(ops.kv_blocks_for(end, page))
        table = i32([blocks])
        pool = Pool(ops.Slabs(), pages, 512, page)
        pool.k.zero_()
        positions = st.arange(history, end, dtype=st.int32, device="cuda")
        slots = ops.resolve_slots(table, st.zeros_like(positions), positions, page)
        pool.write(st.ones(width, 512, dtype=st.bfloat16, device="cuda"), slots)

        query = st.zeros(width, 64, 512, dtype=st.bfloat16, device="cuda")
        out = st.empty_like(query)
        sinks = st.full((64,), -st.inf, device="cuda")
        total, qmap = ops.prefill_q_plan([width])
        scratch = st.empty(ops.dsv4_attention_scratch_bytes(total, False),
                              dtype=st.uint8, device="cuda")
        ops.dsv4_attention(query, pool.k, out, i32([0, width]), table, i32([end]), qmap,
                           total, 1., sinks, window, page, scratch)
        # Zero queries give each visible value the same weight. Only verification rows contain ones.
        expected = st.arange(1, width + 1, device="cuda").clamp_max(window) / window
        reference.assert_close(out, expected.to(out.dtype)[:, None, None].expand_as(out),
                                   rtol=0, atol=0)

    def test_ragged_accepted_prefixes_skip_rejected_rows(self):
        for kind in (DSparkDecoder, DFlashDecoder):
            with self.subTest(kind=kind.__name__):
                decoder = object.__new__(kind)
                table = object()
                decoder._draft_table = Mock(return_value=table)
                decoder._write_ctx = Mock()
                batch = [Request([0] * n, SamplingParams(), out=[1, 2], pos_delta=delta)
                         for n, delta in ((10, 2), (20, -3), (30, 7))]
                self.assertIs(decoder._write_prefixes(batch, [2, 0, 3], [3, 1, 4]), table)
                decoder._write_ctx.assert_called_once_with(
                    [0, 1, 4, 5, 6], [0, 0, 2, 2, 2], [9, 10, 28, 29, 30],
                    [11, 12, 35, 36, 37], table)

    def test_vision_routes_share_workspace_sized_for_the_largest_native_requirement(self):
        from contextlib import nullcontext
        from snowllm import tensor as st
        from snowllm.models.deepseek_v4 import vq_moe

        arena = SimpleNamespace(new=st.empty, flat=lambda n, dtype: st.empty(n, dtype=dtype),
                                frame=nullcontext)
        ctx = SimpleNamespace(arena=arena, modality_runs=((0, 2, False), (2, 6, True)))
        experts = SimpleNamespace(layout=SimpleNamespace(hidden=1))
        moe = vq_moe.VQMoE(None, 'text', experts, None, None, None, lambda ctx, x: x, chunk_size=4)
        moe.vision_bias = 'image'
        with patch.object(vq_moe, 'vq_moe_workspace_bytes', side_effect=lambda n, *_: {2: 9, 4: 7, 6: 8}[n]), \
             patch.object(vq_moe, 'execute_vq') as launch:
            moe(ctx, st.zeros(6, 1))
        self.assertEqual([(len(c.args[1]), c.args[3], c.args[9].nbytes) for c in launch.call_args_list],
                         [(2, 'text', 9), (4, 'image', 9)])

    def test_grouped_output_projection_reads_the_weight_once(self):
        name, raw = 'blk.0.attn_output_a.weight', object()
        reader = SimpleNamespace(raw=Mock(return_value=raw),
                                 gguf={name: SimpleNamespace(quant=SimpleNamespace(name='Q4_K'))})
        geo = SimpleNamespace(o_lora_rank=128, q_dim=768, o_groups=3)
        packed = [object(), object(), object()]
        with patch.object(weights, 'pack_kquant', side_effect=packed) as pack:
            self.assertEqual(weights._output_a(reader, 'blk.0.', geo), packed)
        reader.raw.assert_called_once_with(name)
        self.assertEqual([call.args for call in pack.call_args_list],
                         [(raw, 4, 128, 256, row) for row in (0, 128, 256)])


if __name__ == '__main__':
    unittest.main()
