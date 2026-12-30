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
        from snowllm import tensor as st
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
        from snowllm.engine.forward_context import DecodeShape
        from snowllm.engine.host_io import HostArena

        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.max_prefill_tokens, runner.block_size, runner.ring_blocks = 3, 16, 2
        runner.geo = SimpleNamespace(v41=False)
        runner.cache = Mock()
        runner.cache.plan.create_inputs.return_value = HostArena()
        runner.max_num_seqs, runner.T, runner.max_blocks_per_seq = 2, 2, 2
        runner.host_messages = False
        runner.create_inputs()
        runner.cache.plan.raw_blocks = 4
        runner.runtime._prepare_batch = lambda r, batch: (batch, 'decode')
        runner.runtime._graph_values = lambda r, batch: {}
        batches = []
        runner.forward = lambda b: batches.append((b.num_tokens, b.slot_mapping.tolist(), b.state_indices.item()))
        count = st.cuda.allocation_count()
        cases = list(runner._graph_cases(DecodeShape(2, 2)))
        self.assertEqual(len(cases), 1)
        self.assertEqual(st.cuda.allocation_count(), count)
        self.assertEqual(batches, [(3, [0, 1, 2], 0), (3, [16, 17, 18], 1)])
        runner._graph_table = st.empty(2, 1, dtype=st.int32, device='cuda')
        runner.max_prefill_tokens, runner.max_blocks_per_seq = 16, 1
        runner.create_inputs()
        batches.clear()
        self.assertEqual(len(list(runner._graph_cases(DecodeShape(2, 2)))), 1)
        self.assertEqual(batches, [(14, list(range(14)), 0), (14, list(range(16, 30)), 1)])

    def test_graph_reads_rebuilt_compression_inputs_across_shapes(self):
        from snowllm import tensor as st
        from snowllm.engine.cache import CacheStorage, PagedHistory, RequestState
        from snowllm.engine.forward_context import DecodeShape
        from snowllm.engine.graphs import capture_graph
        from snowllm.models.deepseek_v4.compression import Compression
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime

        page = ops.KV_BLOCK_SIZES[0]
        runner = object.__new__(Runner)
        rt = runner.runtime = DeepSeekRuntime()
        runner.geo = SimpleNamespace(v41=False, compress_ratios=(4, 128), is_indexed=lambda i: i == 0)
        runner.max_num_seqs, runner.T = 2, 3
        runner.block_size, runner.max_prefill_tokens, runner.ring_blocks = page, 4*page+2, 8
        runner.max_blocks_per_seq = 8
        history = PagedHistory({4: 4, 128: 2}, page, 2)
        state = RequestState()
        plan = Compression(runner.geo, 16, page, 2, runner.T, 8*page, history, state, {})
        plan.arm()
        runner.cache = CacheStorage([], page, history=history, state=state, plan=plan)
        runner.create_inputs()
        runner._init_graphs()
        runner._forward_eager = Mock()
        rt.reserve_graph_inputs(runner, [DecodeShape(1, 1), DecodeShape(2, 3)])
        captures = {}
        for n, width in ((1, 1), (2, 3)):
            cases = rt._graph_cases(runner, DecodeShape(n, width))
            try:
                case = next(cases)
                data = case.inputs.tensors
                self.assertIs(data['block_tables'].untyped_storage(), runner._graph_table.untyped_storage())
                keys = ['block_tables', 'seq_lens', 'q_block_map', (4, 'table'), (4, 'out_slots'), (128, 'mask')]
                outputs = {k: st.empty_like(data[k]) for k in keys}
                graph = st.cuda.CUDAGraph()
                self.addCleanup(graph.reset)
                with capture_graph(graph):
                    for k in keys:
                        ops.copy_tensor(outputs[k], data[k])
                captures[n] = case, graph, outputs
            finally:
                cases.close()
            self.assertIsNone(plan.messages)

        start = 4*page + 1
        table = [list(range(8)), list(range(8, 16))]
        for slot in range(2):
            runner.forward(rt._warm_prefill(runner, slot, start+slot, table[slot:slot+1]))
        for step, (n, width) in enumerate(((1, 1), (2, 3), (1, 1), (2, 3))):
            case, graph, outputs = captures[n]
            first = start + step
            batch = rt._warm_decode(runner, n, width, first, table[:n])
            with rt.batch_scope(runner, batch):
                db, key = rt._prepare_batch(runner, batch)
                self.assertEqual(key, case.key)
                values = rt._graph_values(runner, db)
                for k, v in values.items():
                    if k not in rt._RAW_FIELDS:
                        self.assertEqual(case.inputs.tensors[k].data_ptr(), v.data_ptr(), k)
                case.inputs.replay(graph, values)
                for k, out in outputs.items():
                    self.assertTrue(reference.equal(out, values[k]), k)
                self.assertEqual(outputs['seq_lens'].tolist(), [first + width]*n)
            for slot in range(n):
                plan.commit(slot, first+1+slot)

    def test_verify_graph_reads_scheduler_views_across_prefix_lengths(self):
        from dataclasses import replace
        from snowllm import tensor as st
        from snowllm.engine.cache import CacheStorage, PagedHistory, RequestState
        from snowllm.engine.forward_context import DecodeShape
        from snowllm.engine.graphs import GraphBlockTable
        from snowllm.models.deepseek_v4.compression import Compression
        from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime

        page = ops.KV_BLOCK_SIZES[0]
        runner = object.__new__(Runner)
        rt = runner.runtime = DeepSeekRuntime()
        runner.geo = SimpleNamespace(v41=False, compress_ratios=(4,), is_indexed=lambda i: True)
        runner.model = SimpleNamespace()
        runner.max_num_seqs, runner.T, runner.max_prefill_tokens = 2, 3, 2*page
        runner.max_blocks_per_seq, runner.block_size, runner.ring_blocks = 4, page, 4
        runner.host_messages = runner.roll_forward = False
        history = PagedHistory({4: 2}, page, 2)
        state = RequestState()
        plan = Compression(runner.geo, 8, page, 2, 3, 4*page, history, state, {})
        runner.cache = CacheStorage([], page, history=history, state=state, plan=plan)
        tables, stage = runner.create_inputs()
        runner._init_graphs()
        runner._init_stats()
        runner._try_capture = runner._capture
        runner._report = Mock()
        outputs = {}

        def consume(b):
            if b.is_prefill:
                return
            fields = (b.input_ids, b.positions, b.slot_mapping)
            if b.num_tokens not in outputs:
                outputs[b.num_tokens] = [st.empty_like(v) for v in fields]
            for out, v in zip(outputs[b.num_tokens], fields):
                ops.copy_tensor(out, v)
            return outputs[b.num_tokens]

        runner._forward_eager = consume
        shapes = [DecodeShape(2, 3, lengths=(3, 1)), DecodeShape(2, 3)]
        rt.reserve_graph_inputs(runner, shapes)
        runner.capture(shapes, stage=stage)
        for record in runner.graphs.values():
            self.assertIs(record.inputs.tensors['block_tables'].untyped_storage(),
                          runner._graph_table.untyped_storage())
        GraphBlockTable.bind(runner.graphs.values(), tables.updates)
        blocks = [list(range(4)), list(range(4, 8))]
        runner.forward(rt._warm_prefill(runner, 0, page, blocks))
        decoder = object.__new__(DSparkDecoder)
        decoder.runner, decoder.tables, decoder.stage = runner, tables, stage
        decoder.slots = SimpleNamespace(name=lambda r, _: [r.slot])
        decoder.verify_hist = [0]*3
        decoder.sampler = Mock()
        decoder.sampler.commit_for.return_value = None
        decoder.sampler.sample_list.return_value = [0]*6
        decoder._accept = Mock(return_value=1)
        for step, lengths in enumerate(([3, 1], [3, 3], [1, 3], [2, 2])):
            first = page + step
            requests = [Request([0]*first, SamplingParams(), slot=i, blocks=blocks[i],
                                out=[10+step+i], drafts=[21+i, 31+i]) for i in range(2)]
            with (patch.object(ops, 'copy_batch', side_effect=AssertionError('input copy')),
                  patch('snowllm.engine.graphs.copy_message', side_effect=AssertionError('host copy')),
                  patch.object(st.cuda, 'memcpy', side_effect=AssertionError('HIP memcpy'))):
                batch, _ = decoder.verify_prefixes(requests, lengths)
            self.assertEqual(runner.n_graph_replays, step+1)
            ids, pos, slots = outputs[sum(lengths)]
            self.assertEqual(ids.tolist(), batch.host_ids)
            self.assertEqual(pos.tolist(), [first+j for n in lengths for j in range(n)])
            self.assertEqual(slots.tolist(), [i*4*page+first+j for i, n in enumerate(lengths) for j in range(n)])
            for slot in range(2):
                plan.commit(slot, first+1)

        external = st.full(batch.input_ids.shape, 99, dtype=st.int64, device='cuda')
        eager = runner.forward(replace(batch, input_ids=external))
        self.assertEqual(runner.n_graph_replays, 4)
        self.assertEqual(eager[0].tolist(), [99]*4)
        self.assertEqual(batch.input_ids.tolist(), batch.host_ids)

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
