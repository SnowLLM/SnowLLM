# SPDX-License-Identifier: Apache-2.0
import gc
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from snowllm import tensor as st
from snowllm import ops
from snowllm.engine.block_manager import Staging
from snowllm.engine.sampler import Sampler
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.runner import Runner
from snowllm.engine.request import SamplingParams
from snowllm.errors import SnowLLMError

import _tensor_reference as reference
import numpy as np


TEST_TAGS = ('gpu', 'unit')


class RuntimeBufferTests(unittest.TestCase):
    def select_geometry(self, geometry):
        previous = ops.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)
        ops.select_geometry(geometry)

    def test_ngram_reuses_penalty_and_constraint_storage(self):
        from snowllm import capacity
        sampler = Sampler((), seed=1)
        sampler.reserve(3, 16, max_tokens=16, max_requests=2)
        first = SimpleNamespace(params=SamplingParams(no_repeat_ngram_size=2, repetition_penalty=1.1),
                                tokens=[1, 2, 1], prompt=[1, 2], out=[1], drafts=[2])
        constraint = SimpleNamespace(masks=lambda _: iter([bytes([1]*15+[0])]))
        other = SimpleNamespace(params=SamplingParams(constraint=constraint), drafts=[])
        logits = st.ones((3, 16), device='cuda')
        before = capacity._host_reserved
        with patch('snowllm.capacity.reserve_host', side_effect=AssertionError('late host allocation')):
            for _ in range(2):
                logits.fill_(1.)
                with sampler.inputs.reading(reuse=True):
                    sampler._filter(logits, [first, first, other])
                self.assertEqual(np.argwhere(np.isneginf(logits.cpu().numpy())).tolist(), [[0, 2], [1, 1], [2, 15]])
        self.assertEqual(capacity._host_reserved, before)

    def test_prefill_and_history_reuse_device_and_host_storage(self):
        from snowllm import _capi, capacity
        from snowllm.engine.inputs import history_batch
        from snowllm.models.deepseek_v4.compression import Compression
        self.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        runner = SimpleNamespace(max_num_seqs=1, max_prefill_tokens=512, T=6, host_messages=False,
                                 max_blocks_per_seq=32, block_size=16, prev_context=0,
                                 plan_query_tiles=True)
        runner.runtime = PagedRuntime()
        _, verify = Runner.create_inputs(runner)
        messages = Compression.create_inputs(SimpleNamespace(slots=1, table_cap={}), 512)
        request = SimpleNamespace(prefill_src=list(range(512)), prefill_len=512, replay=False,
                                  embeds=None, mrope=None, embed_rows=[], pos_delta=0, blocks=list(range(32)))
        slots = SimpleNamespace(name=lambda *_: [0])
        host = capacity._host_reserved
        gpu = st.cuda.allocation_count()
        for n in (6, 512, 1):
            b = Runner.prefill_batch(runner, [(request, 0, n)], slots)
            with messages.reading(reuse=True):
                hist = history_batch(b.input_ids, b.positions[0], [0], [n], [0],
                                     b.block_tables, b.slot_mapping, messages=messages)
                verify(([999],), ([42],))
                self.assertEqual(b.input_ids.tolist(), list(range(n)))
                self.assertEqual(hist.seq_lens.tolist(), [n])
                self.assertEqual(hist.q_block_map.tolist(), b.q_block_map.tolist())
        self.assertEqual(st.cuda.allocation_count(), gpu)
        self.assertEqual(capacity._host_reserved, host)

    def test_batched_image_prefill_uses_planned_destination(self):
        from snowllm import _capi, capacity
        from snowllm.engine.request import Request
        self.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        visual = SimpleNamespace(max_images=1, max_tokens=4, out_hidden=16, reserve_workspace=None)
        runner = SimpleNamespace(max_num_seqs=2, max_prefill_tokens=8, T=1, host_messages=True,
                                 max_blocks_per_seq=4, block_size=16, prev_context=0,
                                 plan_query_tiles=True, batch_prefill=True,
                                 model=SimpleNamespace(visual=visual))
        runner.runtime = PagedRuntime()
        Runner.create_inputs(runner)
        spans = [(Request([1, 2, 3], SamplingParams(), blocks=[i], embed_rows=[1, 2],
                          embeds=st.full((2, 16), i, dtype=st.bfloat16, device='cuda')), 0, 3)
                 for i in range(2)]
        host = capacity._host_reserved
        before = st.cuda.allocation_count()
        batch = Runner.prefill_batch(runner, spans, SimpleNamespace(name=lambda *_: [0]))
        self.assertEqual(st.cuda.allocation_count(), before)
        self.assertEqual(capacity._host_reserved, host)
        self.assertEqual(batch.embed_rows.tolist(), [1, 2, 4, 5])
        self.assertEqual(batch.embeds.cpu()[:, 0].tolist(), [0, 0, 1, 1])

    def test_dspark_reuses_context_and_proposal_inputs(self):
        from snowllm import capacity, ops
        from snowllm.engine.speculative.dspark import DSparkDecoder
        decoder = object.__new__(DSparkDecoder)
        decoder.graphs = {}
        decoder.block, decoder.mask = 5, 100
        decoder.adaptive = decoder.windowed = False
        decoder.pre = decoder.dconf = None
        decoder.noise = st.empty(5, 1, dtype=st.int64, device='cuda')
        decoder.dlogits = st.empty_like(decoder.noise)
        decoder.runner = SimpleNamespace(max_prefill_tokens=32, max_num_seqs=1, block_size=16, n_draft_eager=0,
            arena=ops.Arena(), taps=decoder.noise, draft_taps=decoder.dlogits,
            model=SimpleNamespace(embed=lambda ids, out: out[:, 0].copy_(ids)))
        seen = []
        decoder.draft = SimpleNamespace(context_feature=lambda taps: taps,
            write_context=lambda feat, rope, slots: seen.append((rope.tolist(), slots.tolist())),
            forward=lambda noise, *args, **kwargs: noise,
            stack=SimpleNamespace(lm_head=lambda hid, out, *, arena: hid),
            markov=lambda base, last, *args: base.view(1, -1))
        decoder._reserve_context_inputs()
        table = st.tensor([[2, 1]], device='cuda', dtype=st.int32)
        req = SimpleNamespace(last=42, num_cached=14, pos_delta=2, done=False)
        host = capacity._host_reserved
        before = st.cuda.allocation_count()
        for _ in range(2):
            decoder._write_ctx(2, [0, 0], [15, 16], [17, 18], table)
            decoder._block([req], table)
            self.assertEqual(seen[-1], ([17, 18], [47, 16]))
            self.assertEqual(req.drafts, [42, 100, 100, 100, 100])
        self.assertEqual(decoder.runner.n_draft_eager, 2)
        self.assertEqual(capacity._host_reserved, host)
        self.assertEqual(st.cuda.allocation_count(), before)

    def test_startup_reserve_tracks_live_allocations(self):
        from snowllm import _capi, capacity
        from snowllm.checkpoint.loader import _host_reserve
        from snowllm.engine.capacity import auxiliary_bytes
        self.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        class InputFixture(SimpleNamespace):
            runtime = PagedRuntime()
            graphs_enabled = False
            create_inputs = Runner.create_inputs

        r = InputFixture(max_num_seqs=1, max_prefill_tokens=512, T=6, host_messages=False,
                            max_blocks_per_seq=256, ctx_cap=4096, context_capacity=None,
                            geo=SimpleNamespace(vocab_size=129280), model=None, vision_bytes=0,
                            arena=object(), num_spec=0)
        kv = dict(host_taken=48<<20, reader_bytes=96<<20, engram_bytes=7<<20)
        before = capacity._host_reserved
        auxiliary_bytes(r, kv)
        self.assertEqual(capacity._host_reserved, before)
        sampler = Sampler(())
        sampler.reserve(r.T, r.geo.vocab_size, max_requests=1, max_tokens=r.ctx_cap+r.T, arena=r.arena)
        tables, stage = r.create_inputs()
        peak = capacity._host_reserved - before + kv['host_taken']
        self.assertEqual(_host_reserve(kv, loaded=True), peak)
        self.assertEqual(_host_reserve(kv), 0)
        kv['reader_bytes'] = peak + kv['engram_bytes'] - 1
        self.assertEqual(_host_reserve(kv), 1)

    def test_sampling_seeds_across_engines(self):
        def draws(seed):
            return Sampler((), seed)._uniform(16).cpu()

        self.assertTrue(reference.equal(draws(0), draws(0)))
        self.assertFalse(reference.equal(draws(None), draws(None)))

    def test_scheduler_messages_are_reserved_before_first_batch(self):
        from snowllm import _capi, capacity
        from snowllm.ops.attention_full import prefill_q_host_map
        self.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        runner = SimpleNamespace(host_messages=True, max_prefill_tokens=8,
                                 max_num_seqs=2, T=3, max_blocks_per_seq=4)
        runner.runtime = PagedRuntime()
        tables, stage = Runner.create_inputs(runner)
        before = st.cuda.allocation_count()
        host_before = capacity._host_reserved
        for n in (1, 8, 3):
            values = list(range(n))
            total, queries = prefill_q_host_map([n])
            ids, positions, last, mapping, lengths, states, cu, resuming, qmap = stage(
                (values, values*3, [n-1]), (values, [n], [0], [0, n], [0], queries))
            tables([[0]])
            self.assertEqual(ids.cpu().tolist(), values)
            self.assertEqual(positions.numel(), 3*n)
            self.assertEqual(qmap.numel(), 2*total)
        self.assertEqual(before, st.cuda.allocation_count())
        self.assertEqual(host_before, capacity._host_reserved)

    def test_pinned_budget_follows_storage_lifetime_and_failed_allocation(self):
        from snowllm import capacity
        from snowllm.engine.host_io import pinned_tensor
        gc.collect()
        before = capacity._host_reserved
        tensor = pinned_tensor((2, 3), st.int32)
        alias = tensor[0]
        self.assertEqual(capacity._host_reserved, before+24)
        del tensor
        gc.collect()
        self.assertEqual(capacity._host_reserved, before+24)
        del alias
        gc.collect()
        self.assertEqual(capacity._host_reserved, before)
        empty = st.empty
        def fail_pinned(*args, **kwargs):
            if kwargs.get('pin_memory'):
                raise RuntimeError('pinned allocation failed')
            return empty(*args, **kwargs)
        with patch.object(st, 'empty', side_effect=fail_pinned):
            with self.assertRaisesRegex(RuntimeError, 'pinned allocation failed'):
                pinned_tensor((2, 3), st.int32)
        self.assertEqual(capacity._host_reserved, before)

    def test_planned_inputs_reject_growth_and_remain_usable(self):
        from snowllm.engine.host_io import HostArena
        messages = HostArena(fixed=True)
        messages.reserve("ids", 2)
        stage = Staging(2)
        with patch('snowllm.capacity.reserve_host', side_effect=AssertionError('late allocation')):
            with self.assertRaisesRegex(SnowLLMError, 'capacity'):
                messages.tensor("ids", [1, 2, 3])
            with self.assertRaisesRegex(SnowLLMError, 'unplanned'):
                messages.tensor("missing", [1])
            with self.assertRaisesRegex(SnowLLMError, 'capacity'):
                stage(([1, 2, 3],), ())
            self.assertEqual(messages.tensor("ids", [1, 2]).tolist(), [1, 2])
            self.assertEqual(stage(([3, 4],), ())[0].tolist(), [3, 4])

    def test_staging_reuses_reserved_storage(self):
        from snowllm.engine.host_io import host_view
        stage = Staging()
        stage.reserve(16)
        before = st.cuda.allocation_count()
        pointers = stage.i64.device.data_ptr(), stage.i32.device.data_ptr()
        for values in ([1], [3, 4, 5, 6], [7, 8]):
            with patch.object(st.cuda, 'memcpy', side_effect=AssertionError('unexpected HIP copy')):
                ids, pos, slots = stage((values, [2**36]), (values,))
            self.assertEqual((ids.data_ptr(), slots.data_ptr()), pointers)
            self.assertIs(host_view(ids).untyped_storage(), stage.i64.host.untyped_storage())
            self.assertIs(host_view(slots).untyped_storage(), stage.i32.host.untyped_storage())
            self.assertEqual(host_view(pos).tolist(), [2**36])
            self.assertEqual(ids.cpu().tolist(), values)
            self.assertEqual(slots.cpu().tolist(), values)
        self.assertEqual(before, st.cuda.allocation_count())

    def test_staging_waits_for_previous_stream_before_reuse(self):
        stage = Staging(4)
        reader = st.cuda.Stream()
        saved = st.empty(4, dtype=st.int32, device='cuda')
        with st.cuda.stream(reader):
            slots, = stage((), ([4, 3, 2, 1],))
            ops.copy_rows(saved, slots)
        with patch.object(reader, 'synchronize', wraps=reader.synchronize) as wait:
            stage((), ([8, 7, 6, 5],))
            wait.assert_called_once_with()
        self.assertEqual(saved.tolist(), [4, 3, 2, 1])

    def test_sampling_and_penalties_reuse_reserved_storage(self):
        from snowllm import capacity
        sampler = Sampler(frozenset(),seed=123)
        sampler.reserve(2,16,max_tokens=16,max_requests=1)
        logits = st.arange(32,dtype=st.float32,device='cuda').view(2,16)
        params = SamplingParams(temperature=.8,top_k=8,top_p=.9,
            presence_penalty=.3,frequency_penalty=.2,repetition_penalty=1.1)
        rows = [SimpleNamespace(params=params,prompt=list(range(10)),out=[2,2,3],drafts=[])]*2
        before = st.cuda.allocation_count()
        host_before = capacity._host_reserved
        for _ in range(2):
            tokens = sampler.sample_list(logits,rows)
            self.assertEqual(len(tokens),2)
            self.assertTrue(all(0<=x<16 for x in tokens))
        self.assertEqual(before, st.cuda.allocation_count())
        self.assertEqual(host_before, capacity._host_reserved)
        self.assertEqual(sampler._penalty_slab.capacity,16*(8+2*4))

    def test_constrained_and_plain_rows_share_sampling_buffers(self):
        from snowllm import capacity
        from snowllm.engine.request import Request
        sampler = Sampler((), seed=123)
        sampler.reserve(3, 128, max_tokens=5, max_requests=2)
        def masks(drafts):
            self.assertEqual(drafts, [7])
            for token in (7, 4):
                yield bytes(int(i == token) for i in range(100))
        params = SamplingParams(temperature=0, top_k=8, frequency_penalty=.1,
                                constraint=SimpleNamespace(masks=masks))
        constrained = Request([7], params, drafts=[7])
        plain = Request([1], SamplingParams(temperature=0))
        rows = [constrained, constrained, plain]
        source = st.arange(384, dtype=st.float32, device="cuda").view(3, 128)
        logits = st.empty_like(source)
        values = st.empty(24, device="cuda")
        indices = st.empty(24, device="cuda", dtype=st.int64)
        host_before = capacity._host_reserved
        before = st.cuda.allocation_count()
        self.assertEqual(sampler.sample_list(logits.copy_(source), rows), [7, 4, 127])
        params.temperature = .6
        p, ids = sampler.probabilities(logits.copy_(source), rows, values, indices)
        self.assertEqual(ids.cpu()[:, 0].tolist(), [7, 4, 127])
        self.assertEqual(p.cpu()[:, 0].tolist(), [1., 1., 1.])
        self.assertEqual(before, st.cuda.allocation_count())
        self.assertEqual(host_before, capacity._host_reserved)

    def test_graph_replay_and_eager_sampling_share_reserved_buffers(self):
        from snowllm.engine.graphs import capture_graph
        sampler = Sampler(frozenset())
        sampler.reserve(1, 16, max_tokens=16, max_requests=1)
        source = st.zeros(1, 16, device='cuda')
        logits = st.empty_like(source)
        st.mul(source, 2, out=logits)
        graph = st.cuda.CUDAGraph()
        with capture_graph(graph, pool=st.cuda.graph_pool_handle()):
            st.mul(source, 2, out=logits)
        rows = [SimpleNamespace(params=SamplingParams(temperature=0))]
        before = st.cuda.allocation_count()
        for token in (3, 7, 2):
            source.zero_()
            source[0, token] = 1
            graph.replay()
            self.assertEqual(sampler.sample_list(logits, rows), [token])
        self.assertEqual(before, st.cuda.allocation_count())

    def test_shared_ids_match_independent_speculative_rows(self):
        from collections import Counter
        from snowllm.ops.sampling import penalties
        sampler=Sampler(frozenset())
        sampler.reserve(6,31,max_tokens=17,max_requests=2)
        a=SimpleNamespace(params=SamplingParams(presence_penalty=.4,frequency_penalty=.2,repetition_penalty=1.3),
                          prompt=[1,2,1],out=[3,3],drafts=[4,1,5])
        b=SimpleNamespace(params=SamplingParams(presence_penalty=-.2,frequency_penalty=.1,repetition_penalty=.9),
                          prompt=[6,7],out=[],drafts=[8])
        rows=[a,b,a,b,a,a]
        logits=st.arange(6*31,dtype=st.float32,device='cuda').view(6,31)/10-9
        expected=logits.clone()
        depths={}
        for i,r in enumerate(rows):
            depth=depths.get(id(r),0); depths[id(r)]=depth+1
            counts=Counter(r.out); counts.update(r.drafts[:depth])
            ids=sorted(set(r.prompt)|counts.keys())
            penalties(expected[i],st.tensor(ids,dtype=st.int64,device='cuda'),
                      st.tensor([counts.get(t,0) for t in ids],dtype=st.int32,device='cuda'),
                      r.params.presence_penalty,r.params.frequency_penalty,r.params.repetition_penalty)
        sampler._penalize(logits,rows)
        self.assertTrue(reference.equal(logits,expected))
        self.assertEqual(sampler._penalty_slab.capacity,17*(2*8+6*4))

    def test_shared_ids_do_not_penalize_future_draft_tokens(self):
        sampler=Sampler(frozenset())
        sampler.reserve(3,16,max_tokens=9,max_requests=1)
        row=SimpleNamespace(params=SamplingParams(repetition_penalty=2),
                            prompt=[1],out=[],drafts=[2,3])
        logits=st.full((3,16),8.,device='cuda')
        sampler._penalize(logits,[row]*3)
        values=logits.cpu().tolist()
        self.assertEqual([values[i][2] for i in range(3)],[8.,4.,4.])
        self.assertEqual([values[i][3] for i in range(3)],[8.,8.,4.])

    def test_penalty_overflow_is_rejected_before_writing(self):
        sampler=Sampler(frozenset())
        sampler.reserve(1,16,max_tokens=8)
        logits=st.ones(1,16,device='cuda')
        row=SimpleNamespace(params=SamplingParams(repetition_penalty=1.1),
                            prompt=list(range(9)),out=[],drafts=[])
        with self.assertRaises(SnowLLMError):
            sampler.sample_list(logits,[row])

    def test_request_rope_factor_remains_configurable(self):
        from snowllm.engine import Engine
        engine=SimpleNamespace(default_rope_factor=1., _rope_orig_max=128, max_model_len=256,
                               runner=SimpleNamespace(supports_scaled_rope=True))
        request=Engine.add(engine,[1],SamplingParams(max_new_tokens=1),rope_factor=2.,queue=False)
        self.assertEqual(request.rope_factor, 2.)


if __name__ == '__main__':
    unittest.main()
