# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from pathlib import Path

import numpy as np

from snowllm import tensor as st

from _tensor_reference import array, assert_close, randn, sigmoid, softmax

from snowllm.ops.inkling import commit_history, draft_gates, draft_mix, draft_scores

from _test_tags import tags

TEST_TAGS = ('gpu', 'unit', 'numerical')


class TestInklingDraft(unittest.TestCase):
    def test_direct_visit_taps(self):
        from unittest.mock import patch
        from snowllm.models.inkling2 import model as module
        from snowllm.ops.inkling import normalize_rows

        rows, hidden = 3, 2304
        gen = np.random.default_rng(97)
        def random(*shape):
            return randn(shape, generator=gen, device="cuda")
        model = object.__new__(module.InklingTextModel)
        model.config = {"rms_norm_eps": 1.e-6}
        model.embedding = random(rows, hidden).bfloat16()
        model.embed_norm, model.norm = random(hidden), random(hidden)
        model.output_query, model.loop_queries = None, object()
        model.start, model.end = 1, 3
        model.visits = (0, 1, 2, 1, 2, 3)
        def layer(x, *args, out=None):
            return normalize_rows(x, 1.e-6, model.embed_norm, out=out)
        model.layers = [layer] * 4
        ids = st.arange(rows, device="cuda", dtype=st.int64)
        embeds = random(1, hidden).bfloat16()
        def mix(blocks, x, query, *args):
            return x.unsqueeze(1).expand(rows, 8 if query is model.loop_queries else 1, hidden)
        def run(taps, mapping, prefill):
            with patch.object(module, "mix", side_effect=mix):
                return model.hidden(ids, None, None, lambda _: (None, None, None), None, prefill,
                                    taps=taps, tap_at=mapping, embeds=embeds, embed_rows=ids[1:2])
        for prefill, visits in ((True, (0, 2, 3, 6)), (False, (3, 1, 5, 6))):
            reference = st.empty(rows, 4, hidden, dtype=st.bfloat16, device="cuda")
            expected = run(reference, {i: j for j, i in enumerate(visits)}, prefill)
            mapping, order = model.tap_layout(visits)
            planes = st.empty(len(mapping), rows+1, hidden, dtype=st.bfloat16, device="cuda")
            taps = planes.transpose(0, 1)[:rows]
            with patch.object(module.ops, "copy_rows", side_effect=AssertionError("tap copy")):
                actual = run(taps, mapping, prefill)
            self.assertEqual(actual.data_ptr(), taps[:, order[-1]].data_ptr())
            assert_close(actual, expected, atol=0, rtol=0)
            for j, plane in enumerate(order):
                assert_close(taps[:, plane], reference[:, j], atol=0, rtol=0)

    def test_mix_tap_planes(self):
        from types import SimpleNamespace
        from snowllm import ops
        from snowllm._capi import ABI_VERSION
        from snowllm.engine.speculative.dflash import DFlashDecoder
        from snowllm.models.inkling2.dspark import InklingDraft
        from snowllm.models.inkling2.runtime import InklingResources
        if ABI_VERSION < 103:
            self.skipTest("requires Inkling tap planes")
        gen = np.random.default_rng(92)
        rows, hidden = 5, 2304
        runner = SimpleNamespace(arena=ops.Arena(), max_num_seqs=3, max_prefill_tokens=rows,
                                 block_size=16, geo=SimpleNamespace(hidden=hidden), decode_rows=rows+2,
                                 tap_at={0: 0, 1: 1, 2: 2}, num_taps=4)
        resources = InklingResources(runner)
        resources.prepare(rows)
        self.addCleanup(resources.release)
        self.assertIsNone(runner.draft_taps)
        self.assertEqual(resources.outputs.bytes_for(rows), runner.taps.nbytes)
        runner.taps.transpose(0, 1).copy_(randn(3, rows+2, hidden, device="cuda", generator=gen).bfloat16())
        taps = runner.taps[:rows]
        order = (2, 1, 2, 0)
        packed = st.stack([taps[:, i] for i in order], dim=1).flatten(1)
        alpha = st.softmax(randn(4, device="cuda", generator=gen), 0)
        gamma = randn(hidden, device="cuda", generator=gen)
        expected = draft_mix(packed, alpha, gamma, 1.e-6)
        actual = draft_mix(taps, alpha, gamma, 1.e-6, tap_slots=order)
        assert_close(actual, expected, atol=0, rtol=0)
        bounded = st.zeros_like(expected[:3])
        indices = st.tensor([-1, rows, -rows-1], dtype=st.int64, device="cuda")
        draft_mix(taps, alpha, gamma, 1.e-6, out=bounded, indices=indices, tap_slots=order)
        assert_close(bounded[0], expected[-1], atol=0, rtol=0)
        self.assertEqual(np.count_nonzero(array(bounded[1:])), 0)
        decoder = object.__new__(DFlashDecoder)
        decoder.runner = runner
        decoder.block = 2
        decoder._reserve_context_inputs()
        draft = decoder.draft = object.__new__(InklingDraft)
        draft.w = {"rnn_mix": alpha, "rnn_norm": gamma}
        draft.eps, draft.tap_slots = 1.e-6, order
        decoder.last_tap_row = st.tensor([4, 0, 4], device="cuda", dtype=st.int64)
        decoder.recurrent = st.empty_like(expected[:3])
        decoder._update_recurrent(3)
        chosen = expected.index_select(0, decoder.last_tap_row)
        assert_close(decoder.recurrent, chosen, atol=0, rtol=0)
        def write_context(feat, positions, slots, *, indices):
            assert_close(draft.recurrent_feature(feat, indices=indices), chosen, atol=0, rtol=0)
        draft.write_context = write_context
        table = st.tensor([[0], [1], [2]], device="cuda", dtype=st.int32)
        decoder._write_ctx([4, 0, 4], [0, 1, 2], [1, 2, 3], [1, 2, 3], table)

    def test_verify_policy_ignores_replaced_drafts(self):
        from types import SimpleNamespace
        from snowllm.engine.dspark_schedule import InklingVerifyPolicy

        policy = InklingVerifyPolicy(8)
        request = SimpleNamespace(drafts=[10, 11, 12, 13, 14, 15, 16])
        self.assertEqual(policy.choose(request, [.8] * 7), 2)
        request.drafts[1] = 44
        policy.observe(request, 4, 3)
        self.assertEqual(policy.by_confidence[8], [1, 1])
        self.assertIsNone(policy.pending)
        for width in policy.widths:
            policy.times[width].extend([width * width] * 2)
        self.assertEqual(policy.choose(request, [.8] * 7), 2)
        request.drafts.clear()
        self.assertEqual(policy.choose(request, [.8] * 7), 8)
        self.assertIsNone(policy.pending)

    def test_recurrent_head(self):
        gen = np.random.default_rng(14)
        def random(*shape, **opts):
            return randn(*shape, generator=gen, **opts)
        device = "cuda"
        rows, hidden, rank = 3, 2304, 256
        taps = random(rows,4,hidden,device=device,dtype=st.bfloat16)
        alpha = st.softmax(random(4, device=device), 0)
        gamma = random(hidden,device=device)
        expected = (taps.float()*alpha.view(1,4,1)).sum(1)
        expected = expected * (expected.square().mean(1,keepdim=True)+1.e-6).rsqrt() * gamma
        assert_close(draft_mix(taps.flatten(1),alpha,gamma,1.e-6),expected.bfloat16(),
                                   atol=.001,rtol=.008)
        p = random(rows,3*rank,device=device)
        b = random(3*rank,device=device)
        prev = random(rows,rank,dtype=st.bfloat16,device=device)
        gate, candidate, output = (p+b).bfloat16().chunk(3,dim=1)
        gate = sigmoid(array(gate).astype(np.float32)).astype(st.bfloat16)
        updated = gate * array(prev) + (st.bfloat16.type(1) - gate) * np.tanh(array(candidate))
        latent=draft_gates(p,b,prev)
        assert_close(prev,updated)
        assert_close(latent, np.tanh(array(output)))
        vocab=107
        base = random(rows,8,vocab+5,device=device)[:,2]
        fold = random(rows,vocab+5,device=device)
        bias=random(vocab,device=device)
        assert_close(draft_scores(base,fold,bias,30),
                                   30*((base[:,:vocab]+(fold[:,:vocab]+bias))/30).tanh())

    def test_search_logits_preserve_matches_and_zero_padding(self):
        from snowllm.ops.inkling import pack_search, search_logits

        generator = np.random.default_rng(17)
        weights = st.from_numpy(np.sign(generator.standard_normal((17, 256), dtype=np.float32))).cuda().bfloat16()
        weights[0].zero_()
        queries = weights.index_select(0, st.tensor([3, 7, 16], device="cuda"))
        logits = search_logits(queries, pack_search(weights, 200064))
        expected = array(queries).astype(np.float32) @ array(weights).astype(np.float32).T
        assert_close(logits[:, :17], expected)
        self.assertEqual(np.count_nonzero(array(logits[:, 17:])), 0)

    def test_sampled_recurrent_step(self):
        from snowllm.ops.inkling import sample_draft_step

        scores = st.tensor([[2., 3., 1., -1.], [1., 0., 2., 4.]], device="cuda")
        temperature = st.tensor([0., .8], device="cuda")
        slots = st.tensor([2, 0], dtype=st.int32, device="cuda")
        ids = st.full((3, 2, 3), -1, dtype=st.int64, device="cuda")
        q = st.full(ids.shape, -1, dtype=st.float32, device=ids.device)
        uniform = st.tensor([.5, .999], device="cuda")
        picked = sample_draft_step(scores, temperature, uniform, slots, ids[:, 1], q[:, 1])
        self.assertEqual(picked.tolist(), [1, 0])
        self.assertEqual(ids[:, 1].tolist(), [[3, 2, 0], [-1, -1, -1], [1, 0, 2]])
        expected = softmax(array(scores)[1, [3, 2, 0]] / .8)
        assert_close(q[0, 1], expected)
        self.assertEqual(q[2, 1].tolist(), [1., 0., 0.])
        self.assertTrue(np.all(array(q[:, 0]) == -1))

    def test_commit_only_accepted_prefix(self):
        device = "cuda"
        gen = np.random.default_rng(97)
        h = randn(4,3,3,32,device=device,dtype=st.bfloat16,generator=gen)
        inputs = randn(9,3,32,device=device,dtype=st.bfloat16,generator=gen)
        expected = h.clone()
        for slot,start,kept in ((2,0,1),(0,4,3),(3,7,2)):
            expected[slot]=st.cat((h[slot],inputs[start:start+kept].transpose(0,1)),dim=1)[:,-3:]
        def i32(values):
            return st.tensor(values,dtype=st.int32,device=device)
        commit_history(inputs,h,i32([2,0,3]),i32([1,3,2]),4,i32([0,4,7,9]))
        assert_close(h,expected,rtol=0,atol=0)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF") and os.getenv("SNOWLLM_INKLING_DSPARK"),
                         "set the Inkling target and DSpark draft paths")
    def test_batched_graph_and_prefix_restore(self):
        self._check_batched_restore(8)

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_INKLING_GGUF") and os.getenv("SNOWLLM_INKLING_DSPARK"),
                         "set the Inkling target and DSpark draft paths")
    def test_batched_short_verification(self):
        self._check_batched_restore(4)

    def _check_batched_restore(self, width):
        from snowllm import cli
        from snowllm.engine import SamplingParams

        root = Path(os.environ["SNOWLLM_INKLING_GGUF"]).parent
        state = cli.build(str(root), 2, 4096, None, 32, 777, None,
                          dflash=os.environ["SNOWLLM_INKLING_DSPARK"],
                          dflash_block=width, dflash_adaptive=width == 8, prefill_chunk=128, prefix_memory_ratio=0.08, batch_prefill=False)
        engine, tokenizer = state.engine.engine, state.tokenizer
        window = engine.dflash.geo.sliding_window
        text = "The files contain lists of integers. Read the table before computing the result. "
        shared = tokenizer.encode(text * 100)[:window + 64]
        self.assertGreater(len(shared), window)
        self.assertGreater(engine.runner.draft_ring_pages, 0)

        def run(suffixes):
            params = SamplingParams(temperature=0, max_new_tokens=24)
            requests = [engine.add(shared + tokenizer.encode(suffix), params) for suffix in suffixes]
            engine.run()
            return requests

        question = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 2 + 2? Answer with a single number."}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="none")
        prompt = tokenizer.encode(question, add_special_tokens=False)
        request = engine.add(prompt, SamplingParams(temperature=0, max_new_tokens=8))
        engine.run()
        self.assertEqual(request.out, [200001, 200008, 371, 150409, 171960, 149878, 150744, 169292])

        first, second = run([" Question 1", " Question 2"])
        before = engine.stats().cache_hits
        restored, other = run([" Question 1", " Question 2"])
        self.assertTrue(second.out)
        self.assertEqual(other.out, second.out)
        self.assertEqual(restored.out, first.out)
        self.assertGreater(restored.cached_tokens, window)
        self.assertGreater(engine.stats().cache_hits, before)
        self.assertGreater(engine.stats().graph_replays, 0)
        self.assertGreater(engine.stats().draft_replays, 0)
        self.assertGreater(sum(engine.dflash.accept_hist[1:]), 0)

        greedy = engine.add(prompt, SamplingParams(temperature=0, max_new_tokens=8))
        sampled = engine.add(prompt, SamplingParams(temperature=.8, top_k=12, max_new_tokens=24))
        engine.run()
        self.assertEqual(greedy.out, request.out)
        self.assertTrue(sampled.out)
        self.assertNotIn(-1, sampled.out)
        self.assertEqual(engine.dflash.sampling.proposals, [None, None])
