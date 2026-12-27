# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import numpy as np

from snowllm import ops, tensor as st
from snowllm.engine.runner import Runner
from snowllm._capi import ABI_VERSION, lib
from snowllm.models.gemma4.runtime import GemmaRuntime, Gemma4Window
from snowllm.engine.inputs import synthetic_batch
from snowllm.models.gemma4.model import inverse_frequencies
from snowllm.models.projection import Linear
from snowllm.ops.attention_full import paged_ring_window
from snowllm.ops.gemma4_attention import attention, layout, make_plan, supports_verify

from _tensor_reference import array, assert_close, equal, randn, softmax

TEST_TAGS = ('gpu', 'unit', 'numerical')


@unittest.skipUnless(hasattr(lib, "snowllm_gemma4_attention_layout"), "requires Gemma 4 kernels")
class Gemma4AttentionTest(unittest.TestCase):
    def check_attention(self, local):
        dim, kv = (256, 8) if local else (512, 2)
        heads, page = 16, 16
        window = 1024 if local else 0
        positions = [1023, 1024, 1041, 1042] if local else [20, 21, 37, 38]
        n = len(positions)
        seq = np.array([0, 0, 1, 1], np.int32)
        pos = np.array(positions, np.int32)
        pages_each = 65 if local else 3
        rng = np.random.default_rng(16)

        def rand(*shape):
            return rng.standard_normal(shape, dtype=np.float32).astype(st.bfloat16)

        def gpu(x):
            return st.from_numpy(x).cuda()

        table = rng.permutation(2 * pages_each).astype(np.int32).reshape(2, -1)
        states = np.array([1, 0], np.int32)
        if local:
            table = states[:, None] * pages_each + np.arange(pages_each, dtype=np.int32)

        def slots(sequence, p):
            return table[sequence, p // page % pages_each] * page + p % page

        mapping = slots(seq, pos)
        q, k = rand(n, heads, dim), rand(n, kv, dim)
        v = rand(n, kv, dim) if local else k
        qw, kw = (.25 + rand(dim).astype(np.float32) * .05 for _ in range(2))
        rate = 10_000. if local else 1_000_000.
        inv = rate ** (np.arange(0, dim, 2, dtype=np.float32) / -dim)
        if not local:
            inv[dim//8:] = 0.
        phase = (pos + (73 if local else 0)).astype(np.float32)[:, None] * inv
        cos, sin = np.cos(phase), np.sin(phase)

        def normalized(x):
            z = x.astype(np.float32)
            return z / np.sqrt(np.square(z).mean(-1, keepdims=True) + 1.e-6)

        def rotated(x, weight):
            a, b = np.split(normalized(x) * weight, 2, axis=-1)
            c, s = cos[:, None], sin[:, None]
            return np.concatenate((a*c - b*s, b*c + a*s), axis=-1).astype(st.bfloat16)

        query = rotated(q, qw)
        cache = rand(2, 2 * pages_each, page, kv, dim)
        if local:
            # Token zero would dominate head zero at position 1024 if the window included it.
            cache[0, table[0, 0], 0, 0] = query[1, 0].astype(np.float32) * 20

        def packed(cache):
            key, value = cache
            pages = len(key)
            key = key.reshape(pages, page, kv, dim//16, 16).transpose(0, 2, 3, 1, 4)
            value = value.reshape(pages, page//4, 4, kv, dim).transpose(0, 3, 1, 4, 2)
            return np.stack((key.reshape(cache[0].shape), value.reshape(cache[1].shape)))

        device_cache = gpu(packed(cache))
        keys, values = cache.reshape(2, -1, kv, dim)
        keys[mapping] = rotated(k, kw)
        values[mapping] = normalized(v)
        expected = []
        for row, p in enumerate(positions):
            history = np.arange(max(0, p + 1 - window) if local else 0, p + 1)
            rows = slots(seq[row], history)
            qq = query[row].astype(np.float32).reshape(kv, heads//kv, dim)
            scores = np.einsum("hgd,khd->hgk", qq, keys[rows].astype(np.float32))
            expected.append(np.einsum("hgk,khd->hgd", softmax(scores), values[rows].astype(np.float32)))
        lengths = gpu(pos[[1, 3]] + 1)
        tables = gpu(table)
        expected = np.stack(expected).reshape(n, -1)
        qmap = ops.prefill_q_plan([2, 2], layout(dim, 2)[0])
        modes = [(True, 0), (False, 0)]
        if hasattr(lib, "snowllm_gemma4_verify_attention"):
            modes.append((True, 2))
        for multirow, verify_width in modes:
            rows = slice(None) if multirow else [1, 3]
            cu = st.tensor([0, 2, 4], device="cuda", dtype=st.int32) if multirow else None
            if local:
                span = window-1 + (2 if multirow else 1) + page-1
                writes, visible, ends = paged_ring_window(gpu(states), lengths, cu, len(pos[rows]),
                                                          pages_each, span, page)
                assert_close(writes.cpu(), mapping[rows])
            else:
                visible, ends, writes = tables, lengths, gpu(mapping[rows])
            plan = make_plan(cu, ends, visible, dim, qmap, window, verify_width=verify_width)
            actual = attention(gpu(q[rows]), gpu(k[rows]), gpu(v[rows]), gpu(qw), gpu(kw),
                               (gpu(cos[rows]), gpu(sin[rows])), writes,
                               device_cache, plan, 1.e-6)
            assert_close(actual.float().cpu(), expected[rows], atol=.008, rtol=.01)
            assert_close(device_cache.cpu(), packed(cache), atol=.016, rtol=.01)
            if not multirow:
                before = device_cache.clone()
                shared = attention(gpu(q[rows]), None, None, gpu(qw), None,
                                   (gpu(cos[rows]), gpu(sin[rows])), None, device_cache, plan, 1.e-6)
                self.assertTrue(equal(shared, actual))
                self.assertTrue(equal(device_cache, before))

    def test_inverse_frequencies_keep_unrotated_dimensions(self):
        cfg = dict(head_dim=256, global_head_dim=512, rope_parameters={
            "sliding_attention": {"rope_theta": 10_000.},
            "full_attention": {"rope_theta": 1_000_000.},
        })
        factors = st.ones(256, device="cuda")
        factors[64:].fill_(float("inf"))
        result = inverse_frequencies(cfg, factors)
        for local, width, theta in ((True, 256, 10_000.), (False, 512, 1_000_000.)):
            expected = theta ** (-np.arange(0, width, 2, dtype=np.float32) / width)
            if not local:
                expected[64:] = 0
            assert_close(result[local], expected, rtol=2e-6, atol=0)

    def test_global_shared_projection_with_proportional_rope(self):
        self.check_attention(False)

    def test_sliding_ring_wrap_with_nonzero_rope_offset(self):
        self.check_attention(True)

    @unittest.skipUnless(supports_verify(16), "requires 16-row Gemma verification")
    def test_wide_verify_tiles_keep_each_requests_causal_origin(self):
        for width in (9, 16):
            with self.subTest(width=width):
                dim, kv, batch, pages = 512, 2, 2, 6
                lengths = st.tensor([65 + width, 70 + width], dtype=st.int32, device="cuda")
                table = st.arange(batch * pages, dtype=st.int32, device="cuda").reshape(batch, pages)
                cache = st.zeros(2, batch * pages, 16, kv, dim, dtype=st.bfloat16, device="cuda")
                # Uniform attention reveals how many tokens each query can see in logical page 4.
                cache[1, 4::pages] = 1.
                queries = st.zeros(batch * width, 16, dim, dtype=cache.dtype, device="cuda")
                scale = st.ones(dim, dtype=st.float32, device="cuda")
                angle = st.zeros(batch * width, dim // 2, dtype=st.float32, device="cuda")
                plan = make_plan(None, lengths, table, dim, None, 0, verify_width=width)
                result = attention(queries, None, None, scale, None, (angle, angle), None,
                                   cache, plan, 1.e-6)
                end = np.array([[65], [70]]) + np.arange(1, width + 1)
                expected = (np.clip(end - 64, 0, 16) / end).astype(st.bfloat16).reshape(-1, 1)
                assert_close(result, np.broadcast_to(expected, result.shape), rtol=0., atol=0.)

    def test_window_prefill_skips_leading_value_pages(self):
        prefix, rows, window, page = 995, 65, 1024, 16
        heads, kv, dim = 16, 8, 256
        span = window - 1 + rows + page - 1
        pages = (span + page - 1) // page
        cu = st.tensor([0, rows], dtype=st.int32, device="cuda")
        lengths = st.tensor([prefix + rows], dtype=st.int32, device="cuda")
        state = st.zeros(1, dtype=st.int32, device="cuda")
        mapping, visible, ends = paged_ring_window(state, lengths, cu, rows, pages, span, page)
        qmap = ops.prefill_q_plan([rows], layout(dim, 1)[0])
        plan = make_plan(cu, ends, visible, dim, qmap, window)
        cache = st.zeros(2, pages, page, kv, dim, dtype=st.bfloat16, device="cuda")
        cache[1, 2].fill_(1)
        q = st.zeros(rows, heads, dim, dtype=cache.dtype, device="cuda")
        k = st.zeros(rows, kv, dim, dtype=cache.dtype, device="cuda")
        weight = st.ones(dim, dtype=st.float32, device="cuda")
        angle = st.zeros(rows, dim // 2, device="cuda")
        actual = attention(q, k, k, weight, weight, (angle, angle), mapping, cache, plan, 1.e-6)

        # Uniform attention over a single nonzero V page isolates the first live 16-key group.
        end = np.arange(prefix + 1, prefix + rows + 1)
        count = 3 * page - np.clip(end - window, 2 * page, 3 * page)
        expected = (count / np.minimum(end, window)).astype(actual.dtype)
        assert_close(actual, np.broadcast_to(expected[:, None], actual.shape), atol=0, rtol=0)

    @unittest.skipUnless((ABI_VERSION >= 101 or hasattr(lib, "snowllm_gemma4_image_attention")), "requires Gemma image attention")
    def test_image_spans_in_mixed_paged_prefill(self):
        lengths, page, dim, kv, window = [146, 19], 16, 256, 8, 64
        rows = sum(lengths)
        table = st.arange(20, device="cuda", dtype=st.int32).reshape(2, 10)
        ends = st.tensor(lengths, device="cuda", dtype=st.int32)
        cu = st.tensor([0, lengths[0], rows], device="cuda", dtype=st.int32)
        positions = [np.arange(n, dtype=np.int32) for n in lengths]
        mapping = st.from_numpy(np.concatenate([p + i * 10 * page for i, p in enumerate(positions)])).cuda()
        qmap = ops.prefill_q_plan(lengths, layout(dim, 2)[0])
        plan = make_plan(cu, ends, table, dim, qmap, window)
        cache = st.zeros(2, 20, page, kv, dim, dtype=st.bfloat16, device="cuda")
        q = st.zeros(rows, 16, dim, dtype=cache.dtype, device="cuda")
        k = st.zeros(rows, kv, dim, dtype=cache.dtype, device="cuda")
        signs = [np.where((p + i) % 5 < 2, 1., -1.) for i, p in enumerate(positions)]
        v = st.tensor(np.concatenate(signs), dtype=q.dtype, device=q.device)[:, None, None].expand_as(k).contiguous()
        norm = st.ones(dim, device="cuda")
        phase = st.zeros(rows, dim // 2, device="cuda")
        future = np.zeros(rows, dtype=np.int32)
        for start, stop in ((5, 42), (48, 139)):
            future[start:stop] = np.arange(stop - start - 1, -1, -1)
        plan = plan._replace(image_lookahead=st.from_numpy(future).cuda())
        actual = attention(q, k, v, norm, norm, (phase, phase), mapping, cache, plan, 1.e-6)
        expected = []
        for i, n in enumerate(lengths):
            for j in range(n):
                offset = j + (lengths[0] if i else 0)
                expected.append(signs[i][max(0, j + 1 - window):j + 1 + future[offset]].mean())
        expected = np.broadcast_to(np.array(expected, dtype=actual.dtype)[:, None], actual.shape)
        assert_close(actual, expected, atol=.004, rtol=.008)

    @unittest.skipUnless(hasattr(lib, "snowllm_gemma4_prefill_oproj"), "requires fused Gemma 4 O projection")
    def test_prefill_projection_ragged_requests_and_single_row(self):
        rng = np.random.default_rng(263)
        def rand(*shape):
            return randn(shape, device="cuda", dtype=st.bfloat16, generator=rng)
        for dim, kv, window in ((256, 8, 1024), (512, 2, 0)):
            with self.subTest(dim=dim):
                heads, hidden, page = 16, 2816, 16
                width = heads * dim
                raw = st.from_numpy(rng.integers(256, size=(hidden, width // 256, 176), dtype=np.uint8)).cuda()
                raw[..., :4].view(st.float16).fill_(.001)
                projection = Linear.from_kquant(raw.flatten(), 5, hidden, width)
                table = st.arange(7, -1, -1, device="cuda", dtype=st.int32).view(2, 4)
                cache = rand(2, 8, page, kv, dim)
                arena = ops.Arena()
                for lengths, prefixes in (([17, 34], [5, 9]), ([1], [7])):
                    batch, rows = len(lengths), sum(lengths)
                    cu = st.tensor([0, lengths[0], rows][:batch+1], dtype=st.int32, device="cuda")
                    ends = st.tensor([n+p for n,p in zip(lengths, prefixes)], dtype=st.int32, device="cuda")
                    pos = [st.arange(p, p+n, device="cuda") for n,p in zip(lengths, prefixes)]
                    mapping = st.cat([table[i, x // page] * page + x.int() % page for i,x in enumerate(pos)])
                    qmap = ops.prefill_q_plan(lengths, layout(dim, batch)[0])
                    plan = make_plan(cu, ends, table[:batch], dim, qmap, window)
                    q, k, v = rand(rows, heads, dim), rand(rows, kv, dim), rand(rows, kv, dim)
                    norm = st.ones(dim, device="cuda", dtype=st.float32)
                    phase = st.ones(rows, dim//2, device="cuda", dtype=st.float32)
                    args = (q, k, v, norm, norm, (phase, st.zeros_like(phase)), mapping, cache, plan, 1.e-6)
                    expected = projection(None, attention(*args))
                    def run():
                        return attention(*args, projection=projection)
                    actual = arena.execute(("gemma_oproj", dim), rows, run)
                    assert_close(actual, expected, rtol=0, atol=0)
                    if batch == 2:
                        graph = st.cuda.CUDAGraph()
                        with st.cuda.graph(graph):
                            captured = run()
                        graph.replay()
                        assert_close(captured, expected, rtol=0, atol=0)

    def test_runner_decode_places_keys_by_cache_length(self):
        runner = object.__new__(Runner)
        runner.runtime = GemmaRuntime()
        runner.arena, runner.block_size, runner.window = None, 16, 1024
        runner.local_shape, runner.page_indices, runner.ring_pages = (8, 256), [0, 0], 65
        runner.sliding = st.empty(1, 2, 2, 65, 16, 1, 1, device="cuda")
        runner.full = st.empty(1, 2, 3, 16, 1, 1, device="cuda")
        batch = synthetic_batch([1, 1], 3, positions=[1115, 25]*3, seq_lens=[1043, 29],
                                slot_mapping=[22, 43], state_indices=[1, 0], need_logits=False)
        def hidden(ids, pos, cache_for, embeds=None, embed_rows=None):
            assert_close(pos.cpu(), st.tensor([1115, 25]))
            assert_close(cache_for(0, True)[1].cpu(), st.tensor([1042, 28], dtype=st.int32))
            assert_close(cache_for(1, False)[1].cpu(), batch.slot_mapping.cpu())
        runner.model = SimpleNamespace(hidden=hidden, eps=1.e-6, config={"global_head_dim": 512})
        runner.runtime.forward(runner, runner.runtime.context(runner, batch))

    def test_restores_only_visible_history_into_another_slot(self):
        live = st.arange(2*2*2*4*4, device="cuda").float().reshape(2, 2, 2, 4, 4, 1, 1)
        saved = st.empty(1, 2, 2, 3, 4, 1, 1, device="cuda")
        window = Gemma4Window(live, saved, 7)
        window.save(0, 0, 19, None)
        live[:, :, 1].zero_()
        window.load(0, 1)
        by_token = array(live.flatten(3, 4))
        visible = np.arange(12, 19) % 16
        assert_close(by_token[:, :, 1, visible], by_token[:, :, 0, visible])
        self.assertEqual(np.count_nonzero(by_token[:, :, 1, 4:12]), 0)
