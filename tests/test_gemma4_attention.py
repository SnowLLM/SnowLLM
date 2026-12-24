# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import torch

from snowllm import ops
from snowllm._capi import lib
from snowllm.engine.gemma4_runner import Gemma4Runner, Gemma4Window
from snowllm.engine.inputs import synthetic_batch
from snowllm.models.gemma4.weights import DenseMatrix
from snowllm.models.projection import pack_kquant
from snowllm.ops.attention_full import paged_ring_window
from snowllm.ops.gemma4_attention import attention, layout, make_plan, supports_verify

TEST_TAGS = ('gpu', 'unit', 'numerical')


@unittest.skipUnless(hasattr(lib, "snowllm_gemma4_attention_layout"), "requires Gemma 4 kernels")
class Gemma4AttentionTest(unittest.TestCase):
    def check_attention(self, local):
        dim, kv = (256, 8) if local else (512, 2)
        heads, page = 16, 16
        window = 1024 if local else 0
        positions = [1023, 1024, 1041, 1042] if local else [20, 21, 37, 38]
        n = len(positions)
        seq = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        pos = torch.tensor(positions, dtype=torch.int32)
        pages_each = 65 if local else 3
        rng = torch.Generator().manual_seed(16)
        def rand(*shape):
            return torch.randn(*shape, generator=rng).bfloat16()
        table = torch.randperm(2 * pages_each, generator=rng).int().view(2, -1)
        states = torch.tensor([1, 0], dtype=torch.int32)
        if local:
            table = states[:, None] * pages_each + torch.arange(pages_each, dtype=torch.int32)
        def slots(sequence, p):
            return table[sequence, p // page % pages_each] * page + p % page
        mapping = slots(seq, pos)
        q, k = rand(n, heads, dim), rand(n, kv, dim)
        v = rand(n, kv, dim) if local else k
        qw, kw = (.25 + rand(dim).float() * .05 for _ in range(2))
        rate = 10_000. if local else 1_000_000.
        inv = rate ** (torch.arange(0, dim, 2).float() / -dim)
        if not local:
            inv[dim//8:] = 0.
        phase = (pos + (73 if local else 0))[:, None] * inv
        cos, sin = phase.cos(), phase.sin()
        def normalized(x):
            z = x.float()
            return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.e-6)
        def rotated(x, weight):
            a, b = (normalized(x) * weight).chunk(2, dim=-1)
            c, s = cos[:, None], sin[:, None]
            return torch.cat((a*c - b*s, b*c + a*s), dim=-1).bfloat16()
        query = rotated(q, qw)
        cache = rand(2, 2 * pages_each, page, kv, dim)
        if local:
            # Token zero would dominate head zero at position 1024 if the window included it.
            cache[0, table[0, 0], 0, 0] = query[1, 0] * 20
        def packed(cache):
            key, value = cache.unbind()
            pages = key.size(0)
            key = key.view(pages, page, kv, dim//16, 16).permute(0, 2, 3, 1, 4)
            value = value.view(pages, page//4, 4, kv, dim).permute(0, 3, 1, 4, 2)
            return torch.stack((key.reshape_as(cache[0]), value.reshape_as(cache[1])))
        device_cache = packed(cache).cuda()
        keys, values = cache.flatten(1, 2).unbind()
        keys[mapping.long()] = rotated(k, kw)
        values[mapping.long()] = normalized(v).bfloat16()
        expected = []
        for row, p in enumerate(positions):
            history = torch.arange(max(0, p + 1 - window) if local else 0, p + 1)
            rows = slots(seq[row], history)
            qq = query[row].float().view(kv, heads//kv, dim)
            scores = torch.einsum("hgd,khd->hgk", qq, keys[rows].float())
            expected.append(torch.einsum("hgk,khd->hgd", scores.softmax(-1), values[rows].float()))
        lengths = (pos[[1, 3]] + 1).cuda()
        tables = table.cuda()
        expected = torch.stack(expected).reshape(n, -1)
        qmap = ops.prefill_q_plan([2, 2], layout(dim, 2)[0])
        modes = [(True, 0), (False, 0)]
        if hasattr(lib, "snowllm_gemma4_verify_attention"):
            modes.append((True, 2))
        for multirow, verify_width in modes:
            rows = slice(None) if multirow else [1, 3]
            cu = torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32) if multirow else None
            if local:
                span = window-1 + (2 if multirow else 1) + page-1
                writes, visible, ends = paged_ring_window(states.cuda(), lengths, cu, len(pos[rows]),
                                                          pages_each, span, page)
                torch.testing.assert_close(writes.cpu(), mapping[rows])
            else:
                visible, ends, writes = tables, lengths, mapping[rows].cuda()
            plan = make_plan(cu, ends, visible, dim, qmap, window, verify_width=verify_width)
            actual = attention(q[rows].cuda(), k[rows].cuda(), v[rows].cuda(), qw.cuda(), kw.cuda(),
                               (cos[rows].cuda(), sin[rows].cuda()), writes,
                               device_cache, plan, 1.e-6)
            torch.testing.assert_close(actual.float().cpu(), expected[rows], atol=.008, rtol=.01)
            torch.testing.assert_close(device_cache.cpu(), packed(cache), atol=.016, rtol=.01)
            if not multirow:
                before = device_cache.clone()
                shared = attention(q[rows].cuda(), None, None, qw.cuda(), None,
                                   (cos[rows].cuda(), sin[rows].cuda()), None, device_cache, plan, 1.e-6)
                self.assertTrue(torch.equal(shared, actual))
                self.assertTrue(torch.equal(device_cache, before))

    def test_global_shared_projection_with_proportional_rope(self):
        self.check_attention(False)

    def test_sliding_ring_wrap_with_nonzero_rope_offset(self):
        self.check_attention(True)

    @unittest.skipUnless(supports_verify(16), "requires 16-row Gemma verification")
    def test_wide_verify_tiles_keep_each_requests_causal_origin(self):
        for width in (9, 16):
            with self.subTest(width=width):
                dim, kv, batch, pages = 512, 2, 2, 6
                lengths = torch.tensor([65 + width, 70 + width], dtype=torch.int32, device="cuda")
                table = torch.arange(batch * pages, dtype=torch.int32, device="cuda").reshape(batch, pages)
                cache = torch.zeros(2, batch * pages, 16, kv, dim, dtype=torch.bfloat16, device="cuda")
                # Uniform attention reveals how many tokens each query can see in logical page 4.
                cache[1, table[:, 4].long()] = 1.
                queries = cache.new_zeros(batch * width, 16, dim)
                scale = torch.ones(dim, dtype=torch.float32, device="cuda")
                angle = torch.zeros(batch * width, dim // 2, dtype=torch.float32, device="cuda")
                plan = make_plan(None, lengths, table, dim, None, 0, verify_width=width)
                result = attention(queries, None, None, scale, None, (angle, angle), None,
                                   cache, plan, 1.e-6)
                end = lengths[:, None] - width + torch.arange(1, width + 1, device="cuda")
                expected = ((end - 64).clamp(0, 16) / end).bfloat16().reshape(-1, 1)
                torch.testing.assert_close(result, expected.expand_as(result), rtol=0., atol=0.)

    def test_window_prefill_skips_leading_value_pages(self):
        prefix, rows, window, page = 995, 65, 1024, 16
        heads, kv, dim = 16, 8, 256
        span = window - 1 + rows + page - 1
        pages = (span + page - 1) // page
        cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
        lengths = torch.tensor([prefix + rows], dtype=torch.int32, device="cuda")
        state = torch.zeros(1, dtype=torch.int32, device="cuda")
        mapping, visible, ends = paged_ring_window(state, lengths, cu, rows, pages, span, page)
        qmap = ops.prefill_q_plan([rows], layout(dim, 1)[0])
        plan = make_plan(cu, ends, visible, dim, qmap, window)
        cache = torch.zeros(2, pages, page, kv, dim, dtype=torch.bfloat16, device="cuda")
        cache[1, 2].fill_(1)
        q = cache.new_zeros(rows, heads, dim)
        k = cache.new_zeros(rows, kv, dim)
        weight = torch.ones(dim, dtype=torch.float32, device="cuda")
        angle = weight.new_zeros(rows, dim // 2)
        actual = attention(q, k, k, weight, weight, (angle, angle), mapping, cache, plan, 1.e-6)

        # Uniform attention over a single nonzero V page isolates the first live 16-key group.
        end = torch.arange(prefix + 1, prefix + rows + 1, device="cuda")
        count = 3 * page - (end - window).clamp(2 * page, 3 * page)
        expected = (count / end.clamp(max=window)).to(actual.dtype)
        torch.testing.assert_close(actual, expected[:, None].expand_as(actual), atol=0, rtol=0)

    @unittest.skipUnless(hasattr(lib, "snowllm_gemma4_image_attention"), "requires Gemma image attention")
    def test_image_spans_in_mixed_paged_prefill(self):
        lengths, page, dim, kv, window = [146, 19], 16, 256, 8, 64
        rows = sum(lengths)
        table = torch.arange(20, device="cuda", dtype=torch.int32).reshape(2, 10)
        ends = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        cu = torch.tensor([0, lengths[0], rows], device="cuda", dtype=torch.int32)
        positions = [torch.arange(n) for n in lengths]
        mapping = torch.cat([p + i * 10 * page for i, p in enumerate(positions)]).to("cuda", torch.int32)
        qmap = ops.prefill_q_plan(lengths, layout(dim, 2)[0])
        plan = make_plan(cu, ends, table, dim, qmap, window)
        cache = torch.zeros(2, 20, page, kv, dim, dtype=torch.bfloat16, device="cuda")
        q = cache.new_zeros(rows, 16, dim)
        k = cache.new_zeros(rows, kv, dim)
        signs = [torch.where((p + i) % 5 < 2, 1., -1.) for i, p in enumerate(positions)]
        v = torch.cat(signs).to(q)[:, None, None].expand_as(k).contiguous()
        norm = torch.ones(dim, device="cuda")
        phase = norm.new_zeros(rows, dim // 2)
        future = torch.zeros(rows, dtype=torch.int32)
        for start, stop in ((5, 42), (48, 139)):
            future[start:stop] = torch.arange(stop - start - 1, -1, -1)
        plan = plan._replace(image_lookahead=future.cuda())
        actual = attention(q, k, v, norm, norm, (phase, phase), mapping, cache, plan, 1.e-6)
        expected = []
        for i, n in enumerate(lengths):
            for j in range(n):
                offset = j + (lengths[0] if i else 0)
                expected.append(signs[i][max(0, j + 1 - window):j + 1 + future[offset]].mean())
        expected = torch.stack(expected).to(actual)[:, None].expand_as(actual)
        torch.testing.assert_close(actual, expected, atol=.004, rtol=.008)

    @unittest.skipUnless(hasattr(lib, "snowllm_gemma4_prefill_oproj"), "requires fused Gemma 4 O projection")
    def test_prefill_projection_ragged_requests_and_single_row(self):
        rng = torch.Generator(device="cuda").manual_seed(263)
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        for dim, kv, window in ((256, 8, 1024), (512, 2, 0)):
            with self.subTest(dim=dim):
                heads, hidden, page = 16, 2816, 16
                width = heads * dim
                raw = torch.randint(256, (hidden, width // 256, 176), device="cuda",
                                    dtype=torch.uint8, generator=rng)
                raw[..., :4].view(torch.float16).fill_(.001)
                projection = DenseMatrix(pack_kquant(raw.flatten(), 5, hidden, width), hidden, width)
                table = torch.arange(7, -1, -1, device="cuda", dtype=torch.int32).view(2, 4)
                cache = rand(2, 8, page, kv, dim)
                arena = ops.Arena()
                for lengths, prefixes in (([17, 34], [5, 9]), ([1], [7])):
                    batch, rows = len(lengths), sum(lengths)
                    cu = torch.tensor([0, lengths[0], rows][:batch+1], dtype=torch.int32, device="cuda")
                    ends = torch.tensor([n+p for n,p in zip(lengths, prefixes)], dtype=torch.int32, device="cuda")
                    pos = [torch.arange(p, p+n, device="cuda") for n,p in zip(lengths, prefixes)]
                    mapping = torch.cat([table[i, x // page] * page + x.int() % page for i,x in enumerate(pos)])
                    qmap = ops.prefill_q_plan(lengths, layout(dim, batch)[0])
                    plan = make_plan(cu, ends, table[:batch], dim, qmap, window)
                    q, k, v = rand(rows, heads, dim), rand(rows, kv, dim), rand(rows, kv, dim)
                    norm = torch.ones(dim, device="cuda", dtype=torch.float32)
                    phase = torch.ones(rows, dim//2, device="cuda", dtype=torch.float32)
                    args = (q, k, v, norm, norm, (phase, torch.zeros_like(phase)), mapping, cache, plan, 1.e-6)
                    expected = projection.linear(attention(*args))
                    def run():
                        return attention(*args, projection=projection)
                    actual = arena.execute(("gemma_oproj", dim), rows, run)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if batch == 2:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured = run()
                        graph.replay()
                        torch.testing.assert_close(captured, expected, rtol=0, atol=0)

    def test_runner_decode_places_keys_by_cache_length(self):
        runner = Gemma4Runner.__new__(Gemma4Runner)
        runner.arena, runner.block_size, runner.window = None, 16, 1024
        runner.local_shape, runner.page_indices, runner.ring_pages = (8, 256), [0, 0], 65
        runner.sliding = torch.empty(1, 2, 2, 65, 16, 1, 1, device="cuda")
        runner.full = torch.empty(1, 2, 3, 16, 1, 1, device="cuda")
        batch = synthetic_batch([1, 1], 3, positions=[1115, 25]*3, seq_lens=[1043, 29],
                                slot_mapping=[22, 43], state_indices=[1, 0], need_logits=False)
        def hidden(ids, pos, cache_for, embeds=None, embed_rows=None):
            torch.testing.assert_close(pos.cpu(), torch.tensor([1115, 25]))
            torch.testing.assert_close(cache_for(0, True)[1].cpu(), torch.tensor([1042, 28], dtype=torch.int32))
            torch.testing.assert_close(cache_for(1, False)[1].cpu(), batch.slot_mapping.cpu())
        runner.model = SimpleNamespace(hidden=hidden, eps=1.e-6, config={"global_head_dim": 512})
        runner._execute(runner._ctx(batch))

    def test_restores_only_visible_history_into_another_slot(self):
        live = torch.arange(2*2*2*4*4, device="cuda").float().reshape(2, 2, 2, 4, 4, 1, 1)
        saved = torch.empty(1, 2, 2, 3, 4, 1, 1, device="cuda")
        window = Gemma4Window(live, saved, 7)
        window.save(0, 0, 19, None)
        live[:, :, 1].zero_()
        window.load(0, 1)
        by_token = live.flatten(3, 4)
        visible = torch.arange(12, 19) % 16
        torch.testing.assert_close(by_token[:, :, 1, visible], by_token[:, :, 0, visible])
        self.assertEqual(by_token[:, :, 1, 4:12].count_nonzero().item(), 0)
