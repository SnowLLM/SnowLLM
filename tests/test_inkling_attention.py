# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from snowllm import tensor as st

from _tensor_reference import array, assert_close, randn, softmax

from snowllm.ops.inkling import attention

TEST_TAGS = ('gpu', 'unit', 'numerical')


def reference(q, k, v, bias, sinks, sequences, positions, table, window):
    q, k, v, bias, sinks = (array(x).astype(np.float32) for x in (q, k, v, bias, sinks))
    sequences, positions, table = map(array, (sequences, positions, table))
    _, heads, dim = q.shape
    pages, page_size, kv_heads, _ = k.shape
    groups = heads // kv_heads
    output = np.zeros_like(q)
    for seq in range(table.shape[0]):
        rows, = np.where((sequences == seq) & (positions >= 0))
        if not rows.size:
            continue
        pos = positions[rows].astype(np.int64)
        key_pos = np.arange(pos.max() + 1)
        page = table[seq, (key_pos // page_size) % table.shape[1]]
        valid_page = (page >= 0) & (page < pages)
        key_pos, page = key_pos[valid_page], page[valid_page]
        keys, values = (cache[page, key_pos % page_size] for cache in (k, v))
        queries = q[rows].reshape(-1, kv_heads, groups, dim)
        scores = np.einsum('qkgd,tkd->qkgt', queries, keys).reshape(rows.size, heads, -1) / dim**.5
        distance = pos[:, None] - key_pos[None, :]
        index = distance.clip(0, bias.shape[2] - 1)[:, None]
        scores += np.take_along_axis(bias[rows], index, 2) * (distance[:, None] < bias.shape[2])
        visible = distance >= 0
        if window:
            visible &= distance < window
        scores = np.where(visible[:, None], scores, -np.inf)
        probs = softmax(np.concatenate((scores, sinks[rows, :, None]), axis=2))[:, :, :-1]
        probs = probs.reshape(rows.size, kv_heads, groups, -1)
        output[rows] = np.einsum('qkgt,tkd->qkgd', probs, values).reshape(rows.size, heads, dim)
    return output


class InklingAttentionTest(unittest.TestCase):
    def check_attention(self, seq, pos, width, extent, windows, seed, bias_dtype=st.float32, position_shift=0):
        device = 'cuda'
        gen = np.random.default_rng(seed)
        def random(*shape):
            return randn(shape, device=device, generator=gen)
        heads, kv_heads, dim, page_size = 24, 8, 128, 16
        pages = 2 * width
        table = st.from_numpy(gen.permutation(pages).astype(np.int32)).cuda().view(2, width)
        table[1, 1], table[1, 2] = -1, pages
        k, v = (random(pages, page_size, kv_heads, dim).bfloat16() for _ in range(2))
        q = random(len(seq), heads, dim).bfloat16()
        bias, sinks = random(len(seq), heads, extent).to(bias_dtype), random(len(seq), heads) * 5
        sequences = st.tensor(seq, dtype=st.int32, device=device)
        positions = st.tensor(pos, dtype=st.int32, device=device)
        for window in windows:
            with self.subTest(window=window):
                expected = reference(q, k, v, bias, sinks, sequences, positions, table, window)
                actual = attention(q, k, v, bias, sinks, sequences, positions + position_shift, table, window)
                actual = array(actual).astype(np.float32)
                diff = actual - expected
                self.assertLess(np.linalg.norm(diff) / np.linalg.norm(expected), .005)
                self.assertLess(np.abs(diff).max(), .032)
                empty = (expected == 0).all(-1)
                self.assertTrue((actual[empty] == 0).all().item())

    def test_masked_values_do_not_change_visible_rows(self):
        gen = np.random.default_rng(995)
        def matrix(*shape):
            return randn(shape, device="cuda", dtype=st.bfloat16, generator=gen)

        for rows in (8, 32):
            with self.subTest(rows=rows):
                start = 16
                positions = st.arange(start, start + rows, dtype=st.int32, device="cuda")
                seq = st.zeros_like(positions)
                table = st.arange((start + rows + 15) // 16, dtype=st.int32, device="cuda")[None]
                q = matrix(rows, 24, 128)
                k, v = (matrix(table.numel(), 16, 8, 128) for _ in range(2))
                args = matrix(rows, 24, 32), matrix(rows, 24).float(), seq, positions, table, 16
                expected = attention(q, k, v, *args)
                def check_mask(indices, kept):
                    changed = v.clone().flatten(0, 1)
                    changed[indices].neg_()
                    actual = attention(q, k, changed.view_as(v), *args)
                    assert_close(actual[kept], expected[kept], atol=0, rtol=0)
                    changed[indices].fill_(float("nan"))
                    actual = attention(q, k, changed.view_as(v), *args)
                    assert_close(actual[kept], expected[kept], atol=0, rtol=0)

                check_mask(slice(start + 3, start + rows), slice(0, 3))
                check_mask(slice(0, 4), slice(3, None))

    def test_gated_output_projection(self):
        from snowllm.models.projection import pack_bf16
        from snowllm.ops.inkling import dense, sigmoid_gate

        gen = np.random.default_rng(916)
        def matrix(*shape):
            return randn(shape, device="cuda", dtype=st.bfloat16, generator=gen)
        weight = pack_bf16(matrix(2304, 3072))
        k, v = (matrix(65, 16, 8, 128) for _ in range(2))
        table = st.arange(65, device="cuda", dtype=st.int32).view(1, -1)
        for rows, prefill in ((1, False), (47, True)):
            sequence = st.zeros(rows, device="cuda", dtype=st.int32)
            positions = st.arange(980, 980 + rows, device="cuda", dtype=st.int32)
            args = (matrix(rows, 24, 128), k, v, matrix(rows, 24, 1024), matrix(rows, 24).float(),
                    sequence, positions, table, 1024)
            gate = matrix(rows, 3072)
            expected = dense(sigmoid_gate(attention(*args).flatten(1), gate), *weight, prefill)
            actual = attention(*args, output_projection=(gate, weight[0], prefill))
            assert_close(actual, expected, atol=0, rtol=0)

    def test_paged_global_and_sliding(self):
        self.check_attention([0, 0, 1, 0, 1, 0, -1, 1], [0, 15, 16, 1023, 1024, 1041, 2, -1],
                             width=66, extent=1024, windows=(0, 1024), seed=234)

    def test_ragged_resumed_prefill_with_wrapped_pages(self):
        self.check_attention([0] * 83 + [1] * 54, [*range(58, 141), *range(159, 213)],
                             width=9, extent=81, windows=(0, 67), seed=473)

    def test_sliding_prefill_near_int32_limit(self):
        # Shifting by complete KV rings preserves the visible keys and their relative distances.
        self.check_attention([1] * 79, list(range(177, 256)), width=8, extent=37,
                             windows=(1, 31, 67), seed=827, position_shift=2**31 - 256)

    def test_split_decode_with_ring_and_sink(self):
        self.check_attention([1, 0], [8192, -1], width=65, extent=1024, windows=(1024, 0),
                             seed=132, bias_dtype=st.bfloat16)

    def test_grouped_global_verify_preserves_row_partitions(self):
        device = "cuda"
        gen = np.random.default_rng(141)

        def matrix(*shape):
            return randn(shape, device=device, dtype=st.bfloat16, generator=gen)

        rows, pages = 8, 132
        q, bias, sinks = matrix(rows, 24, 128), matrix(rows, 24, 1024), matrix(rows, 24).float()
        k, v = (matrix(pages, 16, 8, 128) for _ in range(2))
        seq = st.zeros(rows, device=device, dtype=st.int32)
        positions = st.arange(2045, 2045 + rows, device=device, dtype=st.int32)
        table = st.from_numpy(gen.permutation(pages).astype(np.int32)).cuda()[None]
        v[table[0, 128].item(), 2].fill_(float("nan"))
        for live_rows in (3, 5, 8):
            with self.subTest(live_rows=live_rows):
                def attend(row):
                    return attention(q[row], k, v, bias[row], sinks[row], seq[row], positions[row], table)

                actual = attend(slice(0, live_rows))
                expected = st.cat([attend(slice(i, i + 1)) for i in range(live_rows)])
                assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
                self.assertTrue(np.isfinite(array(actual[:min(live_rows, 5)])).all())

    def test_single_decode_sliding_window(self):
        for position in (8192, 8207):
            with self.subTest(position=position):
                self.check_attention([1], [position], width=65, extent=1024, windows=(1024,),
                                     seed=132, bias_dtype=st.bfloat16)

    def test_batched_decode(self):
        self.check_attention([0, 1], [130, 32], width=7, extent=60, windows=(0, 1), seed=429)


if __name__ == '__main__':
    unittest.main()
