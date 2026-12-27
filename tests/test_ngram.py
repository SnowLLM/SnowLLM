# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

from snowllm.errors import SnowLLMError
from snowllm.models.deepseek_v4.engram import Tables
from snowllm.models.qwen4exp.ple import decode_ngram_rows, ngram_rows

TEST_TAGS = ('hip_shim', 'unit')


def reference(context, multipliers, sizes, offsets, *, wrap=False):
    heads = len(sizes) // (len(context) - 1)
    result = []
    code = context[0] * multipliers[0]
    for order in range(1, len(context)):
        code ^= context[order] * multipliers[order]
        if wrap:
            code %= 1 << 64
        for i in range((order - 1) * heads, order * heads):
            result.append(code % sizes[i] + offsets[i])
    return result


class NgramTests(unittest.TestCase):
    def test_engram_compression_integer_overflow_and_planned_outputs(self):
        tables = Tables.__new__(Tables)
        tables.pad, tables.layers = 19, (14, 1)
        c = tables.constants = dict(token_map=(10, 2, 3, 0, 1), primes=tuple(range(13, 61)),
                                    offsets=tuple(range(0, 4800, 100)),
                                    multipliers=(17, 23, 31, 41, 2**63 - 1, 5, -7, 3))
        ids = [1, 2, 0, 3, 4] * 211
        history = [2, 10]
        past = [tables.pad] + history
        expected = []
        for token in ids:
            past.append(c['token_map'][token])
            expected.append([reference(past[-4:][::-1], c['multipliers'][4*i:4*i+4],
                                       c['primes'][24*i:24*i+24], c['offsets'][24*i:24*i+24])
                             for i in range(2)])
        rows, recent = tables.hash_tokens(ids, history)
        self.assertEqual(rows, expected)
        self.assertEqual(recent, past[-3:])

        layer = np.full((len(ids) + 2, 24), -1, dtype=np.int64)
        dst = memoryview(layer).cast('B').cast('q')
        rows, recent = tables.hash_tokens(ids, history, out=[dst], start=1, only=1)
        self.assertEqual(rows, [])
        self.assertEqual(recent, past[-3:])
        np.testing.assert_array_equal(layer[1:-1], np.asarray(expected)[:, 1])
        self.assertTrue(np.all(layer[[0, -1]] == -1))
        layer.fill(-1)
        rows, recent = tables.hash_tokens(ids[:1], history, out=[dst], start=1, only=1)
        self.assertEqual((rows, recent), ([], history + [2]))
        np.testing.assert_array_equal(layer[1], expected[0][1])
        self.assertTrue(np.all(layer[[0, 2]] == -1))
        target = [[-1] * (514 * 24) for _ in tables.layers]
        tables.hash_tokens(ids[:513], history, out=target, start=1)
        for i, values in enumerate(target):
            self.assertEqual(values[:24], [-1] * 24)
            np.testing.assert_array_equal(np.reshape(values[24:], (-1, 24)), np.asarray(expected)[:513, i])
        self.assertEqual(tables.hash_tokens([], history), ([], history))
        for invalid in (-1, len(c['token_map'])):
            with self.assertRaisesRegex(SnowLLMError, 'exceeds vocabulary'):
                tables.hash_tokens([invalid])

    def test_ple_eos_and_uint64_wrap_in_chunks_and_batched_decode(self):
        for n in (2, 3, 4):
            with self.subTest(order=n):
                heads = (n - 1) * 3
                geo = SimpleNamespace(ngram_size=n, ple_heads=heads, ple_eos_token_id=7,
                                      ngram_multipliers=(2**63 + 31, 2**63 - 1, 11, 43)[:n],
                                      ngram_vocab_sizes=tuple(range(13, 13+heads)),
                                      ngram_offsets=tuple(range(0, 100 * heads, 100)))
                ids = [9, 2, 7, 6, 3, 1] * 189
                past, histories, expected = [3, 4, 7, 3], [], []
                for token in ids:
                    histories.append(past[-(n-1):])
                    ctx = [token]
                    for old in reversed(histories[-1]):
                        if old == 7:
                            break
                        ctx.append(old)
                    expected.append(reference(ctx + [7] * (n - len(ctx)), geo.ngram_multipliers,
                                              geo.ngram_vocab_sizes, geo.ngram_offsets, wrap=True))
                    past.append(token)
                out = np.empty((len(ids), heads), np.int64)
                self.assertIs(ngram_rows(ids, histories[0], geo, out=out), out)
                np.testing.assert_array_equal(out, expected)
                out.fill(-1)
                self.assertIs(decode_ngram_rows(ids, histories, geo, out=out), out)
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_array_equal(decode_ngram_rows(ids[:1], histories[:1], geo), expected[:1])
                np.testing.assert_array_equal(ngram_rows(ids[:513], histories[0], geo), expected[:513])
                self.assertEqual(ngram_rows([], None, geo).shape, (0, heads))
                self.assertEqual(decode_ngram_rows([], None, geo).shape, (0, heads))
                with self.assertRaises(ValueError):
                    ngram_rows(ids, None, geo, out=out[:-1])
                with self.assertRaises(ValueError):
                    decode_ngram_rows(ids, histories, geo, out=out.astype(np.int32))
