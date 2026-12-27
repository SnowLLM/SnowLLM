import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from snowllm import tensor as st

from snowllm import _capi, ops
from snowllm.engine.runner import Runner
from snowllm.engine import Engine, Request, SamplingParams
from snowllm.engine.forward_context import DecodeShape
from snowllm.engine.inputs import synthetic_batch
from snowllm.engine.prefix_cache import LinearResidue, PrefixCache, PrefixStore
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime
from snowllm.engine.paged import PagedRuntime
from snowllm.models.qwen4exp.ple import ngram_rows

from _test_tags import tags


TEST_TAGS = ('gpu', 'unit', 'planner')


class Qwen4ExpPrefillPlanTest(unittest.TestCase):
    def setUp(self):
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        self.runner = object.__new__(Runner)
        self.runner.runtime = Qwen4ExpRuntime()
        self.runner.max_num_seqs = 4
        self.runner.max_blocks_per_seq = 8

    def probe(self, rows):
        def cpu_batch(*args, **kwargs):
            return synthetic_batch(*args, **kwargs,
                tensor=lambda name, values, dtype: st.tensor(values, dtype=dtype))
        with patch('snowllm.models.qwen4exp.runtime.synthetic_batch', cpu_batch):
            return self.runner.runtime._probe_batch(self.runner, rows, True)

    def test_prefill_covers_ragged_batches(self):
        for rows in (1, 3, 63, 64, 65, 1025, 6145, 8192):
            with self.subTest(rows=rows):
                b = self.probe(rows)
                self.assertEqual(b.batch_size, min(rows, 4))
                self.assertEqual(b.num_tokens, rows)
                self.assertEqual(b.host_cu_seqlens[-1], rows)
                self.assertEqual(b.last_row.numel(), b.batch_size)
                self.assertEqual(b.state_indices.numel(), b.batch_size)
                self.assertEqual(b.has_state.numel(), b.batch_size)
                self.assertTrue(b.is_prefill)
                self.assertFalse(b.need_logits)
                for count in range(1, min(rows, 4) + 1):
                    lengths = [rows // count] * count
                    lengths[-1] += rows % count
                    needed, _ = ops.prefill_q_plan(lengths)
                    self.assertGreaterEqual(b.total_q_blocks, needed)
        b = self.probe(6145)
        needed, _ = ops.prefill_q_plan([3073, 3072])
        self.assertGreaterEqual(b.total_q_blocks, needed)

    def test_qsa_job_descriptors_preserve_job_and_null_plan(self):
        self.assertIsNone(ops.qsa_job_descriptors(None))
        self.assertEqual(len(ops.qsa_job_descriptors([])), 0)
        with patch('snowllm.ops.ple._p', side_effect=lambda value: value):
            jobs = ops.qsa_job_descriptors([(1280, 512, 1, 130560, 10, 20, 32, 30)])
        job = jobs[0]
        self.assertEqual((job.at, job.rows, job.request, job.first, job.q_blocks),
                         (1280, 512, 1, 130560, 32))
        self.assertEqual((job.cu, job.length, job.qmap), (10, 20, 30))

    def test_decode_checks_request_boundaries_before_graph_lookup(self):
        def batch(lengths, **fields):
            return synthetic_batch(lengths, 4, seq_lens=[100, 200], chunk_decode=True,
                state_indices=list(range(sum(lengths))),
                tensor=lambda _, values, dtype: st.tensor(values, dtype=dtype), **fields)

        with patch.object(self.runner.runtime, '_feed_ple') as feed:
            for invalid in (batch([1, 3]), batch([2, 3]), batch([1, 3], host_cu_seqlens=None),
                            batch([2, 2], varlen_decode=True)):
                with self.assertRaisesRegex(ops.SnowLLMError, 'equal verification widths'):
                    self.runner.runtime._prepare_batch(self.runner, invalid)
            wrong_state = batch([2, 2])
            wrong_state.state_indices = wrong_state.state_indices[:2]
            with self.assertRaisesRegex(ops.SnowLLMError, 'snapshot per token'):
                self.runner.runtime._prepare_batch(self.runner, wrong_state)
            feed.assert_not_called()
            self.assertEqual(self.runner.runtime._prepare_batch(self.runner, batch([2, 2]))[1], (2, 2))
            self.assertIsNone(self.runner.runtime._prepare_batch(self.runner, batch([1, 3], is_prefill=True))[1])

    def test_decode_ple_gathers_request_histories_together(self):
        geo = SimpleNamespace(ngram_size=3, ple_heads=4, ple_eos_token_id=99,
                              ngram_multipliers=(17, 23, 31), ngram_vocab_sizes=(7, 13, 29, 31),
                              ngram_offsets=(0, 7, 20, 49))
        self.runner.geo, self.runner.ple_mods = geo, [object()]
        ids = [12, 99, 14, 51, 52, 53]
        output = np.empty((len(ids), geo.ple_heads), dtype=np.int64)
        self.runner.ple_table = SimpleNamespace(row_ids=lambda count: output[:count])
        for histories in (None, [[], [12], [12, 99], [99, 50], [50, 51], [51, 52]]):
            batch = SimpleNamespace(is_prefill=False, host_ids=ids, prev_ids=histories)
            expected = np.concatenate([ngram_rows([token], histories[i] if histories else None, geo)
                                       for i, token in enumerate(ids)])
            with patch.object(self.runner.runtime, '_ple_layout', return_value=(0, 0, 0)), \
                    patch.object(self.runner.runtime, '_gather') as gather:
                self.runner.runtime._feed_ple(self.runner, batch)
                gather.assert_called_once()
                _, rows, lo, hi, prepared = gather.call_args.args
                self.assertEqual((lo, hi, prepared), (0, len(ids), 0))
                self.assertTrue(np.shares_memory(rows, output))
                np.testing.assert_array_equal(rows, expected)

    def test_unprepared_workspace_and_graphs_use_uniform_decode(self):
        self.runner.attn_q_tokens = 8
        self.assertEqual(self.runner.runtime._unprepared_probe(self.runner, 64), (32, False))
        with self.assertRaisesRegex(ops.SnowLLMError, 'common verification width'):
            next(self.runner._graph_cases(DecodeShape(2, 3, True, (1, 3))))

    def test_decode_uses_existing_probe(self):
        sentinel = object()
        with patch.object(PagedRuntime, '_probe_batch', return_value=sentinel) as base:
            self.assertIs(self.runner.runtime._probe_batch(self.runner, 12, False), sentinel)
        base.assert_called_once_with(self.runner, 12, False)

    def test_prefetch_tracks_loaded_ple_layers(self):
        self.runner.ple_mods = []
        self.assertFalse(self.runner.prefetch_ple)
        self.runner.ple_mods.append(object())
        self.assertTrue(self.runner.prefetch_ple)


@tags('hip_shim')
class PleChunkOrderTest(unittest.TestCase):
    def setUp(self):
        self.engine = Engine.__new__(Engine)
        self.engine.prefill_chunk = 8192
        self.engine.runner = SimpleNamespace(prefetch_ple=True)
        residue = LinearResidue([(0, SimpleNamespace(state=(), ckpt=()))])
        self.engine.cache = PrefixCache(PrefixStore(SimpleNamespace(align=16), residue, 8))

    def chunks(self, length, cached=0, system_end=0):
        r = Request([0] * length, SamplingParams(), num_prefilled=cached)
        r.prefill_start = cached
        chunks = []
        predicted = None
        while r.num_prefilled < length:
            hi, next_hi = self.engine._prefill_ends(r, system_end)
            self.assertGreater(hi, r.num_prefilled)
            if predicted is not None:
                self.assertEqual(hi, predicted)
            chunks.append(hi - r.num_prefilled)
            predicted = next_hi if next_hi > hi else None
            r.num_prefilled = hi
        return chunks

    def test_only_move_a_remainder_that_preserves_two_chunks(self):
        for length, expected in [(8000, [8000]), (8196, [8192, 4]), (8224, [8192, 32]),
                                 (8256, [8192, 64]), (8320, [128, 8192]),
                                 (8704, [512, 8192]), (8736, [8192, 544]),
                                 (16384, [8192, 8192]), (16448, [8192, 8192, 64])]:
            with self.subTest(length=length):
                self.assertEqual(self.chunks(length), expected)

    def test_respects_cached_prefix_and_system_checkpoint(self):
        self.assertEqual(self.chunks(9216, cached=512), [512, 8192])
        self.assertEqual(self.chunks(8704, system_end=1024), [1024, 7680])
        self.assertEqual(self.chunks(9000, system_end=1024), [1024, 7968, 8])
        self.assertEqual(self.chunks(8464, cached=32), [480, 7952])

    def test_without_prefix_cache_or_prefetch(self):
        self.engine.cache = None
        self.assertEqual(self.chunks(8224), [8192, 32])
        self.assertEqual(self.chunks(8736), [544, 8192])
        self.engine.runner.prefetch_ple = False
        self.assertEqual(self.chunks(8704), [8192, 512])


if __name__ == '__main__':
    unittest.main()
