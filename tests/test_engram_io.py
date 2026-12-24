# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
from pathlib import Path
import struct
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from snowllm import capacity, ops
from snowllm.checkpoint.reader import FileReader, RowTable
from snowllm.errors import SnowLLMError
from snowllm.models.deepseek_v4.engram import EngramWorkspace, Table, Tables

TEST_TAGS = ('gpu', 'unit')


class EngramIOTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "词表.safetensors"
        self.rows = [bytes((i + j) % 256 for j in range(256)) for i in range(8)]
        self.scales = [bytes([13, 10, 26, 0, 127, i, 255, 1]) for i in range(8)]
        self.header = {
            "layers.0.engram.embed.weight": dict(shape=[8, 256], dtype="F8_E4M3", data_offsets=[0, 2048]),
            "layers.0.engram.embed.scale": dict(shape=[8, 8], dtype="F8_E8M0", data_offsets=[2048, 2112]),
        }
        self.write()

    def write(self):
        header = json.dumps(self.header).encode()
        self.path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(self.rows + self.scales))

    def table(self):
        table = Table(self.path, 0, 8)
        self.addCleanup(table.close)
        return table

    def expected(self, ids):
        return b"".join(self.rows[i] + self.scales[i] for i in ids)

    def test_workspace_rejects_one_byte_short_at_startup(self):
        table = self.table()
        ws = EngramWorkspace([table, table], 8, 6)
        gc.collect()
        before = capacity._host_reserved
        limit = before + ops.host_pinned_bytes() + ws.nbytes - 1
        budget = capacity.MemoryBudget(max_host_mem_gib=limit / (1 << 30))
        with patch.object(capacity, "budget", budget):
            with self.assertRaisesRegex(SnowLLMError, "host memory budget"):
                ws.allocate()
        table.close()
        del ws
        gc.collect()
        self.assertEqual(capacity._host_reserved, before)

    def test_decode_larger_than_chunk_keeps_both_tables_live(self):
        tables = [self.table(), self.table()]
        ws = EngramWorkspace(tables, 2, 6)
        gc.collect()
        before = capacity._host_reserved
        ws.allocate()
        self.assertEqual(capacity._host_reserved - before, ws.nbytes)
        self.assertEqual(ws.result_bytes, 2 * 6 * 24 * 264)
        with patch.object(capacity, 'reserve_host', side_effect=AssertionError("late allocation")):
            results = []
            for i, table in enumerate(tables):
                ids = ws.ids[i]
                ids[0] = i + 1
                dst = ws.destination(i, len(ids), False)
                results.append(table.read(ids, dst))
            for i, result in enumerate(results):
                self.assertEqual(result, self.expected([i + 1] + [0] * (6 * 24 - 1)))
            with self.assertRaisesRegex(SnowLLMError, "capacity"):
                ws.destination(0, 2 * 24 + 1, True)

    def test_planned_engram_reads_do_not_grow_the_host_budget(self):
        table = RowTable(self.path, 8, (8 + len(json.dumps(self.header)),), (144,))
        self.addCleanup(table.close)
        tables = object.__new__(Tables)
        tables.tables, tables.layers, tables.pad = [table, table], (14, 1), 0
        tables.constants = dict(token_map=tuple(range(8)), multipliers=(1, 3, 5, 7)*2,
                                primes=(4,)*48, offsets=(0,)*24 + (4,)*24)
        ws = tables.workspace = EngramWorkspace(tables.tables, 8192, 6)
        gc.collect()
        before = capacity._host_reserved
        ws.allocate()
        self.assertEqual(capacity._host_reserved - before, ws.nbytes)
        self.assertEqual(ws.nbytes, table.workspace_bytes(8192*24) + 8192*24*(144 + 3*8))
        state = dict(next=[0], recent=[()], pending=[None])
        batch = SimpleNamespace(batch_size=1, host_seq_lens=[8192], host_ids=[1]*8192, is_prefill=True)
        ctx = SimpleNamespace(M=8192, modality_runs=(), batch=batch,
                              cache=SimpleNamespace(plan=SimpleNamespace(engram=state)))
        with patch.object(capacity, 'reserve_host', side_effect=AssertionError("late allocation")):
            batch.ple_lookahead = (batch.host_ids, [])
            tables.prefetch_next(ctx)
            with patch.object(table, 'submit', wraps=table.submit) as submit:
                rows = tables.prepare(ctx)
                self.assertEqual(submit.call_count, 0)
                self.assertEqual(rows._read(1).nbytes, 8192*24*144)
                rows._prefetch()
                self.assertEqual(rows._read(0).nbytes, 8192*24*144)
            tables.prefetch_next(ctx)
            batch.host_ids, batch.host_seq_lens, ctx.M = list(range(6)), [8198], 6
            batch.is_prefill = False
            expected, _ = tables.hash_tokens(batch.host_ids, state["recent"][0])
            raw = self.path.read_bytes()[table.offsets[0]:]
            for i, result in enumerate(tables.decode_inputs(ctx)):
                self.assertEqual(result.numpy().tobytes(), b''.join(
                    raw[j*144:(j+1)*144] for token in expected for j in token[i]))
            ctx.M = 8193
            batch.is_prefill, batch.host_seq_lens = True, [8193]
            with self.assertRaisesRegex(SnowLLMError, 'capacity'):
                tables.prepare(ctx)
        table.close()
        del result, rows, tables, ws, submit
        gc.collect()
        self.assertEqual(capacity._host_reserved, before)

    def test_prepared_reader_rejects_oversize_without_reallocating(self):
        table = self.table()
        table.prepare_rows(2)
        ids = memoryview(bytearray(24)).cast('q')
        out = bytearray(3*264)
        with patch.object(capacity, 'reserve_host', side_effect=AssertionError("late allocation")):
            with self.assertRaisesRegex(SnowLLMError, 'capacity'):
                table.read(ids, out)
            ids[1] = 7
            self.assertEqual(table.read(ids[:2], memoryview(out)[:528]), self.expected([0, 7]))

    def test_repeated_rows_use_one_shared_batch(self):
        table, ids = self.table(), [7, 1, 7, 0]
        with patch.object(FileReader, "read_rows_host", autospec=True, side_effect=FileReader.read_rows_host) as read:
            self.assertEqual(table.read(ids), self.expected(ids))
        self.assertEqual(read.call_count, 1)
        self.assertEqual(len(read.call_args.args[2]), 4)
        self.assertEqual(read.call_args.args[3:5], (table.offsets, (256, 8)))
        for ids in ([-1], [8]):
            with self.assertRaises(SnowLLMError):
                table.read(ids)

    def test_background_read_uses_owned_result_and_propagates_failure(self):
        table = self.table()
        started, resume = Event(), Event()
        read = table.read

        def delayed(ids):
            started.set()
            self.assertTrue(resume.wait(5))
            return read(ids)

        with patch.object(table, 'read', delayed):
            future = table.submit([2, 7, 2])
            try:
                self.assertTrue(started.wait(5))
                self.assertFalse(future.done())
            finally:
                resume.set()
            result = future.result(timeout=5)
        with self.assertRaisesRegex(SnowLLMError, "Engram read failed"):
            table.submit([8]).result(timeout=5)
        self.assertEqual(table.submit([1]).result(timeout=5), self.expected([1]))
        table.close()
        self.assertEqual(result, self.expected([2, 7, 2]))
        with self.assertRaises(RuntimeError):
            table.submit([0])

    def test_prefetch_follows_execution_order_and_skips_image_rows(self):
        tables = object.__new__(Tables)
        table = self.table()
        tables.tables, tables.layers = [table, table], (14, 1)
        hashes = [[[2]*24, [3]*24], None, [[7]*24, [2]*24]]
        ctx = SimpleNamespace(M=3, modality_runs=((0, 1, False), (1, 2, True), (2, 3, False)),
                              batch=SimpleNamespace(is_prefill=True))
        raw = torch.empty(72, 264, dtype=torch.uint8)

        def copy(dst, src):
            dst.numpy().reshape(-1)[:] = memoryview(src)

        with patch.object(tables, 'hashes', return_value=hashes), patch.object(ops, 'copy_from_host', copy), \
             patch.object(table, 'submit', wraps=table.submit) as submit:
            rows = tables.prepare(ctx)
            self.assertEqual(submit.call_count, 1)
            for layer in (1, 0):
                raw.fill_(99)
                rows.upload(layer, raw)
                self.assertEqual(submit.call_count, 2)
                expected = self.expected(hashes[0][layer]) + bytes(24*264) + self.expected(hashes[2][layer])
                self.assertEqual(raw.numpy().tobytes(), expected)
            ctx.batch.is_prefill = False
            rows = tables.prepare(ctx)
            rows.upload(0, raw)
            self.assertEqual(raw.numpy().tobytes(), expected)
            self.assertEqual(submit.call_count, 2)

    def test_next_chunk_reuses_only_matching_rows_without_advancing_history(self):
        tables = object.__new__(Tables)
        table = self.table()
        tables.tables, tables.layers, tables.pad = [table], (1,), 0
        tables.constants = dict(token_map=tuple(range(8)), multipliers=(1, 3, 5, 7),
                                primes=(7,)*24, offsets=(0,)*24)
        state = dict(next=[3], recent=[(1, 2, 3)], pending=[None])
        ctx = SimpleNamespace(M=2, modality_runs=(), cache=SimpleNamespace(plan=SimpleNamespace(engram=state)),
                              batch=SimpleNamespace(batch_size=1, host_seq_lens=[5], host_ids=[4, 5],
                                                    is_prefill=True, ple_lookahead=([4, 5], [])))
        with patch.object(table, 'submit', wraps=table.submit) as submit:
            tables.prefetch_next(ctx)
            self.assertEqual(state, dict(next=[3], recent=[(1, 2, 3)], pending=[None]))
            rows = tables.prepare(ctx)
            self.assertEqual(submit.call_count, 1)
            expected = tables.hash_tokens([4, 5], (1, 2, 3))[0]
            self.assertEqual(rows._read(0), self.expected(expected[0][0] + expected[1][0]))
            self.assertEqual(state['recent'], [(3, 4, 5)])
            tables.prefetch_next(ctx)
            ctx.batch.host_seq_lens = [7]
            ctx.batch.host_ids = [2, 1]
            rows = tables.prepare(ctx)
            self.assertEqual(submit.call_count, 3)
            expected = tables.hash_tokens([2, 1], (3, 4, 5))[0]
            self.assertEqual(rows._read(0), self.expected(expected[0][0] + expected[1][0]))

    def test_image_only_and_planning_do_no_io(self):
        tables = object.__new__(Tables)
        table = self.table()
        tables.tables, tables.layers = [table], (1,)
        ctx = SimpleNamespace(M=1, modality_runs=((0, 1, True),), batch=SimpleNamespace(is_prefill=True))
        with patch.object(tables, 'hashes', side_effect=[None, [None]]), patch.object(table, 'submit') as submit, \
             patch.object(table, 'read') as read:
            self.assertIsNone(tables.prepare(ctx))
            raw = torch.ones(24, 264, dtype=torch.uint8)
            tables.prepare(ctx).upload(0, raw)
            self.assertFalse(raw.any())
            submit.assert_not_called()
            read.assert_not_called()

    def test_shared_batch_reader_serializes_concurrent_requests(self):
        table = self.table()
        inputs = [[i % 8, 7 - i % 8, 0] for i in range(128)]
        with ThreadPoolExecutor(8) as workers:
            self.assertEqual(list(workers.map(table.read, inputs)), [self.expected(ids) for ids in inputs])

    def test_invalid_ranges_and_truncation_are_rejected(self):
        self.header["layers.0.engram.embed.scale"]["data_offsets"][1] += 1
        self.write()
        with self.assertRaises(SnowLLMError):
            self.table()
        self.header["layers.0.engram.embed.scale"]["data_offsets"][1] -= 1
        self.write()
        table = self.table()
        self.assertEqual(table.read([7]), self.expected([7]))
        with self.path.open("r+b") as file:
            file.truncate(self.path.stat().st_size - 1)
        with self.assertRaisesRegex(SnowLLMError, "truncated"):
            table.read([7])
        self.write()
        self.assertEqual(table.read([0, 7]), self.expected([0, 7]))

    def test_output_lifetime_and_close_release_the_exact_host_budget(self):
        gc.collect()
        before = capacity._host_reserved
        table = self.table()
        self.assertEqual(table.read([]), b'')
        data = table.read([2, 2])
        gc.collect()
        self.assertEqual(capacity._host_reserved - before, 68 * 65536 + 2 * 264)
        table.close()
        self.assertEqual(data, self.expected([2, 2]))
        self.assertEqual(capacity._host_reserved - before, 2 * 264)
        data.release()
        gc.collect()
        self.assertEqual(capacity._host_reserved, before)
        with self.assertRaisesRegex(SnowLLMError, 'closed'):
            table.read([0])

    def test_shared_host_reader_handles_unordered_cross_page_ranges_and_eof(self):
        source = bytes(i % 251 for i in range(12289))
        self.path.write_bytes(source)
        offsets = (ctypes.c_int64 * 7)(4093, 2, 8190, 4093, 0, 12280, 12000)
        sizes = (ctypes.c_int64 * 7)(9, 14, 7, 9, 0, 9, 31)
        data = bytearray([165] * (7 * 64 + 32))
        base = ctypes.addressof(ctypes.c_uint8.from_buffer(data))
        destinations = (ctypes.c_void_p * 7)(*(base + 16 + i * 64 for i in range(7)))
        expected = bytearray(data)
        for i, (offset, size) in enumerate(zip(offsets, sizes)):
            expected[16+i*64:16+i*64+size] = source[offset:offset+size]
        with FileReader(8, 4096, 12, host_only=True) as reader:
            reader.readv_host(self.path, offsets, sizes, destinations)
            self.assertEqual(data, expected)
            offsets[0] = -1
            with self.assertRaises(SnowLLMError):
                reader.readv_host(self.path, offsets, sizes, destinations)
            offsets[0] = 4093
            reader.readv_host(self.path, offsets, sizes, destinations)
            self.assertEqual(data, expected)

    def test_indexed_single_column_reads_keep_order_guards_and_budget(self):
        source = bytes(i % 251 for i in range(37 + 1024 * 90))
        self.path.write_bytes(source)
        table = RowTable(self.path, 1024, (37,), (90,), merge_gap=16384)
        self.addCleanup(table.close)
        ids = [1023, 0, 511, 1, 511] * 900
        data = bytearray([165] * (len(ids) * 90 + 32))
        out = memoryview(data)[16:-16]
        expected = b''.join(source[37+i*90:37+(i+1)*90] for i in ids)
        self.assertEqual(table.read(ids, out), expected)
        self.assertEqual(data[:16] + data[-16:], bytes([165] * 32))
        for bad in ([-1], [1024]):
            with self.assertRaises(SnowLLMError):
                table.read(bad)
        readonly = memoryview(bytes(ctypes.c_int64(511))).cast('q')
        self.assertEqual(table.read(readonly), source[37+511*90:37+512*90])


if __name__ == "__main__":
    unittest.main()
