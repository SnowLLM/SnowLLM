# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from snowllm import _capi, ops, tensor as st
from snowllm.engine.graphs import capture_graph
from snowllm.engine.host_io import MappedBuffer
from snowllm.engine.request import Request, SamplingParams
from snowllm.models.embedding_table import _row_reader
from snowllm.models.qwen4exp.device_ple import DevicePle
from snowllm.models.qwen4exp.ple import PleTable, decode_ngram_rows
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime
from snowllm.ops._common import dry_alloc
from snowllm.tensor import scheduling

TEST_TAGS = ('gpu', 'unit', 'planner')


@unittest.skipUnless(st.cuda.gpu_scheduler_enabled(), 'set SNOWLLM_GRAPH_BACKEND')
class DevicePleTests(unittest.TestCase):
    def setUp(self):
        _capi.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        self.geo = SimpleNamespace(ple_heads=16, ple_head_dim=128, ple_embed_dim=2048,
                                   ngram_size=3, ple_eos_token_id=248044,
                                   ngram_multipliers=(23703573157769, 20109073645365, 8052911324071),
                                   ngram_offsets=tuple(13 * i for i in range(16)),
                                   ngram_vocab_sizes=(13,) * 16)
        self.runner = SimpleNamespace(runtime=Qwen4ExpRuntime(), num_spec=0, draft_geo=None,
                                      tap_layers=(), ple_mods=(1,), graphs_enabled=True,
                                      model=SimpleNamespace(), gpu_util=.90, allow_device_decode=True)

    def test_reservation_gates_and_dry_run(self):
        size = 160003584 * 72
        table = SimpleNamespace(geo=self.geo, quant='IQ4_NL', rows=size // 72,
                                row_bytes=72, byte_ranges=((None, 192, size),))
        for backend, spec in (('snowrt_host', 2), ('hip', 2), ('snowrt_device', 2)):
            with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND=backend):
                self.runner.num_spec = spec
                self.assertIsNone(DevicePle.reserve(self.runner, table))
        self.runner.num_spec = 0
        with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND='snowrt_device'), dry_alloc() as plan:
            for owner, name, value in ((self.runner, 'allow_device_decode', False),
                                       (self.runner, 'graphs_enabled', False),
                                       (self.runner.model, 'moe_offload_plan', object()),
                                       (self.runner.model, '_device_ple_enabled', False)):
                with patch.object(owner, name, value, create=True):
                    self.assertIsNone(DevicePle.reserve(self.runner, table))
            device = DevicePle.reserve(self.runner, table)
            self.assertIsNotNone(device)
            self.assertFalse(device.load())
            self.assertEqual(device.resident_bytes, 0)
            self.assertEqual(device.table_bytes, size)
            self.assertEqual(plan.device, 16 * 72 + 36 * 8)
            self.assertGreaterEqual(plan.pinned_host, 3 * 8)

        with patch('snowllm.engine.device_decode.device_decode_enabled', return_value=True):
            for spec in (1, 5, 31, 32):
                self.runner.num_spec = spec
                with dry_alloc() as plan:
                    device = DevicePle.reserve(self.runner, table)
                    self.assertEqual(device.raw.shape[0], min(spec + 1, 32))
                    self.assertEqual(plan.device, min(spec + 1, 32) * 16 * 72 + 36 * 8)

    def test_invalid_tables_are_rejected_before_replay(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name) / 'table.gguf'
        rows = 13 * 16
        path.write_bytes(bytes(72 * rows - 1))
        table = PleTable.__new__(PleTable)
        self.addCleanup(table.close)
        reader = _row_reader(path, 0, rows, 72)
        with self.assertRaisesRegex(ValueError, 'head offsets'):
            table._init_rows(self.geo, rows - 1, 72, 'IQ4_NL', reader)
        table._init_rows(self.geo, rows, 72, 'IQ4_NL', reader)
        table.byte_ranges = ((path, 0, rows * 72),)
        table.reserve_gather(1, packed=False)
        with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND='snowrt_device'):
            device = DevicePle.reserve(self.runner, table)
            with self.assertRaisesRegex(ops.SnowLLMError, 'PLE payload'):
                device.load()
            self.assertEqual(device.resident_bytes, 0)
            self.geo.ngram_vocab_sizes = (0,) + (13,) * 15
            with self.assertRaisesRegex(ops.SnowLLMError, 'n-gram metadata'):
                DevicePle.reserve(self.runner, table)

    def _make_table(self, width):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name) / 'table.gguf'
        rng = np.random.default_rng(19)
        data = rng.integers(0, 256, (13 * 16, 72), dtype=np.uint8)
        data.reshape(-1, 18)[:, :2] = np.array([0.05], dtype=np.float16).view(np.uint8)
        path.write_bytes(bytes(192) + data.tobytes())
        table = PleTable.__new__(PleTable)
        table._init_rows(self.geo, len(data), 72, 'IQ4_NL', _row_reader(path, 192, len(data), 72))
        self.addCleanup(table.close)
        table.byte_ranges = ((path, 192, 143), (path, 192 + 143, data.nbytes - 143))
        r = self.runner
        r.ple_table = table
        r.num_spec = width - 1
        _, packed, _ = r.runtime._ple_layout(r, width, False)
        table.reserve_gather(width, packed=bool(packed))
        r.ple_emb = st.empty(max(width, (packed + 4095) // 4096), 2048, dtype=st.bfloat16, device='cuda')
        r.ple_gather_buffer = st.empty(width, 2048, dtype=st.float32, device='cuda')
        return DevicePle(table, r.gpu_util, width), data, packed

    def test_mtp_uses_only_committed_prefix_and_current_window(self):
        r = self.runner
        eos = self.geo.ple_eos_token_id
        prefix = [11, 12, eos, 13, 14, 15, 16, 17, 18, 19]
        tokens = st.tensor(prefix, dtype=st.int32, device='cuda')
        cached = st.zeros(1, dtype=st.int64, device='cuda')
        device, data, _ = self._make_table(32)
        ids = st.tensor([999999, 345, eos, 12, 13] + list(range(27)), dtype=st.int64, device='cuda')
        with self.assertRaisesRegex(ops.SnowLLMError, 'reserved window'):
            device.capture_mtp(r, ids[:0], tokens, cached)
        graph = st.cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        for width in (1, 2, 5, 32):
            prepare = device.capture_mtp(r, ids[:width], tokens, cached)
            prepare()
            with capture_graph(graph):
                prepare()
            graph.replay()
            self.assertFalse(device.raw[:width].cpu().numpy().any())
            self.assertTrue(device.load())
            device.prepare(Request([0, 1], SamplingParams(), out=[2]))
            history = device.history.host.tolist()
            _, packed, _ = r.runtime._ple_layout(r, width, False)
            for start in (0, 1, 3, 4, 7, 5):
                cached.fill_(start)
                graph.replay()
                window = ids[:width].tolist()
                past = [prefix[:start] + window[:i] for i in range(width)]
                rows = decode_ngram_rows(window, past, self.geo)
                np.testing.assert_array_equal(device.raw[:width].cpu().numpy(), data[rows].reshape(width, -1))
                self.assertEqual(device.history.host.tolist(), history)
                self.assertEqual(tokens.tolist(), prefix)
                self.assertEqual(cached.tolist(), [start])
                flat = r.ple_emb.view(st.uint8).flatten()[:packed or width * 4096]
                result = flat.cpu().numpy().copy()
                r.runtime._gather(r, rows, 0, width, width if packed else 0)
                np.testing.assert_array_equal(result, flat.cpu().numpy())
            graph.reset()

    def test_ngram_history_and_iq4_rows(self):
        r = self.runner
        device, data, packed = self._make_table(1)
        ids = st.zeros(1, dtype=st.int64, device='cuda')
        prepare = device.capture(r, ids)
        prepare()
        graph = st.cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        with capture_graph(graph):
            prepare()
        graph.replay()
        self.assertEqual(device.resident_bytes, 0)
        self.assertFalse(device.raw.cpu().numpy().any())
        memory = SimpleNamespace(total=data.nbytes, allowance=lambda cap: cap)
        with patch('snowllm.models.qwen4exp.device_ple.gpu_memory_snapshot', return_value=memory):
            self.assertFalse(device.load())
            self.assertEqual(device.resident_bytes, 0)
        self.assertTrue(device.load())
        self.assertEqual(device.resident_bytes, data.nbytes)
        with patch.object(device, '_upload', side_effect=AssertionError):
            self.assertTrue(device.load())
        eos = self.geo.ple_eos_token_id
        for prompt in ([], [5], [123, eos], [eos, 3], [12, 34, 56]):
            request = Request(prompt, SamplingParams(), out=[789])
            device.prepare(request)
            for token in (789, 234, eos, 345, 678, 999999):
                request.out[-1] = token
                ids.fill_(token)
                graph.replay()
                rows = decode_ngram_rows([token], [request.tail(3)[:-1]], self.geo)
                np.testing.assert_array_equal(device.raw.cpu().numpy(), data[rows].reshape(1, -1))
                result = r.ple_emb.view(st.uint8).flatten()[:packed or 4096].cpu().numpy().copy()
                r.runtime._gather(r, rows, 0, 1, int(bool(packed)))
                np.testing.assert_array_equal(result, r.ple_emb.view(st.uint8).flatten()[:packed or 4096].cpu().numpy())
                request.out.append(0)
        graph.reset()
        prepare = device.capture(r, ids)
        control = MappedBuffer(st.int32)
        selector = control.write([0])
        with capture_graph(graph):
            prepare()
            ids.add_(1)
            ops.copy_batch([selector], [(ids == 18).to(st.int32).neg_()])
        plan = scheduling.dispatch([graph], control)
        self.addCleanup(plan.reset)
        device.prepare(Request([0, 1], SamplingParams(), out=[2]))
        ids.fill_(2)
        plan.replay(16)
        self.assertEqual(ids.tolist(), [18])
        rows = decode_ngram_rows([17], [[15, 16]], self.geo)
        np.testing.assert_array_equal(device.raw.cpu().numpy(), data[rows].reshape(1, -1))

        device.unload()
        self.assertEqual(device.resident_bytes, 0)
        ids.fill_(17)
        control.write([0])
        plan.replay(1)
        self.assertFalse(device.raw.cpu().numpy().any())


if __name__ == '__main__':
    unittest.main()
