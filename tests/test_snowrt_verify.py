# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from snowllm import ops, tensor as st
from snowllm.engine.device_decode import device_decode_enabled
from snowllm.engine.graphs import GraphInputs, capture_graph
from snowllm.engine.host_io import HostArena
from snowllm.engine.inputs import synthetic_batch
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.speculative.mtp import MtpDecoder
from snowllm.engine.speculative.verify_inputs import DeviceVerifyInputs
from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
from snowllm.models.inkling2.runtime import InklingRuntime
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime

TEST_TAGS = ('gpu', 'unit')


@unittest.skipUnless(st.cuda.gpu_scheduler_enabled(), 'enable the scheduler')
class VerifyInputsTests(unittest.TestCase):
    def test_model_capabilities_and_common_limits(self):
        class UnknownLayout(PagedRuntime):
            pass

        r = SimpleNamespace(graphs_enabled=True, allow_device_decode=True, model=object(),
                            geo=SimpleNamespace(hidden=2048, v41=False, engram_layer_ids=()),
                            draft_geo=None, draft_options=None, num_spec=0, slots_per_request=32, T=32)
        for runtime, supported in ((PagedRuntime(), True), (Qwen4ExpRuntime(), True),
                                   (UnknownLayout(), False), (InklingRuntime(), False), (DeepSeekRuntime(), False)):
            with self.subTest(runtime=type(runtime).__name__):
                r.runtime = runtime
                self.assertEqual(device_decode_enabled(r), supported)
        r.runtime = Qwen4ExpRuntime()
        r.num_spec = 31
        with patch.dict(os.environ, SNOWLLM_MTP_DRAFT_GRAPH='1'):
            self.assertTrue(device_decode_enabled(r))
            r.slots_per_request = 1
            self.assertFalse(device_decode_enabled(r))
        r.draft_geo = SimpleNamespace(windowed_only=True)
        r.runtime = InklingRuntime()
        self.assertFalse(device_decode_enabled(r))
        r.draft_options = object()
        self.assertTrue(device_decode_enabled(r))
        r.runtime = DeepSeekRuntime()
        self.assertTrue(device_decode_enabled(r))
        r.geo.v41 = True
        self.assertFalse(device_decode_enabled(r))
        r.geo.v41 = False
        r.geo.engram_layer_ids = (1,)
        self.assertFalse(device_decode_enabled(r))
        r.geo.engram_layer_ids = ()
        r.T = 33
        self.assertFalse(device_decode_enabled(r))

    def test_backend_selects_joint_inputs(self):
        model = SimpleNamespace(mtp=SimpleNamespace(layer=SimpleNamespace(attn=object())))
        runner = SimpleNamespace(runtime=Qwen4ExpRuntime, model=model, geo=SimpleNamespace(hidden=2048),
                                 dummy_slot=32, block_size=16, max_num_seqs=1, slots_per_request=32,
                                 max_prefill_tokens=32)
        sampler = SimpleNamespace(_penalty_limit=32)
        with patch.object(st.cuda, 'gpu_scheduler_enabled', return_value=False):
            decoder = MtpDecoder(runner, sampler, None, None, None, num_spec=31, adaptive=True)
            self.assertIsNone(decoder.greedy_io)
        for backend in st.cuda.GRAPH_BACKENDS:
            with self.subTest(backend=backend), patch.dict(
                os.environ, SNOWLLM_GRAPH_BACKEND=backend, SNOWLLM_MTP_DRAFT_GRAPH='1'
            ):
                decoder = MtpDecoder(runner, sampler, None, None, None, num_spec=31, adaptive=True)
                self.assertIsInstance(decoder.greedy_io, DeviceVerifyInputs)

    def test_device_matches_host_for_shared_messages_and_changing_tables(self):
        page = 16
        device = DeviceVerifyInputs(HostArena(fixed=True), 8, page)
        cases = {}
        self.addCleanup(cases.clear)
        for width, mapped in ((3, False), (8, True), (4, True)):
            with self.subTest(width=width, mapped=mapped):
                cases[width] = self._capture(device, width, mapped)
                self._compare(cases[width], width, None, 0, [0, 0, 0])
        for start, shift, blocks in ((0, 5, [2, 3, 7]), (15, -7, [11, 4, 19]), (31, 9, [12, 8, 2])):
            for width in (8, 3, 4, 3):
                with self.subTest(start=start, width=width):
                    self._compare(cases[width], width, start, shift, blocks)

    def _capture(self, device, width, mapped):
        fields = ('input_ids', 'positions', 'slot_mapping', 'seq_lens', 'state_indices',
                  'num_accepted', 'block_tables')
        arena = HostArena() if mapped else None
        batch = synthetic_batch([width], 3, tensor=arena.tensor if arena else None,
                                state_indices=list(range(width)), num_accepted=[1])
        dst = GraphInputs.batch_values(batch, fields)
        cached, delta = [st.empty(1, dtype=st.int64, device='cuda') for _ in range(2)]
        prepare = device.capture(dst, cached, delta)
        graph = st.cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        with capture_graph(graph):
            prepare()
        if graph.snowrt_info is not None:
            self.assertEqual(graph.snowrt_info.packet_count, 1)
        return device, graph, dst, cached, delta

    def _compare(self, outputs, width, start, shift, blocks):
        inputs, graph, dst, cached, delta = outputs
        if start is None:
            start, ids, states = 0, [0] * width, list(range(width))
            positions, slots = [0] * width, [-1] * width
        else:
            req = Request([0] * start, SamplingParams(), out=[8], blocks=blocks, pos_delta=shift)
            ids, states = list(range(100, 100 + width)), list(reversed(range(width)))
            inputs.write(req, ids, states)
            positions = list(range(start + shift, start + shift + width))
            slots = [blocks[p // inputs.page] * inputs.page + p % inputs.page for p in range(start, start + width)]
        table = st.tensor([blocks], dtype=st.int32, device='cuda')
        GraphInputs({'block_tables': dst['block_tables']}).replay(graph, {'block_tables': table})
        graph.wait_for_host()
        self.assertEqual(cached.tolist(), [start])
        self.assertEqual(delta.tolist(), [shift])
        self.assertEqual({k: v.tolist() for k, v in dst.items()}, dict(
            input_ids=ids, positions=[positions] * 3, slot_mapping=slots, seq_lens=[start + width],
            state_indices=states, num_accepted=[1], block_tables=[blocks]))

    def test_device_rejects_missing_page_before_replay(self):
        device = DeviceVerifyInputs(HostArena(fixed=True), 3, 16)
        req = Request([0] * 15, SamplingParams(), out=[8], blocks=[1])
        with self.assertRaisesRegex(ops.SnowLLMError, 'KV pages'):
            device.write(req, [3, 5, 8], [1, 2, 3])


if __name__ == '__main__':
    unittest.main()
