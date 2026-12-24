# SPDX-License-Identifier: Apache-2.0
import ctypes
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TEST_TAGS = ('hip_shim', 'unit')

if Path('/dev/kfd').exists() or Path('/dev/dri').exists():
    raise RuntimeError('use tests/hip_shim/run.py to isolate the HIP test runtime')

hip = ctypes.CDLL('libamdhip64.so.7')
hip.shim_expect.argtypes = [ctypes.c_void_p, ctypes.c_int]
hip.shim_expect.restype = None
hip.shim_argmax.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint]
hip.shim_argmax.restype = None

import torch
from snowllm import _capi, ops
from snowllm.engine import Engine, SamplingParams
from snowllm.engine.resources import ResourceSet
from snowllm.engine.runner import BaseRunner
from snowllm.ops.metadata import _copy_descriptor, _copy_workspace_size


class SyntheticRunner(BaseRunner):
    slots_per_request = 1
    num_spec = 0
    T = 1
    arena = None

    def __init__(self, model, num_kv_blocks, max_blocks_per_seq, max_num_seqs,
                 *, max_prefill_tokens, **kwargs):
        self.model, self.geo = model, model.geo
        self.max_num_seqs = self.dummy_slot = max_num_seqs
        self.block_size = ops.KV_BLOCK_SIZES[0]
        self.max_blocks_per_seq = max_blocks_per_seq
        self.max_prefill_tokens = max_prefill_tokens
        self.capacity = num_kv_blocks
        self.resources = ResourceSet()
        self.history = []

    def finish_pools(self, graph_bytes):
        return self.capacity

    def forward(self, batch):
        self.history.append((batch.is_prefill, list(batch.host_ids)))
        self.inputs.used()
        return torch.empty(len(batch.host_seq_lens), self.geo.vocab_size, device='cuda')


class ControlFlow(unittest.TestCase):
    def setUp(self):
        _capi.select_geometry(_capi.GEO_QWEN36_35B_A3B)

    def test_unexpected_launch_fails(self):
        code = "import torch; torch.empty(16, device='cuda').fill_(7)"
        child = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, timeout=60)
        self.assertEqual(child.returncode, -signal.SIGABRT, child.stderr)
        self.assertIn(b'unexpected HIP kernel submission', child.stderr)

    def test_device_budget(self):
        free, total = torch.cuda.mem_get_info()
        self.assertGreater(free, 0)
        size = 4096
        ptr = ctypes.c_void_p()
        self.assertEqual(hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(size)), 0)
        try:
            self.assertEqual(torch.cuda.mem_get_info(), (free - size, total))
            refused = ctypes.c_void_p()
            self.assertNotEqual(hip.hipMalloc(ctypes.byref(refused), ctypes.c_size_t(free)), 0)
            self.assertFalse(refused.value)
            self.assertEqual(torch.cuda.mem_get_info(), (free - size, total))
        finally:
            self.assertEqual(hip.hipFree(ptr), 0)
        self.assertEqual(torch.cuda.mem_get_info(), (free, total))

    def test_copy_dispatch(self):
        x = torch.empty(8, 4, device='cuda')
        y = torch.empty_like(x)
        for dst, src, submissions, scratch in ((x, x, 0, 0), (y, x, 1, 0),
                                               (x[1:], x[:-1], 2, 7 * 4 * x.element_size())):
            with self.subTest(submissions=submissions):
                self.assertEqual(_copy_workspace_size(_copy_descriptor(dst, src)), scratch)
                hip.shim_expect(_capi.lib.snowllm_abi_version, submissions)
                self.assertIs(ops.copy_rows(dst, src), dst)
                self.assertEqual(hip.shim_remaining(), 0)

    def engine(self):
        model = SimpleNamespace(geo=SimpleNamespace(vocab_size=64), config={})
        with patch('snowllm.engine._runner_for', return_value=SyntheticRunner):
            return Engine(model, num_kv_blocks=16, max_num_seqs=2, max_model_len=64,
                          prefill_chunk=4, stop_token_ids=[63], enforce_eager=True, seed=1)

    def step(self, engine, kind, *tokens):
        host = engine.sampler.output.host
        host.fill_(-1)
        hip.shim_expect(_capi.lib.snowllm_abi_version, int(bool(tokens)))
        if tokens:
            self.assertLessEqual(len(tokens), host.numel())
            values = (ctypes.c_int64 * len(tokens))(*tokens)
            hip.shim_argmax(host.data_ptr(), values, len(tokens))
        self.assertEqual(engine.step(), kind)
        self.assertEqual(hip.shim_remaining(), 0)

    def test_chunked_request(self):
        engine = self.engine()
        request = engine.add([1, 2, 3, 4, 5], SamplingParams(temperature=0, max_new_tokens=3))
        self.step(engine, 'prefill')
        self.assertEqual(request.out, [])
        self.step(engine, 'prefill', 11)
        self.step(engine, 'decode', 12)
        self.step(engine, 'decode', 13)
        self.assertEqual(request.out, [11, 12, 13])
        self.assertEqual(request.finish_reason, 'length')
        self.assertEqual(engine.runner.history, [(True, [1, 2, 3, 4]), (True, [5]),
                                                  (False, [11]), (False, [12])])
        self.check_idle(engine)

    def test_stop_and_retire_in_batch(self):
        engine = self.engine()
        a, b = [engine.add([i], SamplingParams(temperature=0, max_new_tokens=4)) for i in (1, 2)]
        self.step(engine, 'prefill', 11)
        self.step(engine, 'prefill', 21)
        self.step(engine, 'decode', 63, 22)
        self.assertEqual(a.finish_reason, 'stop')
        self.assertEqual(engine.running, [b])
        self.assertIn(a.slot, engine.slots.free)
        self.step(engine, 'decode', 63)
        self.assertEqual((a.out, b.out), ([11, 63], [21, 22, 63]))
        self.assertEqual(engine.runner.history[-2:], [(False, [11, 21]), (False, [22])])
        self.check_idle(engine)

    def check_idle(self, engine):
        self.step(engine, 'idle')
        self.assertFalse(engine.running or engine.waiting)
        self.assertCountEqual(engine.slots.free, range(engine.max_num_seqs))
        self.assertEqual(len(engine.blocks.free), engine.blocks.total)



if __name__ == '__main__':
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError('expected ROCm PyTorch with one simulated device')
    suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful() or bool(result.skipped) or not result.testsRun)
