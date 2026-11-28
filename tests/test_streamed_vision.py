# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from snowllm.checkpoint.reader import FileReader
from snowllm.checkpoint.vision_cache import VisionWeightCache
from snowllm.models.vision_layers import VisionLinear
from snowllm.ops.arena import Arena


class PackedVisionTests(unittest.TestCase):
    def test_cold_build_warm_reuse_and_stream_order(self):
        weights = {'v.blk.0.ffn_gate_up.weight': torch.randn(256, 128, dtype=torch.bfloat16),
                   'mm.0.weight': torch.randn(120, 9 * 128, dtype=torch.bfloat16),
                   'mm.0.bias': torch.randn(120, dtype=torch.bfloat16)}
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, XDG_CACHE_HOME=root):
            source = Path(root, 'vision.gguf')
            source.touch()
            g = SimpleNamespace(parts=[source], tensors=weights)
            rd = SimpleNamespace(gguf=weights, tensor=lambda name: weights[name].cuda())
            cache = VisionWeightCache(g, False)
            cache.prepare(rd)
            self.assertEqual(cache.path.stat().st_size, cache.size)
            with patch.object(VisionWeightCache, '_pack', side_effect=AssertionError('repacked')):
                VisionWeightCache(g, False).prepare(rd)
            bias = cache.linear(rd, 'mm.0').bias.cpu()
            torch.testing.assert_close(bias[:120], weights['mm.0.bias'])
            self.assertFalse(bias[120:].count_nonzero())
            source.write_bytes(b'updated checkpoint')
            self.assertNotEqual(VisionWeightCache(g, False).path, cache.path)
            offsets = []
            native_read = FileReader.read_device
            def read(reader, path, offset, out):
                offsets.append(offset)
                native_read(reader, path, offset, out)
            arena = Arena()
            x = torch.randn(2, 128, device='cuda', dtype=torch.bfloat16)
            refs = []
            layers = []
            for kind, weight in zip(('gate', 'up'), weights['v.blk.0.ffn_gate_up.weight'].chunk(2)):
                layer = cache.linear(rd, 'v.blk.0.ffn_' + kind)
                layers.append(layer)
                out = torch.empty_like(x)
                VisionLinear.pack(weight.cuda(), None).forward(x, out, None)
                refs.append(out)
            actual = [torch.empty_like(x) for layer in layers]
            def walk():
                for layer, out in zip(layers, actual):
                    layer.forward(x, out, None)
            with FileReader(1, 1 << 20, 2) as reader, patch.object(FileReader, 'read_device', read):
                arena.vision_reader = reader
                arena.execute(('packed',), len(x), walk)
            self.assertEqual(offsets, [layer.offset for layer in layers])
            for ref, got in zip(refs, actual):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
            self.assertFalse(any(isinstance(t, torch.Tensor) for layer in layers for t in vars(layer).values()))

    def test_failed_build_leaves_no_partial_cache(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, XDG_CACHE_HOME=root):
            source = Path(root, 'head.gguf')
            source.touch()
            g = SimpleNamespace(parts=[source], tensors={'mm.1.weight': torch.empty(128, 128)})
            cache = VisionWeightCache(g, False)
            dummy = torch.empty(128*128, device='meta', dtype=torch.bfloat16)
            with patch.object(cache, '_pack', side_effect=[dummy, OSError('read interrupted')]):
                with self.assertRaisesRegex(OSError, 'read interrupted'):
                    cache.prepare(None)
            self.assertEqual(list(cache.path.parent.iterdir()), [])
