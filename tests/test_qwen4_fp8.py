# SPDX-License-Identifier: Apache-2.0
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from snowllm import tensor as st
from snowllm.errors import SnowLLMError

from snowllm.models.qwen4exp import ple_io, prepare_safetensors_config

TEST_TAGS = ('hip_shim', 'unit')


class Qwen4Fp8Tests(unittest.TestCase):
    def test_only_qwen4_moe_requires_fp8_ple_metadata(self):
        cfg = {}
        self.assertIs(prepare_safetensors_config(None, cfg, {}, model_type="qwen4_exp"), cfg)
        with self.assertRaisesRegex(SnowLLMError, "128x128"):
            prepare_safetensors_config(None, cfg, {}, model_type="qwen4_moe")

    def test_sharded_ple_uses_global_rows_and_checkpoint_hash_constants(self):
        config = dict(ple_layer_ids=[2], num_hidden_layers=4, ngram_size=3,
                      heads_per_ngram=1, ple_embed_dim=8, eos_token_id=11,
                      output_gate_type="sigmoid", split_ngram_parts=3)
        quant = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        prefix = "model.language_model.layers.1.ple.ple_embedding."
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "constants"
            meta.write_bytes(struct.pack("<7qH", 3, 5, 7, 0, 3, 3, 4, 0x3F00))
            entries = {prefix + name: (meta, dtype, (count,), offset, size)
                       for name, dtype, count, offset, size in (
                           ("layer_multipliers", st.int64, 3, 0, 24),
                           ("ngram_heads_offsets", st.int64, 2, 24, 16),
                           ("ngram_heads_vocab_sizes", st.int64, 2, 40, 16),
                           ("ngram_embedding.weight_scale", st.bfloat16, 1, 56, 2))}
            raw = np.arange(28, dtype=np.uint8).reshape(7, 4)
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_bytes(raw[:5].tobytes())
            b.write_bytes(b"header" + raw[5:].tobytes())
            for i, (file, offset, rows) in enumerate(((a, 0, 2), (a, 8, 3), (b, 6, 2))):
                entries[prefix + f"ngram_embedding.shard_{i}.weight"] = (
                    file, st.uint8, (rows, 4), offset, rows * 4)
            rd = SimpleNamespace(file_range=entries.__getitem__, uncached_shards=set(),
                                 weight_map={key: spec[0].name for key, spec in entries.items()})
            cfg = prepare_safetensors_config(rd, config, quant, model_type="qwen4_moe")
            self.assertEqual(rd.uncached_shards, {"a", "b"})
            self.assertEqual((cfg["ple_layers"], cfg["ngram_head_dim"]), ([1], 4))
            self.assertEqual(cfg["ngram_multipliers"], (3, 5, 7))
            self.assertEqual(cfg["ngram_head_offsets"], (0, 3))
            self.assertEqual(cfg["ngram_head_vocab_sizes"], (3, 4))
            with patch("snowllm.models.embedding_table.host_buffer", bytearray):
                count, scale, reader = ple_io.ple_storage(rd, cfg)
                try:
                    self.assertEqual((count, scale, len(reader.parts)), (7, 0.5, 2))
                    ids = np.array([6, 1, 5, 2, 0, 6], dtype=np.int64)
                    self.assertEqual(bytes(reader.read(ids)), raw[ids].tobytes())
                finally:
                    reader.close()
