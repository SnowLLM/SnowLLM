# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import _tensor_reference as ref
from snowllm import ops, tensor as st
from snowllm._capi import GEO_DEEPSEEK_V41_FLASH, lib
from snowllm.errors import SnowLLMError
from snowllm.models.deepseek_v4.engram import Tables
from snowllm.models.deepseek_v4.v41 import _check_iq_layer

TEST_TAGS = ('gpu', 'unit', 'numerical')


class Metadata(dict):
    arch = "deepseek41"
    need = dict.__getitem__

    def ranges(self, name):
        yield self.path, 64, self[name].nbytes

    def file_of(self, name):
        return self.path

    def file_offset(self, name):
        return 64

    def is_bf16_exact(self, name):
        return True


def tensor(shape, fmt, **kwargs):
    return SimpleNamespace(shape=shape, quant=SimpleNamespace(name=fmt), **kwargs)


class DeepSeek41IQTests(unittest.TestCase):
    def test_dspark_sidecar_detection(self):
        from snowllm.checkpoint.gguf.dflash import is_dflash
        from snowllm.checkpoint.gguf.dspark import config
        from snowllm.models.geometry import DSparkGeometry

        g = Metadata({"tokenizer.ggml.tokens": range(129280), "tokenizer.ggml.mask_token_id": 128799,
                      "fc.weight": tensor((5120, 15360), "BF16")})
        g.arch = "dflash"
        self.assertTrue(is_dflash(g))
        g["markov_w1.weight"] = tensor((129280, 256), "BF16")
        self.assertTrue(is_dflash(g))
        fields = {"block_count": 3, "embedding_length": 5120, "context_length": 1048576,
                  "rope.dimension_count": 64, "rope.freq_base": 10000, "block_size": 5,
                  "target_layers": [37, 38, 39], "expert_count": 128, "expert_used_count": 3,
                  "expert_feed_forward_length": 2304, "expert_gating_func": 4,
                  "hyper_connection.count": 4, "hyper_connection.single_pass": True,
                  "hyper_connection.sinkhorn_iterations": 20, "hyper_connection.epsilon": 1e-6,
                  "attention.key_length": 512, "attention.head_count": 64, "attention.head_count_kv": 1,
                  "attention.compress_ratios": [0] * 3, "attention.layer_norm_rms_epsilon": 1e-20,
                  "attention.q_lora_rank": 1280, "attention.output_lora_rank": 1024,
                  "attention.output_group_count": 8, "attention.sliding_window": 128}
        g.update({"{arch}." + k: v for k, v in fields.items()})
        self.assertFalse(is_dflash(g))
        geo = DSparkGeometry.from_config(config(g))
        self.assertTrue(geo.windowed_only and geo.stack.v41)
        self.assertEqual((geo.block_size, geo.tap_layers, geo.markov_rank), (5, (37, 38, 39), 256))
        self.assertEqual((geo.stack.moe_num_experts, geo.stack.moe_topk), (128, 3))

    def test_vision_router_runs(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        from snowllm.models.deepseek_v4.layers import MoE

        arena = SimpleNamespace(new=st.empty, flat=lambda n, dtype: st.empty(n, dtype=dtype),
                                frame=nullcontext)
        ctx = SimpleNamespace(arena=arena, modality_runs=((0, 2, False), (2, 6, True), (6, 7, False)),
                              batch=SimpleNamespace(input_ids=st.arange(7)))
        moe = MoE("text", None, None, None, None, lambda ctx, x: x, SimpleNamespace(hidden=1))
        moe.vision_router = "image"
        moe.backend = SimpleNamespace(workspace_bytes={1: 4, 2: 9, 4: 7}.__getitem__, forward=Mock())
        moe(ctx, st.zeros(7, 1))
        self.assertEqual([(c.args[1], c.args[5].nbytes, c.args[6].tolist()) for c in moe.backend.forward.call_args_list],
                         [("text", 9, [0, 1]), ("image", 9, [2, 3, 4, 5]), ("text", 9, [6])])

    def test_clip_vision_projector(self):
        from snowllm.models.deepseek_v4.vision import DeepSeekV41ClipVision
        weights = np.arange(2 * 9 * 4, dtype=np.int64).reshape(2, 36)
        expected = weights.reshape(2, 4, 9).transpose(0, 2, 1).reshape(2, 36)
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                w = st.from_numpy(weights).to(device)
                rd = SimpleNamespace(tensor={"mm.1.weight": w, "mm.2.weight": w}.__getitem__)
                ref.assert_close(DeepSeekV41ClipVision.read_projection(rd, "mm.1"), expected)
                ref.assert_close(DeepSeekV41ClipVision.read_projection(rd, "mm.2"), weights)

    def test_embedded_engram_offsets(self):
        with TemporaryDirectory() as directory:
            g = Metadata({
                "{arch}.ple.layers": [1, 14],
                "{arch}.ple.ngram_size": 4,
                "{arch}.ple.heads_per_ngram": 8,
                "{arch}.ple.head_vocab_sizes": [3] * 48,
                "{arch}.ple.head_offsets": list(range(0, 144, 3)),
                "{arch}.ple.layer_multipliers": [1, 2, 3, 4] * 2,
                "{arch}.engram.token_map": [1, 0, 2],
                "{arch}.engram.pad_token_id": 1,
                "tokenizer.ggml.tokens": ["a", "b", "c"],
                "per_layer_token_embd.weight": tensor((144, 256), "IQ4_NL", rows=144, nbytes=144**2),
            })
            g.path = Path(directory) / "table.gguf"
            g.path.write_bytes(bytes(64 + 144**2))
            tables = Tables(g)
            self.assertIs(tables.tables[0], tables.tables[1])
            self.assertEqual(tables.tables[0].offsets, (64,))
            self.assertEqual(tables.tables[0].row_bytes, 144)
            rows, recent = tables.hash_tokens([0])
            self.assertEqual(rows[0][0], list(range(1, 72, 3)))
            self.assertEqual(rows[0][1], list(range(73, 144, 3)))
            self.assertEqual(tables.hash_tokens([2], recent)[0][0], tables.hash_tokens([0, 2])[0][1])
            g["{arch}.ple.head_offsets"][24] = 0
            with self.assertRaisesRegex(SnowLLMError, "Engram layout"):
                Tables(g)

    def test_mixed_expert_validation(self):
        geo = SimpleNamespace(hidden=5120, moe_inter=2304, moe_num_experts=384, o_groups=8,
                              o_lora_rank=1024, q_dim=32768, engram_layer_ids=())
        g = Metadata()
        for role in ("gate", "up", "down"):
            shape = (5120, 2304) if role == "down" else (2304, 5120)
            g[f"blk.0.ffn_{role}_exps.weight"] = tensor((384, *shape), "IQ2_XS" if role == "down" else "IQ2_XXS")
            g[f"blk.0.ffn_{role}_shexp.weight"] = tensor(shape, "Q8_0")
        g["blk.0.attn_output_a.weight"] = tensor((8192, 4096), "Q6_K")
        g["blk.0.exp_probs_b.bias"] = tensor((384,), "F32")
        g["blk.0.ffn_gate_inp.weight"] = tensor((384, 5120), "F32")
        _check_iq_layer(g, geo, 0)
        for gate, down in (("IQ1_S", "IQ1_S"), ("IQ1_S", "IQ2_XXS"), ("IQ2_XXS", "IQ2_XXS")):
            for role in ("gate", "up", "down"):
                g[f"blk.0.ffn_{role}_exps.weight"].quant.name = down if role == "down" else gate
                g[f"blk.0.ffn_{role}_shexp.weight"].quant.name = "Q6_K"
            _check_iq_layer(g, geo, 0)
        g["blk.0.ffn_up_shexp.weight"].quant.name = "Q8_0"
        with self.assertRaisesRegex(SnowLLMError, "ffn_up_shexp"):
            _check_iq_layer(g, geo, 0)
        g["blk.0.ffn_up_shexp.weight"].quant.name = "Q6_K"
        g["blk.0.ffn_up_exps.weight"].quant.name = "IQ1_S"
        with self.assertRaisesRegex(SnowLLMError, "ffn_up_exps"):
            _check_iq_layer(g, geo, 0)

    @unittest.skipUnless(hasattr(lib, "snowllm_moe_compact_iq_role_bytes") or
                         hasattr(lib, "snowllm_moe_compact_iq_bytes"), "requires compact IQ kernels")
    def test_invalid_expert_input(self):
        ops.select_geometry(GEO_DEEPSEEK_V41_FLASH)
        for name in ("IQ1_S", "IQ2_XS"):
            with self.subTest(name=name), self.assertRaisesRegex(SnowLLMError, "invalid compact IQ"):
                ops.moe_lowbit_shuffle_down(st.empty(16, dtype=st.uint8), ops.LOWBIT_FORMATS[name], 1)
