# SPDX-License-Identifier: Apache-2.0
import unittest

from snowllm.checkpoint.gguf.gemma4 import config
from snowllm.errors import SnowLLMError

TEST_TAGS = ('cpu', 'unit')


class Metadata(dict):
    arch = "gemma4"
    need = dict.__getitem__


class Gemma4ConfigTests(unittest.TestCase):
    def setUp(self):
        self.metadata = Metadata({
            "{arch}.block_count": 3, "{arch}.context_length": 262144, "{arch}.embedding_length": 2816,
            "{arch}.feed_forward_length": 2112, "{arch}.expert_feed_forward_length": 704,
            "{arch}.expert_count": 128, "{arch}.expert_used_count": 8, "{arch}.final_logit_softcapping": 30.,
            "{arch}.attention.head_count": 16, "{arch}.attention.head_count_kv": [8, 2, 8],
            "{arch}.attention.sliding_window_pattern": [True, False, True], "{arch}.attention.sliding_window": 1024,
            "{arch}.attention.layer_norm_rms_epsilon": 1e-6, "{arch}.attention.shared_kv_layers": 0,
            "{arch}.embedding_length_per_layer_input": 0,
            "tokenizer.ggml.tokens": ["<pad>", "<eos>", "<bos>", "<turn|>", "<|tool_response>"],
            "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.eos_token_id": 1,
        })
        for suffix, width, theta in (("", 512, 1e6), ("_swa", 256, 1e4)):
            for field in ("attention.key_length", "attention.value_length", "rope.dimension_count"):
                self.metadata["{arch}." + field + suffix] = width
            self.metadata["{arch}.rope.freq_base" + suffix] = theta

    def test_keeps_per_layer_geometry_and_rope(self):
        cfg = config(self.metadata)
        self.assertEqual(cfg["layer_types"], ["sliding_attention", "full_attention", "sliding_attention"])
        self.assertEqual((cfg["num_key_value_heads"], cfg["head_dim"]), (8, 256))
        self.assertEqual((cfg["num_global_key_value_heads"], cfg["global_head_dim"]), (2, 512))
        self.assertEqual(cfg["rope_parameters"]["sliding_attention"]["rope_theta"], 1e4)
        self.assertEqual(cfg["rope_parameters"]["full_attention"]["rope_theta"], 1e6)
        self.assertTrue(cfg["tie_word_embeddings"])

    def test_rejects_mixed_local_geometry(self):
        self.metadata["{arch}.attention.head_count_kv"][-1] = 4
        with self.assertRaisesRegex(SnowLLMError, "consistent KV heads"):
            config(self.metadata)
