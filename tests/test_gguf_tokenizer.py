# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from tokenizers import Tokenizer
from snowllm.checkpoint.gguf.tokenizer import tokenizer_json


class Metadata(dict):
    need = dict.__getitem__


def tokenizer(arch, pre, section_order=None):
    g = Metadata({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre,
                  "tokenizer.ggml.tokens": ["x", "y", "xy", "<slice>"], "tokenizer.ggml.merges": [],
                  "{arch}.rope.section_order": section_order})
    g.arch = arch
    return Tokenizer.from_str(json.dumps(tokenizer_json(g)))


class GGUFTokenizerTests(unittest.TestCase):
    def test_whole_vocab_token_without_merge_rule(self):
        for arch, pre in (("glm5-next", "glm4"), ("lfm2moe", "lfm2"), ("inkling2_loop", "inkling2")):
            self.assertEqual(tokenizer(arch, pre).encode("xy").ids, [2])
        self.assertEqual(tokenizer("qwen35moe", "qwen35").encode("xy").ids, [0, 1])



if __name__ == "__main__":
    unittest.main()
