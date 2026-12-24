# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from tokenizers import Tokenizer
from snowllm.checkpoint.gguf.tokenizer import build, stop_token_ids, tokenizer_json

TEST_TAGS = ('cpu', 'unit')


class Metadata(dict):
    need = dict.__getitem__


def metadata(arch, pre, section_order=None):
    g = Metadata({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre,
                  "tokenizer.ggml.tokens": ["x", "y", "xy", "<slice>"], "tokenizer.ggml.merges": [],
                  "{arch}.rope.section_order": section_order})
    g.arch = arch
    return g


def tokenizer(arch, pre, section_order=None):
    return Tokenizer.from_str(json.dumps(tokenizer_json(metadata(arch, pre, section_order))))


class GGUFTokenizerTests(unittest.TestCase):
    def test_gemma4_spaces_bytes_chat_bos_and_stops(self):
        g = Metadata({
            "tokenizer.ggml.model": "gemma4",
            "tokenizer.ggml.tokens": ["<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "▁a",
                                      "<turn|>", "<|tool_response>", "<0xC3>", "<0xA9>"],
            "tokenizer.ggml.token_type": [3, 3, 3, 3, 1, 1, 1, 3, 4, 6, 6],
            "tokenizer.ggml.merges": ["▁ a"],
            "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.unknown_token_id": 3,
            "tokenizer.ggml.eos_token_id": 1, "tokenizer.ggml.padding_token_id": 0,
            "tokenizer.ggml.add_bos_token": True,
            "tokenizer.chat_template": "{{ bos_token }}{{ messages[0].content }}<turn|>",
        })
        g.arch = "gemma4"
        tok = build(g)
        self.assertEqual(tok.encode(" aé"), [2, 6, 9, 10])
        self.assertEqual(tok.decode([6, 9, 10]), " aé")
        chat = tok.apply_chat_template([{"role": "user", "content": " aé"}], return_dict=True)
        self.assertEqual(chat["input_ids"], [2, 6, 9, 10, 7])
        self.assertEqual(tok.decode([7, 8], skip_special_tokens=True), "<|tool_response>")
        self.assertEqual(stop_token_ids(g), (1, 7, 8))

    def test_minicpm_tokenizer_preserves_multimodal_ids(self):
        g = metadata("qwen35moe", "qwen35", "zyxt")
        markers = {"image_token": "<|image_pad|>", "video_token": "<|video_pad|>",
                   "image_start_token": "<image>", "image_end_token": "</image>",
                   "slice_start_token": "<slice>", "slice_end_token": "</slice>",
                   "image_id_start_token": "<image_id>", "image_id_end_token": "</image_id>"}
        vocab = ["x", *markers.values()]
        g["tokenizer.ggml.tokens"] = vocab
        g["tokenizer.ggml.token_type"] = [1] + [3] * len(markers)
        tok = build(g)
        for key, token in markers.items():
            self.assertEqual(getattr(tok, key + "_id"), vocab.index(token))
            self.assertEqual(tok.encode(token, add_special_tokens=False), [vocab.index(token)])

    def test_minicpm5_bos_number_groups_and_stop_tokens(self):
        g = metadata("minicpm5_moe", "minicpm5")
        g.update({
            "tokenizer.ggml.tokens": ["<s>", "</s>", "<think>", "<unk>", "1", "2", "3",
                                      "4", "12", "123", "1234", "<|im_end|>", "<unused_token_0>"],
            "tokenizer.ggml.token_type": [3, 3, 4, 3, 1, 1, 1, 1, 1, 1, 1, 3, 3],
            "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.unknown_token_id": 3, "tokenizer.ggml.add_bos_token": True,
            "tokenizer.ggml.merges": ["1 2", "12 3", "123 4"],
        })
        tok = build(g)
        self.assertEqual(tok.encode("1234"), [0, 9, 7])
        self.assertEqual(tok.encode("1", "2"), [0, 4, 0, 5])
        self.assertEqual(tok.decode([0, 2, 11, 12], skip_special_tokens=True),
                         "<think><unused_token_0>")
        self.assertEqual(stop_token_ids(g), (1, 11))

    def test_whole_vocab_token_without_merge_rule(self):
        for arch, pre in (("glm5-next", "glm4"), ("lfm2moe", "lfm2"), ("inkling2_loop", "inkling2")):
            self.assertEqual(tokenizer(arch, pre).encode("xy").ids, [2])
        self.assertEqual(tokenizer("qwen35moe", "qwen35").encode("xy").ids, [0, 1])

    def test_minicpm_splits_combining_marks(self):
        word = "किताब"
        mini = tokenizer("qwen35moe", "qwen35", "zyxt")
        qwen = tokenizer("qwen35moe", "qwen35")
        self.assertEqual([span for _, span in mini.pre_tokenizer.pre_tokenize_str(word)],
                         [(0, 1), (1, 3), (3, 5)])
        self.assertEqual([span for _, span in qwen.pre_tokenizer.pre_tokenize_str(word)], [(0, 5)])


if __name__ == "__main__":
    unittest.main()
