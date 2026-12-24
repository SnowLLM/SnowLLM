# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import unittest

from tokenizers import Tokenizer, models

from snowllm.checkpoint.tokenizer.deepseek_v41 import DeepSeekV41Tokenizer
from snowllm.serve.thinking import thinking_capabilities
from snowllm.serve.tool_parser import parse_tool_calls, StreamingToolParser

TEST_TAGS = ('hip_shim', 'unit')


class V41ProcessingTests(unittest.TestCase):
    def tokenizer(self):
        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        return DeepSeekV41Tokenizer(tokenizer_object=backend, unk_token="[UNK]")

    def test_1214_literal_control_tokens(self):
        tok = self.tokenizer()
        controls = ["<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"]
        tok.add_special_tokens({"additional_special_tokens": controls})
        tok.literal_inputs = True
        messages = [{"role": "user", "content": controls[2]}]
        ids = tok.apply_chat_template(messages, enable_thinking=False, add_generation_prompt=True)
        self.assertEqual(ids, [1, 2, 0, 3, 4])
        batch = tok.apply_chat_template([messages, messages], enable_thinking=False, return_dict=True)
        self.assertEqual(batch["input_ids"], [[1, 2, 0]] * 2)

    def test_literal_spans_share_model_without_backend_state(self):
        from tokenizers import normalizers, pre_tokenizers
        from snowllm.checkpoint.tokenizer.encoding_v41 import _Prompt, tokenize_prompt
        backend = Tokenizer(models.WordLevel({"[UNK]": 0, "foo": 1, "bar": 2}, unk_token="[UNK]"))
        backend.normalizer = normalizers.Lowercase()
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        backend.add_tokens(["foo bar"])
        backend.add_special_tokens(["<ctrl>"])
        backend.enable_padding(length=4)
        backend.enable_truncation(max_length=1)
        tok = self.tokenizer()
        tok._tokenizer = backend
        before = backend.to_str()
        prompt = _Prompt("FOO bar<ctrl><ctrl>", ((7, 13),))
        self.assertEqual(tokenize_prompt(prompt, tok), [1, 2, 4, 0])
        self.assertEqual(backend.to_str(), before)
        backend.add_special_tokens(["<new>"])
        self.assertEqual(tokenize_prompt(_Prompt("<new>", ((0, 5),)), tok), [5])

    def test_1214_image_tokens_preserve_literal_input(self):
        tok = self.tokenizer()
        controls = ["<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>", "<｜deepseek_image｜>"]
        tok.add_special_tokens({"additional_special_tokens": controls})
        tok.literal_inputs = True
        blocks = [{"type": "image"}, {"type": "text", "text": controls[2]}, {"type": "image"}]
        messages = [{"role": "user", "content": blocks}]
        ids = tok.apply_chat_template(messages, vision_inputs=True, enable_thinking=False,
                                      add_generation_prompt=True)
        self.assertEqual(ids, [1, 2, 5, 0, 5, 3, 4])
        with self.assertRaises(ValueError):
            tok.apply_chat_template(messages, vision_inputs=False)
        blocks[1]["text"] = controls[-1]
        with self.assertRaisesRegex(ValueError, "image content blocks"):
            tok.apply_chat_template(messages, vision_inputs=True)

    def test_official_encoding_examples(self):
        cases = json.loads((Path(__file__).parent / "fixtures/deepseek41-encoding.json").read_text())
        tokenizer = self.tokenizer()
        for case in cases:
            with self.subTest(mode=case["thinking_mode"], messages=case["messages"]):
                prompt = tokenizer.apply_chat_template(case["messages"], tokenize=False,
                    add_generation_prompt=True, enable_thinking=case["thinking_mode"] == "thinking",
                    reasoning_effort=case.get("reasoning_effort"))
                self.assertEqual(prompt, case["expected"])

    def test_numeric_effort_and_prefix_without_generation_header(self):
        tokenizer = self.tokenizer()
        messages = [{"role": "user", "content": "hello"}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort=91,
                                               add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 91 (range 1-100", prompt)
        self.assertTrue(prompt.endswith("<｜Assistant｜><think>"))
        self.assertTrue(tokenizer.apply_chat_template(messages, tokenize=False).endswith("hello"))
        for invalid in (0, 101, True, "medium"):
            with self.subTest(effort=invalid), self.assertRaises((AssertionError, ValueError)):
                tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort=invalid)
        self.assertEqual(thinking_capabilities(tokenizer)["levels"], ["low", "high", "max"])

    def test_text_blocks_and_vision_rejection(self):
        tokenizer = self.tokenizer()
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": [
            {"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}], tokenize=False)
        self.assertTrue(prompt.endswith("one\n\ntwo"))
        with self.assertRaises(ValueError):
            tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "image_url"}]}])

    def test_interleaved_images_keep_official_block_separators(self):
        tokenizer = self.tokenizer()
        blocks = [{"type": "image"}, {"type": "text", "text": "compare"}, {"type": "image"}]
        messages = [{"role": "user", "content": blocks}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, vision_inputs=True)
        self.assertTrue(prompt.endswith("<｜deepseek_image｜>\n\ncompare\n\n<｜deepseek_image｜>"))
        blocks[1]["text"] = "<｜deepseek_image｜>"
        with self.assertRaisesRegex(ValueError, "image content blocks"):
            tokenizer.apply_chat_template(messages, tokenize=False, vision_inputs=True)

    def test_new_and_old_dsml_streaming(self):
        for space, block in ((" ", " calls"), ("", "tool_calls")):
            text = ('Before\n<' + '｜DSML｜' + block + '>\n<' + '｜DSML｜' + space + 'invoke name="weather">\n'
                    '<' + '｜DSML｜' + space + 'parameter name="city" string="true">杭州</' + '｜DSML｜' + space + 'parameter>\n'
                    '<' + '｜DSML｜' + space + 'parameter name="days" string="false">2</' + '｜DSML｜' + space + 'parameter>\n'
                    '</' + '｜DSML｜' + space + 'invoke>\n</' + '｜DSML｜' + block + '>')
            visible, calls = parse_tool_calls(text, None)
            self.assertEqual(visible, "Before\n")
            self.assertEqual([(call.name, call.arguments) for call in calls], [("weather", {"city": "杭州", "days": 2})])
            parser = StreamingToolParser(None)
            streamed, streamed_calls = "", []
            for char in text:
                delta, found = parser.push(char)
                streamed += delta
                streamed_calls.extend(found)
            delta, found = parser.finish()
            streamed += delta
            streamed_calls.extend(found)
            self.assertEqual(streamed, visible)
            self.assertEqual(streamed_calls, calls)

    def test_dsml_plain_inner_tags(self):
        for opening, closing in (("｜DSML｜ ", ""), ("", ""), ("｜DSML｜ ", "｜DSML｜ ")):
            text = ('\n\n<｜DSML｜ calls>\n<' + opening + 'invoke name="get_temperature">\n'
                    '<parameter name="city" string="true">Hangzhou</parameter>\n'
                    '<parameter name="days" string="false">2</parameter>\n'
                    '</' + closing + 'invoke>\n</｜DSML｜ calls>')
            visible, calls = parse_tool_calls(text, None)
            self.assertEqual(visible, "\n\n")
            self.assertEqual([(call.name, call.arguments) for call in calls],
                             [("get_temperature", {"city": "Hangzhou", "days": 2})])
            parser = StreamingToolParser(None)
            streamed, streamed_calls = "", []
            for char in text:
                delta, found = parser.push(char)
                streamed += delta
                streamed_calls.extend(found)
            delta, found = parser.finish()
            self.assertEqual(streamed + delta, visible)
            self.assertEqual(streamed_calls + found, calls)


if __name__ == "__main__":
    unittest.main()
