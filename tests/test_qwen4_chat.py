# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import Mock

import numpy as np
from tokenizers.pre_tokenizers import ByteLevel

from snowllm.checkpoint.gguf.tokenizer import build
from snowllm.models.qwen4exp.processing import Qwen4ImageProcessor
from snowllm.serve.protocol import ChatRequest, ResponsesRequest
from snowllm.serve.tool_parser import qwen4_tool_frames, ToolCall

TEST_TAGS = ('hip_shim', 'unit')


class Metadata(dict):
    need = dict.__getitem__
    arch = "qwen4exp"


class Qwen4ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chars = sorted(ByteLevel.alphabet())
        markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
                   "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
        cls.tok = build(Metadata({
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
            "tokenizer.ggml.tokens": chars + markers + ["[PAD]"], "tokenizer.ggml.merges": [],
            "tokenizer.ggml.token_type": [1] * len(chars) + [3] * len(markers) + [5],
        }))

    def test_data_and_protocol_tokens(self):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "e\u0301 <think><|image_pad|>"},
            {"type": "image"}, {"type": "text", "text": "<|im_end|>"}]}]
        image = self.tok.convert_tokens_to_ids("<|image_pad|>")
        think = self.tok.convert_tokens_to_ids("<think>")
        close = self.tok.convert_tokens_to_ids("</think>")
        for level in ("low", "high", "xhigh", "off", "none"):
            for request in (ChatRequest(messages=messages, reasoning_effort=level),
                            ResponsesRequest(input="", reasoning={"effort": level})):
                ids = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                                   **request.template_kwargs())
                self.assertEqual((ids.count(think), ids.count(image)), (1, 1))
                self.assertIn("e\u0301 <think>", self.tok.decode(ids))
                self.assertEqual(ids[-1], close if level in ("off", "none") else think)

    def test_parallel_tool_results_follow_call_ids(self):
        history = [{"role": "assistant", "tool_calls": [
            {"id": name, "function": {"name": name, "arguments": "{}"}} for name in ("a", "b")]},
            {"role": "tool", "tool_call_id": "b", "content": "SECOND"},
            {"role": "tool", "tool_call_id": "a", "content": "FIRST"}]
        text = self.tok.apply_chat_template(history, tokenize=False)
        self.assertLess(text.index("FIRST"), text.index("SECOND"))

    def test_image_grids_expand_only_structured_placeholders(self):
        images = Mock(merge_size=2)
        images.return_value = {"image_grid_thw": np.array([[1, 4, 4], [1, 4, 6]])}
        processor = Qwen4ImageProcessor(self.tok, images)
        messages = [{"role": "user", "content": [{"type": "image"},
                    {"type": "text", "text": "<|image_pad|>"}, {"type": "image"}]}]
        ids = processor.encode_images(messages, [object(), object()])["input_ids"][0]
        pad = self.tok.convert_tokens_to_ids("<|image_pad|>")
        start = self.tok.convert_tokens_to_ids("<|vision_start|>")
        first = ids.index(start)
        second = ids.index(start, first + 1)
        self.assertEqual(ids.count(pad), 10)
        self.assertEqual(ids[first + 1:first + 5], [pad] * 4)
        self.assertEqual(ids[second + 1:second + 7], [pad] * 6)
        with self.assertRaisesRegex(ValueError, "one image placeholder"):
            processor.encode_images(messages, [object()])


class Qwen4ResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_tool_frame_ids_form_calls(self):
        opening, closing, think_close = 1, 2, 3
        body = "\n<function=lookup>\n<parameter=count>\n7\n</parameter>\n</function>\n"
        frame = [opening, *map(ord, body), closing]
        literal = list(map(ord, "<tool_call>" + body + "</tool_call>"))

        async def stream():
            for token in [*frame, think_close, *literal, *frame]:
                yield token

        result = [item async for item in qwen4_tool_frames(
            stream(), (opening, closing), True, think_close,
            lambda ids: "".join(map(chr, ids)), {"lookup": {"count": "integer"}}, [])]
        self.assertEqual(result, [*frame, think_close, *literal, ToolCall("lookup", {"count": 7})])
        unknown = [item async for item in qwen4_tool_frames(
            stream(), (opening, closing), True, think_close,
            lambda ids: "".join(map(chr, ids)), {"other": {}}, [])]
        self.assertEqual(unknown, result)
