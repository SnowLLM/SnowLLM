# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import unittest

from snowllm.serve.tool_parser import GEMMA_CLOSE, GEMMA_OPEN, StreamingToolParser, ToolCall, parse_tool_calls

from _test_tags import tags

TEST_TAGS = ('cpu', 'unit')


class Gemma4ToolParserTests(unittest.TestCase):
    def test_literals_parallel_calls_and_stream_boundaries(self):
        text = ('before' + GEMMA_OPEN + 'call:weather.get{city:<|"|>杭州<|"|>,'
                'data:{tags:[<|"|>007<|"|>,false,null,{x:-2.1e2}],ok:true},'
                '<|"|>special key<|"|>:<|"|>literal <tool_call|> {,}:\n"one"\\two<|"|>}'
                + GEMMA_CLOSE + GEMMA_OPEN + 'call:ping{}' + GEMMA_CLOSE + 'after')
        calls = [ToolCall("weather.get", {"city": "杭州", "data": {
            "tags": ["007", False, None, {"x": -210}], "ok": True},
            "special key": 'literal <tool_call|> {,}:\n"one"\\two'}), ToolCall("ping", {})]
        self.assertEqual(parse_tool_calls(text, None), ("beforeafter", calls))
        for chunks in [[*text]] + [[text[:i], text[i:]] for i in range(len(text) + 1)]:
            with self.subTest(chunks=chunks):
                parser = StreamingToolParser(None)
                events = [event for chunk in chunks for event in parser.events(chunk)]
                self.assertEqual(parser.finish(), ("", []))
                self.assertEqual([e for e in events if isinstance(e, ToolCall)], calls)
                self.assertEqual("".join(e for e in events if isinstance(e, str)), "beforeafter")

    def test_serving_format_preserves_literal_frames_from_other_models(self):
        gemma = GEMMA_OPEN + "call:x{}" + GEMMA_CLOSE
        xml = "<tool_call><function=x></function></tool_call>"
        for native, visible in ((True, xml), (False, gemma)):
            parser = StreamingToolParser({"x": {}}, gemma=native)
            events = [event for character in gemma + xml for event in parser.events(character)]
            self.assertEqual(parser.finish(), ("", []))
            self.assertEqual("".join(e for e in events if isinstance(e, str)), visible)
            self.assertEqual([e for e in events if isinstance(e, ToolCall)], [ToolCall("x", {})])

    def test_incomplete_and_invalid_frames_do_not_emit_calls(self):
        for frame in ("call:x{a:}", "call:x{a:[1,]}", "call:x{x:1e999}", "call:x{x:NaN}",
                      'call:x{a:<|"|>unclosed}', "call:x{a:null} trailing", "not_a_call{x:1}"):
            self.assertEqual(parse_tool_calls(GEMMA_OPEN + frame + GEMMA_CLOSE, {}), ("", []), frame)
        parser = StreamingToolParser({})
        self.assertEqual(parser.push(GEMMA_OPEN + 'call:x{a:<|"|>'), ("", []))
        self.assertEqual(parser.finish(), ("", []))
        self.assertEqual(parser.push(GEMMA_OPEN + "call:y{}" + GEMMA_CLOSE), ("", [ToolCall("y", {})]))
        self.assertEqual(parse_tool_calls("answer <|tool_c", {}), ("answer <|tool_c", []))

    @tags('checkpoint')
    @unittest.skipUnless(os.getenv("SNOWLLM_GEMMA4_GGUF"), "requires the Gemma 4 GGUF tokenizer")
    def test_gguf_template_chat_and_responses_roundtrip(self):
        from snowllm.checkpoint.gguf import GGUF
        from snowllm.checkpoint.gguf.files import find_gguf
        from snowllm.checkpoint.gguf.tokenizer import build
        from snowllm.serve.api import _parse_tool_args
        from snowllm.serve.responses import _input_to_messages

        path = Path(os.environ["SNOWLLM_GEMMA4_GGUF"])
        tokenizer = build(GGUF(find_gguf(path) if path.is_dir() else path))
        args = {"city": "Paris", "options": {"units": ["C", "F"], "days": 2}}
        user = {"role": "user", "content": "Look up the forecast."}
        function = {"name": "weather", "arguments": json.dumps(args)}
        call = {"id": "call_1", "type": "function", "function": dict(function)}
        assistant = {"role": "assistant", "content": "", "tool_calls": [call]}
        output = {"role": "tool", "tool_call_id": "call_1", "content": "25 C"}
        histories = [_parse_tool_args([user, assistant, output]), _input_to_messages([
            user, {"type": "function_call", "call_id": "call_1", **function},
            {"type": "function_call_output", "call_id": "call_1", "output": "25 C"}], None)]
        for messages in histories:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            self.assertIn('<|tool_response>response:weather{value:<|"|>25 C<|"|>}<tool_response|>', prompt)
            start = prompt.index(GEMMA_OPEN)
            frame = prompt[start:prompt.index(GEMMA_CLOSE, start) + len(GEMMA_CLOSE)]
            ids = tokenizer.encode(frame, add_special_tokens=False)
            for skip in (False, True):
                self.assertEqual(parse_tool_calls(tokenizer.decode(ids, skip_special_tokens=skip), {}),
                                 ("", [ToolCall("weather", args)]))


if __name__ == "__main__":
    unittest.main()
