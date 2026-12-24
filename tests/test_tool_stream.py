# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm.serve import generation as gen
from snowllm.serve.state import Alias
from snowllm.serve.tool_parser import StreamingToolParser, ToolCall
from snowllm.serve.tool_stream import ToolFragment

TEST_TAGS = ('hip_shim', 'unit')


TYPES = {"write": {"text": "string", "n": "integer"}}
TEXT = 'a"\\雪\n<line>🍊'
FRAMES = [
    ('<tool_call>\n<function=write>\n<parameter=n>\n3\n</parameter>\n<parameter=text>\n',
     '\n</parameter>\n</function>\n</tool_call>'),
    ('<tool_call>write<arg_key>text</arg_key><arg_value>', '</arg_value></tool_call>'),
    ('<｜DSML｜tool_calls>\n<｜DSML｜invoke name="write">\n<｜DSML｜parameter name="text" string="true">',
     '</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>'),
    ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="write"><｜DSML｜ parameter name="text" string="true">',
     '</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'),
    ('<function name="write"><param name="text"><![CDATA[', ']]></param></function>'),
    ('<|tool_call>call:write{text:<|"|>', '<|"|>}<tool_call|>'),
    ('<|tool_call_start|>[write(text="', '")]<|tool_call_end|>'),
]


class NativeStreamTests(unittest.TestCase):
    def test_all_native_formats_publish_stable_string_prefixes_before_close(self):
        for head, tail in FRAMES:
            text = 'abc雪🍊' if head.startswith('<|tool_call_start') else TEXT
            frame = head + text + tail
            for width in (1, 2, 5, 13, len(frame)):
                with self.subTest(head=head, width=width):
                    parser = StreamingToolParser(TYPES, minicpm5=head.startswith('<function'), stream=True)
                    events = []
                    for i in range(0, len(frame), width):
                        events.extend(parser.events(frame[i:i+width]))
                        if width == 1 and i == len(head + text) - 1:
                            self.assertFalse(any(isinstance(e, ToolCall) for e in events))
                            self.assertIn('雪', ''.join(e.text for e in events))
                    self.assertEqual(parser.finish(), ("", []))
                    call, = [e for e in events if isinstance(e, ToolCall)]
                    self.assertEqual(call.arguments["text"], text)
                    prefix = ''.join(e.text for e in events if isinstance(e, ToolFragment))
                    self.assertTrue(json.dumps(call.arguments, ensure_ascii=False).startswith(prefix), prefix)
                    self.assertFalse(prefix.endswith("}"))

    def test_ambiguous_values_and_entities_are_buffered(self):
        for frame in ('<tool_call><function=write><parameter=data>\n{"x":[1,2]}\n</parameter></function></tool_call>',
                      '<function name="write"><param name="text">x&amp;y</param></function>',
                      '<function name="write"><param name="text"><![CDATA[x]]><![CDATA[y]]></param></function>',
                      '<|tool_call_start|>[write(text="a\\nb")]<|tool_call_end|>'):
            parser = StreamingToolParser(TYPES, minicpm5=frame.startswith('<function'), stream=True)
            events = [event for c in frame for event in parser.events(c)]
            call = events[-1]
            self.assertIsInstance(call, ToolCall)
            prefix = ''.join(e.text for e in events[:-1])
            self.assertTrue(json.dumps(call.arguments, ensure_ascii=False).startswith(prefix), prefix)

    def test_invalid_frame_after_preview_is_an_error(self):
        parser = StreamingToolParser(TYPES, stream=True)
        self.assertTrue(list(parser.events(FRAMES[0][0] + 'incomplete')))
        with self.assertRaises(ValueError):
            list(parser.events('</tool_call>'))


class FramedStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_special_token_frames_share_stream_events(self):
        for kind in ('inkling', 'qwen4'):
            with self.subTest(kind=kind):
                tok = SimpleNamespace(decode=lambda ids: ''.join(chr(i) for i in ids))
                model = SimpleNamespace()
                if kind == 'inkling':
                    model.chat_channels = {-1: 'role', -3: 'end'}
                    model.tool_invoke_id = -2
                    args = json.dumps(dict(name="write", args={"text": TEXT}))
                    ids = [-1, *map(ord, "write"), -2, *map(ord, args), -3]
                else:
                    tok.tool_frame_ids = (-1, -3)
                    body = '\n<function=write>\n<parameter=text>\n' + TEXT + '\n</parameter>\n</function>\n'
                    ids = [-1, *map(ord, body), -3]
                req = SimpleNamespace(finish_reason='stop', stop_sequence=None)

                async def stream(_):
                    for i, token in enumerate(ids):
                        yield token
                        if i == len(ids) - 2:
                            self.assertGreater(len(chunks), 1)

                engine = SimpleNamespace(engine=SimpleNamespace(stop_token_ids=()), stream=stream,
                                         submit=lambda *a, **kw: req)
                server = SimpleNamespace(model_name='m', model=model, engine=engine, tokenizer=tok,
                                         aliases={'m': Alias(1, 2048)}, default_max_tokens=256,
                                         think_open_id=None, think_close_id=None, sampling={})
                chunks = []
                events = []
                with patch.object(gen, 'serving', return_value=server):
                    async for event in gen.generate([1], gen.Common(stream=True), reasoning=False, types=TYPES):
                        events.append(event)
                        if isinstance(event, gen.ToolArgumentDelta):
                            chunks.append(event.text)
                self.assertIsInstance(events[0], gen.ToolCallStart)
                self.assertIsInstance(events[-2], gen.ToolCallDone)
                self.assertEqual(events[0].call_id, events[-2].call_id)
                self.assertEqual(''.join(chunks), events[-2].arguments)
                self.assertEqual(json.loads(''.join(chunks)), {"text": TEXT})
                self.assertEqual(events[-1].finish_reason, "tool_calls")
