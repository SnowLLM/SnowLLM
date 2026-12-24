# SPDX-License-Identifier: Apache-2.0
import unittest

from snowllm.serve.tool_parser import StreamingToolParser, ToolCall

TEST_TAGS = ('cpu', 'unit')


class MiniCPM5ToolParserTests(unittest.TestCase):
    def parse(self, chunks):
        parser = StreamingToolParser({"lookup": {"q": "string", "limit": "integer"}}, minicpm5=True)
        events = [e for chunk in chunks for e in parser.events(chunk)]
        tail, calls = parser.finish()
        return "".join(e for e in events if isinstance(e, str)) + tail, [
            e for e in events if isinstance(e, ToolCall)] + calls

    def test_chunk_boundaries_and_cdata(self):
        text = ('before<function name="lookup"><param name="q"><![CDATA[a</function> & b]]>'
                '</param><param name="limit">2</param></function><function name="lookup"></function>after')
        expected = "beforeafter", [ToolCall("lookup", {"q": "a</function> & b", "limit": 2}),
                                   ToolCall("lookup", {})]
        self.assertEqual(self.parse(text), expected)
        for i in range(len(text)):
            self.assertEqual(self.parse((text[:i], text[i:])), expected)

    def test_unknown_calls_reach_the_agent(self):
        self.assertEqual(self.parse(['<function name="other"></function>']), ("", [ToolCall("other", {})]))

    def test_invalid_and_incomplete_calls_stay_visible(self):
        for text in ('<function name="lookup"><param',
                     '<function name="lookup"><param>a</param></function>'):
            self.assertEqual(self.parse(text), (text, []))
