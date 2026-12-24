# SPDX-License-Identifier: Apache-2.0
import unittest

from snowllm.serve.responses import _input_to_messages
from snowllm.serve.generation import _developer_as_system

TEST_TAGS = ('hip_shim', 'unit')


class ResponsesInputTests(unittest.TestCase):
    def test_minicpm_combines_instructions_and_leading_system_messages(self):
        history = [{"role": "system", "content": "Use vanilla."},
                   {"role": "user", "content": "Which flavor?"}]
        messages = _input_to_messages(history, "Speak Spanish.")
        self.assertEqual(_developer_as_system(messages, "minicpmv4_7"),
                         [{"role": "system", "content": "Speak Spanish.\n\nUse vanilla."}, history[1]])
        self.assertEqual(len(messages), 3)

    def test_assistant_messages_keep_order_and_reasoning(self):
        history = [{"type": "reasoning", "summary": [{"text": "plan"}]},
                   {"role": "assistant", "content": ""},
                   {"role": "assistant", "content": "first"},
                   {"type": "reasoning", "summary": [{"text": "second plan"}]},
                   {"role": "assistant", "content": "second"},
                   {"type": "function_call", "call_id": "id", "name": "f", "arguments": "{}"}]
        messages = _input_to_messages(history, None)
        self.assertEqual([m["content"] for m in messages], ["", "first", "second"])
        self.assertEqual([m.get("reasoning_content") for m in messages], ["plan", None, "second plan"])
        self.assertEqual(messages[-1]["tool_calls"][0]["function"], {"name": "f", "arguments": {}})


if __name__ == "__main__":
    unittest.main()
