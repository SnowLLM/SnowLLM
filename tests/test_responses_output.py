# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm.engine.request import Request, SamplingParams
from snowllm.serve import generation as gen, responses
from snowllm.serve.protocol import ResponsesRequest


class ResponsesOutputTests(unittest.IsolatedAsyncioTestCase):
    def test_sampling_defaults_overrides_and_tool_choice(self):
        state = SimpleNamespace(sampling={"temperature": 0.7, "top_p": 0.9})
        with patch.object(gen, "serving", return_value=state):
            for fields, expected in (({}, (0.7, 0.9, "auto")),
                                     ({"temperature": 0.0, "tool_choice": "none"}, (0.0, 0.9, "none"))):
                req = ResponsesRequest(input="Hi", **fields)
                out = responses._response_obj("id", 0, "local", req, [], None, "completed", None)
                self.assertEqual((out["temperature"], out["top_p"], out["tool_choice"]), expected)

    async def test_terminal_event_matches_finish_reason(self):
        req = ResponsesRequest(input="Hi")
        r = Request([1], SamplingParams(), out=[2])
        for reason, status in (("length", "incomplete"), ("stop", "completed")):
            async def generate(*args, **kwargs):
                yield gen.ContentDelta("x")
                yield gen.Finish(r, reason)

            with patch.object(gen, "generate", generate):
                stream = responses._sse([1], req, req, False, None, "id", 0, "local", None)
                events = [json.loads(frame.removeprefix("data: ")) async for frame in stream]
            final = events[-1]
            self.assertEqual(final["type"], f"response.{status}")
            self.assertEqual(final["response"]["status"], status)
            self.assertEqual(final["response"]["incomplete_details"],
                             {"reason": "max_output_tokens"} if reason == "length" else None)
