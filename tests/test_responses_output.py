# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from snowllm.engine.request import Request
from snowllm.serve import api, generation as gen, responses, state
from snowllm.serve.state import Alias
from snowllm.serve.protocol import ResponsesRequest

TEST_TAGS = ('hip_shim', 'unit')


class ResponsesOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_item_reference_rejected_before_prompt_preparation(self):
        transport = httpx.ASGITransport(app=api.app)
        with patch.object(state, '_STATE', SimpleNamespace(model=None)), patch.object(gen, 'prepare_prompt') as prepare:
            async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
                for ref in ({'type': 'item_reference', 'id': 'msg_1'}, {'id': 'msg_1'},
                            {'type': None, 'id': 'msg_1'}):
                    for stream in (False, True):
                        with self.subTest(ref=ref, stream=stream):
                            reply = await client.post('/v1/responses', json={'stream': stream, 'input': [
                                ref, {'role': 'user', 'content': 'What did I say?'}]})
                            self.assertEqual(reply.status_code, 400)
                            self.assertIn('item_reference', reply.json()['detail'])
                            self.assertIn('Resend the full referenced item', reply.json()['detail'])
            prepare.assert_not_called()

    async def test_stream_failure_keeps_engine_details_in_server_log(self):
        async def generate(*args, **kwargs):
            yield gen.ToolCallStart(0, 'call_1', 'lookup')
            yield gen.ToolArgumentDelta(0, '{}')
            yield gen.ToolCallDone(0, 'call_1', 'lookup', '{}')
            yield gen.ContentDelta('partial')
            raise RuntimeError('backend-only detail')

        req = ResponsesRequest(input='Hi', stream=True)
        with patch.object(gen, 'generate', generate), patch.object(gen, 'serving',
                return_value=SimpleNamespace(sampling={})), self.assertLogs(responses.log) as logs:
            events = [event async for event in responses._response_events(
                [1], req, False, None, 'id', 0, 'local', None)]
        self.assertEqual(events[-1]['type'], 'response.failed')
        output = events[-1]['response']['output']
        self.assertEqual(output, [e['item'] for e in events if e['type'] == 'response.output_item.done'])
        self.assertEqual([(item['type'], item['status']) for item in output],
                         [('function_call', 'completed'), ('message', 'incomplete')])
        self.assertEqual(output[1]['content'][0]['text'], 'partial')
        self.assertEqual(events[0]['response']['output'], [])
        self.assertNotIn('backend-only detail', json.dumps(events))
        self.assertIn('backend-only detail', '\n'.join(logs.output))

    async def test_parallel_tool_calls_limit_applies_to_stream_and_final_output(self):
        pieces = ['<tool_call><function=first></function></tool_call>',
                  '<tool_call><function=second></function></tool_call>', 'tail']

        async def tokens(request):
            for token in request.out:
                yield token

        def submit(prompt, params, **kwargs):
            return Request(prompt, params, out=[0, 1, 2], finish_reason='stop')

        engine = SimpleNamespace(engine=SimpleNamespace(stop_token_ids=()), stream=tokens, submit=submit)
        tokenizer = SimpleNamespace(decode=lambda ids: ''.join(pieces[i] for i in ids))
        server = SimpleNamespace(model_name='local', model=None, engine=engine, tokenizer=tokenizer,
                                 aliases={'local': Alias(1, 128)}, default_max_tokens=16, sampling={},
                                 think_open_id=None, think_close_id=None)
        tools = [{'type': 'function', 'name': fn} for fn in ('first', 'second')]
        with patch.object(state, '_STATE', server), \
             patch.object(gen, 'prompt_with_images', return_value=([1], None)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
                for parallel, names in ((False, ['first']), (True, ['first', 'second'])):
                    for stream in (False, True):
                        with self.subTest(parallel=parallel, stream=stream):
                            reply = await client.post('/v1/responses', json={'input': 'Hi', 'tools': tools,
                                'parallel_tool_calls': parallel, 'stream': stream})
                            self.assertEqual(reply.status_code, 200)
                            if stream:
                                events = [json.loads(line[6:]) for line in reply.text.splitlines()
                                          if line.startswith('data: ')]
                                added = [e['item'] for e in events if e['type'] == 'response.output_item.added']
                                self.assertEqual([i['name'] for i in added if i['type'] == 'function_call'], names)
                                body = events[-1]['response']
                            else:
                                body = reply.json()
                            calls = [i['name'] for i in body['output'] if i['type'] == 'function_call']
                            self.assertEqual(calls, names)
                            self.assertEqual(body['output'][-1]['content'][0]['text'], 'tail')
                            self.assertEqual(body['usage']['output_tokens'], len(pieces))

                            chat_tools = [{'type': 'function', 'function': {'name': t['name']}} for t in tools]
                            reply = await client.post('/v1/chat/completions', json={
                                'messages': [{'role': 'user', 'content': 'Hi'}], 'tools': chat_tools,
                                'parallel_tool_calls': parallel, 'stream': stream})
                            self.assertEqual(reply.status_code, 200)
                            if stream:
                                choices = [json.loads(line[6:])['choices'][0] for line in reply.text.splitlines()
                                           if line.startswith('data: {')]
                                calls = [call for choice in choices for call in choice['delta'].get('tool_calls', [])]
                                self.assertEqual(choices[-1]['finish_reason'], 'tool_calls')
                                for i in range(len(names)):
                                    args = ''.join(c['function']['arguments'] for c in calls if c['index'] == i)
                                    self.assertEqual(args, '{}')
                                calls = [call for call in calls if 'id' in call]
                                self.assertEqual([call['index'] for call in calls], list(range(len(names))))
                            else:
                                choice = reply.json()['choices'][0]
                                calls = choice['message']['tool_calls']
                                self.assertEqual(choice['finish_reason'], 'tool_calls')
                                self.assertEqual(choice['message']['content'], 'tail')
                            self.assertEqual([call['function']['name'] for call in calls], names)

    def test_sampling_defaults_overrides_and_tool_choice(self):
        state = SimpleNamespace(sampling={"temperature": 0.7, "top_p": 0.9})
        with patch.object(gen, "serving", return_value=state):
            for fields, expected in (({}, (0.7, 0.9, "auto")),
                                     ({"temperature": 0.0, "tool_choice": "none"}, (0.0, 0.9, "none"))):
                req = ResponsesRequest(input="Hi", **fields)
                out = responses._response_obj("id", 0, "local", req, [], None, "completed", None)
                self.assertEqual((out["temperature"], out["top_p"], out["tool_choice"]), expected)

    async def test_plain_and_streaming_usage_counts_generated_ids(self):
        pieces = {1: b"<think>", 2: b"</think>", 3: b"work", 4: b"answer", 5: b" ",
                  6: b" <thi", 7: b"nk>w", 8: b"ork</th", 9: b"ink>", 10: b"w", 11: b"ork",
                  12: b"\xef", 13: b"\xbf", 14: b"\xbd", 15: b"!", 99: b"EOS"}
        channels = {20: "thinking", 21: "text", 22: "end", 23: "role"}
        cases = [
            ([1], [3, 2, 4, 99], None, "stop", 1),
            ([4], [5, 1, 10, 11, 2, 4], None, "stop", 2),
            ([4], [6, 7, 8, 9, 4], None, "stop", 2),
            ([1], [12, 13, 14, 2, 4], None, "stop", 3),
            ([4], [4, 1, 3, 2], None, "stop", 0),
            ([4], [1, 2, 4], None, "stop", 0),
            ([1], [10, 11], None, "length", 2),
            ([4], [23, 20, 10, 11, 22, 21, 4, 20, 15, 99], channels, "stop", 3),
        ]

        def decode(ids):
            return b"".join(pieces[i] for i in ids).decode(errors="replace")

        async def stream(request):
            for token in request.out:
                yield token

        engine = SimpleNamespace(engine=SimpleNamespace(stop_token_ids={99}), stream=stream)
        model = SimpleNamespace()
        server = SimpleNamespace(model=model, engine=engine, tokenizer=SimpleNamespace(decode=decode),
                                 think_open_id=1, think_close_id=2, model_name="local", sampling={},
                                 aliases={"local": Alias(1, 128)}, default_max_tokens=32)
        transport = httpx.ASGITransport(app=api.app)
        with patch.object(state, "_STATE", server):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for prompt, output, channel_map, reason, expected in cases:
                    model.chat_channels = channel_map
                    def submit(ids, params, **kwargs):
                        return Request(ids, params, out=output, finish_reason=reason)

                    engine.submit = submit
                    status = "incomplete" if reason == "length" else "completed"
                    with self.subTest(output=output), patch.object(gen, "prompt_with_images", return_value=(prompt, None)):
                        for streamed in (False, True):
                            reply = await client.post("/v1/responses", json={"input": "Hi", "stream": streamed})
                            self.assertEqual(reply.status_code, 200)
                            if streamed:
                                final = json.loads(reply.text.strip().splitlines()[-1].removeprefix("data: "))
                                self.assertEqual(final["type"], f"response.{status}")
                                body = final["response"]
                            else:
                                body = reply.json()
                            self.assertEqual(body["status"], status)
                            self.assertEqual(body["incomplete_details"],
                                             {"reason": "max_output_tokens"} if reason == "length" else None)
                            usage = body["usage"]
                            self.assertEqual(usage["output_tokens_details"]["reasoning_tokens"], expected)
                            self.assertEqual(usage["output_tokens"], len(output))
                            self.assertEqual(usage["total_tokens"], len(prompt) + len(output))
                            if channel_map:
                                items = [(item["type"], item["content"][0]["text"]) for item in body["output"]]
                                self.assertEqual(items, [("reasoning", "work"), ("message", "answer"),
                                                         ("reasoning", "!")])
