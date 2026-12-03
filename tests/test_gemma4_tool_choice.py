# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from snowllm.engine.request import Request
from snowllm.serve import api, generation as gen, state
from snowllm.serve.state import Alias


class Gemma4ToolChoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tail = ''
        self.reason = 'stop'
        self.inputs = []

        def submit(prompt, params, **kwargs):
            self.prompt = ''.join(map(chr, prompt))
            return Request(prompt, params, out=list(map(ord, self.tail)), finish_reason=self.reason)

        async def stream(request):
            for token in request.out:
                yield token

        def render(messages, kwargs, tools):
            self.inputs.append((messages, tools))
            return [ord('p')], None

        model = SimpleNamespace(config={'model_type': 'gemma4'})
        engine = SimpleNamespace(submit=submit, stream=stream, engine=SimpleNamespace(stop_token_ids=()))
        tokenizer = SimpleNamespace(encode=lambda s, **kwargs: list(map(ord, s)),
                                    decode=lambda ids, **kwargs: ''.join(map(chr, ids)),
                                    reasoning_tags=('<|channel>thought\n', '<channel|>'))
        server = SimpleNamespace(model=model, engine=engine, tokenizer=tokenizer, model_name='gemma',
                                 aliases={'gemma': Alias(1, 4096)}, default_max_tokens=64, sampling={},
                                 think_open_id=None, think_close_id=None)
        self.enterContext(patch.object(state, '_STATE', server))
        self.enterContext(patch.object(gen, 'prompt_with_images', render))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                                                     base_url='http://test'))
        self.names = ('heat', 'lookup')
        self.chat = {'messages': [{'role': 'user', 'content': 'Find Paris'}],
                     'tools': [{'type': 'function', 'function': {'name': name}} for name in self.names]}

    async def test_named_and_required_force_the_native_frame(self):
        args = 'city:<|"|>Paris<|"|>}<tool_call|>'
        for choice, suffix, start, selected in (
                ({'type': 'function', 'function': {'name': 'lookup'}}, args, 'lookup{', ['lookup']),
                ('required', 'lookup{' + args, '', list(self.names))):
            self.tail = suffix
            res = await self.client.post('/v1/chat/completions', json={**self.chat, 'tool_choice': choice})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(self.prompt, 'p<|tool_call>call:' + start)
            self.assertEqual([t['function']['name'] for t in self.inputs[-1][1]], selected)
            item = res.json()['choices'][0]
            self.assertEqual(item['finish_reason'], 'tool_calls')
            fn = item['message']['tool_calls'][0]['function']
            self.assertEqual((fn['name'], json.loads(fn['arguments'])), ('lookup', {'city': 'Paris'}))
            self.assertEqual(res.json()['usage']['prompt_tokens'], len(self.prompt))

    async def test_strict_schemas_are_rejected_for_gemma_auto(self):
        fn = {'name': 'lookup', 'strict': True}
        for path, data in (
                ('/v1/chat/completions', {**self.chat, 'tools': [{'type': 'function', 'function': fn}]}),
                ('/v1/responses', {'input': 'hi', 'tools': [{'type': 'function', **fn}]}),
                ('/v1/messages', {'messages': self.chat['messages'], 'max_tokens': 20, 'model': 'gemma',
                                  'tools': [{'input_schema': {}, **fn}]})):
            res = await self.client.post(path, json=data)
            self.assertEqual(res.status_code, 400)
            self.assertIn('strict', res.text.lower())
        self.assertFalse(self.inputs)

    async def test_auto_rejects_undeclared_native_tools(self):
        self.tail = '<|tool_call>call:missing{}<tool_call|>'
        res = await self.client.post('/v1/chat/completions', json=self.chat)
        self.assertEqual(res.status_code, 502)
        self.assertIn('allowed tools', res.json()['detail'])

    async def test_none_and_rejected_choices(self):
        self.tail = 'Paris'
        res = await self.client.post('/v1/chat/completions', json={**self.chat, 'tool_choice': 'none'})
        self.assertEqual(res.json()['choices'][0]['message'], {'role': 'assistant', 'content': 'Paris'})
        self.assertEqual((self.prompt, self.inputs[-1][1]), ('p', None))
        for options in ({'tools': [], 'tool_choice': 'required'},
                        {'tool_choice': {'type': 'function', 'function': {'name': 'missing'}}}):
            res = await self.client.post('/v1/chat/completions', json={**self.chat, **options})
            self.assertEqual(res.status_code, 400)
        for self.tail in ('ordinary text', 'other{}<tool_call|>'):
            res = await self.client.post('/v1/chat/completions', json={**self.chat, 'tool_choice': 'required'})
            self.assertEqual(res.status_code, 502)
        with self.assertLogs(api.log):
            res = await self.client.post('/v1/chat/completions', json={**self.chat, 'tool_choice': 'required',
                                                                        'stream': True})
        self.assertIn('"error"', res.text)
        self.assertNotIn('[DONE]', res.text)

    async def test_truncated_frames_keep_the_protocol_length_reason(self):
        self.reason, self.tail = 'length', 'lookup{'
        res = await self.client.post('/v1/chat/completions', json={**self.chat, 'tool_choice': 'required'})
        choice = res.json()['choices'][0]
        self.assertEqual(choice['finish_reason'], 'length')
        self.assertNotIn('tool_calls', choice['message'])
        res = await self.client.post('/v1/responses', json={'input': 'Find Paris', 'tool_choice': 'required',
                                     'tools': self.chat['tools']})
        self.assertEqual(res.json()['status'], 'incomplete')
        self.assertEqual(res.json()['incomplete_details'], {'reason': 'max_output_tokens'})
        self.assertFalse(any(item['type'] == 'function_call' for item in res.json()['output']))
        res = await self.client.post('/v1/messages', json={'model': 'gemma', 'max_tokens': 1,
            'messages': self.chat['messages'], 'tools': [{'name': name, 'input_schema': {}} for name in self.names],
            'tool_choice': {'type': 'any'}})
        self.assertEqual(res.json()['stop_reason'], 'max_tokens')
        self.assertFalse(any(item['type'] == 'tool_use' for item in res.json()['content']))

    async def test_responses_named_and_messages_any_use_the_same_parser(self):
        self.tail = 'city:<|"|>Paris<|"|>}<tool_call|>'
        tools = [{'type': 'function', 'name': name} for name in self.names]
        res = await self.client.post('/v1/responses', json={'input': 'Find Paris', 'tools': tools,
                                     'tool_choice': {'type': 'function', 'name': 'lookup'}})
        self.assertEqual(self.prompt, 'p<|tool_call>call:lookup{')
        self.assertEqual(res.json()['output'][0]['name'], 'lookup')
        self.tail = 'lookup{' + self.tail
        res = await self.client.post('/v1/messages', json={'model': 'gemma', 'max_tokens': 64,
            'messages': self.chat['messages'], 'tools': [{'name': name, 'input_schema': {}} for name in self.names],
            'tool_choice': {'type': 'any'}})
        self.assertEqual(self.prompt, 'p<|tool_call>call:')
        self.assertEqual(res.json()['stop_reason'], 'tool_use')
        self.assertEqual(res.json()['content'][0]['input'], {'city': 'Paris'})
