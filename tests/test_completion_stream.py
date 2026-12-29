# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from snowllm.engine.async_engine import AsyncEngine
from snowllm.engine.request import Request, SamplingParams
from snowllm.execution import ExecutionScheduler
from snowllm.serve import api, generation as gen
from snowllm.serve.state import Alias

from _serving import registered_model

TEST_TAGS = ('hip_shim', 'unit')


class CompletionStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_joint_replay_streams_the_completed_prefix_before_next_step_finishes(self):
        for joint, waiting in ((True, False), (False, False), (True, True)):
            with self.subTest(joint=joint, waiting=waiting):
                scheduler = ExecutionScheduler()
                scheduler.waiting = int(waiting)
                native = SimpleNamespace(runner=SimpleNamespace(model=object()), waiting=[], running=[],
                                         spec=SimpleNamespace(joint_replays=0))
                api = AsyncEngine(native, scheduler=scheduler)
                native.add = lambda prompt, params, **kwargs: Request(prompt, params)
                req = api.submit([0], SamplingParams(max_new_tokens=4))
                consumed = threading.Event()

                def step():
                    if native.waiting:
                        native.running.append(native.waiting.pop())
                        req.out.extend([1, 2])
                        native.spec.joint_replays += int(joint)
                    else:
                        req.out.append(3)
                        if not consumed.wait(3):
                            raise RuntimeError('first prefix was not delivered')
                        req.out.append(4)
                        req.done = True
                        native.running.clear()

                native.step = step
                try:
                    with patch.object(api, 'call', wraps=api.call) as calls:
                        api.start()
                        stream = api.stream(req)
                        self.assertEqual([await anext(stream), await anext(stream)], [1, 2])
                        consumed.set()
                        self.assertEqual([token async for token in stream], [3, 4])
                        self.assertEqual(calls.call_count, 1 if joint and not waiting else 2)
                        self.assertEqual(api.context.steps, 2)
                finally:
                    consumed.set()
                    await api.close()
                    await scheduler.close()

    async def test_server_cancellation_is_reported_by_all_generation_routes(self):
        scheduler = ExecutionScheduler()
        self.addAsyncCleanup(scheduler.close)
        chat = {'messages': [{'role': 'user', 'content': 'Hi'}]}
        routes = [('responses', {'input': 'Hi'}), ('messages', {**chat, 'model': 'local', 'max_tokens': 8}),
                  ('chat/completions', chat), ('completions', {'prompt': 'Hi'})]
        requests = []

        def cancel():
            engine.cancel_all()
            engine._apply()

        def add(prompt, params, **kwargs):
            request = Request(prompt, params)
            requests.append(request)
            asyncio.get_running_loop().call_soon(cancel)
            return request

        tokenizer = SimpleNamespace(encode=lambda _: [1], decode=lambda _: '')
        server = SimpleNamespace(model_name='local', model=None, aliases={'local': Alias(1, 128)},
                                 default_max_tokens=8, tokenizer=tokenizer, sampling={},
                                 think_open_id=None, think_close_id=None)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
            with registered_model(server), patch.object(gen, 'prompt_with_images', return_value=([1], None)):
                for route, body in routes:
                    for stream in (False, True):
                        with self.subTest(route=route, stream=stream):
                            native = SimpleNamespace(add=add, waiting=[], running=[], stop_token_ids=(),
                                                     runner=SimpleNamespace(model=object()))
                            engine = AsyncEngine(native, scheduler=scheduler)
                            server.engine = engine
                            try:
                                reply = await client.post('/v1/' + route, json={**body, 'stream': stream})
                            finally:
                                await engine.close()
                            self.assertEqual((requests[-1].finish_reason, requests[-1].out), ('abort', []))
                            if not stream:
                                self.assertEqual(reply.status_code, 503)
                                self.assertIn('cancelled', reply.text)
                                continue
                            self.assertEqual(reply.status_code, 200)
                            self.assertNotIn('[DONE]', reply.text)
                            frames = [json.loads(line[6:]) for line in reply.text.splitlines() if line.startswith('data: ')]
                            terminal = frames[-1]
                            if route == 'responses':
                                self.assertEqual(terminal['type'], 'response.failed')
                                terminal = terminal['response']
                                self.assertEqual(terminal['status'], 'failed')
                            elif route == 'messages':
                                self.assertEqual(terminal['type'], 'error')
                            self.assertIn('cancelled', terminal['error']['message'])

    async def test_malformed_chat_image_returns_client_error(self):
        state = SimpleNamespace(processor=None, limit_mm_per_prompt=1)
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            with registered_model(state):
                for image in ({}, {'image_url': 'url'}, {'image_url': {}},
                              {'image_url': {'url': 1}}, {'image_url': {'url': ''}}):
                    with self.subTest(image=image):
                        response = await client.post('/v1/chat/completions', json={'messages': [
                            {'role': 'user', 'content': [{'type': 'image_url', **image}]}]})
                        self.assertEqual(response.status_code, 400)
                        self.assertIn('image_url.url', response.json()['detail'])

    async def test_partial_output_followed_by_engine_failure(self):
        state = SimpleNamespace(model_name='local', aliases={'local': Alias(1, 128)},
                                default_max_tokens=None, tokenizer=SimpleNamespace(encode=lambda _: [1]))

        async def generate(*args, **kwargs):
            yield gen.ContentDelta('partial')
            if raises:
                raise RuntimeError('injected failure')
            yield gen.Finish(Request([1], SamplingParams(), out=[2]), 'error')

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                     base_url='http://test') as client:
            with registered_model(state), \
                 patch.object(gen, 'generate', generate), patch.object(gen, 'thinking_open', return_value=False), \
                 patch.object(gen, 'prompt_with_images', return_value=([1], None)):
                for route, data in (('completions', {'prompt': 'Hi'}),
                                    ('chat/completions', {'messages': [{'role': 'user', 'content': 'Hi'}]})):
                    for raises in (False, True):
                        with self.subTest(route=route, raises=raises), self.assertLogs(api.log, level='ERROR'):
                            response = await client.post('/v1/' + route, json={**data, 'model': 'local',
                                'stream': True, 'stream_options': {'include_usage': True}})
                            frames = [line.removeprefix('data: ') for line in response.text.splitlines() if line]
                            self.assertEqual(response.status_code, 200)
                            self.assertNotIn('[DONE]', frames)
                            chunks = list(map(json.loads, frames))
                            choice = chunks[-2]['choices'][0]
                            partial = choice['text'] if route == 'completions' else choice['delta']['content']
                            self.assertEqual(partial, 'partial')
                            self.assertEqual(chunks[-1]['error']['type'], 'server_error')
                            self.assertTrue(all(c['choices'][0]['finish_reason'] is None for c in chunks[:-1]))
