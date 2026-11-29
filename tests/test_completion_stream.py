# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from snowllm.engine.request import Request, SamplingParams
from snowllm.serve import api, generation as gen
from snowllm.serve.state import Alias


class CompletionStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_chat_image_returns_client_error(self):
        state = SimpleNamespace(processor=None, limit_mm_per_prompt=1)
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            with patch.object(gen, 'serving', return_value=state):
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
            with patch.object(api, 'serving', return_value=state), patch.object(gen, 'serving', return_value=state), \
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
