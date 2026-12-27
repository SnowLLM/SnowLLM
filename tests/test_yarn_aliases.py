# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from snowllm.context import ContextCapacity
from snowllm.engine import Engine, SamplingParams
from snowllm.errors import SnowLLMError
from snowllm.serve import api, generation, state

from _serving import registered_model

TEST_TAGS = ('hip_shim', 'unit')


class YarnAliasTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        model = SimpleNamespace(config=dict(model_type='qwen3_5_moe_text', max_position_embeddings=262144))
        capacity = ContextCapacity.for_model(model, 409600)
        self.engine = Engine.__new__(Engine)
        self.engine.default_rope_factor = capacity.rope_factor
        self.engine.max_model_len = capacity.per_request
        self.engine.sampler = SimpleNamespace(stop_token_ids=())
        self.engine.runner = SimpleNamespace(context_capacity=capacity, auto_yarn=True, supports_scaled_rope=True)

    def test_explicit_names_take_precedence_and_fixed_models_keep_their_names(self):
        aliases = state.model_aliases(['model', 'model-512k=3', 'second'], self.engine)
        self.assertEqual(aliases['model-512k'], state.Alias(3., 409600))
        self.assertEqual(aliases['second-512k'], state.Alias(2., 409600))
        self.assertNotIn('model-512k-1m', aliases)
        explicit = state.model_aliases(['Model', 'Model-512K=3'], self.engine)
        self.assertEqual(explicit['Model-512K'].factor, 3.)
        self.assertNotIn('Model-512k', explicit)
        self.assertNotIn('Model-512K-1m', explicit)
        for specs in (['=2'], ['Model='], ['Model=bad'], ['Model-512K=3', 'Model-512k=4']):
            with self.assertRaises(SnowLLMError):
                state.model_aliases(specs, self.engine)
        for auto_yarn, supports_scaled_rope in ((False, True), (False, False), (True, False)):
            self.engine.runner.auto_yarn = auto_yarn
            self.engine.runner.supports_scaled_rope = supports_scaled_rope
            self.engine.default_rope_factor = 1.
            self.assertEqual(state.model_aliases(['model'], self.engine), {'model': state.Alias(1., 409600)})
        with self.assertRaises(SnowLLMError):
            state.model_aliases(['model=2'], self.engine)

    async def test_list_routes_and_responses_use_the_same_aliases(self):
        submitted = []

        def submit(prompt, params, **kwargs):
            request = self.engine.add(prompt, params, queue=False, **kwargs)
            submitted.append(request.rope_factor)
            request.out.append(2)
            request.finish_reason = 'stop'
            return request

        async def stream(request):
            for token in request.out:
                yield token

        aliases = state.model_aliases(['local'], self.engine)
        server = SimpleNamespace(model_name='local', model=None, aliases=aliases,
            engine=SimpleNamespace(engine=self.engine, submit=submit, stream=stream),
            tokenizer=SimpleNamespace(decode=lambda ids: 'ok', encode=lambda text: [1]), sampling={},
            think_open_id=None, think_close_id=None, default_max_tokens=8, created=0)
        expected = {'local': 1.5625, 'local-256k': 1., 'local-512k': 2., 'local-1m': 1_000_000 / 262144}
        with registered_model(server), patch.object(generation, 'prompt_with_images', return_value=([1], None)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
                models = (await client.get('/v1/models')).json()['data']
                self.assertEqual({r['id']: r['context_length'] for r in models}, dict.fromkeys(expected, 409600))
                for name, factor in expected.items():
                    body = dict(input='hi', model=name, max_output_tokens=409599)
                    for streaming in (False, True):
                        reply = await client.post('/v1/responses', json={**body, 'stream': streaming})
                        self.assertEqual(reply.status_code, 200, reply.text)
                        if streaming:
                            events = [json.loads(s[6:]) for s in reply.text.splitlines() if s.startswith('data: ')]
                            self.assertEqual(events[-1]['type'], 'response.completed')
                            self.assertTrue(all(e['response']['model'] == name for e in events if 'response' in e))
                        else:
                            self.assertEqual(reply.json()['model'], name)
                        self.assertEqual(submitted[-1], factor)
                    reply = await client.post('/v1/responses', json={**body, 'max_output_tokens': 409600})
                    self.assertEqual(reply.status_code, 400)
                    with self.assertRaises(SnowLLMError):
                        self.engine.add([1], SamplingParams(max_new_tokens=409600), rope_factor=factor, queue=False)
                messages = [dict(role='user', content='hi')]
                for path, body in [('messages', dict(messages=messages, max_tokens=8)),
                                   ('chat/completions', dict(messages=messages)), ('completions', dict(prompt='hi')),
                                   ('responses', dict(input='hi'))]:
                    for supplied in ('local-256K', 'local-512K', 'local-1M'):
                        reply = await client.post('/v1/' + path, json={**body, 'model': supplied})
                        self.assertEqual(reply.status_code, 200, reply.text)
                        self.assertEqual(reply.json()['model'], supplied.lower())
                        self.assertEqual(submitted[-1], expected[supplied.lower()])
                    count = len(submitted)
                    for invalid in ('local-513K', 'LOCAL-512k', 'local-1MB'):
                        reply = await client.post('/v1/' + path, json={**body, 'model': invalid, 'stream': True})
                        self.assertEqual(reply.status_code, 404, reply.text)
                        self.assertIn(invalid, reply.text)
                    self.assertEqual(len(submitted), count)
                reply = await client.post('/v1/messages/count_tokens', json={'messages': messages, 'model': 'missing'})
                self.assertEqual(reply.status_code, 404)
                self.assertEqual(reply.json()['error']['type'], 'not_found_error')
                reply = await client.post('/v1/responses', json={'input': 'hi'})
                self.assertEqual(reply.json()['model'], 'local')
                self.assertEqual(submitted[-1], expected['local'])
