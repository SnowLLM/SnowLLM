# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from snowllm.engine import Engine
from snowllm.engine.request import Request, SamplingParams
from snowllm.engine.sampler import Sampler
from snowllm.engine.speculative.decoder import DSparkScheduling
from snowllm.engine.speculative.mtp import MtpDecoder
from snowllm.serve import api, generation as gen
from snowllm.serve.state import Alias
from snowllm.serve.tool_constraints import ToolConstraint

from _serving import registered_model

TEST_TAGS = ('hip_shim', 'unit')


def tokenizer():
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


PARAMS = {"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "北京"]}},
          "required": ["city"], "additionalProperties": False}
LOOKUP = {"name": "lookup", "parameters": PARAMS, "strict": True}
TOOLS = [{"type": "function", "function": LOOKUP}, {"type": "function", "function": {"name": "other"}}]
CALL = '{"tool_calls":[{"name":"lookup","arguments":{"city":"Paris"}}]}'


class ToolGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()

    def compile(self, tools=TOOLS, required=True, parallel=False):
        policy = ToolConstraint(tools, required, parallel)
        policy.compile(self.tok, [self.tok.eos_token_id])
        return policy

    def draft_request(self, policy, *, enabled=True, mtp=False, budget=128):
        engine = SimpleNamespace(default_rope_factor=1., max_model_len=4096, mtp_tool_draft=enabled,
                                 _adaptive_sources=mtp, mtp_prompt_lookup=False, dflash=None)
        params = SamplingParams(constraint=policy.tokens, max_new_tokens=budget)
        return engine, Engine.add(engine, [1], params, queue=False)

    def test_draft_uses_only_committed_tokens_and_stops_at_a_choice(self):
        policy = self.compile()
        engine, req = self.draft_request(policy)
        ids = self.tok.encode(CALL)
        policy.tokens.reasoning_end = 7
        policy.tokens.matcher = Mock(wraps=policy.tokens.matcher)
        sampler = SimpleNamespace(is_stop=lambda r, t: False)
        self.assertEqual(req.tool_state.tokens(req, 5), [])
        policy.tokens.matcher.compute_ff_tokens.assert_not_called()
        Sampler.append(sampler, req, 7)
        req.drafts = [self.tok.eos_token_id] * 5
        scheduler = SimpleNamespace(scheduler=Mock())
        for remember in (False, True):
            lengths = DSparkScheduling.select_lengths(scheduler, [req], 4096, remember=remember)
            self.assertEqual(lengths, [6])
        Engine._apply_draft_overlays(engine, [req], lengths)
        policy.tokens.matcher.compute_ff_tokens.assert_called_once()
        self.assertEqual(req.drafts, ids[:5])
        self.assertEqual(req.out, [7])
        self.assertEqual(len(list(policy.tokens.masks(req.drafts))), 6)
        Sampler.append(sampler, req, ids[0])
        self.assertEqual(req.tool_state.tokens(req, 5), ids[1:6])
        self.assertEqual(policy.tokens.matcher.compute_ff_tokens.call_count, 2)
        at = CALL.index("lookup")
        for token in ids[1:at]:
            Sampler.append(sampler, req, token)
        self.assertEqual(req.tool_state.tokens(req, 5), [])
        for token in ids[at:]:
            Sampler.append(sampler, req, token)
        self.assertEqual(req.finish_reason, "stop")
        self.assertEqual(req.tool_state.tokens(req, 5), [])

    def test_constrained_mtp_respects_budget_and_draft_switch(self):
        policy = self.compile(TOOLS[:1])
        ids = self.tok.encode(CALL)
        decoder = SimpleNamespace(tool_states={})
        _, req = self.draft_request(policy, mtp=True, budget=5)
        self.assertIsNone(req.tool_state)
        req.drafts = [ids[0]]
        self.assertTrue(MtpDecoder._offer_tool_draft(decoder, req, 31))
        self.assertEqual(req.drafts, ids[:4])
        _, disabled = self.draft_request(self.compile(), enabled=False)
        self.assertIsNone(disabled.tool_draft)
        self.assertIsNone(disabled.tool_state)
        self.assertIsNotNone(disabled.params.constraint)

    def test_free_text_and_parameter_values_do_not_force_a_draft(self):
        for prefix in ('{"content":"hello', '{"tool_calls":[{"name":"other","arguments":{"x":"'):
            policy = self.compile(required=False)
            _, req = self.draft_request(policy)
            for token in self.tok.encode(prefix):
                self.assertTrue(policy.tokens.advance(token))
                req.out.append(token)
            self.assertEqual(req.tool_state.tokens(req, 5), [])

    def test_sampled_overlay_releases_only_replaced_proposals(self):
        policy = self.compile(required=False)
        engine, req = self.draft_request(policy)
        sampling = Mock()
        engine.dflash = SimpleNamespace(sampling=sampling)
        ids = self.tok.encode(CALL)
        req.drafts = [42] * 5
        Engine._apply_draft_overlays(engine, [req], 6)
        sampling.release.assert_not_called()
        self.assertEqual(req.drafts, [42] * 5)
        for token in ids[:4]:
            Sampler.append(SimpleNamespace(is_stop=lambda r, t: False), req, token)
        Engine._apply_draft_overlays(engine, [req], 6)
        sampling.release.assert_called_once_with(req)
        self.assertEqual(req.drafts, ids[4:9])

    def test_mask_rejects_unknown_name_wrong_type_and_extra_fields(self):
        policy = self.compile()
        matcher = policy.tokens.matcher
        for value in [CALL, CALL.replace("Paris", "北京"), CALL.replace("lookup", "other").replace('"Paris"', '2')]:
            ids = self.tok.encode(value)
            self.assertEqual(matcher.validate_tokens(ids), len(ids))
        for value in [CALL.replace("lookup", "invented"), CALL.replace("Paris", "London"),
                      CALL.replace('"Paris"', '2'), CALL.replace('"Paris"', '"Paris","x":0'),
                      CALL.replace('"city":"Paris"', ''), '{"tool_calls":[]}', '{"content":"no"}']:
            ids = self.tok.encode(value)
            self.assertLess(matcher.validate_tokens(ids), len(ids))
        self.assertFalse(matcher.compute_logit_bias()[self.tok.eos_token_id])

    def test_speculation_only_commits_the_accepted_prefix(self):
        cursor = self.compile().tokens
        ids = self.tok.encode(CALL)
        cursor.reasoning_end = 7
        masks = list(cursor.masks([8, 7, ids[0], self.tok.eos_token_id]))
        self.assertEqual(masks[:2], [None, None])
        self.assertEqual(len(masks), 4)
        self.assertTrue(masks[2][ids[0]] and masks[3][ids[1]])
        self.assertEqual(cursor.reasoning_end, 7)
        self.assertTrue(cursor.advance(7))
        for token in ids:
            self.assertTrue(cursor.advance(token))
        self.assertTrue(cursor.complete())

    def test_parallel_and_optional_replies(self):
        value = CALL[:-2] + ',' + CALL.split('[', 1)[1]
        policy = self.compile(required=False, parallel=True)
        for text in (value, '{"content":"hello"}'):
            ids = self.tok.encode(text)
            self.assertEqual(policy.tokens.matcher.validate_tokens(ids), len(ids))
        self.assertEqual(len(policy.parse(value)), 2)
        self.assertEqual(policy.parse('{"content":"hello"}'), ['hello'])
        ids = self.tok.encode(value)
        self.assertLess(self.compile().tokens.matcher.validate_tokens(ids), len(ids))

    def test_nested_objects_and_arrays(self):
        arg = {"type": "object", "properties": {"stops": {"type": "array", "items": PARAMS, "minItems": 1}},
               "required": ["stops"]}
        policy = self.compile([{"function": dict(LOOKUP, parameters=arg)}])
        for valid, value in [(True, '[{"city":"Paris"}]'), (False, '[]'), (False, '[{"city":"Rome"}]')]:
            ids = self.tok.encode(CALL.replace('"city":"Paris"', '"stops":' + value))
            self.assertEqual(policy.tokens.matcher.validate_tokens(ids) == len(ids), valid)

    def test_auto_streams_only_text_across_split_json_escapes(self):
        text = '🍊 "北京"\n\\'
        reply = json.dumps({"content": text}, separators=(",", ":"))
        policy = self.compile(required=False)
        deltas = [delta for char in reply for delta in policy.feed(char)]
        self.assertEqual("".join(deltas), text)
        self.assertFalse("".join(policy.finish()))
        policy = self.compile(required=False)
        for char in CALL:
            self.assertFalse(policy.feed(char))
        self.assertEqual(policy.finish()[0].name, "lookup")


class ToolChoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tok = tokenizer()
        self.tail = CALL
        self.reason = "stop"
        self.inputs = []

        def submit(prompt, params, **kwargs):
            self.params = params
            return Request(prompt, params, out=self.tok.encode(self.tail), finish_reason=self.reason)

        async def stream(request):
            for token in request.out:
                yield token

        def render(messages, kwargs, tools):
            self.inputs.append((messages, tools))
            return self.tok.encode("prompt"), None

        model = SimpleNamespace(config={"model_type": "gemma4"})
        engine = SimpleNamespace(submit=submit, stream=stream, engine=SimpleNamespace(stop_token_ids=(self.tok.eos_token_id,)))
        self.server = SimpleNamespace(model=model, engine=engine, tokenizer=self.tok, model_name="local",
                                      aliases={"local": Alias(1, 4096)}, default_max_tokens=256, sampling={},
                                      think_open_id=None, think_close_id=None)
        self.enterContext(registered_model(self.server))
        self.enterContext(patch.object(gen, "prompt_with_images", render))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                                                     base_url="http://test"))
        self.chat = {"messages": [{"role": "user", "content": "Find Paris"}], "tools": TOOLS}
        self.path = "/v1/chat/completions"

    async def test_all_models_share_named_and_required_calls(self):
        for family in ("deepseek_v4", "gemma4", "minicpm5_moe", "qwen4_moe", "inkling2_loop"):
            self.server.model.config["model_type"] = family
            for choice in ("required", {"type": "function", "function": {"name": "lookup"}}):
                res = await self.client.post(self.path, json={**self.chat, "tool_choice": choice})
                self.assertEqual(res.status_code, 200, res.text)
                self.assertIsNotNone(self.params.constraint)
                item = res.json()["choices"][0]
                self.assertEqual(item["finish_reason"], "tool_calls")
                fn = item["message"]["tool_calls"][0]["function"]
                self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("lookup", {"city": "Paris"}))
                if isinstance(choice, dict):
                    self.assertNotIn('"other"', self.inputs[-1][0][0]["content"])

    async def test_all_apis_validate_before_completion(self):
        for path, body, marker in (
                (self.path, self.chat, "tool_calls"),
                ("/v1/responses", {"input": "Paris", "tools": [dict(LOOKUP, type="function")]}, "function_call"),
                ("/v1/messages", {"model": "local", "max_tokens": 128, "messages": self.chat["messages"],
                   "tools": [{"name": "lookup", "input_schema": PARAMS, "strict": True}]}, "tool_use")):
            self.tail = CALL
            for stream in (False, True):
                res = await self.client.post(path, json={**body, "stream": stream})
                self.assertEqual(res.status_code, 200, res.text)
                self.assertIn(marker, res.text)
                if not stream:
                    self.assertIn("Paris", res.text)
            for bad in (CALL.replace('Paris', 'London'), CALL.replace('lookup', 'madeup')):
                self.tail = bad
                res = await self.client.post(path, json=body)
                self.assertEqual(res.status_code, 502, res.text)
                with self.assertLogs(level="ERROR"):
                    res = await self.client.post(path, json={**body, "stream": True})
                self.assertNotIn("response.function_call_arguments.done", res.text)
                self.assertNotIn("message_stop", res.text)
                self.assertNotIn("[DONE]", res.text)
                self.assertNotIn('madeup', res.text)
                self.assertIn('error', res.text)

    async def test_parallel_argument_streams_reassemble_by_index(self):
        values = [{"query": '雪🍊\\"}{"\n', "filter": [{"foo": [True, 3, None]}]}, {}]
        self.tail = json.dumps({"tool_calls": [{"name": "other", "arguments": v} for v in values]},
                               separators=(",", ":"))

        async def events(path, **body):
            result = await self.client.post(path, json={**body, "stream": True})
            return [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: {")]

        chat = await events(self.path, **self.chat)
        calls = [c for e in chat for c in e["choices"][0]["delta"].get("tool_calls", [])]
        heads = [c for c in calls if "id" in c]
        self.assertEqual([c["index"] for c in heads], [0, 1])
        self.assertEqual(len({c["id"] for c in heads}), 2)
        self.assertEqual(chat[-1]["choices"][0]["finish_reason"], "tool_calls")
        responses = await events("/v1/responses", input="Hi", tools=[dict(LOOKUP, type="function"),
                                                                    {"type": "function", "name": "other"}])
        self.assertEqual(responses[-1]["type"], "response.completed")
        messages = await events("/v1/messages", model="local", messages=self.chat["messages"], max_tokens=300,
                                tools=[{"name": "lookup", "strict": True, "input_schema": PARAMS},
                                       {"name": "other", "input_schema": {}}])
        self.assertEqual(messages[-2]["delta"]["stop_reason"], "tool_use")
        for i, args in enumerate(values):
            chunks = [c["function"]["arguments"] for c in calls if c["index"] == i]
            self.assertGreater(len(chunks), 2)
            self.assertEqual(chunks[0], "")
            self.assertEqual(json.loads("".join(chunks)), args)
            item = responses[-1]["response"]["output"][i]
            response_chunks = [e["delta"] for e in responses if e.get("item_id") == item["id"]
                               and e["type"] == "response.function_call_arguments.delta"]
            self.assertEqual(response_chunks, chunks[1:])
            self.assertEqual("".join(response_chunks), item["arguments"])
            self.assertEqual([e["delta"]["partial_json"] for e in messages if e.get("index") == i
                              and e["type"] == "content_block_delta"], chunks[1:])

    async def test_partial_stream_never_synthesizes_closing_braces(self):
        self.tail = CALL.split('Paris')[0] + 'Par'
        self.reason = "length"
        res = await self.client.post(self.path, json={**self.chat, "stream": True})
        chunks = [json.loads(line[6:])["choices"][0] for line in res.text.splitlines()
                  if line.startswith("data: {")]
        self.assertEqual(chunks[-1]["finish_reason"], "length")
        self.assertEqual("".join(c["function"]["arguments"] for chunk in chunks
                                 for c in chunk["delta"].get("tool_calls", [])), '{"city":"Par')
        res = await self.client.post("/v1/responses", json={"input": "Hi", "stream": True,
                                     "tools": [dict(LOOKUP, type="function")]})
        self.assertNotIn("response.function_call_arguments.done", res.text)
        last = json.loads(res.text.splitlines()[-2][6:])["response"]
        self.assertEqual(last["status"], "incomplete")
        self.assertEqual(last["output"][0]["status"], "incomplete")
        self.assertEqual(last["output"][0]["arguments"], '{"city":"Par')
        res = await self.client.post("/v1/messages", json={"model": "local", "max_tokens": 100, "stream": True,
            "messages": self.chat["messages"], "tools": [{"name": "lookup", "input_schema": PARAMS, "strict": True}]})
        self.assertIn('"stop_reason": "max_tokens"', res.text)
        self.assertNotIn('"stop_reason": "tool_use"', res.text)

    async def test_auto_native_unknown_and_strict_text(self):
        self.tail = '<|tool_call>call:missing{}<tool_call|>'
        res = await self.client.post(self.path, json={**self.chat, "tools": TOOLS[1:]})
        self.assertEqual(res.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "missing")
        self.assertIsNone(self.params.constraint)
        self.tail = '{"content":"normal reply"}'
        res = await self.client.post(self.path, json=self.chat)
        self.assertEqual(res.json()["choices"][0]["message"]["content"], "normal reply")
        self.assertIsNotNone(self.params.constraint)
        self.reason, self.tail = "length", '{"content":"partial reply'
        res = await self.client.post(self.path, json=self.chat)
        self.assertEqual(res.json()["choices"][0]["message"]["content"], "partial reply")
        self.assertEqual(res.json()["choices"][0]["finish_reason"], "length")

    async def test_auto_keeps_native_tools_unless_strict_is_requested(self):
        self.tail = "ordinary reply"
        for options in ({}, {"strict": False}):
            fn = {"name": "lookup", "parameters": PARAMS, **options}
            for path, body in (
                    (self.path, {**self.chat, "tools": [{"type": "function", "function": fn}]}),
                    ("/v1/responses", {"input": "Find Paris", "tools": [dict(fn, type="function")]}),
                    ("/v1/messages", {"model": "local", "max_tokens": 128, "messages": self.chat["messages"],
                                      "tools": [{"name": "lookup", "input_schema": PARAMS, **options}]})):
                with self.subTest(path=path, options=options):
                    res = await self.client.post(path, json=body)
                    self.assertEqual(res.status_code, 200, res.text)
                    self.assertIn(self.tail, res.text)
                    self.assertIsNone(self.params.constraint)
                    messages, tools = self.inputs[-1]
                    self.assertEqual(messages, self.chat["messages"])
                    self.assertEqual(tools[0]["function"]["name"], "lookup")

    async def test_invalid_requests_rejected_before_rendering(self):
        for options in ({"tools": [], "tool_choice": "required"},
                        {"vllm_xargs": {"no_repeat_ngram_size": 3}},
                        {"tools": [dict(TOOLS[1], strict=True)]},
                        {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
                        {"tools": [TOOLS[0], TOOLS[0]]},
                        {"tools": [{"type": "function", "function": dict(LOOKUP, strict="yes")}]},
                        *({"tools": [{"type": "function", "function": dict(LOOKUP, parameters=s)}]}
                          for s in ({"type": "string"}, {"$ref": "https://example.com/"}, {"properties": []},
                                    {"properties": {"cities": {"type": "object", "additionalProperties": True}}},
                                    {"additionalProperties": True}, {"required": ["undeclared"]}))):
            res = await self.client.post(self.path, json={**self.chat, **options})
            self.assertEqual(res.status_code, 400, res.text)
        self.assertFalse(self.inputs)

    async def test_named_and_parallel_restrictions_apply_to_the_whole_response(self):
        self.tail = CALL.replace("lookup", "other")
        named = {"type": "function", "function": {"name": "lookup"}}
        res = await self.client.post(self.path, json={**self.chat, "tool_choice": named})
        self.assertEqual(res.status_code, 502)
        self.tail = CALL[:-2] + "," + self.tail.split("[", 1)[1]
        res = await self.client.post(self.path, json={**self.chat, "parallel_tool_calls": False})
        self.assertEqual(res.status_code, 502)
        res = await self.client.post(self.path, json=self.chat)
        calls = res.json()["choices"][0]["message"]["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in calls], ["lookup", "other"])

    async def test_none_and_truncation(self):
        self.tail = "Paris"
        res = await self.client.post(self.path, json={**self.chat, "tool_choice": "none"})
        self.assertEqual(res.json()["choices"][0]["message"], {"role": "assistant", "content": "Paris"})
        self.assertIsNone(self.inputs[-1][1])
        self.reason, self.tail = "length", CALL[:-1]
        res = await self.client.post(self.path, json={**self.chat, "tool_choice": "required"})
        choice = res.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("tool_calls", choice["message"])
        res = await self.client.post("/v1/responses", json={"input": "Paris", "tools": TOOLS, "tool_choice": "required"})
        self.assertEqual(res.json()["status"], "incomplete")
        self.assertEqual(res.json()["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertFalse(any(item["type"] == "function_call" for item in res.json()["output"]))
        res = await self.client.post("/v1/messages", json={"model": "local", "max_tokens": 1,
            "messages": self.chat["messages"], "tools": [{"name": "lookup", "input_schema": PARAMS}],
            "tool_choice": {"type": "any"}})
        self.assertEqual(res.json()["stop_reason"], "max_tokens")
        self.assertFalse(any(item["type"] == "tool_use" for item in res.json()["content"]))

    async def test_required_without_strict_and_named_cross_protocol(self):
        tools = [{"type": "function", "name": name} for name in ("lookup", "other")]
        res = await self.client.post("/v1/responses", json={"input": "Find Paris", "tools": tools,
            "tool_choice": {"type": "function", "name": "lookup"}})
        self.assertEqual(res.json()["output"][0]["name"], "lookup")
        self.assertNotIn('"other"', self.inputs[-1][0][0]["content"])
        res = await self.client.post("/v1/messages", json={"model": "local", "max_tokens": 128,
            "messages": self.chat["messages"], "tools": [{"name": "lookup", "input_schema": {}}],
            "tool_choice": {"type": "any", "disable_parallel_tool_use": True}})
        self.assertEqual(res.json()["stop_reason"], "tool_use")
        self.assertEqual(res.json()["content"][0]["input"], {"city": "Paris"})
        self.assertIsNotNone(self.params.constraint)
        self.tail = "ordinary text"
        body = {**self.chat, "tool_choice": "required", "tools": TOOLS[1:]}
        res = await self.client.post(self.path, json=body)
        self.assertEqual(res.status_code, 502)
        with self.assertLogs(api.log):
            res = await self.client.post(self.path, json={**body, "stream": True})
        self.assertIn('"error"', res.text)
        self.assertNotIn("[DONE]", res.text)
