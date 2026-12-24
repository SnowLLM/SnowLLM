# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
import httpx
from jinja2 import Environment

from snowllm.serve import api, generation as gen
from snowllm.serve.protocol import ChatRequest, MessagesRequest, ResponsesRequest
from snowllm.serve.state import Alias
from snowllm.serve.thinking import thinking_capabilities

TEST_TAGS = ('hip_shim', 'unit')


DISABLED = [
    {"enable_thinking": False}, {"thinking": False}, {"thinking": {"type": "disabled"}},
    {"reasoning_effort": "none"}, {"reasoning_effort": " NONE "},
    {"chat_template_kwargs": {"enable_thinking": False}},
    {"chat_template_kwargs": {"thinking": False}},
    {"chat_template_kwargs": {"thinking": {"type": "disabled"}}},
    {"chat_template_kwargs": {"enable_thinking": 0}},
    {"chat_template_kwargs": {"thinking": "off"}},
    {"chat_template_kwargs": {"reasoning_effort": "none"}},
    {"enable_thinking": True, "thinking": False},
    {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}},
]


def state(required=True):
    return SimpleNamespace(model_name="LFM2.5-8B-A1B", created=0,
        aliases={"LFM2.5-8B-A1B": Alias(1, 8192)},
        model=SimpleNamespace(thinking_required=required),
        tokenizer=SimpleNamespace(thinking_controls={"switch": True, "levels": ["none", "high"]}))


class ThinkingControlsTests(unittest.TestCase):
    def test_gemma4_level_alias_uses_binary_switch_and_rejects_unknown_efforts(self):
        gemma = state(False)
        gemma.model.config = {"model_type": "gemma4"}
        with patch.object(gen, "serving", return_value=gemma):
            for value, enabled in (("NONE", False), (" minimal ", True), ("low", True), ("HIGH", True)):
                for req in (ChatRequest(messages=[], thinking_level=value),
                            ChatRequest(messages=[], chat_template_kwargs={"thinking_level": value}),
                            ResponsesRequest(input="Hello", thinking_level=value),
                            ResponsesRequest(input="Hello", reasoning={"effort": value})):
                    self.assertIs(gen.template_options(req)["enable_thinking"], enabled)
            for req in (ChatRequest(messages=[], thinking_level="nonsense"),
                        ResponsesRequest(input="Hello", reasoning={"effort": 42}),
                        ChatRequest(messages=[], thinking_level="high", reasoning_effort="none")):
                with self.assertRaises(HTTPException) as error:
                    gen.template_options(req)
                self.assertEqual(error.exception.status_code, 400)

        self.assertEqual(ChatRequest(messages=[], thinking_level="high").template_kwargs(), {})
        native = {"thinking_level": "high"}
        self.assertEqual(ChatRequest(messages=[], chat_template_kwargs=native).template_kwargs(), native)

    def test_template_receives_boolean_thinking_switch(self):
        for value, enabled in (({"type": "adaptive"}, True), ({"type": "enabled"}, True),
                               ({"type": "disabled"}, False), ("off", False), (0, False)):
            fields = {"thinking": value}
            for req in (ChatRequest(messages=[], **fields),
                        ChatRequest(messages=[], chat_template_kwargs=fields),
                        ResponsesRequest(input="Hi", chat_template_kwargs=fields)):
                with self.subTest(value=value, request=type(req).__name__):
                    options = req.template_kwargs()
                    self.assertIs(options["thinking"], enabled)
                    self.assertIs(options["enable_thinking"], enabled)
        options = ResponsesRequest(input="Hi", reasoning={"effort": " NONE "}).template_kwargs()
        self.assertIs(options["enable_thinking"], False)
        self.assertEqual(options["reasoning_effort"], "none")

    def test_effort_levels_declared_on_a_normalized_template_variable(self):
        source = """
        {% if enable_thinking %}
          {%- set effort = reasoning_effort | default('xhigh') -%}
          {%- if effort == 'high' %}{% set effort = 'xhigh' %}{% endif -%}
          {%- if effort in ('xhigh', 'medium', 'low') %}{{ effort }}{% endif -%}
        {% else %}off{% endif %}
        """
        template = Environment().from_string(source)
        tokenizer = SimpleNamespace(get_chat_template=lambda: source,
            apply_chat_template=lambda messages, **kwargs: template.render(**kwargs))
        capabilities = thinking_capabilities(tokenizer)
        self.assertTrue(capabilities["switch"])
        self.assertEqual(capabilities["levels"], ["xhigh", "medium", "low"])

    def test_effort_map_in_template_with_generation_blocks(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        source = """
        {% set levels = {'none': 0.0, 'medium': 0.7, 'xhigh': 0.99, 'max': 0.99} %}
        {% set effort = reasoning_effort if reasoning_effort is defined else 0.9 %}
        {% if effort is string %}{% set key = effort | trim %}
        {% if key not in levels %}{{ raise_exception('unknown effort') }}{% endif %}
        {% generation %}{{ levels[key] }}{% endgeneration %}{% endif %}
        """
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel()),
                                            chat_template=source)
        self.assertEqual(thinking_capabilities(tokenizer)["levels"], ["none", "medium", "xhigh", "max"])

    def test_required_model_capabilities_override_template_switch(self):
        tok = state().tokenizer
        required = thinking_capabilities(tok, required=True)
        self.assertTrue(required["required"])
        self.assertFalse(required["switch"])
        self.assertEqual(required["levels"], [])
        self.assertTrue(thinking_capabilities(tok)["switch"])

    def test_chat_disable_spellings_and_conflicts_are_rejected(self):
        for required in (True, False):
            with patch.object(gen, "serving", return_value=state(required)):
                for fields in DISABLED:
                    with self.subTest(required=required, fields=fields):
                        req = ChatRequest(messages=[{"role": "user", "content": "Hi"}], **fields)
                        if required:
                            with self.assertRaises(HTTPException) as error:
                                gen.check_unsupported(req)
                            self.assertEqual(error.exception.status_code, 400)
                            self.assertIn("requires thinking", error.exception.detail)
                        else:
                            gen.check_unsupported(req)

    def test_enabled_default_and_history_controls_are_allowed(self):
        for fields in ({}, {"enable_thinking": None}, {"reasoning_effort": None},
                       {"enable_thinking": True}, {"thinking": {"type": "enabled"}},
                       {"thinking": {"type": "adaptive"}}, {"preserve_thinking": False},
                       {"chat_template_kwargs": {"preserve_thinking": False}}):
            with self.subTest(fields=fields), patch.object(gen, "serving", return_value=state()):
                gen.check_unsupported(ChatRequest(messages=[{"role": "user", "content": "Hi"}], **fields))

    def test_responses_and_messages_disabling_are_rejected(self):
        requests = [ResponsesRequest(input="Hi", reasoning={"effort": "none"}),
                    ResponsesRequest(input="Hi", chat_template_kwargs={"thinking": False}),
                    MessagesRequest(model="local", max_tokens=8, thinking={"type": "disabled"},
                                    messages=[{"role": "user", "content": "Hi"}])]
        with patch.object(gen, "serving", return_value=state()):
            for req in requests:
                with self.subTest(request=type(req).__name__), self.assertRaises(HTTPException):
                    gen.check_unsupported(req)


class ThinkingHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_listed_image_support_requires_processor_and_prompt_allowance(self):
        st = state()
        with patch.object(api, "serving", return_value=st):
            for processor, limit, expected in ((None, 4, ["text"]), (object(), 0, ["text"]),
                                               (object(), 1, ["text", "image"])):
                with self.subTest(limit=limit, has_processor=processor is not None):
                    st.processor, st.limit_mm_per_prompt = processor, limit
                    model, = (await api.models())["data"]
                    self.assertEqual(model["input_modalities"], expected)

    async def test_all_protocols_reject_before_prompt_or_streaming_starts(self):
        calls = [("/v1/chat/completions", dict(messages=[{"role": "user", "content": "Hi"}], **fields))
                 for fields in DISABLED]
        calls += [("/v1/responses", {"input": "Hi", "reasoning": {"effort": "none"}}),
                  ("/v1/responses", {"input": "Hi", "chat_template_kwargs": {"enable_thinking": False}}),
                  ("/v1/messages", {"model": "LFM2.5-8B-A1B", "max_tokens": 8,
                   "messages": [{"role": "user", "content": "Hi"}], "thinking": {"type": "disabled"}}),
                  ("/v1/messages/count_tokens", {"model": "LFM2.5-8B-A1B",
                   "messages": [{"role": "user", "content": "Hi"}], "thinking": {"type": "disabled"}})]
        prompt = Mock(side_effect=AssertionError("rejected requests must not build a prompt"))
        with patch.object(gen, "serving", return_value=state()), \
                patch.object(api, "serving", return_value=state()), \
                patch.object(gen, "prompt_with_images", prompt):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
                for path, body in calls:
                    for stream in (False, True):
                        with self.subTest(path=path, body=body, stream=stream):
                            r = await http.post(path, json={**body, "stream": stream})
                            self.assertEqual(r.status_code, 400, r.text)
                            self.assertIn("requires thinking", r.text)
                            self.assertNotIn("text/event-stream", r.headers["content-type"])
                r = await http.get("/v1/models")
                self.assertTrue(r.json()["data"][0]["thinking"]["required"])
                self.assertFalse(r.json()["data"][0]["thinking"]["switch"])
        prompt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
