# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from snowllm.checkpoint.loader import sampling_defaults, sampling_profiles
from snowllm.engine.request import Request
from snowllm.serve import api, generation
from snowllm.serve.state import Alias
from snowllm.serve.protocol import CompletionRequest

from _serving import registered_model

TEST_TAGS = ('hip_shim', 'unit')


class SamplingDefaultsTests(unittest.TestCase):
    def test_explicit_greedy_checkpoint_and_request_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, expected in ((False, 0.0), (True, 0.7), (None, 0.7)):
                config = {"temperature": 0.7, "top_k": 12, "repetition_penalty": 1.05}
                if mode is not None:
                    config["do_sample"] = mode
                (root / "generation_config.json").write_text(json.dumps(config))
                state = SimpleNamespace(sampling=sampling_defaults(root))
                with self.subTest(mode=mode), patch.object(generation, "serving", return_value=state):
                    default = generation.params(CompletionRequest(prompt="Hi"), 8)
                    override = generation.params(CompletionRequest(prompt="Hi", temperature=0.4), 8)
                    self.assertEqual((default.temperature, default.top_k), (expected, 12))
                    self.assertEqual(override.temperature, 0.4)
                    self.assertEqual(default.repetition_penalty, 1.05)

    def test_lfm_gguf_fills_missing_fields_and_honors_metadata(self):
        checkpoint = Mock(arch="lfm2moe")
        metadata = {"general.name": "Feb5E04Da4910Dd56D33F0Cd03747Ff298C1E801"}
        checkpoint.get.side_effect = metadata.get
        with patch("snowllm.checkpoint.loader.is_gguf", return_value=True), \
                patch("snowllm.checkpoint.gguf.files.find_gguf"), \
                patch("snowllm.checkpoint.gguf.GGUF", return_value=checkpoint):
            expected = dict(temperature=0.2, top_k=80, repetition_penalty=1.05)
            self.assertEqual(sampling_profiles(Path(".")), (expected, {}))
            metadata["general.sampling.penalty_repeat"] = 1.0
            self.assertEqual(sampling_defaults(Path("."))["repetition_penalty"], 1.0)

    def test_general_recommendations_when_checkpoint_has_no_sampling_metadata(self):
        cases = [
            (("Qwen3.6-27B", "Qwen3.8-27B", "Qwen3.8-Flash-Next", "Qwen4-35B-A3B"),
             dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, repetition_penalty=1.0)),
            (("Qwen3.6-35B-A3B",),
             dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, repetition_penalty=1.0)),
            (("MiniCPM5-15B-A2.5B", "GLM-5.3-Flash"), dict(temperature=1.0, top_p=0.95)),
            (("MiniCPM-V-4.7-35B-A3B",), dict(temperature=1.0, top_p=0.95, top_k=20)),
            (("Gemma 4 26B-A4B IT",), dict(temperature=1.0, top_p=0.95, top_k=64)),
            (("DeepSeek-V4-Flash-0731", "DeepSeek-V4.1-Flash-1017"), dict(temperature=1.0, top_p=1.0)),
            (("Inkling-2-Mini",), dict(temperature=1.0)),
            (("LFM2.5-8B-A1B",), dict(temperature=0.2, top_k=80, repetition_penalty=1.05)),
            (("MinerU", "MinerU VLM"), dict(temperature=0.01, top_p=0.001, top_k=1)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for names, expected in cases:
                for name in names:
                    with self.subTest(name=name):
                        self.assertEqual(sampling_profiles(Path(directory), name)[0], expected)

    def test_checkpoint_overrides_only_the_fields_it_supplies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "generation_config.json").write_text('{"do_sample":false,"presence_penalty":0}')
            general, off = sampling_profiles(root, "Qwen3.6-35B-A3B")
            self.assertEqual((general["temperature"], general["presence_penalty"], general["top_k"]), (0, 0, 20))
            self.assertEqual((off["temperature"], off["presence_penalty"]), (0.7, 1.5))
            self.assertEqual(sampling_profiles(root, "custom-finetune"), (dict(temperature=0, presence_penalty=0), {}))

    def test_model_specific_recommendations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model, expected in (("Qwen3.8 Flash Next", (0.8, 20, 1.5, 1.0)),
                                    ("MiniCPM5-15B-A2.5B", (0.8, 20, 1.5, 1.0)),
                                    ("MiniCPM-V-4.7-35B-A3B", (0.95, 100, 0.0, 1.03))):
                with self.subTest(model=model):
                    _, off = sampling_profiles(root, model)
                    self.assertEqual(off, dict(temperature=0.7, top_p=expected[0], top_k=expected[1],
                                               presence_penalty=expected[2], repetition_penalty=expected[3]))
            self.assertEqual(sampling_profiles(root, "custom-finetune")[1], {})


class SamplingHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_effective_defaults_reach_engine_across_protocols(self):
        seen = []

        def submit(prompt, params, **kwargs):
            seen.append((params.temperature, params.top_p, params.top_k, params.presence_penalty))
            return Request(prompt, params, out=[3], finish_reason="stop")

        async def stream(request):
            for token in request.out:
                yield token

        tokenizer = SimpleNamespace(
            encode=lambda text: [3], decode=lambda ids: "".join({1: "<think>", 2: "</think>", 3: "ok"}[i] for i in ids),
            apply_chat_template=lambda messages, **kw: {"input_ids": [1] if kw.get("enable_thinking", True) else [1, 2]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "Qwen4-35B-A3B-FP8"
            root.mkdir()
            (root / "generation_config.json").write_text('{"temperature":0.6}')
            defaults, off = sampling_profiles(root)
        engine = SimpleNamespace(engine=SimpleNamespace(stop_token_ids=set()), submit=submit, stream=stream)
        server = SimpleNamespace(model_name="alias", model=None, engine=engine, tokenizer=tokenizer,
                                 aliases={"alias": Alias(1, 128)}, default_max_tokens=8, limit_mm_per_prompt=0,
                                 think_open_id=1, think_close_id=2, sampling=defaults, non_thinking_sampling=off)
        chat = {"messages": [{"role": "user", "content": "Hi"}]}
        standard = (0.6, 0.95, 20, 0.0)
        direct = (0.7, 0.8, 20, 1.5)
        cases = [
            ("chat/completions", {**chat, "chat_template_kwargs": {"enable_thinking": False}}, direct),
            ("responses", {"input": "Hi", "reasoning": {"effort": "none"}, "temperature": None}, direct),
            ("messages", {**chat, "model": "alias", "max_tokens": 8, "thinking": {"type": "disabled"}}, direct),
            ("chat/completions", {**chat, "thinking": False, "seed": 1, "temperature": 0,
                                  "presence_penalty": 0, "top_k": 0}, (0, 0.8, 0, 0)),
            ("chat/completions", chat, standard),
            ("completions", {"prompt": "Hi"}, standard),
        ]
        with registered_model(server):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                for path, body, expected in cases:
                    with self.subTest(path=path, body=body):
                        response = await client.post("/v1/" + path, json=body)
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(seen[-1], expected)
                        if path == "responses":
                            self.assertEqual((response.json()["temperature"], response.json()["top_p"]), expected[:2])
