# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from snowllm.checkpoint.loader import sampling_defaults
from snowllm.serve import generation
from snowllm.serve.protocol import CompletionRequest


class SamplingDefaultsTests(unittest.TestCase):
    def test_explicit_greedy_checkpoint_and_request_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, expected in ((False, 0.0), (True, 0.7), (None, 0.7)):
                config = {"temperature": 0.7, "top_k": 12}
                if mode is not None:
                    config["do_sample"] = mode
                (root / "generation_config.json").write_text(json.dumps(config))
                state = SimpleNamespace(sampling=sampling_defaults(root))
                with self.subTest(mode=mode), patch.object(generation, "serving", return_value=state):
                    default = generation.params(CompletionRequest(prompt="Hi"), 8)
                    override = generation.params(CompletionRequest(prompt="Hi", temperature=0.4), 8)
                    self.assertEqual((default.temperature, default.top_k), (expected, 12))
                    self.assertEqual(override.temperature, 0.4)
