# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm import tensor as st
from PIL import Image

from snowllm.engine import Engine, Request, SamplingParams
from snowllm.models.gemma4.vision import Gemma4Vision, image_lookahead
from snowllm.serve.responses import _input_to_messages
from snowllm.serve.generation import _split_images

TEST_TAGS = ('hip_shim', 'unit')


class Gemma4VisionTest(unittest.TestCase):
    def test_pooled_grid(self):
        tower = object.__new__(Gemma4Vision)
        tower.patch_size = 16
        for size, expected in (((512, 512), (48, 48)), ((2400, 10), (3, 777)),
                               ((10000, 1), (3, 840)), ((1, 10000), (840, 3))):
            with self.subTest(size=size):
                self.assertEqual(tower.image_grid(Image.new("RGB", size)), expected)

    def test_responses_keeps_image_order_delimiters_and_embedding_rows(self):
        items = [
            {"type": "input_image", "image_url": "first"},
            {"type": "input_text", "text": "and"},
            {"type": "input_image", "image_url": "second"},
        ]
        messages = _input_to_messages([{"role": "user", "content": items}], None)
        by_name = {"first": Image.new("RGB", (48, 48), "red"), "second": Image.new("RGB", (96, 48), "blue")}
        with patch("snowllm.serve.generation._load_image", side_effect=lambda url, mode: by_name[url]):
            messages, images = _split_images(messages)
        self.assertEqual([part["type"] for part in messages[0]["content"]], ["image", "text", "image"])
        self.assertEqual(images, list(by_name.values()))

        tower = object.__new__(Gemma4Vision)
        tower.patch_size, tower.out_hidden, tower.max_images = 16, 2, 4
        tower.blocks = [SimpleNamespace(attn_norm=st.empty(2, dtype=st.bfloat16))]
        tower.image_grid = lambda im: (im.height // 16, im.width // 16)
        def encode(images):
            for patches, h, w, out in images:
                out.copy_(patches[0, :2])
        tower.encode_images = encode
        tokenizer = SimpleNamespace(model_max_length=16, apply_chat_template=lambda *a, **k: {"input_ids": [7, 9, 6, 9, 8]},
                                    convert_tokens_to_ids={"<|image>": 10, "<image|>": 11}.__getitem__)
        with patch("snowllm.models.gated_vision.check_vision_room"):
            result = tower.prepare_images(tokenizer, messages, images, 9)
        self.assertEqual(result["prompt"], [7, 10, 9, 11, 6, 10, 9, 9, 11, 8])
        self.assertEqual(result["embed_rows"], [2, 6, 7])
        self.assertEqual(result["embeds"].tolist(), [[1, -1], [-1, -1], [-1, -1]])

    def test_mixed_batch_chunk_boundary_and_future_keys(self):
        engine = object.__new__(Engine)
        engine.prefill_chunk, engine.cache = 5, None
        engine.runner = SimpleNamespace(prefetch_ple=False)
        r = Request(prompt=list(range(12)), params=SamplingParams(), whole_image_ranges=((3, 7), (8, 11)))
        self.assertEqual(engine._prefill_ends(r, 0), (3, 3))
        r.num_prefilled = 3
        self.assertEqual(engine._prefill_ends(r, 0), (8, 8))
        text = Request(prompt=[1, 2], params=SamplingParams())
        self.assertEqual(image_lookahead([(text, 0, 2), (r, 3, 8), (r, 8, 12)]),
                         [0, 0, 3, 2, 1, 0, 0, 2, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, "one prefill chunk"):
            image_lookahead([(r, 3, 6)])
