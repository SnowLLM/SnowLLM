# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from snowllm import tensor as st
from snowllm.models.inkling2.processing import patches, prepare, vision_metadata

TEST_TAGS = ('hip_shim', 'unit')


class InklingVisionTest(unittest.TestCase):
    def test_alpha_and_partial_patches(self):
        image = Image.new("RGBA", (41, 20), (255, 0, 0, 0))
        image.putpixel((40, 0), (0, 255, 0, 255))
        pixels = patches(image, 1, 2, 20, 2).view(8, 3, 20, 20)
        self.assertEqual(pixels.dtype, st.bfloat16)
        values = pixels.numpy()
        np.testing.assert_array_equal(values[0, 0, 0, :9], np.array([0.6] * 8 + [0.2], st.bfloat16))
        np.testing.assert_array_equal(values[4, :, 0, 0], [-1, 1, -1])
        self.assertEqual(values[4, 0, 0, 1], np.array(-1 - 2/255, st.bfloat16))
        self.assertTrue(np.all(values[2] == values[4, 0, 0, 1]))

    def test_bilinear_inputs_follow_merged_patch_order(self):
        images = [(None, 1, 2), (None, 1, 1)]
        pos, idx, weights = vision_metadata(images, side=2, merge=2)
        self.assertEqual(pos[:5].tolist(), [[1, 1], [2, 1], [1, 2], [2, 2], [3, 1]])
        self.assertEqual(pos[8:].tolist(), [[1, 1], [2, 1], [1, 2], [2, 2]])
        self.assertEqual(idx[:, 0].tolist(), [0, 0, 2, 2])
        self.assertEqual(weights[:, 1].tolist(), [.75, .25, 0., 0.])
        self.assertEqual(idx[0, 8:].tolist(), [0, 1, 2, 3])
        self.assertEqual(weights[0, 8:].tolist(), [1., 1., 1., 1.])

    def test_interleaved_images(self):
        marker = 200054
        tok = Mock(model_max_length=64)
        tok.apply_chat_template.return_value = {"input_ids": [1, marker, 2, marker, 3]}

        def encode(pixels, rows, cols, out):
            out.copy_(pixels[::4, 0, None])

        tower = SimpleNamespace(patch_size=20, merge=2, forward=encode,
                                allocate_output=lambda n: st.empty(n, 1, dtype=st.bfloat16))
        model = SimpleNamespace(visual=tower, image_token_id=marker)
        images = [Image.new("RGB", (80, 40), "red"), Image.new("RGB", (40, 40), "blue")]
        result = prepare(model, tok, [], images)
        self.assertEqual(result["prompt"], [1, marker, marker, 2, marker, 3])
        self.assertEqual(result["embed_rows"], [1, 2, 4])
        self.assertEqual(result["embeds"].flatten().tolist(), [1, 1, -1])
        with self.assertRaisesRegex(ValueError, "placeholder"):
            prepare(model, tok, [], images[:1])
        tok.model_max_length = 6
        with self.assertRaisesRegex(ValueError, "context"):
            prepare(model, tok, [], images)


if __name__ == "__main__":
    unittest.main()
