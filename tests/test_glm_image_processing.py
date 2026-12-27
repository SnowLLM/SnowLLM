# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from snowllm import snow, tensor as st
from snowllm.models.glm5_next.vision import Glm5NextVision

TEST_TAGS = ('hip_shim', 'unit', 'numerical')


class GlmImageProcessingTests(unittest.TestCase):
    def setUp(self):
        self.tower = object.__new__(Glm5NextVision)
        self.tower.patch_size = 14
        self.tower.min_tokens = 16
        self.tower.max_tokens = 128

    def test_matches_pil_processor(self):
        try:
            from transformers.models.glm5_next.image_processing_pil_glm5_next import Glm5NextImageProcessorPil
        except ImportError:
            self.skipTest("Transformers build does not include the GLM5 Next PIL reference")
        tower = self.tower
        processor = Glm5NextImageProcessorPil(min_image_tokens=tower.min_tokens, max_image_tokens=tower.max_tokens)
        random = np.random.default_rng(512)
        for w, h, channels in ((112, 112, 3), (311, 185, 4), (30, 12, 2), (1, 1, 1),
                               (448, 448, 4), (3000, 1, 3), (1, 4000, 3), (1867, 413, 3)):
            with self.subTest(size=(w, h), channels=channels):
                shape = (h, w, channels) if channels > 1 else (h, w)
                image = Image.fromarray(random.integers(0, 256, shape, dtype=np.uint8))
                # Earlier Transformers releases dropped alpha. Use an explicit white background.
                source = image
                if "A" in image.getbands():
                    white = Image.new("RGBA", image.size, "white")
                    source = Image.alpha_composite(white, image.convert("RGBA")).convert("RGB")
                ref = processor(images=source, return_tensors="np")
                grid = tower.image_grid(image)
                self.assertEqual(ref.image_grid_thw.tolist(), [[1, *grid]])
                np.testing.assert_array_equal(tower.patches(image, *grid).numpy(), ref.pixel_values)
                buf = st.empty(ref.pixel_values.shape[0] + 1, ref.pixel_values.shape[1], dtype=st.float32)
                out = buf[1:]
                with patch.object(snow, "empty", side_effect=AssertionError("unexpected patch allocation")):
                    self.assertIs(tower.patches(image, *grid, out=out), out)
                np.testing.assert_array_equal(out.numpy(), ref.pixel_values)

    def test_alpha_is_composited_before_resize(self):
        tower = self.tower
        grid = (8, 8)
        size = (112, 112)
        palette = Image.new("P", size, 1)
        palette.info["transparency"] = 1
        for im, color in ((palette, (255, 255, 255)), (Image.new("LA", size, (17, 0)), (255, 255, 255)),
                          (Image.new("RGBA", size, (0, 128, 255, 128)), (127, 191, 255))):
            with self.subTest(mode=im.mode):
                expected = tower.patches(Image.new("RGB", size, color), *grid)
                np.testing.assert_array_equal(tower.patches(im, *grid).numpy(), expected.numpy())

    def test_workspace_budget_and_grid_guard(self):
        tower = self.tower
        image = Image.new("RGB", (141, 170), (128, 32, 255))
        h, w = tower.image_grid(image)
        self.assertEqual((h, w), (14, 12))
        rgb_bytes = h * w * tower.patch_size**2 * 3
        cost = tower.preprocessing_bytes(image, w, rgb_bytes)
        self.assertEqual(cost, rgb_bytes + tower.patches(image, h, w).nbytes)
        tower.workspace = object()
        self.assertLess(tower.preprocessing_bytes(image, w, rgb_bytes), cost)
        with self.assertRaisesRegex(ValueError, "grid"):
            tower.patches(image, h + 2, w)
