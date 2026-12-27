# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from snowllm import tensor as st
from snowllm.models.minicpmv.processing import canvas_positions, nearest_position_ids, processor
from snowllm.models.multimodal import mrope_positions

TEST_TAGS = ('hip_shim', 'unit')


class ImageProcessorTests(unittest.TestCase):
    def test_qwen_positions_across_two_grids(self):
        marker = 17
        ids = [5] + [marker] * 6 + [8] + [marker] * 2 + [4]
        grids = st.tensor([[1, 4, 6], [1, 2, 4]])
        pos, delta = mrope_positions(ids, grids, marker, 2)
        self.assertEqual(pos.dtype, st.int64)
        self.assertEqual(pos.tolist(), [[0, 1, 1, 1, 1, 1, 1, 4, 5, 5, 7],
                                         [0, 1, 1, 1, 2, 2, 2, 4, 5, 5, 7],
                                         [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7]])
        self.assertEqual(delta, -3)

    def test_minicpm_nearest_positions(self):
        ids = nearest_position_ids([(2, 2), (1, 3), (4, 1)], side=4)
        self.assertEqual(ids.dtype, st.int32)
        self.assertEqual(ids.tolist(), [0, 2, 8, 10, 0, 1, 2, 0, 4, 8, 12])

    def test_minicpm_detail_tiles_and_newline(self):
        config = dict(image_start_id=1, image_end_id=2, slice_start_id=3,
                      slice_end_id=4, newline_id=5)
        crop = [3, 9, 9, 9, 9, 4]
        prompt = [7, 8, 1] + [9] * 8 + [2] + crop * 2 + [5] + crop * 2 + [6]
        ids = np.array([prompt])
        for mode, merge in [('4x', 2), ('16x', 4)]:
            sizes = np.array([[2, 4]] + [[2, 2]] * 4) * merge
            with self.subTest(mode=mode):
                pos, delta = canvas_positions(config, dict(input_ids=ids, mm_token_type_ids=ids == 9,
                                                          target_sizes=sizes), mode)
                self.assertEqual(pos[:, 2].tolist(), [2, 1, 1])
                self.assertEqual(pos[1, 3:11].tolist(), [2] * 4 + [5] * 4)
                self.assertEqual(pos[2, 3:11].tolist(), [2, 3, 4, 5] * 2)
                self.assertEqual(pos[:, 11].tolist(), [2, 6, 6])
                self.assertEqual(pos[:, 24].tolist(), [2, 3, 6])
                self.assertEqual(pos[:, 25].tolist(), [2, 4, 2])
                self.assertEqual(pos[:, -2].tolist(), [2, 5, 5])
                self.assertEqual(pos[:, -1].tolist(), [7, 7, 7])
                self.assertEqual(delta, 8 - len(prompt))

    def test_minicpm_image_only_processor(self):
        cfg = dict(patch_size=14, scale_resolution=56, max_slice_nums=1, downsample_mode="16x")

        class Tokens(SimpleNamespace):
            def __call__(self, text, return_tensors):
                self.text = text[0]
                return {"input_ids": np.array([[1, 7, 2]])}

        tok = Tokens(convert_tokens_to_ids=lambda _: 7)
        model = processor(tok, cfg)
        enc = model(text=["<|image_pad|>"], images=[Image.new("RGB", (56, 56), "red")],
                    return_tensors="np", downsample_mode="16x")
        self.assertEqual(tok.text, "<image_id>0</image_id><image><|image_pad|></image>")
        self.assertEqual(enc["mm_token_type_ids"].tolist(), [[False, True, False]])
        self.assertEqual(enc["target_sizes"].tolist(), [[4, 4]])
        self.assertEqual(enc["pixel_values"].shape, (1, 3, 14, 224))
        np.testing.assert_array_equal(enc["pixel_values"][0, :, 0, 0], [1, -1, -1])


if __name__ == '__main__':
    unittest.main()
