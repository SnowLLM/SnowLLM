# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from snowllm.models.glm_deepseek_vision import VisionTower


class VisionBudgetTest(unittest.TestCase):
    def test_encoding_peak_and_embeddings_across_slots(self):
        for glm, merge, columns, dtype in (
            (True, 2, 12, torch.float32), (False, 3, 9, torch.bfloat16)
        ):
            with self.subTest(glm=glm):
                tower = SimpleNamespace(glm=glm, merge=merge, max_images=2, min_tokens=4,
                                        max_tokens=12, patch_size=14, out_hidden=64,
                                        _budgets={}, encode=Mock(return_value=9000))
                expected = 9000 + 3 * 24 * 64 * 2
                self.assertEqual(VisionTower.request_bytes(tower, 32, 3), expected)
                pixels, h, w, output = tower.encode.call_args.args
                self.assertEqual((h, w), (merge, columns * merge))
                self.assertEqual(pixels.shape, (h * w, 14**2 * (6 if glm else 3)))
                self.assertEqual(pixels.dtype, dtype)
                self.assertEqual(output.shape, (12, 64))
                self.assertTrue(tower.encode.call_args.kwargs['estimate'])
                self.assertEqual(VisionTower.request_bytes(tower, 32, 3), expected)
                tower.encode.assert_called_once()
                self.assertEqual(VisionTower.request_bytes(tower, 8, 1), 9000 + 7 * 64 * 2)
                self.assertEqual(VisionTower.request_bytes(tower, 4, 1), 0)
                tower.max_images = 0
                self.assertEqual(VisionTower.request_bytes(tower, 32, 3), 0)
