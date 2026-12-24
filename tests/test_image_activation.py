# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from snowllm.ops.image import activation

TEST_TAGS = ('gpu', 'unit', 'planner')


class ImageActivationTests(unittest.TestCase):
    def test_strided_channel_parameters(self):
        x = torch.ones(2, 3, 2, device="cuda")
        affine = torch.tensor([[1., 3.], [2., 5.], [4., 7.]], device="cuda")
        scale, shift = affine.unbind(1)
        torch.testing.assert_close(activation(x, None, scale, shift),
                                   x * scale.view(1, 3, 1) + shift.view(1, 3, 1),
                                   rtol=0, atol=0)

    def test_shift_without_scale(self):
        shifts = torch.tensor([-4., 2., 8.], device="cuda")
        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            for kind in (None, "relu"):
                with self.subTest(dtype=dtype, kind=kind):
                    x = torch.arange(12, device="cuda", dtype=dtype).reshape(2, 3, 2) - 6
                    expected = x + shifts.view(1, 3, 1).to(dtype)
                    if kind == "relu":
                        expected = expected.relu()
                    torch.testing.assert_close(activation(x, kind, shift=shifts), expected,
                                               rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
