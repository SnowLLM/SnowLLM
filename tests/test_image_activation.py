# SPDX-License-Identifier: Apache-2.0
import unittest

from snowllm import tensor as st
from _tensor_reference import assert_close

from snowllm.ops.image import activation

TEST_TAGS = ('gpu', 'unit', 'planner')


class ImageActivationTests(unittest.TestCase):
    def test_strided_channel_parameters(self):
        x = st.ones(2, 3, 2, device="cuda")
        affine = st.tensor([[1., 3.], [2., 5.], [4., 7.]], device="cuda")
        scale, shift = affine[:, 0], affine[:, 1]
        assert_close(activation(x, None, scale, shift),
                                   x * scale.view(1, 3, 1) + shift.view(1, 3, 1),
                                   rtol=0, atol=0)

    def test_shift_without_scale(self):
        shifts = st.tensor([-4., 2., 8.], device="cuda")
        for dtype in (st.float16, st.float32, st.bfloat16):
            for kind in (None, "relu"):
                with self.subTest(dtype=dtype, kind=kind):
                    x = st.arange(12, device="cuda", dtype=dtype).reshape(2, 3, 2) - 6
                    expected = x + shifts.view(1, 3, 1).to(dtype)
                    if kind == "relu":
                        expected = st.clamp_min(expected, 0)
                    assert_close(activation(x, kind, shift=shifts), expected,
                                               rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
