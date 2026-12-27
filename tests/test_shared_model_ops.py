# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from _tensor_reference import normal_factory
from snowllm import ops, tensor as st

TEST_TAGS = ('gpu', 'unit', 'numerical')


class SharedModelOpsTests(unittest.TestCase):
    def test_vision_frequencies_fill_the_reserved_table(self):
        for theta, dim in ((100., 36), (10000., 32), (10000., 64)):
            expected = theta ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
            buf = st.empty(dim // 2, dtype=st.float32)
            self.assertIs(ops.direct_inv_freq(theta, dim, out=buf), buf)
            np.testing.assert_array_equal(buf.numpy(), expected)
            np.testing.assert_array_equal(ops.direct_inv_freq(theta, dim).numpy(), expected)
            self.assertEqual(ops.direct_inv_freq(theta, dim, device="meta").shape, buf.shape)

    def test_index_copy_replay_keeps_unselected_embeddings(self):
        randn = normal_factory(31)
        values = randn(3, 896, device="cuda", dtype=st.bfloat16)
        indices = st.tensor([4, 0, 6], device="cuda")
        for dtype in (st.bfloat16, st.float32):
            original = randn(8, 896, device="cuda", dtype=dtype)
            output = original.clone()
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph):
                ops.index_copy(output, 0, indices, values)
            values.neg_()
            graph.replay()
            expected = original.cpu().numpy()
            expected[[4, 0, 6]] = values.cpu().numpy()
            np.testing.assert_array_equal(output.cpu().numpy(), expected)

    def test_vision_rope_with_class_token(self):
        positions = (np.indices((4, 6))[::-1].reshape(2, 24).T + 1).copy()
        inv = np.power(10000., -np.arange(0, 32, 2, dtype=np.float32) / 32)
        angles = (positions.astype(np.float32)[:, :, None] * inv).reshape(24, 32)
        angles = np.pad(np.tile(angles, (1, 2)), ((1, 0), (0, 0)))
        cos, sin = ops.vision_rope_table(st.from_numpy(positions), st.from_numpy(inv), cls_token=True)
        np.testing.assert_array_equal(cos.numpy(), np.cos(angles))
        np.testing.assert_array_equal(sin.numpy(), np.sin(angles))


if __name__ == "__main__":
    unittest.main()
