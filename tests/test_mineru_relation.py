# SPDX-License-Identifier: Apache-2.0

TEST_TAGS = ('gpu', 'unit', 'numerical')


def main():
    import numpy as np
    from snowllm import tensor as st
    from snowllm.ops.image import pointwise_64_8_f32
    from _tensor_reference import assert_close, normal_factory

    randn = normal_factory(133)
    weight = randn(8, 64, 1, 1, device='cuda') / 8
    matrix = weight.cpu().numpy().reshape(8, 64)
    for batch, height, width in ((1, 1, 1), (2, 1, 31), (3, 3, 11), (2, 7, 13), (1, 302, 302)):
        pixels = randn(batch, height, width, 64, device='cuda')
        x = pixels.permute(0, 3, 1, 2)
        for bias in (None, randn(8, device='cuda')):
            pointwise_64_8_f32(x, weight, bias)
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph):
                actual = pointwise_64_8_f32(x, weight, bias)
            pixels.mul_(0.5)
            graph.replay()
            expected = np.einsum('oc,bchw->bohw', matrix, x.cpu().numpy())
            if bias is not None:
                expected += bias.cpu().numpy()[None, :, None, None]
            assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    print('PASS 64 to 8 channel projection, tails, bias and graph replay')


if __name__ == '__main__':
    main()
