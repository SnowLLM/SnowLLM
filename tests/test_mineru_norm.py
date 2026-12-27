# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TEST_TAGS = ('gpu', 'unit', 'numerical')


class MinerUNormTests(unittest.TestCase):
    def test_qwen2_vl_layer_norm_order(self):
        check_layer_norms()

    def test_rounded_rmsnorm(self):
        check_rounded_rmsnorm()


def check_layer_norms():
    from _tensor_reference import assert_close, normal_factory
    from snowllm import tensor as st
    from snowllm import ops
    from snowllm.models.mineru.qwen2_vl import Layer, Qwen2VLForConditionalGeneration

    randn = normal_factory(173)

    def identity(ctx, x, rope=None):
        return x.clone()

    x = randn(3, 896, dtype=st.bfloat16, device="cuda")
    weights = randn(5, 896, dtype=x.dtype, device=x.device)
    layers = [Layer(identity, identity, weights[i], weights[i + 1]) for i in (0, 2)]
    model = SimpleNamespace(layers=layers, norm=weights[-1], inv_freq=None,
                            embed_tokens=lambda ids: x.clone())
    ctx = SimpleNamespace(batch=SimpleNamespace(input_ids=None, embeds=None, positions=None),
                          arena=ops.Arena(), eps=1e-6, open=lambda: None, close=lambda: None)
    with patch.object(ops, "rope_cos_sin", return_value=(None, None)):
        actual = Qwen2VLForConditionalGeneration.forward(model, ctx, out=st.empty_like(x))
    expected = st.empty_like(x)
    for weight in weights[:-1]:
        ops.rmsnorm_rows(x, weight, expected, ctx.eps, round_before_weight=True)
        x.add_(expected)
    ops.rmsnorm_rows(x, weights[-1], expected, ctx.eps, round_before_weight=True)
    assert_close(actual, expected, atol=0, rtol=0)


def check_rounded_rmsnorm():
    from _tensor_reference import equal, normal_factory
    from snowllm import tensor as st
    from snowllm import ops
    from snowllm.ops.trace import dummy_run

    randn = normal_factory(173)
    for rows in (1, 2, 8, 32, 128, 512):
        for stride in (896, 1024):
            gamma = randn(896, dtype=st.bfloat16, device="cuda") * 2
            value = randn(rows, stride, dtype=gamma.dtype, device="cuda")[
                :, :896
            ]
            expected = st.empty(
                rows, 896, dtype=value.dtype, device=value.device
            )
            actual = st.empty_like(expected)
            for scale in (1e-20, 1.0, 64.0, 1e20):
                value.copy_(randn(*value.shape, dtype=value.dtype, device=value.device) * scale)
                ops.dsv4_rmsnorm(value, None, expected, 1e-5)
                st.mul(expected, gamma, out=expected)
                with patch(
                    "snowllm.tensor.mul",
                    side_effect=AssertionError(
                        "normalization must fuse the multiply"
                    ),
                ):
                    ops.rmsnorm_rows(
                        value, gamma, actual, 1e-5, round_before_weight=True
                    )
                assert equal(
                    actual.view(st.int16), expected.view(st.int16)
                )
            value.copy_(randn(*value.shape, dtype=value.dtype, device=value.device))
            ops.dsv4_rmsnorm(value, None, expected, 1e-5)
            st.mul(expected, gamma, out=expected)
            copied = value.clone()
            ops.rmsnorm_rows(copied, gamma, copied, 1e-5, round_before_weight=True)
            assert equal(copied.view(st.int16), expected.view(st.int16))
            graph = st.cuda.CUDAGraph()
            with st.cuda.graph(graph):
                ops.rmsnorm_rows(
                    value, gamma, actual, 1e-5, round_before_weight=True
                )
            value.copy_(randn(*value.shape, dtype=value.dtype, device=value.device))
            ops.dsv4_rmsnorm(value, None, expected, 1e-5)
            st.mul(expected, gamma, out=expected)
            graph.replay()
            assert equal(actual.view(st.int16), expected.view(st.int16))
            actual.fill_(7)
            with dummy_run():
                ops.rmsnorm_rows(
                    value, gamma, actual, 1e-5, round_before_weight=True
                )
            st.cuda.synchronize()
            assert (actual.cpu().numpy() == 7).all(), "planning must not launch the kernel"
    print(
        "PASS: fused rounded RMSNorm is bitexact across rows, strides, aliases and graph replay",
        flush=True,
    )


if __name__ == "__main__":
    unittest.main()
