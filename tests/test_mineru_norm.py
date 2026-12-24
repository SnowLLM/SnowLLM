# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TEST_TAGS = ('gpu', 'unit', 'numerical')


class MinerUNormTests(unittest.TestCase):
    def test_qwen2_vl_layer_norm_order(self):
        import torch

        torch.manual_seed(173)
        with torch.inference_mode():
            check_layer_norms()

    def test_rounded_rmsnorm(self):
        check_rounded_rmsnorm()


def check_layer_norms():
    import torch
    from snowllm import ops
    from snowllm.models.mineru.qwen2_vl import Layer, Qwen2VLForConditionalGeneration

    def identity(ctx, x, out):
        out.copy_(x)

    x = torch.randn(3, 896, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(5, 896, dtype=x.dtype, device=x.device)
    layers = [Layer(identity, identity, weights[i], weights[i + 1]) for i in (0, 2)]
    model = SimpleNamespace(layers=layers, norm=weights[-1], inv_freq=None,
                            embed_tokens=lambda ids, out: out.copy_(x))
    ctx = SimpleNamespace(batch=SimpleNamespace(input_ids=None, embeds=None, positions=None),
                          residual=torch.empty_like(x), x=torch.empty_like(x), blk=torch.empty_like(x),
                          eps=1e-6, cos=None, sin=None, open=lambda: None, close=lambda: None)
    with patch.object(ops, "rope_cos_sin"):
        actual = Qwen2VLForConditionalGeneration.forward(model, ctx)
    expected = torch.empty_like(x)
    for weight in weights[:-1]:
        ops.rmsnorm_rows(x, weight, expected, ctx.eps, round_before_weight=True)
        x.add_(expected)
    ops.rmsnorm_rows(x, weights[-1], expected, ctx.eps, round_before_weight=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def check_rounded_rmsnorm():
    import torch
    from snowllm import ops
    from snowllm.ops.trace import dummy_run

    torch.manual_seed(173)
    with torch.inference_mode():
        for rows in (1, 2, 8, 32, 128, 512):
            for stride in (896, 1024):
                gamma = torch.randn(896, dtype=torch.bfloat16, device="cuda") * 2
                value = torch.randn(rows, stride, dtype=gamma.dtype, device="cuda")[
                    :, :896
                ]
                expected = torch.empty(
                    rows, 896, dtype=value.dtype, device=value.device
                )
                actual = torch.empty_like(expected)
                for scale in (1e-20, 1.0, 64.0, 1e20):
                    value.copy_(torch.randn_like(value) * scale)
                    ops.dsv4_rmsnorm(value, None, expected, 1e-5)
                    torch.mul(expected, gamma, out=expected)
                    with patch(
                        "torch.mul",
                        side_effect=AssertionError(
                            "normalization must fuse the multiply"
                        ),
                    ):
                        ops.rmsnorm_rows(
                            value, gamma, actual, 1e-5, round_before_weight=True
                        )
                    assert torch.equal(
                        actual.view(torch.int16), expected.view(torch.int16)
                    )
                value.normal_()
                ops.dsv4_rmsnorm(value, None, expected, 1e-5)
                torch.mul(expected, gamma, out=expected)
                copied = value.clone()
                ops.rmsnorm_rows(copied, gamma, copied, 1e-5, round_before_weight=True)
                assert torch.equal(copied.view(torch.int16), expected.view(torch.int16))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    ops.rmsnorm_rows(
                        value, gamma, actual, 1e-5, round_before_weight=True
                    )
                value.normal_()
                ops.dsv4_rmsnorm(value, None, expected, 1e-5)
                torch.mul(expected, gamma, out=expected)
                graph.replay()
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                actual.fill_(7)
                with dummy_run():
                    ops.rmsnorm_rows(
                        value, gamma, actual, 1e-5, round_before_weight=True
                    )
                torch.cuda.synchronize()
                assert bool((actual == 7).all()), "planning must not launch the kernel"
        print(
            "PASS: fused rounded RMSNorm is bitexact across rows, strides, aliases and graph replay",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
