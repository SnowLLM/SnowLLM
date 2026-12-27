# SPDX-License-Identifier: Apache-2.0
import sys

if sys.version_info >= (3, 11):
    from typing import assert_type
else:
    from typing_extensions import assert_type

from snowllm import ops
from snowllm import tensor as st
from snowllm.engine.forward_context import ForwardContext
from snowllm.models.deepseek_v4.v41 import V41Projection
from snowllm.models.projection import Linear
from snowllm.models.qwen3_5.layers import FullAttention, GatedDeltaNet
from snowllm.models.qwen3_5.model import Qwen3_5MoeForCausalLM


def check_linear(ctx: ForwardContext, x: st.Tensor, weight: st.Tensor, raw: st.Tensor) -> None:
    dense = Linear.from_bf16(weight)
    assert_type(dense.weight, st.Tensor)
    assert_type(dense(ctx, x), st.Tensor)
    quant = Linear.from_kquant(raw, 4, 256, 256, rows=193, compact=True)
    assert_type(quant.weight, ops.KQuantProjWeight)
    assert_type(quant(None, x, dtype=st.float32), st.Tensor)
    fp8 = V41Projection.from_bf16(weight, fp8=True)
    assert_type(fp8, V41Projection)
    assert_type(fp8(ctx, x), st.Tensor)


def check_decoder(model: Qwen3_5MoeForCausalLM, ctx: ForwardContext, x: st.Tensor,
                  rope: tuple[st.Tensor, st.Tensor]) -> None:
    for layer in model.layers:
        assert_type(layer.attn, FullAttention | GatedDeltaNet)
        assert_type(layer.attn(ctx, x, rope), st.Tensor)
        assert_type(layer.mlp(ctx, x), st.Tensor)
