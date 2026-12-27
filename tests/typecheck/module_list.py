# SPDX-License-Identifier: Apache-2.0
import sys
if sys.version_info >= (3, 11):
    from typing import assert_type
else:
    from typing_extensions import assert_type

from snowllm.engine.forward_context import ForwardContext
from snowllm.models.lfm2.layers import Layer
from snowllm.models.lfm2.model import Lfm2MoeForCausalLM
from snowllm.tensor import Tensor, nn


def check_lfm2(model: Lfm2MoeForCausalLM, ctx: ForwardContext, x: Tensor,
               residual: Tensor, rope: tuple[Tensor, Tensor]) -> None:
    assert_type(model.layers, nn.ModuleList[Layer])
    for i, layer in enumerate(model.layers):
        assert_type(layer, Layer)
        assert_type(model.layers[i], Layer)
        next_norm = model.layers[i + 1].operator_norm if i + 1 < len(model.layers) else model.norm
        assert_type(next_norm, Tensor)
        assert_type(layer(ctx, x, residual, rope, next_norm), tuple[Tensor, Tensor])
    assert_type(model(ctx), Tensor)
    assert_type(model(ctx, out=x), Tensor)
