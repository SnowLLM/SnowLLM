# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from snowllm import tensor as st
from snowllm.tensor import nn

from .. import ops


class VocabEmbedding(nn.Module):
    def __init__(self, weight: st.Tensor, quant: int = 0) -> None:
        super().__init__()
        self.weight, self.quant = weight, quant

    def forward(self, input_ids: st.Tensor, out: st.Tensor | None = None, *,
                arena: ops.Arena | None = None) -> st.Tensor:
        gather = ops.gather_embedding_q4_k if self.quant == 4 else ops.gather_embedding
        return gather(input_ids, self.weight, out, arena=arena)
