# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from snowllm import tensor as st
from snowllm.tensor import nn

from .. import ops
from ..ops.allocation import active_arena, result_tensor


class LMHead(nn.Module):
    def __init__(self, w: st.Tensor | ops.KQuantExpertWeight, vocab: int | None = None) -> None:
        super().__init__()
        self.w, self.vocab = w, vocab
        self.scratch: st.Tensor | None = None
        self.arena: ops.Arena | None = None

    def forward(self, last: st.Tensor, buf: st.Tensor | None = None, *,
                scratch: st.Tensor | None = None, arena: ops.Arena | None = None) -> st.Tensor:
        rows = last.shape[0]
        if buf is None:
            vocab = self.vocab if self.vocab is not None else ops.geo().vocab_size
            buf = result_tensor(None, last, rows, vocab, dtype=st.float32, arena=arena)
        out = buf if rows == buf.shape[0] else buf[:rows]
        if scratch is None:
            arena = active_arena() if arena is None else arena
            if arena is not None:
                scratch = arena.workspace(ops.lm_head_scratch_bytes(rows))
            elif self.arena is not None:
                # Draft calls outside the active plan must leave retained outputs intact.
                with self.arena.frame():
                    self.arena.at = max(self.arena.at, self.arena.tail_high)
                    scratch = self.arena.workspace(ops.lm_head_scratch_bytes(rows))
                    return ops.inference_head(last, self.w, out, scratch)
            else:
                scratch = self.scratch
        return ops.inference_head(last, self.w, out, scratch)
