# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from ... import snow
from ..._capi import SnowLLMError, build_geometry
from ..head import LMHead
from ..qwen3_5 import weights as qwen

if TYPE_CHECKING:
    from snowllm import tensor as st

    from ... import ops
    from ...checkpoint.gguf.source import GGUFWeightSource
    from .. import placement
    from ..qwen3_5.model import Qwen3_5MoeForCausalLM


def validate_config(cfg: dict) -> None:
    qwen.select_geometry(cfg)
    geo = qwen.ModelGeometry.from_config(cfg)
    if geo.vocab_size != 248144:
        raise SnowLLMError(f"MiniCPM-V 4.7 35B-A3B expects 248144 tokens, got {geo.vocab_size}")
    qwen.check_geometry(cfg, replace(geo, vocab_size=build_geometry().vocab_size),
                        qwen.BAKED + qwen.BAKED_MOE)


class _Weights:
    def __init__(self, source: qwen.Weights, vocab: int) -> None:
        self.source, self.vocab = source, vocab

    def __getattr__(self, name: str) -> object:
        return getattr(self.source, name)

    def blocks(self, key: str) -> list[st.Tensor]:
        blocks = cast("GGUFWeightSource", self.source).blocks(key)
        if key != "lm_head.weight":
            return blocks
        raw, = blocks
        rows = self.source.rows(key)
        return [snow.cat((raw.reshape(rows, -1),
                           snow.zeros(self.vocab - rows, raw.numel() // rows,
                                       dtype=raw.dtype, device=raw.device))).flatten()]

    def read(self, key: str, out: st.Tensor | None = None) -> st.Tensor:
        value = self.source.read(key, out=out)
        if key == "lm_head.weight" and value.shape[0] < self.vocab:
            padded = snow.zeros(self.vocab, value.shape[1], dtype=value.dtype, device=value.device)
            padded[:value.shape[0]].copy_(value)
            return padded
        return value


class _Head(LMHead):
    def __init__(self, head: LMHead, vocab: int) -> None:
        super().__init__(head.w)
        self.valid_vocab = vocab

    def forward(self, last: st.Tensor, buf: st.Tensor | None = None, *,
                scratch: st.Tensor | None = None, arena: ops.Arena | None = None) -> st.Tensor:
        out = super().forward(last, buf, scratch=scratch, arena=arena)
        out[:, self.valid_vocab:].fill_(float("-inf"))
        return out


def load_weights(w: qwen.Weights, cfg: dict, want: range, fp8: bool = False, with_mtp: bool = False,
                 device_map: placement.DeviceMap | None = None) -> Qwen3_5MoeForCausalLM:
    if fp8:
        raise SnowLLMError("MiniCPM-V compressed-tensors FP8 is not supported; use BF16 or GGUF")
    vocab = cfg["vocab_size"]
    # Reuse the compiled Qwen vocabulary and mask the extra output rows before sampling.
    padded = {**cfg, "vocab_size": build_geometry().vocab_size}
    model = qwen.load_weights(cast("qwen.Weights", _Weights(w, padded["vocab_size"])), padded, want,
                              False, False, device_map)
    model.config = cfg
    model.lm_head = _Head(model.lm_head, vocab)
    model.multimodal_type = "minicpmv4_7"
    return model
