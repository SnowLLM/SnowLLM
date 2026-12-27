# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...checkpoint.gguf.dflash import DraftSource
    from ..geometry import DFlashGeometry

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import SnowLLMError
from ..geometry import pad_gemm_n
from .dflash_draft import DraftBackbone


class DSparkDraft(DraftBackbone):
    def propose(self, hidden: st.Tensor, logits: st.Tensor, anchor: st.Tensor,
                path: st.Tensor | None = None, confidence: st.Tensor | None = None) -> st.Tensor:
        b = anchor.numel()
        if not b or hidden.shape[0] % b:
            raise SnowLLMError("DSpark hidden rows do not match its proposal block")
        block = hidden.shape[0] // b
        return ops.dspark_markov(
            logits[:, :self.w["markov_w1"].shape[0]], self.w["markov_w1"], self.w["markov_w2"],
            anchor, block, pre_head=hidden, conf_weight=self.w["conf_weight"],
            conf_bias=self.w["conf_bias"], confidence=confidence, out=path)


def load_heads(src: DraftSource, geo: DFlashGeometry, weights: dict) -> None:
    if src.has("embed_tokens.weight") or src.has("lm_head.weight"):
        raise SnowLLMError("DSpark currently shares its target's embedding and output head")
    vocab = pad_gemm_n(geo.vocab_size)
    def markov(key: str) -> st.Tensor:
        raw = snow.to_device(src.dense(f"markov_head.{key}.weight"), dtype=st.bfloat16).contiguous()
        if raw.shape != (geo.vocab_size, geo.markov_rank):
            raise SnowLLMError(f"DSpark {key} has incompatible shape {tuple(raw.shape)}")
        if vocab != geo.vocab_size:
            padded = snow.zeros(vocab, geo.markov_rank, dtype=raw.dtype, device=raw.device)
            padded[:geo.vocab_size].copy_(raw)
            return padded
        return raw

    def confidence(name: str) -> st.Tensor:
        return snow.to_device(src.dense(name), dtype=st.float32).reshape(-1)

    weights["conf_weight"] = confidence("confidence_head.proj.weight")
    bias = "confidence_head.proj.bias"
    weights["conf_bias"] = confidence(bias) if src.has(bias) else None
    if weights["conf_weight"].numel() != geo.hidden + geo.markov_rank:
        raise SnowLLMError("DSpark confidence head must consume hidden and Markov features")
    # W2's unpacked source can borrow W1's slot until the shuffle is enqueued.
    weights["markov_w2"] = ops.dspark_pack_weight(markov("markov_w2"))
    weights["markov_w1"] = markov("markov_w1")
