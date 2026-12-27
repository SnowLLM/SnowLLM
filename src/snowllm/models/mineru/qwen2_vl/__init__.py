# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from .... import ops, snow
from ...._capi import GEO_MINERU_12B, SnowLLMError, build_geometry
from ....checkpoint.reader import cast_weight
from ....engine.forward_context import with_forward_context
from ... import placement
from ...embedding import VocabEmbedding
from ...geometry import ModelGeometry
from ...head import LMHead
from ...lfm2.layers import Attention, DenseMLP, Layer
from ...projection import Linear, pack_bf16

if TYPE_CHECKING:
    from ....checkpoint.loader import WeightSource
    from ....engine.forward_context import ForwardContext


def validate_config(cfg: dict) -> None:
    ops.select_geometry(GEO_MINERU_12B)
    expected = dict(
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        vocab_size=151936,
        tie_word_embeddings=True,
        hidden_act="silu",
    )
    bad = [
        f"{k}={cfg.get(k)!r} (want {v!r})"
        for k, v in expected.items()
        if cfg.get(k) != v
    ]
    if cfg.get("quantization_config"):
        bad.append("quantized Qwen2-VL weights are not supported")
    if bad:
        raise SnowLLMError(
            "unsupported MinerU Qwen2-VL configuration: " + ", ".join(bad)
        )


class BiasedProjection(Linear[st.Tensor]):
    def __init__(self, n: int, k: int, dense: st.Tensor, bias: st.Tensor | None) -> None:
        super().__init__(n, k, dense)
        self.bias = bias

    def forward(self, ctx: ForwardContext | None, x: st.Tensor, out: st.Tensor | None = None, *,
                dtype: st.dtype | None = None) -> st.Tensor:
        if ctx is None or dtype not in (None, st.bfloat16):
            raise SnowLLMError("Qwen2-VL projection requires a forward context and BF16 output")
        return ops.vision_projection(ctx.arena, x, self.weight, self.bias, out=out, m=ctx.M, n=self.n, k=self.k)


class Qwen2VLForConditionalGeneration(nn.Module):
    device_map: placement.DeviceMap | None
    multimodal_type = "qwen2_vl"

    def __init__(self, cfg: dict, geo: ModelGeometry, layers: Iterable[Layer],
                 embed: VocabEmbedding, norm: st.Tensor, head: LMHead) -> None:
        super().__init__()
        self.config, self.geo = cfg, geo
        self.layers = nn.ModuleList(layers)
        self.embed_tokens, self.norm, self.lm_head = embed, norm, head
        self.eps, self.mtp = cfg["rms_norm_eps"], None
        self.inv_freq = snow.to_device(ops.base_inv_freq(cfg["rope_theta"], geo.head_size))

    @with_forward_context
    def forward(self, ctx: ForwardContext, *, out: st.Tensor | None = None) -> st.Tensor:
        b = ctx.batch
        residual = self.embed_tokens(b.input_ids)
        if b.embeds is not None:
            ops.index_copy(residual, 0, b.embed_rows, b.embeds)
        rope = ops.rope_cos_sin(b.positions, self.inv_freq)
        x = ops.rmsnorm_rows(
            residual, self.layers[0].operator_norm, out=out, eps=ctx.eps, round_before_weight=True
        )
        for i, layer in enumerate(self.layers):
            next_norm = self.layers[i + 1].operator_norm if i + 1 < len(self.layers) else self.norm
            x, residual = layer(ctx, x, residual, rope, next_norm)
        return x


def load_weights(w: WeightSource, cfg: dict, want: Sequence[int], fp8: bool = False, with_mtp: bool = False,
                 device_map: placement.DeviceMap | None = None) -> Qwen2VLForConditionalGeneration:
    if fp8 or tuple(want) != tuple(range(cfg["num_hidden_layers"])):
        raise SnowLLMError("MinerU serving requires all BF16 Qwen2-VL layers")
    native = build_geometry()
    geo = ModelGeometry(
        native.hidden,
        native.num_heads,
        native.num_kv_heads,
        native.head_size,
        native.vocab_size,
        cfg["num_hidden_layers"],
        False,
        0,
        0,
        0,
        0,
        0,
        mlp_inter=cfg["intermediate_size"],
    )
    def read(key: str) -> st.Tensor:
        return cast_weight(w.read(key), st.bfloat16)

    weight = read("model.embed_tokens.weight")
    embed = VocabEmbedding(weight)
    with placement.place(device_map, "head"):
        head = LMHead(ops.lm_head_shuffle_weight(weight))
    layers = []
    for i in want:
        prefix = f"model.layers.{i}."
        with placement.place(device_map, "dense", i):

            def projection(name: str) -> BiasedProjection:
                value = read(prefix + name + ".weight")
                if name == "self_attn.q_proj":
                    padded = snow.zeros(
                        2, 8, 64, 896, dtype=value.dtype, device=value.device
                    )
                    padded[:, :7].copy_(value.view(2, 7, 64, 896))
                    value = padded.view(1024, 896)
                elif name == "self_attn.o_proj":
                    padded = snow.zeros(
                        896, 2, 8, 64, dtype=value.dtype, device=value.device
                    )
                    padded[:, :, :7].copy_(value.view(896, 2, 7, 64))
                    value = padded.view(896, 1024)
                packed, n, k, _ = pack_bf16(value)
                if name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    return BiasedProjection(
                        n,
                        k,
                        packed,
                        biases[("q", "k", "v").index(name.split(".")[1][0])],
                    )
                return BiasedProjection(n, k, packed, None)

            biases = []
            for name in ("q", "k", "v"):
                value = read(prefix + "self_attn." + name + "_proj.bias")
                if name == "q":
                    # A zero eighth query per KV head keeps the attention tile compact.
                    padded = snow.zeros(
                        2, 8, 64, dtype=value.dtype, device=value.device
                    )
                    padded[:, :7].copy_(value.view(2, 7, 64))
                    value = padded.view(1024)
                biases.append(value)
            q, k, v, o = (projection("self_attn." + name + "_proj") for name in ("q", "k", "v", "o"))
            attn = Attention(q, k, v, o, None, None, geo)
            mlp = DenseMLP(
                *(
                    projection("mlp." + name + "_proj")
                    for name in ("gate", "up", "down")
                )
            )
            layers.append(
                Layer(
                    attn,
                    mlp,
                    read(prefix + "input_layernorm.weight"),
                    read(prefix + "post_attention_layernorm.weight"),
                )
            )
    model = Qwen2VLForConditionalGeneration(
        cfg, geo, layers, embed, read("model.norm.weight"), head
    )
    model.device_map = device_map
    return model
