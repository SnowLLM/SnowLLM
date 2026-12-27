# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops
from ..._capi import GEO_MINICPM5_MOE, SnowLLMError, build_geometry
from ...checkpoint.gguf.source import KQUANT_ID, pack_routed_expert, routed_formats
from .. import placement
from ..embedding import VocabEmbedding
from ..geometry import ModelGeometry
from ..head import LMHead
from ..lfm2.layers import DenseMLP, Layer
from ..moe import ExpertWeight, FusedMoE
from ..projection import Linear
from .layers import Attention
from .model import MiniCPM5MoEForCausalLM

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFReader


def validate_config(cfg: dict) -> None:
    ops.select_geometry(GEO_MINICPM5_MOE)
    g = build_geometry()
    expected = dict(hidden_size=g.hidden, vocab_size=g.vocab_size, head_dim=g.head_size,
                    num_attention_heads=g.num_heads, num_key_value_heads=g.num_kv_heads,
                    n_routed_experts=g.moe_num_experts, num_experts_per_tok=g.moe_topk,
                    n_shared_experts=1, first_k_dense_replace=1, use_gated_attention=True,
                    intermediate_size=8192, moe_intermediate_size=g.moe_inter)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise SnowLLMError(f"MiniCPM5 expects {key}={value}, got {cfg.get(key)!r}")
    if abs(cfg["routed_scaling_factor"] - 3.66) > 1e-6:
        raise SnowLLMError("unsupported MiniCPM5 router scale")


def _format(rd: GGUFReader, name: str) -> int:
    fmt = KQUANT_ID.get(rd.gguf[name].quant.name)
    if fmt not in (4, 6, 8):
        raise SnowLLMError(f"{name}: unsupported MiniCPM5 weight format {rd.gguf[name].quant.name}")
    return fmt


def _experts(rd: GGUFReader, prefix: str, suffix: str, count: int, device_map: placement.DeviceMap | None,
             i: int, group: str) -> tuple[ExpertWeight, ExpertWeight]:
    gate, up, down = [prefix + f"ffn_{op}_{suffix}.weight" for op in ("gate", "up", "down")]
    if suffix == "exps":
        gf, df = routed_formats(rd, gate, up, down)
    else:
        gf, df = ("kquant", _format(rd, gate)), ("kquant", _format(rd, down))
        if _format(rd, up) != gf[1]:
            raise SnowLLMError(f"{prefix}gate and up expert weights must share a format")
    with placement.place(device_map, group + ".gate_up", i):
        gu = pack_routed_expert(gf, (rd.raw(gate), rd.raw(up)), count)
    with placement.place(device_map, group + ".down", i):
        dw = pack_routed_expert(df, (rd.raw(down),), count, down=True)
    return gu, dw


def load_gguf_weights(rd: GGUFReader, cfg: dict, want: Sequence[int],
                      device_map: placement.DeviceMap | None = None, mtp: bool = False) -> MiniCPM5MoEForCausalLM:
    want = tuple(want)
    if want != tuple(range(cfg["num_hidden_layers"])):
        raise SnowLLMError("MiniCPM5 serving requires all target layers")
    geo = ModelGeometry(cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
                        cfg["head_dim"], cfg["vocab_size"], len(want), True, 0, 0, 0, 0, 0,
                        cfg["n_routed_experts"], cfg["moe_intermediate_size"], cfg["num_experts_per_tok"],
                        cfg["intermediate_size"])

    def projection(name: str) -> Linear[ops.KQuantProjWeight]:
        n, k = rd.gguf[name].shape
        return Linear.from_kquant(rd.raw(name), _format(rd, name), n, k)

    with placement.place(device_map, "head"):
        head = LMHead(ops.lm_head_kquant_shuffle_weight(rd.raw("output.weight"), _format(rd, "output.weight")))
    embed_name = "token_embd.weight"
    embed = None if rd.gguf[embed_name].quant.name == "Q4_K" else VocabEmbedding(rd.tensor(embed_name))
    layers = []
    for i in want:
        p = f"blk.{i}."
        with placement.place(device_map, "dense", i):
            q, k, v, gate, output = (projection(p + "attn_" + op + ".weight")
                                     for op in ("q", "k", "v", "gate", "output"))
            attn = Attention(q, k, v, gate, output, geo)
            mlp = None
            if i < cfg["first_k_dense_replace"]:
                mlp = DenseMLP(*(projection(p + "ffn_" + op + ".weight") for op in ("gate", "up", "down")))
        if mlp is None:
            router_name = p + "ffn_gate_inp.weight"
            if not rd.gguf.is_bf16_exact(router_name):
                raise SnowLLMError(f"{router_name} requires an FP32 router backend")
            router = ops.moe_shuffle_router(rd.tensor(router_name, st.bfloat16),
                                            rd.tensor(p + "exp_probs_b.bias", st.float32))
            gu, dw = _experts(rd, p, "exps", geo.moe_num_experts, device_map, i, "experts")
            sg, sd = cast(tuple[ops.KQuantExpertWeight, ops.KQuantExpertWeight],
                          _experts(rd, p, "shexp", 1, device_map, i, "shared"))
            mlp = FusedMoE(router, gu, dw, shared_gate_up_w=sg, shared_down_w=sd)
            mlp.bind_disk(i)
        layers.append(Layer(attn, mlp, rd.tensor(p + "attn_norm.weight"), rd.tensor(p + "ffn_norm.weight")))
    norm = rd.tensor("output_norm.weight")
    # A Q4 embedding is loaded directly, so its slot can hold earlier packing buffers.
    if embed is None:
        embed = VocabEmbedding(rd.raw(embed_name).view(geo.vocab_size, -1), 4)
    model = MiniCPM5MoEForCausalLM(dict(cfg, norm_eps=cfg["rms_norm_eps"]), geo, layers, embed, norm, head)
    model.device_map = device_map
    return model
