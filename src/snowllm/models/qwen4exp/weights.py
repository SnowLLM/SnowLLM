# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFWeightSource
    from ...checkpoint.loader import WeightSource
    from ..moe import ExpertWeight, SharedWeight
    from ..qwen3_5.layers import QKVProj
    from ..qwen3_5.weights import Weights

from ... import ops, snow
from ..._capi import GEO_QWEN4_35B_A3B, GEO_QWEN38_FLASH_NEXT, SnowLLMError, lib
from ...checkpoint.gguf.dequant import pack_q8
from ...checkpoint.reader import Reader, cast_weight
from .. import placement
from ..embedding import VocabEmbedding
from ..geometry import Qwen4ExpGeometry, pad_gemm_n
from ..moe import FusedMoE
from ..projection import Linear, pack_kquant
from ..qwen3_5.weights import (
    BAKED,
    BAKED_MOE,
    Staging,
    check_geometry,
    gamma,
    load_full_attn,
    load_linear_attn,
    load_lm_head,
    load_moe_fp8,
    router,
)
from .layers import (
    HcHead,
    HcQuant,
    HyperMix,
    Ple,
    QsaIndexer,
    Qwen4ExpDecoderLayer,
    Qwen4ExpFullAttention,
    Qwen4ExpLinearAttention,
)
from .model import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
    Qwen4MoeForConditionalGeneration,
)
from .mtp import Qwen4ExpMTP
from .ple import PleTable
from .ple_io import read_ple_config

PREFIX = "model.language_model."


HC_KQUANT = (3, 4, 5, 6, 8, 20, 21, 23, 50, 51)
HC_UP_KQUANT = (8, 20, 50, 51)


def prepare_safetensors_config(rd: Reader, cfg: dict, quant: dict, *, model_type: str | None) -> dict:
    if model_type != "qwen4_moe":
        return cfg
    if quant.get("quant_method") != "fp8" or quant.get("weight_block_size") != [128, 128]:
        raise SnowLLMError("Qwen4 safetensors require 128x128 block-scaled FP8 experts")
    return read_ple_config(rd, cfg)


def _hc_formats(w: GGUFWeightSource, p: str) -> tuple[int, int] | None:
    down, up = (w.kquant_format(p + n) for n in
                ("input_mix_weight_down.weight", "input_mix_weight_up.weight"))
    return (down, up) if down in HC_KQUANT and up in HC_UP_KQUANT else None


def pack_hc_down(fmt: int, raw: st.Tensor, n: int, k: int) -> HcQuant:
    weight = pack_kquant(raw, fmt, n, k)
    return HcQuant(n, *ops.flash_prepare_weight(0, weight.quant, weight.meta, fmt, n, k))


def pack_hc_up(weight: st.Tensor, geo: Qwen4ExpGeometry, fmt: int | None = None) -> st.Tensor | HcQuant:
    if fmt is None:
        weight = snow.to_device(weight, dtype=st.bfloat16).contiguous()
    prepared, meta = ops.qwen4exp_hc_up_prepare(weight, geo.hc_count, geo.hidden, geo.hc_lowrank, fmt)
    if fmt is None:
        return prepared
    return HcQuant(geo.hc_dim, *ops.flash_prepare_weight(2, prepared, meta, fmt, geo.hc_dim, geo.hc_lowrank))


def _hc_down(w: GGUFWeightSource, p: str, geo: Qwen4ExpGeometry, inject: bool, fmt: int) -> HcQuant:
    K, lr = geo.hc_dim, geo.hc_lowrank
    rows = lr + (geo.hc_count if inject else 0)
    n = pad_gemm_n(rows)
    per = ops.kquant_bytes(fmt, 1, K)[2]
    blocks = ops.zero_bytes(n * per)
    raw, = w.blocks(p + "input_mix_weight_down.weight")
    blocks[:lr * per] = raw
    if inject:
        key = p + "block_inject_weight.weight"
        if w.kquant_format(key) == fmt:
            injection, = w.blocks(key)
            blocks[lr * per:rows * per] = injection
        elif fmt == 8:
            pack_q8(w.read_f32(key), out=blocks[lr * per:rows * per])
    return pack_hc_down(fmt, blocks, n, K)


def _hc_up(w: GGUFWeightSource, p: str, geo: Qwen4ExpGeometry, fmt: int) -> st.Tensor | HcQuant:
    raw, = w.blocks(p + "input_mix_weight_up.weight")
    return pack_hc_up(raw, geo, fmt)


def _hyper(w: Weights, p: str, geo: Qwen4ExpGeometry, inject: bool) -> HyperMix:
    g = gamma(w.read(p + "hc_norm.weight"))
    fmts = _hc_formats(cast("GGUFWeightSource", w), p) if hasattr(w, "kquant_format") else None
    if fmts is not None:
        w = cast("GGUFWeightSource", w)
        down_fmt, up_fmt = fmts
        injection = None
        if inject and down_fmt != 8:
            key = p + "block_inject_weight.weight"
            if w.kquant_format(key) != down_fmt:
                injection = w.read(key) if w.quant_names(key) == ["BF16"] else w.read_f32(key)
        return HyperMix(g, _hc_down(w, p, geo, inject, down_fmt),
                        _hc_up(w, p, geo, up_fmt), inject, geo, injection)
    down = w.read(p + "input_mix_weight_down.weight")
    if inject:
        down = snow.cat([down, w.read(p + "block_inject_weight.weight")], dim=0)
    up = w.read(p + "input_mix_weight_up.weight")
    return HyperMix(g, Linear.from_bf16(down), pack_hc_up(up, geo), inject, geo)


def _ple(w: Weights, lp: str, geo: Qwen4ExpGeometry) -> Ple:
    p = lp + "ple."
    key, value = Linear.from_bf16(w.read(p + "key_proj.weight")), Linear.from_bf16(w.read(p + "value_proj.weight"))
    if key.k != value.k:
        raise SnowLLMError(f"{p}: key_proj reads {key.k} columns and value_proj {value.k}; both "
                           "project the same ngram embedding")
    conv = (cast("GGUFWeightSource", w).read_f32(p + "conv1d.weight") if hasattr(w, "read_f32")
            else cast_weight(w.read(p + "conv1d.weight"), st.float32).squeeze(1))
    ple = Ple(key, value,
              gamma(w.read(p + "norm_key.weight")), gamma(w.read(p + "norm_query.weight")),
              gamma(w.read(p + "norm_conv.weight")),
              cast_weight(conv), geo)
    ple.state = snow.zeros(1, ple.hist, geo.hc_dim, dtype=st.bfloat16, device="cuda")
    return ple


def _experts(w: GGUFWeightSource, p: str, geo: Qwen4ExpGeometry) -> tuple[ExpertWeight, ExpertWeight]:
    e = geo.moe_num_experts
    gu_fmt, dn_fmt = w.quant_names(p + "experts.gate_up_proj"), w.quant_names(
        p + "experts.down_proj")
    if len(set(gu_fmt)) != 1:
        raise SnowLLMError(f"{p}: gate is {gu_fmt[0]} and up is {gu_fmt[1]}; the pair is one "
                           f"weight to the kernels and must share a format")
    gu, dn = gu_fmt[0], dn_fmt[0]
    gate, up = w.blocks(p + "experts.gate_up_proj")
    if gu in ops.LOWBIT_FORMATS:
        gate_up = ops.moe_lowbit_shuffle_gate_up_split(gate, up, ops.LOWBIT_FORMATS[gu], e)
    elif gu in ops.KQUANT_FORMATS:
        gate_up = ops.moe_kquant_shuffle_gate_up(gate, up, ops.KQUANT_FORMATS[gu], e)
    elif gu == "BF16":
        shape = (e, geo.moe_inter, geo.hidden)
        gate_up = ops.moe_shuffle_gate_up(gate.view(st.bfloat16).view(shape),
                                         up.view(st.bfloat16).view(shape))
    else:
        raise SnowLLMError(f"{p}experts.gate_up_proj is {gu}, which this build cannot serve")
    del gate, up
    down_raw, = w.blocks(p + "experts.down_proj")
    if dn in ops.LOWBIT_FORMATS:
        down = ops.moe_lowbit_shuffle_down(down_raw, ops.LOWBIT_FORMATS[dn], e)
    elif dn in ops.KQUANT_FORMATS:
        down = ops.moe_kquant_shuffle_down(down_raw, ops.KQUANT_FORMATS[dn], e)
    elif dn == "BF16":
        down = ops.moe_shuffle_down(down_raw.view(st.bfloat16).view(
            e, geo.hidden, geo.moe_inter))
    else:
        raise SnowLLMError(f"{p}experts.down_proj is {dn}, which this build cannot serve")
    return gate_up, down


def _shared(w: GGUFWeightSource, p: str) -> tuple[SharedWeight, SharedWeight]:
    fmt = {n: w.quant_names(p + f"shared_expert.{n}.weight")[0]
           for n in ("gate_proj", "up_proj", "down_proj")}
    # Shared kernels require metadata for both projections or neither.
    quantized = (not (set(fmt.values()) - set(ops.KQUANT_FORMATS))
                 and fmt["gate_proj"] == fmt["up_proj"])
    if quantized:
        gate, = w.blocks(p + "shared_expert.gate_proj.weight")
        up, = w.blocks(p + "shared_expert.up_proj.weight")
        gate_up = ops.moe_kquant_shuffle_gate_up(
            gate, up, ops.KQUANT_FORMATS[fmt["gate_proj"]], 1)
    else:
        gate = w.read(p + "shared_expert.gate_proj.weight").unsqueeze(0)
        up = w.read(p + "shared_expert.up_proj.weight").unsqueeze(0)
        gate_up = ops.moe_shuffle_gate_up(gate, up)
    if quantized:
        down, = w.blocks(p + "shared_expert.down_proj.weight")
        down = ops.moe_kquant_shuffle_down(down, ops.KQUANT_FORMATS[fmt["down_proj"]], 1)
    else:
        down = ops.moe_shuffle_down(w.read(p + "shared_expert.down_proj.weight").unsqueeze(0))
    return gate_up, down


def load_moe(w: GGUFWeightSource, lp: str, geo: Qwen4ExpGeometry,
             dmap: placement.DeviceMap | None = None, layer: int | None = None) -> FusedMoE:
    p = lp + "mlp."
    router_w = ops.moe_shuffle_router(router(w, p))
    with placement.place(dmap, "experts", layer):
        gate_up, down = _experts(w, p, geo)
    with placement.place(dmap, "shared", layer):
        shared_gate_up, shared_down = _shared(w, p)
    return FusedMoE(router_w, gate_up, down, shared_gate_up_w=shared_gate_up,
                    shared_down_w=shared_down).bind_disk(layer)


def _indexer(w: Weights, lp: str, geo: Qwen4ExpGeometry, qkv: QKVProj) -> QsaIndexer:
    p = lp + "self_attn.indexer."
    qk = cast_weight(w.read(p + "index_qk_proj.weight"), st.bfloat16)
    want = (geo.index_n_heads + geo.index_kv_heads) * geo.index_head_dim
    if qk.shape[0] != want:
        raise SnowLLMError(f"{p}index_qk_proj is {qk.shape[0]} rows; {geo.index_n_heads} query "
                           f"heads and {geo.index_kv_heads} key heads of {geo.index_head_dim} "
                           f"want {want}")
    qkv.bind_index(ops.qkv_proj_index_shuffle_w(qk), want)
    return QsaIndexer(gamma(w.read(p + "q_layernorm.weight")),
                      gamma(w.read(p + "k_layernorm.weight")), geo)


def load_decoder_layer(w: Weights, i: int, stg: Staging, geo: Qwen4ExpGeometry,
                       dmap: placement.DeviceMap | None = None, lp: str | None = None,
                       is_full: bool | None = None) -> Qwen4ExpDecoderLayer:
    lp = f"{PREFIX}layers.{i}." if lp is None else lp
    is_full = geo.layer_types[i] == "full_attention" if is_full is None else is_full
    with placement.place(dmap, "dense", i):
        if is_full:
            base = load_full_attn(w, lp, stg, geo)
            attn = Qwen4ExpFullAttention(base.qkv_proj, base.qk_norm_rope, base.o_proj, geo,
                                         _indexer(w, lp, geo, base.qkv_proj))
        else:
            attn = Qwen4ExpLinearAttention(load_linear_attn(w, lp, stg, geo).w)
        attn_hc = _hyper(w, lp + "attn_hyper_connection.", geo, True)
        mlp_hc = _hyper(w, lp + "mlp_hyper_connection.", geo, True)
        ple = _ple(w, lp, geo) if i in geo.ple_layers else None
    moe = (load_moe_fp8(w, lp, stg, geo, dmap, i).bind_disk(i) if hasattr(stg, "gate8")
           else load_moe(cast("GGUFWeightSource", w), lp, geo, dmap, i))
    return Qwen4ExpDecoderLayer(attn, moe, attn_hc, mlp_hc, is_full, i, ple)


MTP_PREFIX = "mtp.layers.0."


def load_mtp(w: Weights, stg: Staging, geo: Qwen4ExpGeometry, at: int,
             dmap: placement.DeviceMap | None = None) -> Qwen4ExpMTP:
    # The planner accounts for this decoder at the index after the main layers.
    layer = load_decoder_layer(w, at, stg, geo, dmap=dmap, lp=MTP_PREFIX, is_full=True)
    ops.synchronize()
    E = geo.hidden
    if w.has("mtp.fc.weight"):
        eh = w.read("mtp.fc.weight")
        if eh.shape != (E, 2 * E):
            raise SnowLLMError(f"mtp.fc has shape {tuple(eh.shape)}, expected {(E, 2 * E)}")
        embed, hidden = eh.split(E, dim=1)
    else:
        embed = w.read("mtp.fc_embedding.weight")
        hidden = w.read("mtp.fc_hidden.weight")
        if embed.shape != (E, E) or hidden.shape != (E, E):
            raise SnowLLMError(f"each Qwen4 MTP input projection must have shape {(E, E)}")
    return Qwen4ExpMTP(
        layer=layer, eh_embed=Linear.from_bf16(cast_weight(embed)), eh_hidden=Linear.from_bf16(cast_weight(hidden)),
        enorm=gamma(w.read("mtp.pre_fc_norm_embedding.weight")),
        hnorm=gamma(w.read("mtp.pre_fc_norm_hidden.weight")),
        head_fold=HcHead(_hyper(w, "mtp.hyper_connection_mixer.", geo, False)))


def load_weights(w: Weights, cfg: dict, want: range, fp8: bool, with_mtp: bool,
                 device_map: placement.DeviceMap | None = None, *, mtp_head_shortlist: bool = False,
                 mtp_head_shortlist_quant: str = "q4"
                 ) -> Qwen4ExpForConditionalGeneration:
    if fp8 and not hasattr(lib, "snowllm_moe_supports_fp8_bf16_shared"):
        raise SnowLLMError("Qwen4 FP8 needs SnowLLM-Kernels with BF16 shared-expert support")
    geo = Qwen4ExpGeometry.from_config(cfg)
    stg = Staging(geo, kquant=not fp8, split_fp8=fp8)
    mtp = (load_mtp(w, stg, geo, len(geo.layer_types), device_map)
           if with_mtp and (fp8 or w.has("mtp.fc.weight")) else None)
    # Pack the vocabulary matrices while the decoder's weight slots are still free.
    lm_head = load_lm_head(w, device_map, geo=geo, mtp=mtp, shortlist=mtp_head_shortlist,
                           shortlist_quant=mtp_head_shortlist_quant)
    embed = VocabEmbedding(w.read(PREFIX + "embed_tokens.weight"))
    layers = []
    for i in want:
        layers.append(load_decoder_layer(w, i, stg, geo, device_map))
        ops.synchronize()
    del stg
    head = HcHead(_hyper(w, PREFIX + "hyper_connection_mixer.", geo, False))
    rope = ops.rope_table_from_config(cfg).to_device()
    model = Qwen4ExpModel(layers, embed, head, rope.inv_freq, geo)
    model_cls = (Qwen4MoeForConditionalGeneration if cfg.get("model_type") == "qwen4_moe_text"
                 else Qwen4ExpForConditionalGeneration)
    m = model_cls(model, lm_head, cfg, geo, mtp)
    m.ple_table = (PleTable.from_safetensors(cast("WeightSource", w).rd, cfg, geo) if fp8
                   else PleTable(cast("GGUFWeightSource", w).rd.gguf, geo))
    return m



def select_geometry(cfg: dict) -> None:
    geometries = {2048: (GEO_QWEN4_35B_A3B, 256), 2560: (GEO_QWEN38_FLASH_NEXT, 320)}
    width = cfg["hidden_size"]
    if width not in geometries:
        raise SnowLLMError(f"unsupported qwen4exp hidden width {width}")
    geometry, rank = geometries[width]
    if (cfg["hc_count"], cfg["hc_lowrank"]) != (4, rank):
        raise SnowLLMError(f"qwen4exp width {width} requires four HC streams of rank {rank}")
    ops.select_geometry(geometry)


def validate_config(cfg: dict) -> None:
    select_geometry(cfg)
    check_geometry(cfg, Qwen4ExpGeometry.from_config(cfg), BAKED + BAKED_MOE + ("moe_topk",))
