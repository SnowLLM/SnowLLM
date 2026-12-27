# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import _capi, ops, snow
from ..._capi import SnowLLMError
from ...capacity import largest_fitting
from ...checkpoint.gguf.source import GGUFReader
from .. import placement
from ..geometry import DeepSeekV4Geometry
from ..norm import RMSNormRows
from ..projection import Linear, pack_kquant
from .layers import (
    Attention,
    AttnFanout,
    Compressor,
    HyperMix,
    Indexer,
    Layer,
    MoE,
    NormProjection,
    Rope,
)
from .model import DeepSeekV4ForCausalLM

if TYPE_CHECKING:
    from ...ops.expert_cache import ExpertStore
    from .engram import Tables
    from .layers import ExpertWeight
    from .v41 import DeepSeekV41ForCausalLM
    from .vq_moe import VQMoE


Progress = Callable[[int, int], None] | None

KQUANT = {"Q2_K": 2, "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8}


def _kquant(rd: GGUFReader, name: str, n: int, k: int) -> Linear[ops.KQuantProjWeight]:
    fmt = KQUANT[rd.gguf[name].quant.name]
    return Linear.from_kquant(rd.raw(name), fmt, n, k)


def _output_a(rd: GGUFReader, p: str, geo: DeepSeekV4Geometry) -> list[ops.KQuantProjWeight]:
    name = p + "attn_output_a.weight"
    fmt = KQUANT[rd.gguf[name].quant.name]
    raw = rd.raw(name)
    return [pack_kquant(raw, fmt, geo.o_lora_rank, geo.q_dim // geo.o_groups,
                        group * geo.o_lora_rank) for group in range(geo.o_groups)]


def _f32(rd: GGUFReader, name: str) -> st.Tensor:
    return rd.tensor(name, st.float32).flatten()


def _bf16(rd: GGUFReader, name: str) -> st.Tensor:
    return rd.tensor(name, st.bfloat16).flatten()


def _compressor(rd: GGUFReader, p: str, stem: str, head_dim: int, ratio: int) -> Compressor:
    width = (2 if ratio == 4 else 1) * head_dim
    ape = (None if ratio in (1, 2) else
           rd.tensor(f"{p}{stem}_ape.weight", st.float32).reshape(ratio, width))
    return Compressor(
        ape,
        _f32(rd, f"{p}{stem}_norm.weight"), head_dim, ratio)


def _fanout(rd: GGUFReader, p: str, geo: DeepSeekV4Geometry, ratio: int,
            indexed: bool) -> tuple[ops.Dsv4Proj, ops.KQuantProjWeight, tuple[int, ...]]:
    names = [(p + "attn_kv.weight", geo.kv_dim)]
    which = ops.Dsv4Proj.KV
    if ratio:
        width = (2 if ratio == 4 else 1) * geo.head_size
        names += [(p + "attn_compressor_kv.weight", width),
                  (p + "attn_compressor_gate.weight", width)]
        which = ops.Dsv4Proj.FANOUT_COMPRESSED
        if indexed:
            iw = 2 * geo.index_head_dim
            names += [(p + "indexer_compressor_kv.weight", iw),
                      (p + "indexer_compressor_gate.weight", iw)]
            which = ops.Dsv4Proj.FANOUT_INDEXED
    fmts = {rd.gguf[n].quant.name for n, _ in names}
    if len(fmts) > 1:
        raise SnowLLMError(
            f"{p}: the projections off attn_norm are stored at {', '.join(sorted(fmts))}, and one "
            f"launch can carry only one width -- they share a weight buffer, so a mixed "
            f"quantization here would need requantizing to the widest of them")
    fmt = KQUANT[fmts.pop()]
    n = sum(w for _, w in names)
    if len(names) == 1:
        raw = rd.raw(names[0][0])
    else:
        sizes = [rd.gguf[name].nbytes for name, _ in names]
        raw = snow.empty(sum(sizes), dtype=st.uint8, device="cuda")
        for (name, _), dst in zip(names, raw.split(sizes)):
            rd.raw(name, out=dst)
    quant, meta = ops.gemm_kquant_shuffle_b(fmt, raw, n, geo.hidden)
    return which, ops.KQuantProjWeight(quant, meta, fmt), tuple(w for _, w in names)


def _hyper(rd: GGUFReader, p: str, stem: str, geo: DeepSeekV4Geometry) -> HyperMix:
    fn = rd.tensor(f"{p}{stem}_fn.weight", st.float32).reshape(-1, geo.hc_mult * geo.hidden)
    return HyperMix(NormProjection(ops.Dsv4Proj.HC_FN, fn, narrow=True),
                    _f32(rd, f"{p}{stem}_scale.weight"),
                    _f32(rd, f"{p}{stem}_base.weight"), geo.hc_mult, geo.hc_sinkhorn_iters,
                    geo.hc_eps)


def _moe(rd: GGUFReader, p: str, geo: DeepSeekV4Geometry, hashed: bool, norm: RMSNormRows,
         dmap: placement.DeviceMap | None = None, layer: int | None = None, cache_store: ExpertStore | None = None,
         protect_resident: bool = False) -> MoE | VQMoE:
    hashed = hashed or p + 'ffn_gate_tid2eid.weight' in rd.gguf
    offloading = cache_store is not None or protect_resident
    if hashed and offloading:
        dmap, cache_store = None, None
    if cache_store is not None and layer not in cache_store.specs:
        cache_store = None
    if p + "ffn_exps_vq.blob" in rd.gguf:
        from .vq_moe import load
        return load(rd, p, geo, norm, dmap, layer)
    fmt = {n: rd.gguf[p + n].quant.name for n in
           ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")}
    routed = {v for k, v in fmt.items() if "exps" in k}
    kq = routed <= set(KQUANT) and not (routed & set(ops.LOWBIT_FORMATS))
    bad = [k for k, v in fmt.items()
           if "exps" in k and v not in ops.LOWBIT_FORMATS and not kq]
    if bad:
        raise SnowLLMError(f"{p}: {', '.join(bad)} is not one of the expert formats this build "
                           f"serves ({', '.join(sorted(set(ops.LOWBIT_FORMATS) | set(KQUANT)))})")
    e = geo.moe_num_experts
    router = rd.tensor(p + "ffn_gate_inp.weight").reshape(e, geo.hidden)
    bias_key = p + "exp_probs_b.bias"
    bias = _f32(rd, bias_key) if bias_key in rd.gguf else None
    router_w = ops.moe_shuffle_router(router, bias)
    del router, bias
    from ...ops.disk_moe import bind_standard, disk_iq_weights
    disk_iq = disk_iq_weights(rd.gguf, layer, fmt) if geo.v41 and not hashed and cache_store is None else None
    cached = None
    if disk_iq is not None:
        gate_up, down = disk_iq
    elif cache_store is not None:
        from ...ops.expert_cache import CachedExperts
        with ops.host_memory(False):
            resident_gu = _routed_gate_up(rd, p, fmt, kq, e) if cache_store.mode == 'down' else None
        cached = CachedExperts(cache_store, layer, resident_gu)
        gate_up, down = cached.gate_up, cached.down
    else:
        with ops.host_memory(False) if offloading else contextlib.nullcontext():
            gate_up, down = _routed(rd, p, fmt, kq, e, dmap, layer)
    with placement.place(dmap, "shared.gate_up", layer), (
            ops.host_memory(False) if offloading else contextlib.nullcontext()):
        shared_gate_up = ops.moe_kquant_shuffle_gate_up(
            rd.raw(p + "ffn_gate_shexp.weight"), rd.raw(p + "ffn_up_shexp.weight"),
            KQUANT[fmt["ffn_gate_shexp.weight"]], 1)
    with placement.place(dmap, "shared.down", layer), (
            ops.host_memory(False) if offloading else contextlib.nullcontext()):
        shared_down = ops.moe_kquant_shuffle_down(rd.raw(p + "ffn_down_shexp.weight"),
                                                  KQUANT[fmt["ffn_down_shexp.weight"]], 1)
    tid2eid = None
    if hashed:
        tid2eid = rd.raw(p + "ffn_gate_tid2eid.weight").view(st.int32).reshape(
            -1, geo.moe_topk)
    result = MoE(router_w, gate_up, down, shared_gate_up, shared_down, norm, geo, tid2eid)
    if cached is not None:
        result.backend = cached
    return bind_standard(result, layer, gguf=rd.gguf if disk_iq is not None else None)


def _routed_gate_up(rd: GGUFReader, p: str, fmt: dict[str, str], kq: bool, e: int) -> ExpertWeight:
    gate, up = rd.transient(p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight")
    if kq:
        return ops.moe_kquant_shuffle_gate_up(gate, up, KQUANT[fmt["ffn_gate_exps.weight"]], e)
    return ops.moe_lowbit_shuffle_gate_up_split(gate, up, ops.LOWBIT_FORMATS[fmt["ffn_gate_exps.weight"]], e)


def _routed(rd: GGUFReader, p: str, fmt: dict[str, str], kq: bool, e: int,
            dmap: placement.DeviceMap | None, layer: int | None) -> tuple[ExpertWeight, ExpertWeight]:
    with placement.place(dmap, "experts.gate_up", layer):
        gate_up = _routed_gate_up(rd, p, fmt, kq, e)
    with placement.place(dmap, "experts.down", layer):
        down_raw, = rd.transient(p + "ffn_down_exps.weight")
        if kq:
            down = ops.moe_kquant_shuffle_down(down_raw, KQUANT[fmt["ffn_down_exps.weight"]], e)
        else:
            down = ops.moe_lowbit_shuffle_down(
                down_raw, ops.LOWBIT_FORMATS[fmt["ffn_down_exps.weight"]], e)
    return gate_up, down


def _attention(rd: GGUFReader, p: str, geo: DeepSeekV4Geometry, layer: int,
               rope: Rope) -> Attention:
    ratio = geo.compress_ratios[layer]
    group_k = geo.q_dim // geo.o_groups
    wo_a = [Linear(geo.o_lora_rank, group_k, weight)
            for weight in _output_a(rd, p, geo)]
    compressor = indexer = proj = None
    indexed = bool(ratio) and geo.is_indexed(layer)
    if ratio:
        compressor = _compressor(rd, p, "attn_compressor", geo.head_size, ratio)
        if indexed:
            proj = NormProjection(
                ops.Dsv4Proj.INDEX_PROJ,
                rd.tensor(p + "indexer.proj.weight", st.float32).reshape(
                    geo.index_n_heads, geo.hidden), narrow=True)
            indexer = Indexer(
                _kquant(rd, p + "indexer.attn_q_b.weight",
                        geo.index_n_heads * geo.index_head_dim, geo.q_lora_rank),
                _compressor(rd, p, "indexer_compressor", geo.index_head_dim, ratio),
                geo.index_n_heads, geo.index_head_dim, geo.index_topk)
    which, arm, widths = _fanout(rd, p, geo, ratio, indexed)
    fanout = AttnFanout(
        which, arm, widths,
        _kquant(rd, p + "attn_q_a.weight", geo.q_lora_rank, geo.hidden),
        proj, _bf16(rd, p + "attn_norm.weight"), geo.hidden, geo.eps)
    return Attention(
        fanout, RMSNormRows(_bf16(rd, p + "attn_q_a_norm.weight")),
        _kquant(rd, p + "attn_q_b.weight", geo.q_dim, geo.q_lora_rank),
        RMSNormRows(_bf16(rd, p + "attn_kv_a_norm.weight")),
        wo_a, _kquant(rd, p + "attn_output_b.weight", geo.hidden,
                      geo.o_lora_rank * geo.o_groups),
        _f32(rd, p + "attn_sinks.weight"), ratio, geo, rope, compressor, indexer)


@dataclasses.dataclass(frozen=True)
class ExpertCachePolicy:
    cut: int
    window: int
    ratio: float = 1.2

    def __post_init__(self) -> None:
        if not math.isfinite(self.ratio) or self.ratio <= 0:
            raise SnowLLMError('--dsv41-expert-cache-ratio must be positive and finite')

    @classmethod
    def from_config(cls, cfg: dict, ratio: float | None = None) -> "ExpertCachePolicy | None":
        if cfg.get("variant") != "v41_flash":
            return None
        return cls(max(cfg["kv_source_layers"]), cfg["sliding_window"], cls.ratio if ratio is None else ratio)

    def capacities(self, layers: Collection[int], count: int, topk: int, experts: int,
                   batch_limit: int, fits: Callable[[dict[int, int]], bool]) -> dict[int, int]:
        uniform = dict.fromkeys(layers, count)
        if (batch_limit <= self.window or self.ratio == 1 or not topk < count < experts - 1
                or not min(layers) < self.cut <= max(layers)):
            return uniform

        reverse = self.ratio < 1
        ratio = 1 / self.ratio if reverse else self.ratio

        def layout(large: int, small: int) -> dict[int, int]:
            return {i: large if (i < self.cut) != reverse else small for i in layers}

        def desired(n: int) -> int:
            return round(min(experts - 1, n * ratio))

        def fits_ratio(n: int) -> bool:
            return fits(layout(desired(n), n))

        small = largest_fitting(fits_ratio, count) if fits_ratio(topk) else topk
        if small == count:
            return uniform
        # A single rounding step on many layers can free dozens of slots on a lone layer.
        limit = min(experts - 1, desired(small) + 1)
        if limit <= count or not fits(layout(count + 1, small)):
            return uniform
        large = largest_fitting(lambda n: fits(layout(n, small)), limit)
        return layout(large, small)


def use_legacy_expert_cache(rd: GGUFReader, cfg: dict, count: int) -> bool:
    return (rd.gguf.arch != 'deepseek41' and
            (bool(os.environ.get('SNOWLLM_MOE_CACHE_DIRS')) or
             0 < count < cfg.get('num_experts_per_tok', 0) or
             not hasattr(_capi.lib, 'snowllm_moe_disk_execute')) and
            not any(name.endswith('ffn_exps_vq.blob') for name in rd.gguf.tensors))


def validate_config(cfg: dict) -> None:
    geo = DeepSeekV4Geometry.from_config(cfg)
    if geo.v41:
        expected = dict(q_lora_rank=1280, o_lora_rank=1024, o_groups=8, index_n_heads=32,
                        index_head_dim=128, index_topk=512, hc_mult=4, moe_num_experts=384,
                        moe_inter=2304, moe_topk=6, candidate_source_layer=20,
                        candidate_topk_blocks=2048, candidate_block_size=8)
        bad = [f"{key}={getattr(geo, key)} (expected {value})" for key, value in expected.items()
               if getattr(geo, key) != value]
        if (geo.compress_ratios != (0, 0) + (2,) * 18 + (1,) * 20
                or geo.kv_source_layers != (2, 8, 14, 20)
                or geo.index_source_layers != (2, 8, 14, 20, 24, 28, 32, 36)):
            bad.append("unsupported compression or shared-layer layout")
        if bad:
            raise SnowLLMError("unsupported V4.1 Flash configuration: " + ", ".join(bad))
    ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH if geo.v41 else _capi.GEO_DEEPSEEK_V4_FLASH)
    build = _capi.build_geometry()
    baked = (("hidden", geo.hidden), ("vocab_size", geo.vocab_size),
             ("num_heads", geo.num_heads), ("head_size", geo.head_size))
    bad = [(n, v, getattr(build, n)) for n, v in baked if getattr(build, n) != v]
    if bad:
        detail = ", ".join(f"{n}={c} (build {b})" for n, c, b in bad)
        raise SnowLLMError(
            f"this build's kernels are compiled for a different shape than the checkpoint: {detail}")
    if geo.tie_word_embeddings:
        raise SnowLLMError("this checkpoint ties the LM head to the embedding, which the "
                           "DeepSeek-V4 path does not read yet")


def load_gguf_weights(rd: GGUFReader, cfg: dict, want: range, progress: Progress = None,
                      device_map: placement.DeviceMap | None = None, mtp: bool = False,
                      moe_cache_experts: int = 0, moe_cache_mode: str = 'all',
                      disk_offload: int | None = None, engram: Tables | None = None,
                      cache_policy: ExpertCachePolicy | None = None
                      ) -> DeepSeekV4ForCausalLM | DeepSeekV41ForCausalLM:
    geo = DeepSeekV4Geometry.from_config(cfg)
    if tuple(want) != tuple(range(geo.num_layers)):
        geo = dataclasses.replace(geo, num_layers=len(want))
    model = load(rd, geo, progress=progress, device_map=device_map,
                 moe_cache_experts=moe_cache_experts, moe_cache_mode=moe_cache_mode,
                 disk_offload=disk_offload, engram=engram, cache_policy=cache_policy)
    model.config = dict(cfg)
    return model


def _transient_need(rd: GGUFReader, geo: DeepSeekV4Geometry, cache_store: ExpertStore | None = None) -> int:
    need = 0
    for i in range(geo.num_layers):
        p = f"blk.{i}."
        got = {n: rd.gguf[p + n].nbytes for n in
               ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
               if p + n in rd.gguf}
        if len(got) == 3:
            cached = cache_store is not None and i in cache_store.specs
            if cache_store is not None and cached and cache_store.mode == 'all':
                continue
            need = max(need, got["ffn_gate_exps.weight"] + got["ffn_up_exps.weight"],
                       0 if cached else got["ffn_down_exps.weight"])
    return need


def load(rd: GGUFReader, geo: DeepSeekV4Geometry, progress: Progress = None,
         embed: st.Tensor | None = None, head: ops.KQuantExpertWeight | None = None,
         device_map: placement.DeviceMap | None = None, moe_cache_experts: int = 0,
         moe_cache_mode: str = 'all', disk_offload: int | None = None, engram: Tables | None = None,
         cache_policy: ExpertCachePolicy | None = None
         ) -> DeepSeekV4ForCausalLM | DeepSeekV41ForCausalLM:
    if (moe_cache_experts or disk_offload) and (geo.v41 or any(
            name.endswith("ffn_exps_vq.blob") for name in rd.gguf.tensors)):
        from ...ops.disk_moe import Catalog, Store, building
        catalog = Catalog()
        with ops.dry_load(), building(catalog):
            load(rd, geo, None, embed, head, device_map, engram=engram)
        if geo.v41 and cache_policy is None:
            cache_policy = ExpertCachePolicy(max(geo.kv_source_layers), geo.sliding_window)
        store = Store(catalog, device_map, geo.moe_topk, moe_cache_mode, moe_cache_experts, disk_offload,
                      cache_policy=cache_policy)
        try:
            with building(store):
                model = load(rd, geo, progress, embed, head, device_map, engram=engram)
            model.moe_offload_plan = store
            return model
        except BaseException:
            store.close()
            raise
    if geo.v41:
        from .v41 import load as load_v41
        return load_v41(rd, geo, progress, device_map, tables=engram)
    if geo.tie_word_embeddings:
        raise SnowLLMError("this checkpoint ties the LM head to the embedding, which the "
                           "DeepSeek-V4 path does not read yet")
    dmap = device_map
    from ...ops.expert_cache import ExpertStore
    offload_plan = (ExpertStore(rd, geo, moe_cache_experts, moe_cache_mode, offload=disk_offload,
                               device_map=dmap) if moe_cache_experts or disk_offload else None)
    cache_store = offload_plan if offload_plan is not None and offload_plan.active else None
    rd.reserve_transient(_transient_need(rd, geo, cache_store))
    rope = Rope(geo)
    layers = []
    for i in range(geo.num_layers):
        p = f"blk.{i}."
        with placement.place(dmap, "dense", i):
            attn = _attention(rd, p, geo, i, rope)
        layers.append(Layer(
            attn,
            _moe(rd, p, geo, geo.is_hashed(i), RMSNormRows(_bf16(rd, p + "ffn_norm.weight")),
                 dmap, i, cache_store, protect_resident=offload_plan is not None),
            _hyper(rd, p, "hc_attn", geo),
            _hyper(rd, p, "hc_ffn", geo), i))
        if progress is not None:
            progress(i + 1, geo.num_layers)

    if embed is None:
        embed = rd.tensor("token_embd.weight").reshape(geo.vocab_size,
                                                       geo.hidden)
    if head is None:
        with placement.place(dmap, "head"):
            out_raw, = rd.transient("output.weight")
            head = ops.lm_head_kquant_shuffle_weight(
                out_raw, KQUANT[rd.gguf["output.weight"].quant.name])
    rd.drop_transient()
    hc_fn = rd.tensor("output_hc_fn.weight",
                      st.float32).reshape(-1, geo.hc_mult * geo.hidden)
    assert embed is not None
    model = DeepSeekV4ForCausalLM(geo, layers, embed, RMSNormRows(_bf16(rd, "output_norm.weight")),
                                 head,
                                 NormProjection(ops.Dsv4Proj.HC_FN, hc_fn),
                                 _f32(rd, "output_hc_scale.weight"),
                                 _f32(rd, "output_hc_base.weight"), rope=rope)
    model.moe_cache_store = cache_store
    model.moe_offload_plan = offload_plan
    return model
