# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...engine.forward_context import Dsv4Context, with_forward_context
from ...ops import deepseek41 as native
from ...ops.deepseek41 import output_projection_plan
from ..embedding import VocabEmbedding
from ..head import LMHead
from ..norm import RMSNormRows
from ..projection import Linear
from .compression import mask_stride
from .layers import Compressor, Rope, _ws
from .pools import Fp4Pool

if TYPE_CHECKING:
    from types import SimpleNamespace
    from typing import overload

    from typing_extensions import Unpack

    from ...checkpoint.gguf import GGUF
    from ...checkpoint.gguf.source import GGUFReader
    from ...engine.forward_context import ForwardContext
    from ...ops.disk_moe import Store
    from .. import placement
    from ..geometry import DeepSeekV4Geometry
    from ..projection import LinearOptions, QuantizedOptions
    from .compression import RatioPlan
    from .engram import Engram, EngramRows, Tables
    from .layers import MoE
    from .model import DeepSeekV4ForCausalLM
    from .pools import LayerPools, Pool
    from .runtime import DeepSeekRuntime
    from .vq_moe import VQMoE
    from .weights import Progress


_INDEX_SCORE_TILE_BYTES = 512 << 20


def index_score_tile_rows(rows: int, stride_cap: int) -> int:
    return max(1, min(rows, _INDEX_SCORE_TILE_BYTES // (4 * stride_cap)))


class V41Projection(Linear):
    def __init__(self, n: int, k: int, weight: st.Tensor | ops.KQuantProjWeight, *,
                 which: ops.Dsv4Proj | None = None, fp8: bool = False,
                 rows: int | None = None, columns: int | None = None,
                 **options: Unpack[LinearOptions]) -> None:
        super().__init__(n, k, weight, rows=rows, columns=columns, **options)
        self.which, self.fp8 = which, fp8

    if TYPE_CHECKING:
        @classmethod
        @overload
        def from_bf16(cls, tensor: st.Tensor, **options: Unpack[LinearOptions]) -> V41Projection: ...

        @classmethod
        @overload
        def from_bf16(cls, tensor: st.Tensor, *, which: ops.Dsv4Proj | None = None, fp8: bool = False,
                      **options: Unpack[LinearOptions]) -> V41Projection: ...

        @classmethod
        def from_bf16(cls, tensor: st.Tensor, **options: object) -> V41Projection: ...

        @classmethod
        @overload
        def from_kquant(cls, raw: st.Tensor, fmt: int, n: int, k: int, row0: int = 0,
                        **options: Unpack[QuantizedOptions]) -> V41Projection: ...

        @classmethod
        @overload
        def from_kquant(cls, raw: st.Tensor, fmt: int, n: int, k: int, row0: int = 0, *,
                        which: ops.Dsv4Proj | None = None, fp8: bool = False,
                        **options: Unpack[QuantizedOptions]) -> V41Projection: ...

        @classmethod
        def from_kquant(cls, raw: st.Tensor, fmt: int, n: int, k: int, row0: int = 0,
                        **options: object) -> V41Projection: ...

    def _project(self, ctx: ForwardContext | None, x: st.Tensor, out: st.Tensor, dtype: st.dtype) -> st.Tensor:
        if ctx is None:
            raise ops.SnowLLMError("DeepSeek V4.1 projection requires a forward context")
        arena = ctx.arena
        with arena.frame():
            x = arena.dense(x, st.bfloat16)
            if self.fp8:
                x = native.fp8_quant(arena.copy(x))
            if self.which is not None and dtype == st.bfloat16:
                return native.projection(arena, self.which, x, self.dense, self.quant,
                                         out=out, k=self.k, path=ctx.path)
            return super()._project(ctx, x, out, dtype)


def linear(rd: GGUFReader, name: str, *, fp32: bool = False, which: ops.Dsv4Proj | None = None) -> V41Projection:
    tensor = rd.gguf[name]
    fmt = tensor.quant.name
    dtype = st.float32 if fp32 else st.bfloat16
    if fmt in ("Q4_K", "Q5_K", "Q6_K"):
        return V41Projection.from_kquant(rd.raw(name), ops.KQUANT_FORMATS[fmt], *tensor.shape,
                                         dtype=dtype, which=which)
    return V41Projection.from_bf16(rd.tensor(name, st.bfloat16), dtype=dtype,
                                   fp8=fmt == "FP8_32X32", which=which)


class HyperMix(nn.Module):
    def __init__(self, weight: st.Tensor, scale: st.Tensor, base: st.Tensor, geo: DeepSeekV4Geometry) -> None:
        super().__init__()
        self.weight, self.scale, self.base, self.geo = weight, scale, base, geo

    def forward(self, ctx: Dsv4Context, streams: st.Tensor, split: st.Tensor | None = None) -> st.Tensor:
        if split is None:
            split = ctx.arena.new(ctx.M, 24, dtype=st.float32)
        with ctx.arena.frame():
            mixes = native.hc_mixes(streams, self.weight, eps=ctx.eps, arena=ctx.arena)
            return ops.dsv4_hc_split_sinkhorn(mixes, self.scale, self.base, out=split, n_hc=4,
                                              iters=self.geo.hc_sinkhorn_iters, eps=self.geo.hc_eps)


class Attention(nn.Module):
    rope: Rope

    def __init__(self, geo: DeepSeekV4Geometry, layer: int, q_a: V41Projection, q_b: V41Projection,
                 kv: V41Projection, q_norm: RMSNormRows, kv_norm: RMSNormRows, o_a: list[Linear],
                 o_b: V41Projection, sinks: st.Tensor, compressor: Compressor | None = None,
                 comp_kv: V41Projection | None = None, comp_gate: V41Projection | None = None,
                 index_q: V41Projection | None = None, index_proj: V41Projection | None = None,
                 index_k: V41Projection | None = None, index_norm: RMSNormRows | None = None) -> None:
        super().__init__()
        self.geo, self.layer, self.ratio = geo, layer, geo.compress_ratios[layer]
        self.q_a, self.q_b, self.kv = q_a, q_b, kv
        self.q_norm, self.kv_norm = q_norm, kv_norm
        self.o_a, self.o_b, self.sinks = nn.ModuleList(o_a), o_b, sinks
        self.compressor, self.comp_kv, self.comp_gate = compressor, comp_kv, comp_gate
        self.index_q, self.index_proj = index_q, index_proj
        self.index_k, self.index_norm = index_k, index_norm

    def _compress(self, ctx: Dsv4Context, lp: LayerPools, x: st.Tensor, plan: RatioPlan) -> None:
        a = ctx.arena
        with a.frame():
            assert self.compressor is not None and self.comp_kv is not None and lp.carry is not None
            kv = self.comp_kv(ctx, x)
            gate = self.comp_gate(ctx, x) if self.comp_gate is not None else None
            latent = self.compressor(ctx, lp.carry, None, plan.out_slots, kv, gate, plan, None, 0)
            if plan.n_new:
                assert latent is not None and plan.positions is not None
                assert self.index_norm is not None and self.index_k is not None
                assert isinstance(lp.index_k, Fp4Pool) and isinstance(lp.comp, Fp4Pool)
                rot = self.rope(ctx, plan.positions, True)
                key = self.index_norm(ctx, self.index_k(ctx, latent))
                lp.index_k.write(key, plan.out_slots, count=plan.n_work_dev, cos=rot[0], sin=rot[1])
                lp.comp.write(latent, plan.out_slots, count=plan.n_work_dev, cos=rot[0], sin=rot[1])

    def _index(self, ctx: Dsv4Context, lp: LayerPools, x: st.Tensor, qr: st.Tensor, plan: RatioPlan,
               rot: tuple[st.Tensor, st.Tensor], selection: tuple[st.Tensor, st.Tensor],
               candidates: st.Tensor | None) -> None:
        a, b, g = ctx.arena, ctx.batch, self.geo
        with a.frame():
            assert self.index_q is not None and self.index_proj is not None
            assert lp.index_k is not None and b.seq_of_row is not None
            q = self.index_q(ctx, qr).view(ctx.M, 32, 128)
            ops.dsv4_rope_tail(q, *rot)
            packed = ops.dsv41_fp4_pack(q.view(-1, 128), index=True, arena=a)
            ops.dsv41_fp4_unpack(packed, out=q.view(-1, 128), index=True)
            weights = ops.dsv4_indexer_weights(self.index_proj(ctx, x), scale=1.0 / math.sqrt(128 * 32),
                                                arena=a)
            tile = index_score_tile_rows(ctx.M, plan.stride_cap)
            for lo in range(0, ctx.M, tile):
                hi = min(lo + tile, ctx.M)
                with a.frame():
                    if tile == ctx.M:
                        tq, tw, positions, seq = q, weights, b.positions, b.seq_of_row
                        mask, (selected, counts) = candidates, selection
                    else:
                        tq, tw = q[lo:hi], weights[lo:hi]
                        positions, seq = b.positions[lo:hi], b.seq_of_row[lo:hi]
                        mask = None if candidates is None else candidates[lo:hi]
                        selected, counts = selection[0][lo:hi], selection[1][lo:hi]
                    scores = native.index_scores(tq, lp.index_k.k, plan.table, tw, positions, seq,
                        plan.comp_lens, out=_ws(a, st.float32, hi - lo, tile, plan.stride, plan.stride_cap),
                        ratio=self.ratio, candidates=mask if self.layer > g.candidate_source_layer else None,
                        candidate_block=g.candidate_block_size)
                    if self.layer == g.candidate_source_layer:
                        assert mask is not None
                        block_scores, block_pos, block_lens = native.candidate_scores(scores,
                            positions=positions, lengths=plan.comp_lens, seq=seq, block=g.candidate_block_size,
                            width=mask.shape[1], arena=a)
                        ops.dsv4_indexer_topk_mask(block_scores, mask, block_pos,
                            block_lens, seq, 1, g.candidate_topk_blocks)
                    ops.dsv4_indexer_topk_mask(scores, None, positions, plan.comp_lens, seq,
                        self.ratio, g.index_topk, sel=selected, sel_cnt=counts)

    def forward(self, ctx: Dsv4Context, lp: LayerPools, x: st.Tensor, rot: tuple[st.Tensor, st.Tensor],
                selection: tuple[st.Tensor, st.Tensor], candidates: st.Tensor | None) -> st.Tensor:
        a, b, g = ctx.arena, ctx.batch, self.geo
        out = a.new(ctx.M, g.hidden)
        with a.frame():
            qr = self.q_norm(ctx, self.q_a(ctx, x))
            plan = None
            if self.ratio:
                assert b.plans is not None
                plan = b.plans[self.ratio]
            if not (b.ced_stage == "replay" and self.layer == max(g.kv_source_layers)):
                self.write_kv(ctx, lp, x, rot)
            compressed = plan if plan is not None and plan.max_n_comp > 0 else None
            if compressed is not None and self.index_q is not None:
                self._index(ctx, lp, x, qr, compressed, rot, selection, candidates)
            q = self.q_b(ctx, qr).view(ctx.M, 64, 512)
            ops.dsv4_rope_tail(q, *rot)
            if b.block_q:
                assert ctx.cache is not None
                attended = ops.dsv4_attention(q, lp.raw.k, cu=b.cu_seqlens, table=b.block_tables,
                    lens=b.seq_lens, qmap=b.q_block_map, q_blocks=b.total_q_blocks, scale=1.0 / math.sqrt(512),
                    sinks=self.sinks, window=g.sliding_window, page=ctx.cache.block_size, block_q=True, arena=a)
            else:
                comp = lp.comp if compressed is not None else None
                attended = native.attention(q, lp.raw.k, b.block_tables, b.positions, b.seq_of_row,
                    self.sinks, window=g.sliding_window, arena=a, split=ctx.path == ops.Path.DECODE,
                    compressed=comp.k if comp is not None else None,
                    comp_table=compressed.table if compressed is not None else None,
                    selection=selection[0] if compressed is not None else None,
                    counts=selection[1] if compressed is not None else None, start=b.swa_start)
            with a.frame():
                low = q.view(-1)
                path, need, _ = output_projection_plan(ctx.M, ctx.path, low.nbytes)
                scratch = a.flat(need, st.uint8)
                return ops.dsv4_o_proj(attended.view(ctx.M, -1), *rot,
                    [p.weight for p in self.o_a], self.o_b.weight,
                    out=out, scratch=scratch, path=path, low=low, fp8=True, fp8_b=self.o_b.fp8)

    def write_kv(self, ctx: Dsv4Context, lp: LayerPools, x: st.Tensor, rot: tuple[st.Tensor, st.Tensor]) -> None:
        with ctx.arena.frame():
            self.project_kv(ctx, x, *rot, lp.raw, ctx.batch.slot_mapping)
            if self.compressor is not None:
                assert ctx.batch.plans is not None
                self._compress(ctx, lp, x, ctx.batch.plans[self.ratio])

    def project_kv(self, ctx: Dsv4Context, x: st.Tensor, cos: st.Tensor, sin: st.Tensor, dest: Pool,
                   slots: st.Tensor) -> None:
        raw = self.kv_norm(ctx, self.kv(ctx, x))
        ops.dsv4_rope_tail(raw.view(ctx.M, 1, self.geo.kv_dim), cos, sin)
        native.fp8_quant(raw)
        dest.write(raw, slots)


class Layer(nn.Module):
    def __init__(self, attn: Attention, moe: MoE | VQMoE | DSparkMoE, attn_norm: RMSNormRows,
                 hc_attn: HyperMix, hc_ffn: HyperMix, engram: Engram | None = None) -> None:
        super().__init__()
        self.attn, self.moe, self.attn_norm = attn, moe, attn_norm
        self.hc_attn, self.hc_ffn, self.engram = hc_attn, hc_ffn, engram

    def forward(self, ctx: Dsv4Context, lp: LayerPools, streams: st.Tensor, pre: st.Tensor,
                rot: tuple[st.Tensor, st.Tensor], *, spare: st.Tensor | None,
                mixes: tuple[st.Tensor, st.Tensor], selection: tuple[st.Tensor, st.Tensor],
                candidates: st.Tensor | None, engram_rows: EngramRows | None) -> tuple[st.Tensor, st.Tensor]:
        if self.engram is not None:
            self.engram(ctx, streams, engram_rows)
        output = streams if spare is not None else None
        for i, (mix, dest) in enumerate(((self.hc_attn, spare), (self.hc_ffn, output))):
            # Planned encoder outputs can reuse attention scratch after the branch finishes.
            with contextlib.nullcontext() if dest is None else ctx.arena.frame():
                next_mix = mix(ctx, streams, split=mixes[i])
                folded = ops.dsv4_hc_weighted_sum(streams, pre, arena=ctx.arena)
                if i == 0:
                    update = self.attn(ctx, lp, self.attn_norm(ctx, folded), rot, selection, candidates)
                else:
                    update = self.moe(ctx, folded)
                streams = ops.dsv4_hc_expand(update, streams, next_mix[:, 4:8], next_mix[:, 8:],
                                             out=dest, arena=ctx.arena)
            pre = next_mix[:, :4]
        return streams, pre

    def write_kv(self, ctx: Dsv4Context, lp: LayerPools, streams: st.Tensor, pre: st.Tensor,
                 rot: tuple[st.Tensor, st.Tensor]) -> None:
        with ctx.arena.frame():
            folded = ops.dsv4_hc_weighted_sum(streams, pre, arena=ctx.arena)
            self.attn.write_kv(ctx, lp, self.attn_norm(ctx, folded), rot)


class DeepSeekV41ForCausalLM(nn.Module):
    @staticmethod
    def runtime() -> DeepSeekRuntime:
        from .runtime import DeepSeekRuntime
        return DeepSeekRuntime()

    mtp = None
    config: dict
    moe_offload_plan: Store | None

    def __init__(self, geo: DeepSeekV4Geometry, layers: list[Layer], embed: st.Tensor | VocabEmbedding,
                 norm: RMSNormRows, head: ops.KQuantExpertWeight, rope: Rope, engram: Tables | None) -> None:
        super().__init__()
        self.geo, self.layers = geo, nn.ModuleList(layers)
        self.embed = embed if isinstance(embed, VocabEmbedding) else VocabEmbedding(embed)
        self.norm, self.rope = norm, rope
        self.head, self.lm_head, self.engram = head, LMHead(head, geo.vocab_size), engram
        self.moe_cache_store = None

    @with_forward_context
    def forward(self, ctx: Dsv4Context, *, embedded: st.Tensor | None = None,
                pre_head: st.Tensor | None = None) -> st.Tensor:
        a, b, g = ctx.arena, ctx.batch, self.geo
        assert ctx.cache is not None and ctx.cache.plan is not None and b.plans is not None
        replay = b.ced_stage == "replay"
        encoder = b.ced_stage == "encoder"
        trace = ops.tracing()
        plan = trace if trace is not None else a.planner.active
        transient = encoder and getattr(plan, "lifetimes", None) == "uses"
        streams = a.new(ctx.M, g.hc_mult, g.hidden)
        spare = None if transient else a.like(streams)
        rotations = (self.rope(ctx, b.positions, False), self.rope(ctx, b.positions, True))
        mixes = (a.new(ctx.M, 24, dtype=st.float32), a.new(ctx.M, 24, dtype=st.float32))
        pre = native.hc_init(mixes[1], ctx.cache.plan.ced.pre[0, :ctx.M] if replay else None)[:, :4]
        selection = (a.new(ctx.M, mask_stride(g.index_topk), dtype=st.int32), a.new(ctx.M, dtype=st.int32))
        candidate_stride = (mask_stride(-(-ctx.cache.plan.mask_cap[1] // g.candidate_block_size))
                            if 1 in b.plans else 0)
        candidates = None if encoder else a.new(ctx.M, candidate_stride, dtype=st.int8)
        engram_rows = (self.engram.prepare(ctx) if self.engram is not None
                       and not replay and not b.engram_inputs else None)
        cut = max(g.kv_source_layers, default=0)
        if replay:
            ops.copy_tensor(streams, ctx.cache.plan.ced.streams[0, :ctx.M])
        else:
            if embedded is None:
                with a.frame():
                    hidden = self.embed(b.input_ids, arena=a)
                    if b.embeds is not None:
                        ops.index_copy(hidden, 0, b.embed_rows, b.embeds)
                    ops.dsv4_hc_broadcast(hidden, out=streams)
            else:
                ops.dsv4_hc_broadcast(embedded, out=streams)
        lo, hi = (cut if replay else 0), (cut if encoder else len(self.layers))
        for i in range(lo, hi):
            layer = self.layers[i]
            if embedded is None:
                ctx.tap_streams(streams, i)
            rot = rotations[bool(layer.attn.ratio)]
            streams, pre = layer(ctx, ctx.cache.layers[i], streams, pre, rot, spare=spare, mixes=mixes,
                                 selection=selection, candidates=candidates, engram_rows=engram_rows)
        if self.engram is not None and engram_rows is not None and b.ple_lookahead is not None:
            self.engram.prefetch_next(ctx)
        if encoder:
            # Decoder layers share global KV, so build it before discarding encoder rows.
            layer = self.layers[cut]
            layer.write_kv(ctx, ctx.cache.layers[cut], streams, pre, rotations[bool(layer.attn.ratio)])
            ctx.cache.plan.ced.append(ctx, streams, pre)
        if not replay:
            ctx.cache.plan.slide(b.plans)
        if encoder:
            return streams[-1:, 0]
        if b.last_row is not None:
            streams = ops.gather_rows(streams, b.last_row)
            pre = ops.gather_rows(pre, b.last_row)
        folded = ops.dsv4_hc_weighted_sum(streams, pre, arena=a)
        if pre_head is not None:
            ops.copy_tensor(pre_head, folded)
        return self.norm(ctx, folded)


class DSparkMoE(nn.Module):
    def __init__(self, rd: GGUFReader, p: str, geo: DeepSeekV4Geometry, norm: RMSNormRows) -> None:
        super().__init__()
        if (geo.hidden, geo.moe_inter, geo.moe_num_experts, geo.moe_topk, geo.moe_num_shared,
            geo.routed_scaling_factor, geo.norm_topk_prob, geo.scoring_func, geo.swiglu_limit,
            geo.swiglu_limit_shexp) != (5120, 2304, 128, 3, 1, 1.5, True, "sqrt_softplus", 10, 10):
            raise ops.SnowLLMError("unsupported DSpark MXFP4 routing")
        self.norm = norm
        router = p + "ffn_gate_inp.weight"
        if not rd.gguf.is_bf16_exact(router):
            raise ops.SnowLLMError(f"{router} requires FP32 routing")
        self.router = rd.tensor(router)
        self.bias = rd.tensor(p + "exp_probs_b.bias", st.float32)
        self.routed, self.shared = [], []
        for part, shape in (("gate", (2304, 5120)), ("up", (2304, 5120)), ("down", (5120, 2304))):
            name = p + f"ffn_{part}_exps.weight"
            t = rd.gguf[name]
            if t.shape != (128, *shape) or t.quant.name != "MXFP4":
                raise ops.SnowLLMError(f"unsupported {name}: {t.shape} {t.quant.name}")
            self.routed.append(rd.raw(name))
            self.shared.append(rd.tensor(p + f"ffn_{part}_shexp.weight"))

    def forward(self, ctx: Dsv4Context, folded: st.Tensor) -> st.Tensor:
        x = self.norm(ctx, folded)
        return native.dspark_mxfp4(ctx.arena, x, self.router, self.bias, self.routed, self.shared)


def _check_iq_layer(g: GGUF, geo: DeepSeekV4Geometry, layer: int) -> None:
    prefix = f"blk.{layer}."
    h, inter, experts = geo.hidden, geo.moe_inter, geo.moe_num_experts

    def require(name: str, shape: tuple[int, ...], formats: set[str]) -> str:
        t = g[prefix + name]
        if t.shape != shape or t.quant.name not in formats:
            raise ops.SnowLLMError(f"unsupported {prefix}{name}: {t.shape} {t.quant.name}")
        return t.quant.name

    iq = {"IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S"}
    gate = require("ffn_gate_exps.weight", (experts, inter, h), iq)
    require("ffn_up_exps.weight", (experts, inter, h), {gate})
    require("ffn_down_exps.weight", (experts, h, inter), iq)
    shared_formats = {"Q5_K", "Q6_K", "Q8_0"}
    shared = require("ffn_gate_shexp.weight", (inter, h), shared_formats)
    require("ffn_up_shexp.weight", (inter, h), {shared})
    require("ffn_down_shexp.weight", (h, inter), shared_formats)
    require("exp_probs_b.bias", (experts,), {"F32"})
    require("ffn_gate_inp.weight", (experts, h), {"F32", "BF16"})
    if not g.is_bf16_exact(prefix + "ffn_gate_inp.weight"):
        raise ops.SnowLLMError(f"{prefix}router weights require FP32 routing")
    require("attn_output_a.weight", (geo.o_groups * geo.o_lora_rank, geo.q_dim // geo.o_groups),
            {"Q4_K", "Q5_K", "Q6_K"})
    if layer in geo.engram_layer_ids:
        require("engram_gate.weight", (geo.hc_mult, h), {"F32"})
        require("engram_kv.weight", ((geo.hc_mult + 1) * h, 6144), {"Q6_K"})


def load(rd: GGUFReader, geo: DeepSeekV4Geometry, progress: Progress = None,
         device_map: placement.DeviceMap | None = None, *,
         target: DeepSeekV41ForCausalLM | DeepSeekV4ForCausalLM | SimpleNamespace | None = None,
         tables: Tables | None = None) -> DeepSeekV41ForCausalLM:
    from .. import placement
    from .engram import Engram, Tables
    from .weights import KQUANT, _bf16, _f32, _moe, _output_a
    embedded = rd.gguf.arch == "deepseek41"
    draft = rd.gguf.arch == "dflash" and target is not None
    if draft:
        from ..._capi import lib
        if not hasattr(lib, "snowllm_dspark_mxfp4"):
            raise ops.SnowLLMError("MXFP4 DSpark requires a newer SnowLLM-Kernels build")
    if embedded:
        from ..._capi import lib
        if not (hasattr(lib, "snowllm_moe_compact_iq_role_bytes") or
                hasattr(lib, "snowllm_moe_compact_iq_bytes")):
            raise ops.SnowLLMError("deepseek41 IQ experts require a newer SnowLLM-Kernels build")
    for i in range(geo.num_layers):
        if embedded:
            _check_iq_layer(rd.gguf, geo, i)
            continue
        if draft:
            continue
        if f"blk.{i}.ffn_exps_vq.blob" not in rd.gguf:
            raise ops.SnowLLMError("V4.1 currently requires VQ routed experts")
        if target is None and rd.gguf[f"blk.{i}.attn_output_a.weight"].quant.name != "Q4_K":
            raise ops.SnowLLMError("V4.1 currently requires Q4_K attention output projections")
    if tables is None and geo.engram_layer_ids:
        tables = Tables(rd.gguf)
    rope, layers = Rope(geo), []
    for i in range(geo.num_layers):
        p = f"blk.{i}."
        with placement.place(device_map, "dense", i):
            def norm(name: str) -> RMSNormRows:
                return RMSNormRows(_bf16(rd, p + name))

            def mix(stem: str) -> HyperMix:
                return HyperMix(rd.tensor(p + stem + "_fn.weight", st.float32).view(24, -1),
                                _f32(rd, p + stem + "_scale.weight"),
                                _f32(rd, p + stem + "_base.weight"), geo)

            source = i in geo.kv_source_layers
            indexed = i in geo.index_source_layers
            compressor = (Compressor(None, _f32(rd, p + "attn_compressor_norm.weight"), 512,
                                     geo.compress_ratios[i]) if source else None)
            o_a = []
            name = p + "attn_output_a.weight"
            group_k = geo.q_dim // geo.o_groups
            if rd.gguf[name].quant.name in ("Q4_K", "Q5_K", "Q6_K"):
                o_a = [Linear(geo.o_lora_rank, group_k, quant)
                       for quant in _output_a(rd, p, geo)]
            else:
                weight = rd.tensor(name, st.bfloat16)
                for group in range(geo.o_groups):
                    start = group * geo.o_lora_rank
                    o_a.append(Linear.from_bf16(weight[start:start + geo.o_lora_rank]))
                del weight
            attn = Attention(geo, i, linear(rd, p + "attn_q_a.weight", which=ops.Dsv4Proj.Q_A),
                linear(rd, p + "attn_q_b.weight", which=ops.Dsv4Proj.Q_B),
                linear(rd, p + "attn_kv.weight", which=ops.Dsv4Proj.KV), norm("attn_q_a_norm.weight"), norm("attn_kv_a_norm.weight"),
                o_a, linear(rd, p + "attn_output_b.weight", which=ops.Dsv4Proj.O_B), _f32(rd, p + "attn_sinks.weight"),
                compressor,
                linear(rd, p + "attn_compressor_kv.weight", fp32=geo.compress_ratios[i] > 1) if source else None,
                linear(rd, p + "attn_compressor_gate.weight", fp32=True) if source and geo.compress_ratios[i] > 1 else None,
                linear(rd, p + "indexer.attn_q_b.weight", which=ops.Dsv4Proj.INDEX_Q_B) if indexed else None,
                linear(rd, p + "indexer.proj.weight", which=ops.Dsv4Proj.INDEX_PROJ) if indexed else None,
                linear(rd, p + ("indexer.attn_k.weight" if embedded else "indexer.wk.weight")) if source else None,
                norm("indexer.k_norm.weight") if source else None)
            attn.rope = rope
            engram = None
            if i in geo.engram_layer_ids:
                if embedded:
                    weight = rd.tensor(p + "engram_gate.weight", st.float32)
                    projection = linear(rd, p + "engram_kv.weight")
                else:
                    weight = rd.tensor(p + "engram_q.weight", st.float32) * rd.tensor(p + "engram_k.weight", st.float32)
                    projection = linear(rd, p + "engram_wkv.weight")
                assert tables is not None
                engram = Engram(tables, i, projection, weight)
            attn_norm, hc_attn, hc_ffn = norm("attn_norm.weight"), mix("hc_attn"), mix("hc_ffn")
        moe = (DSparkMoE(rd, p, geo, norm("ffn_norm.weight")) if draft else
               _moe(rd, p, geo, False, norm("ffn_norm.weight"), device_map, i))
        layers.append(Layer(attn, moe, attn_norm, hc_attn, hc_ffn, engram))
        if progress is not None:
            progress(i + 1, geo.num_layers)
    if embedded and ops.drying() is None:
        # Avoid pinning the released expert packing slab with the long-lived embedding and LM head.
        from ..._platform import release_device_cache
        release_device_cache()
    if target is not None:
        embed = target.embed if isinstance(target.embed, VocabEmbedding) else target.embed.weight
    elif rd.gguf["token_embd.weight"].quant.name == "Q4_K":
        embed = VocabEmbedding(rd.raw("token_embd.weight").view(geo.vocab_size, geo.hidden // 256 * 144), 4)
    else:
        embed = rd.tensor("token_embd.weight").view(geo.vocab_size, geo.hidden)
    if target is not None:
        head = target.head
    else:
        with placement.place(device_map, "head"):
            head = ops.lm_head_kquant_shuffle_weight(rd.raw("output.weight"), KQUANT[rd.gguf["output.weight"].quant.name])
    return DeepSeekV41ForCausalLM(geo, layers, embed, RMSNormRows(_bf16(rd, "output_norm.weight")), head, rope, tables)
