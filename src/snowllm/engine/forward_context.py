# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from .. import ops
from ..ops.deepseek41 import attention_scratch_bytes

PLAN_MAIN = ("main",)
PLAN_MTP = ("mtp",)
PLAN_MTP_DECODE = ("mtp_decode",)
PLAN_MTP_SELECTED = ("mtp-decode-selected-head",)
PLAN_DECODE = ("decode",)
PLAN_DRAFT = ("draft",)


def i32(x: object) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int32, device="cuda")


def i64(x: object) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int64, device="cuda")


def positions(p: list[int]) -> torch.Tensor:
    return i64(list(p)*3).view(3,len(p))


class DecodeShape(NamedTuple):
    B: int
    T: int
    chunk: bool = False
    lengths: tuple[int, ...] = ()


def plain_decode_shapes(max_num_seqs: int) -> list[DecodeShape]:
    return [DecodeShape(n, 1) for n in range(1, max_num_seqs + 1)]


@dataclass
class Batch:
    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    is_prefill: bool
    num_tokens: int
    state_indices: torch.Tensor
    num_accepted: torch.Tensor | None = None
    last_row: torch.Tensor | None = None
    cu_seqlens: torch.Tensor | None = None
    has_state: torch.Tensor | None = None
    total_q_blocks: int = 0
    q_block_map: torch.Tensor | None = None
    need_logits: bool = True
    embeds: torch.Tensor | None = None
    embed_rows: torch.Tensor | None = None
    ckpt_at: torch.Tensor | None = None
    ckpt_slots: torch.Tensor | None = None
    ckpt_n: int = 0
    chunk_decode: bool = False
    varlen_decode: bool = False
    roll_forward: bool = False
    seq_of_row: torch.Tensor | None = None
    prev_ids: list[list[int]] | None = None
    host_ids: list[int] | None = None
    host_seq_lens: list[int] | None = None
    host_cu_seqlens: list[int] | None = None
    engram_inputs: tuple[torch.Tensor, ...] = ()
    ple_ready: torch.cuda.Event | None = None
    ple_lookahead: tuple[list[int], list[int]] | None = None
    carry_source_offset: int = 0
    plans: dict | None = None
    inplace: bool = False
    split: bool = False
    block_q: bool = False
    ced_stage: str = "full"
    ced_keep: int = 0
    swa_start: int = 0
    v41_microbatches: int = 0
    image_ranges: tuple = ()
    image_lookahead: torch.Tensor | None = None
    greedy_draft: bool = False
    verify: bool = False
    linear_table: torch.Tensor | None = None
    linear_start: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return self.seq_lens.numel()

    @property
    def tokens_per_req(self) -> int:
        return self.input_ids.numel() // self.batch_size

    @property
    def varlen_attn(self) -> bool:
        return self.varlen_decode or ops.paged_attention_varlen(
            self.is_prefill,self.tokens_per_req,self.chunk_decode)


@dataclass
class ForwardContext:
    batch: Batch
    M: int
    eps: float
    path: ops.Path
    arena: ops.Arena
    plan_key: tuple
    defer_end: bool = False

    x: torch.Tensor | None = None
    decode_plan: torch.Tensor | None = None
    attention_prepared: torch.Tensor | None = None
    decode_ws: torch.Tensor | None = None
    decode_ws_bytes: int = 0
    num_slots: int = 0
    block_size: int = 0
    kv_int8: bool = False
    kv_nvfp4: bool = field(default=False, kw_only=True)
    mscale: torch.Tensor | None = None

    residual: torch.Tensor | None = None
    blk: torch.Tensor | None = None
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None

    taps: torch.Tensor | None = None
    tap_at: dict | None = None

    @property
    def decode(self) -> bool:
        return not self.batch.is_prefill

    def streams(self, a: ops.Arena, M: int) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.x.shape[1]
        return a.new(M, H), a.new(M, H)

    def begin_plan(self, *, required: bool = False) -> None:
        if self.arena is None:
            return
        planned = self.arena.planner.begin(self.plan_key)
        self.arena.reset()
        if required and not planned:
            raise ops.SnowLLMError("activation plan is missing for this batch")

    def end_plan(self) -> None:
        if self.arena is not None:
            self.arena.end_plan()

    def open(self) -> None:
        self.begin_plan()
        a, M = self.arena, self.M
        self.residual, self.blk = self.streams(a, M)
        self.cos = a.new(M, 64, dtype=torch.float32)
        self.sin = a.new(M, 64, dtype=torch.float32)
        b = self.batch
        self.attention_prepared = None
        if self.decode_plan is not None and not b.is_prefill:
            self.attention_prepared = ops.paged_attention_prepare(b.seq_lens,b.tokens_per_req,
                self.num_slots,self.block_size,b.varlen_attn,a)

    def close(self) -> None:
        if not self.defer_end:
            self.end_plan()

    def apply_mscale(self) -> None:
        self.cos.mul_(self.mscale)
        self.sin.mul_(self.mscale)

    def tap_streams(self, streams: torch.Tensor, layer: int) -> None:
        j = self.tap_at.get(layer) if self.tap_at is not None else None
        if j is not None:
            hidden = streams.shape[-1]
            ops.dspark_tap_mean(streams, self.taps[:self.M, j * hidden:(j + 1) * hidden])


class QsaStep(NamedTuple):
    resume: torch.Tensor
    snaps: torch.Tensor
    pos: torch.Tensor
    comp: torch.Tensor
    weights: torch.Tensor
    cells: torch.Tensor


@dataclass
class Qwen4ExpContext(ForwardContext):
    geo: object = None
    max_prefill_seqs: int = 0
    ple_emb: torch.Tensor | None = None
    ple_prepared: torch.Tensor | None = None
    ple_fused: bool = False
    ple_has_state: torch.Tensor | None = None
    stream_buf: torch.Tensor | None = None
    inv_freq: torch.Tensor | None = None
    qsa_max_blocks: int = 0
    qsa_seq_of_row: torch.Tensor | None = None
    qsa_cu_seqlens: torch.Tensor | None = None
    qsa_lens: list | None = None
    qsa_jobs: object = None
    qsa_job_row: torch.Tensor | None = None
    qsa: QsaStep | None = None
    hc_xn: torch.Tensor | None = None
    xn_live: bool = False

    def open(self) -> None:
        super().open()
        a, b, g, M = self.arena, self.batch, self.geo, self.M
        self.xn_live = False
        self.hc_xn = None if b.is_prefill else a.new(M, g.hc_count, g.hidden)
        self.qsa_jobs = ops.qsa_job_descriptors(self.qsa_lens)
        self.qsa_job_row = None
        if self.qsa_lens and b.cu_seqlens is not None and ops.qsa_prefill_metadata_available():
            self.qsa_job_row = a.new(M, dtype=torch.int32)
        self.qsa = QsaStep(*ops.qsa_metadata(b.state_indices,b.positions,b.seq_lens,M,
            g.index_ratio,g.index_n_heads,1.0/math.sqrt(float(g.index_head_dim)),b.is_prefill,a,
            max_prefill_seqs=self.max_prefill_seqs,cu=b.cu_seqlens,job_row=self.qsa_job_row))

    def take_xn(self) -> torch.Tensor | None:
        live, self.xn_live = self.xn_live, False
        return self.hc_xn if live else None

    def streams(self, a: ops.Arena, M: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geo
        carrier = (a.new(M, g.hc_count, g.hidden) if self.stream_buf is None
                   else self.stream_buf[:M])
        return carrier, a.new(M, g.hidden)


@dataclass
class Glm5NextContext(ForwardContext):
    num_spec: int = 0
    embedded: torch.Tensor | None = None
    sparse: object = None
    hidden: torch.Tensor | None = None
    head_hidden: torch.Tensor | None = None
    draft_hidden: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    last_hidden: torch.Tensor | None = None
    scratch: Callable[[int], torch.Tensor] | None = None
    ws: torch.Tensor | None = None
    embedding_weight: torch.Tensor | None = None
    next_ids: torch.Tensor | None = None
    max_pools: int = 0
    require_plan: bool = False
    plan_workspace: bool = True

    def open(self) -> None:
        from ..ops.glm5_next import prepare_embedding
        self.begin_plan(required=self.require_plan)
        self.embedded, self.sparse = prepare_embedding(
            self.batch,self.embedding_weight,self.max_pools,self.next_ids,self.arena)
        if self.next_ids is None and self.batch.embeds is not None:
            ops.index_copy(self.embedded, 0, self.batch.embed_rows, self.batch.embeds)

    def workspace(self, n: int) -> None:
        if self.arena is None or not self.plan_workspace:
            self.ws = self.scratch(n)
        else:
            self.ws = self.arena.workspace(n,'workspace:glm')


@dataclass
class Dsv4Context(ForwardContext):
    modality_runs: tuple = ()
    cache: object = None
    geo: object = None
    decode_max_m: int = 1
    embedded: torch.Tensor | None = None
    pre_head: torch.Tensor | None = None
    rot: dict | None = None

    banks: tuple[torch.Tensor, torch.Tensor | None] | None = None
    hidden: torch.Tensor | None = None

    def open(self) -> None:
        self.begin_plan()
        a, t, g = self.arena, self.M, self.geo
        trace = ops.tracing()
        plan = trace if trace is not None else a.planner.active
        transient = self.batch.ced_stage == "encoder" and getattr(plan, "lifetimes", None) == "uses"
        self.banks = (a.new(t, g.hc_mult, g.hidden), None if transient else a.new(t, g.hc_mult, g.hidden))
        self.hidden = (None if self.batch.ced_stage == "replay" or getattr(g, "v41", False) else
                       self.embedded if self.embedded is not None else a.new(t, g.hidden))

    def close(self) -> None:
        self.rot = self.banks = self.hidden = None
        self.mixes = self.pre_mix = self.selection = self.selection_counts = None
        self.candidates = self.engram_rows = None
        super().close()


class Dsv4Walker:
    def __init__(self, arena: ops.Arena | None = None, decode_max_m: int = 1) -> None:
        self.arena = arena if arena is not None else ops.Arena()
        self.decode_max_m = max(1, int(decode_max_m))
        self.tap_at: dict[int, int] = {}
        self.taps: torch.Tensor | None = None

    def set_decode_max_m(self, rows: int) -> None:
        self.decode_max_m = max(1, int(rows))

    def context(self, stack: object, b: Batch, cache: object, tag: tuple = PLAN_MAIN,
                embedded: torch.Tensor | None = None,
                pre_head: torch.Tensor | None = None, *, path: ops.Path | None = None) -> Dsv4Context:
        if b.ced_stage == "encoder":
            b.ced_keep = cache.plan.ced.retained(b)
        path = (ops.Path.PREFILL if b.is_prefill else ops.Path.DECODE) if path is None else path
        ctx = Dsv4Context(
            batch=b, M=b.input_ids.numel(), eps=stack.geo.eps,
            path=path,
            arena=self.arena, plan_key=self.plan_key(b, tag, embedded, geo=stack.geo, path=path),
            cache=cache, geo=stack.geo, decode_max_m=self.decode_max_m, embedded=embedded,
            pre_head=pre_head, taps=self.taps, tap_at=self.tap_at)
        if b.image_ranges:
            from ..models.deepseek_v4.image_processing import modality_runs
            end = b.host_seq_lens[0]
            ctx.modality_runs = modality_runs(b.image_ranges, end-ctx.M, end)
        return ctx

    def bare_context(self, stack: object, rows: int) -> Dsv4Context:
        return Dsv4Context(batch=None, M=rows, eps=stack.geo.eps, path=ops.Path.DECODE,
                           arena=self.arena, plan_key=(), geo=stack.geo,
                           decode_max_m=self.decode_max_m)

    def plan_key(self, b: Batch, tag: tuple = PLAN_MAIN,
                 embedded: torch.Tensor | None = None, *, geo=None, path=None) -> tuple:
        tiles = ()
        projection = None
        projection_reuse = False
        path = (ops.Path.PREFILL if b.is_prefill else ops.Path.DECODE) if path is None else path
        if getattr(geo, "v41", False):
            from ..models.deepseek_v4.v41 import output_projection_plan
            rows = b.input_ids.numel()
            projection, _, projection_reuse = output_projection_plan(rows, path, rows * geo.q_dim * 2)
        if getattr(b, "v41_microbatches", 0):
            from ..models.deepseek_v4.v41 import index_score_tile_rows
            rows = b.input_ids.numel()
            tiles = tuple(-(-rows // index_score_tile_rows(rows, pl.stride_cap))
                          for _, pl in sorted(b.plans.items()))
        return (tag, b.inplace, b.is_prefill, path, b.last_row is not None, embedded is not None,
                b.split, tuple(sorted(self.tap_at)),
                b.input_ids.numel() == 1,
                projection,
                0 if b.is_prefill else attention_scratch_bytes(b.input_ids.numel(), True),
                ops.dsv4_projection_plan(b.input_ids.numel(),self.decode_max_m).path,
                getattr(b, "v41_microbatches", 0),
                b.ced_stage,
                b.ced_keep,
                projection_reuse,
                tiles,
                tuple((int(pl.keep_dst is not None), int(pl.n_new > 0), int(pl.max_n_comp > 0),
                       int(pl.keep_carry is not None),int(pl.keep_new is not None))
                      for _, pl in sorted(b.plans.items())))

    def plan_widths(self, widest: int, *, v41=False) -> tuple:
        cap = self.decode_max_m
        got = [1]
        if widest > 1:
            got.append(min(widest, cap))
        if widest > cap:
            got.append(widest)
        if v41:
            from .._capi import lib
            got.append(min(widest, lib.snowllm_dsv41_projection_decode_rows()))
        return tuple(sorted(set(got)))

    def plan_for(self, stack: object, ctx: Dsv4Context, after: int = 0) -> None:
        planner = self.arena.planner
        if planner.buf is None:
            return
        self.arena.plan(ctx.plan_key, ctx.M, lambda: stack(ctx), after,lifetimes='uses')

    def run(self, stack: object, tokens: torch.Tensor, positions: torch.Tensor,
            cache: object, *, ced: bool = True, final: bool = True,
            is_prefill: bool | None = None) -> torch.Tensor | None:
        first = int(positions[0].item())
        b = cache.plan.batch(tokens, positions, [first], [tokens.numel()], [0])
        prefill = first == 0 or tokens.numel() > 1 if is_prefill is None else is_prefill
        if getattr(stack.geo, "v41", False) and ced and not prefill:
            b.is_prefill = False
        elif getattr(stack.geo, "v41", False) and ced:
            b.ced_stage = "encoder"
            b.need_logits = final
            stack(self.context(stack, b, cache))
            if not final:
                return None
            b = cache.plan.ced.batch(b)
        return stack(self.context(stack, b, cache))
