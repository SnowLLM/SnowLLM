# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypeVar, cast

from snowllm import tensor as st

from .. import ops, snow
from ..ops.allocation import active_arena
from ..ops.deepseek41 import attention_scratch_bytes, output_projection_plan

if TYPE_CHECKING:
    from ..models.geometry import DeepSeekV4Geometry, Qwen4ExpGeometry
    from .cache import CacheStorage
    from .host_io import HostArena

PLAN_MAIN = ("main",)
PLAN_MTP = ("mtp",)
PLAN_MTP_DECODE = ("mtp_decode",)
PLAN_MTP_SELECTED = ("mtp-decode-selected-head",)
PLAN_DECODE = ("decode",)
PLAN_DRAFT = ("draft",)


_Forward = TypeVar("_Forward", bound=Callable[..., object])


def with_forward_context(forward: _Forward) -> _Forward:
    @wraps(forward)
    def run(self, ctx: "ForwardContext", *args, **kwargs):
        scope = ctx.arena if ctx.arena is not active_arena() else None
        try:
            ctx.open()
            if scope is not None:
                with scope.activate():
                    return forward(self, ctx, *args, **kwargs)
            return forward(self, ctx, *args, **kwargs)
        finally:
            ctx.close()

    return cast(_Forward, run)


def i32(x: object) -> st.Tensor:
    return snow.tensor(x, dtype=st.int32, device="cuda")


def i64(x: object) -> st.Tensor:
    return snow.tensor(x, dtype=st.int64, device="cuda")


def positions(p: list[int]) -> st.Tensor:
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
    input_ids: st.Tensor
    positions: st.Tensor
    slot_mapping: st.Tensor
    block_tables: st.Tensor
    seq_lens: st.Tensor
    is_prefill: bool
    num_tokens: int
    state_indices: st.Tensor
    num_accepted: st.Tensor | None = None
    last_row: st.Tensor | None = None
    cu_seqlens: st.Tensor | None = None
    has_state: st.Tensor | None = None
    total_q_blocks: int = 0
    q_block_map: st.Tensor | None = None
    need_logits: bool = True
    embeds: st.Tensor | None = None
    embed_rows: st.Tensor | None = None
    ckpt_at: st.Tensor | None = None
    ckpt_slots: st.Tensor | None = None
    ckpt_n: int = 0
    chunk_decode: bool = False
    varlen_decode: bool = False
    roll_forward: bool = False
    seq_of_row: st.Tensor | None = None
    prev_ids: list[list[int]] | None = None
    host_ids: list[int] | None = None
    host_seq_lens: list[int] | None = None
    host_cu_seqlens: list[int] | None = None
    engram_inputs: tuple[st.Tensor, ...] = ()
    ple_ready: st.cuda.Event | None = None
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
    image_lookahead: st.Tensor | None = None
    greedy_draft: bool = False
    verify: bool = False
    linear_table: st.Tensor | None = None
    linear_start: st.Tensor | None = None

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

    decode_plan: st.Tensor | None = None
    attention_prepared: st.Tensor | None = None
    decode_ws_bytes: int = 0
    num_slots: int = 0
    block_size: int = 0
    kv_int8: bool = False
    qsa_format: int = field(default=0, kw_only=True)
    mscale: st.Tensor | None = None

    taps: st.Tensor | None = None
    tap_at: dict | None = None

    @property
    def decode(self) -> bool:
        return not self.batch.is_prefill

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
        a = self.arena
        b = self.batch
        self.attention_prepared = None
        if self.decode_plan is not None and not b.is_prefill:
            self.attention_prepared = ops.paged_attention_prepare(b.seq_lens,b.tokens_per_req,
                self.num_slots,self.block_size,b.varlen_attn,a)

    def close(self) -> None:
        if not self.defer_end:
            self.end_plan()

    def tap_streams(self, streams: st.Tensor, layer: int) -> None:
        j = self.tap_at.get(layer) if self.tap_at is not None else None
        if j is not None:
            assert self.taps is not None
            hidden = streams.shape[-1]
            ops.dspark_tap_mean(streams, self.taps[:self.M, j * hidden:(j + 1) * hidden])


class QsaStep(NamedTuple):
    resume: st.Tensor
    snaps: st.Tensor
    pos: st.Tensor
    comp: st.Tensor
    weights: st.Tensor
    cells: st.Tensor


@dataclass
class Qwen4ExpContext(ForwardContext):
    geo: "Qwen4ExpGeometry" = field(kw_only=True)
    max_prefill_seqs: int = 0
    ple_emb: st.Tensor | None = None
    ple_prepared: st.Tensor | None = None
    ple_fused: bool = False
    ple_has_state: st.Tensor | None = None
    inv_freq: st.Tensor | None = None
    qsa_max_blocks: int = 0
    qsa_seq_of_row: st.Tensor | None = None
    qsa_cu_seqlens: st.Tensor | None = None
    qsa_lens: list | None = None
    qsa_inputs: "HostArena | None" = None
    qsa_jobs: object = None
    qsa_job_row: st.Tensor | None = None
    qsa: QsaStep | None = None

    def open(self) -> None:
        super().open()
        a, b, g, M = self.arena, self.batch, self.geo, self.M
        self.qsa_jobs = ops.qsa_job_descriptors(self.qsa_lens)
        self.qsa_job_row = None
        if self.qsa_lens and b.cu_seqlens is not None and ops.qsa_prefill_metadata_available():
            self.qsa_job_row = a.new(M, dtype=st.int32)
        self.qsa = QsaStep(*ops.qsa_metadata(b.state_indices,b.positions,b.seq_lens,M,
            g.index_ratio,g.index_n_heads,1.0/math.sqrt(float(g.index_head_dim)),b.is_prefill,a,
            max_prefill_seqs=self.max_prefill_seqs,cu=b.cu_seqlens,job_row=self.qsa_job_row))

    def close(self) -> None:
        if self.qsa_inputs is not None and ops.drying() is None:
            self.qsa_inputs.used()
        super().close()


@dataclass
class Glm5NextContext(ForwardContext):
    num_spec: int = 0
    scratch: Callable[[int], st.Tensor] | None = None
    max_pools: int = 0
    require_plan: bool = False
    plan_workspace: bool = True

    def open(self) -> None:
        self.begin_plan(required=self.require_plan)

    def workspace(self, n: int) -> st.Tensor:
        if self.arena is None or not self.plan_workspace:
            assert self.scratch is not None
            return self.scratch(n)
        return self.arena.workspace(n, 'workspace:glm')


@dataclass
class Dsv4Context(ForwardContext):
    modality_runs: tuple = ()
    plan_started: bool = False
    cache: "CacheStorage | None" = None
    geo: "DeepSeekV4Geometry" = field(kw_only=True)
    decode_max_m: int = 1

    def open(self) -> None:
        # DSpark's input metadata must stay live across the stack.
        if not self.plan_started:
            self.begin_plan()


@dataclass
class _DraftContext(Dsv4Context):
    # DSpark builds batch metadata inside the active plan, after creating the context.
    batch: Batch = field(init=False, repr=False, compare=False)


class _Dsv4Stack(Protocol):
    geo: "DeepSeekV4Geometry"

    def __call__(self, ctx: Dsv4Context, /) -> st.Tensor: ...


class Dsv4Walker:
    def __init__(self, arena: ops.Arena | None = None, decode_max_m: int = 1) -> None:
        self.arena = arena if arena is not None else ops.Arena()
        self.decode_max_m = max(1, int(decode_max_m))
        self.tap_at: dict[int, int] = {}
        self.taps: st.Tensor | None = None

    def context(self, stack: _Dsv4Stack, b: Batch, cache: "CacheStorage", tag: tuple = PLAN_MAIN,
                *, path: ops.Path | None = None) -> Dsv4Context:
        if b.ced_stage == "encoder":
            assert cache.plan is not None
            b.ced_keep = cache.plan.ced.retained(b)
        path = (ops.Path.PREFILL if b.is_prefill else ops.Path.DECODE) if path is None else path
        ctx = Dsv4Context(
            batch=b, M=b.input_ids.numel(), eps=stack.geo.eps,
            path=path,
            arena=self.arena, plan_key=self.plan_key(b, tag, geo=stack.geo, path=path),
            cache=cache, geo=stack.geo, decode_max_m=self.decode_max_m,
            taps=self.taps, tap_at=self.tap_at)
        if b.image_ranges:
            from ..models.deepseek_v4.image_processing import modality_runs
            assert b.host_seq_lens is not None
            end = b.host_seq_lens[0]
            ctx.modality_runs = modality_runs(b.image_ranges, end-ctx.M, end)
        return ctx

    def bare_context(self, stack: _Dsv4Stack, rows: int, key: tuple = ()) -> Dsv4Context:
        return _DraftContext(M=rows, eps=stack.geo.eps, path=ops.Path.DECODE,
                             arena=self.arena, plan_key=key, geo=stack.geo,
                             decode_max_m=self.decode_max_m)

    def plan_key(self, b: Batch, tag: tuple, *, geo: "DeepSeekV4Geometry", path: ops.Path) -> tuple:
        assert b.plans is not None
        plans = sorted(b.plans.items())
        rows = b.input_ids.numel()
        tiles = ()
        projection = None
        projection_reuse = False
        if geo.v41:
            projection, _, projection_reuse = output_projection_plan(rows, path, rows * geo.q_dim * 2)
        if b.v41_microbatches:
            from ..models.deepseek_v4.v41 import index_score_tile_rows
            tiles = tuple(-(-rows // index_score_tile_rows(rows, pl.stride_cap)) for _, pl in plans)
        return (tag, b.inplace, b.is_prefill, path, b.last_row is not None,
                b.split, tuple(sorted(self.tap_at)), rows == 1, projection,
                0 if b.is_prefill else attention_scratch_bytes(rows, True, exact=True),
                ops.dsv4_projection_plan(rows, self.decode_max_m).path,
                b.v41_microbatches, b.ced_stage, b.ced_keep, projection_reuse, tiles,
                tuple((int(pl.keep_dst is not None), int(pl.n_new > 0), int(pl.max_n_comp > 0),
                       int(pl.keep_carry is not None),int(pl.keep_new is not None))
                      for _, pl in plans))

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

    def plan_for(self, stack: _Dsv4Stack, ctx: Dsv4Context, after: int = 0) -> None:
        planner = self.arena.planner
        if planner.buf is None:
            return
        self.arena.plan(ctx.plan_key, ctx.M, lambda: stack(ctx), after,lifetimes='uses')

    def run(self, stack: _Dsv4Stack, tokens: st.Tensor, positions: st.Tensor,
            cache: "CacheStorage", *, ced: bool = True, final: bool = True,
            is_prefill: bool | None = None) -> st.Tensor | None:
        assert cache.plan is not None
        first = int(positions[0].item())
        b = cache.plan.batch(tokens, positions, [first], [tokens.numel()], [0])
        prefill = first == 0 or tokens.numel() > 1 if is_prefill is None else is_prefill
        if stack.geo.v41 and ced and not prefill:
            b.is_prefill = False
        elif stack.geo.v41 and ced:
            b.ced_stage = "encoder"
            b.need_logits = final
            stack(self.context(stack, b, cache))
            if not final:
                return None
            b = cache.plan.ced.batch(b)
        return stack(self.context(stack, b, cache))
