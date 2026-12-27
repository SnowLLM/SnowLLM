# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops, snow
from ...engine.cache import tensor
from ...engine.cache_resources import allocate_messages
from ...engine.forward_context import (
    PLAN_DECODE,
    PLAN_MAIN,
    PLAN_MTP_DECODE,
    Batch,
    DecodeShape,
    ForwardContext,
)
from ...engine.graphs import GraphCase, GraphInputs
from ...engine.host_io import HostArena
from ...engine.inputs import synthetic_batch
from ...engine.paged import PagedRuntime
from ...engine.prefix_cache import NoResidue, Residue, copy_window
from ...engine.request import Request
from ...engine.resources import (
    ActivationProbe,
    ActivationReservation,
    ProbeGroup,
    ResourceSet,
)
from ...engine.runtime import ForwardResult
from ...engine.speculative.state import MtpState
from ...errors import SnowLLMError
from ...ops.attention_full import paged_ring_window
from ...ops.gemma4_attention import layout, make_plan, supports_verify

if TYPE_CHECKING:
    from ...engine.runner import Runner
    from ...ops.gemma4_attention import AttentionPlan
    from ...ops.pools import Slabs
    from .model import CacheFor, Gemma4TextModel

    class _GemmaRunner(Runner):
        model: Gemma4TextModel
        d_sidx: st.Tensor
        window: int
        local_count: int
        local_shape: tuple[int, int]
        page_indices: list[int]
        verify_plans: dict[int, tuple[str]]
        verify_maps: dict[tuple[int, int], dict[bool, tuple[int, st.Tensor]]]
        sliding: st.Tensor
        full: st.Tensor
        windows: st.Tensor | None


_PLAN_VERIFY = ("gemma4_verify",)
_PLAN_VERIFY_PREFILL = ("gemma4_verify_prefill",)


class Gemma4Window(Residue):
    mid_walk = False

    def __init__(self, live: st.Tensor, saved: st.Tensor | None, lookback: int) -> None:
        self.live = live
        self.lookback = lookback
        self.saved = saved
        self.positions: dict[int, int] = {}

    def bytes_each(self) -> int:
        assert self.saved is not None
        return self.saved[0].nbytes

    def _copy(self, i: int, slot: int, end: int, restore: bool) -> None:
        live = self.live[:, :, slot]
        assert self.saved is not None
        saved = self.saved[i]
        page = live.size(3)
        start = max(0, end - self.lookback) // page
        stop = (end + page - 1) // page
        copy_window(live, saved, start, stop - start, restore, ops.copy_tensor)

    def save(self, i: int, slot: int, m: int, r: Request) -> bool:
        self._copy(i, slot, m, False)
        self.positions[i] = m
        return True

    def load(self, i: int, slot: int, raw_blocks: list[int] | None = None, held: object = None) -> None:
        self._copy(i, slot, self.positions[i], True)

    def drop(self, i: int) -> None:
        self.positions.pop(i, None)


class Gemma4Resources(ResourceSet):
    def allocate_messages(self, slabs: Slabs | None) -> None:
        r = self.r
        allocate_messages(r, slabs)
        r.verify_maps = {}
        if r.drafting:
            r.mtp_h = tensor(slabs, (r.max_num_seqs, r.geo.hidden), st.bfloat16)
            r.verify_maps = {(n, width): cast("GemmaRuntime", r.runtime)._query_maps(r, [width] * n)
                             for width, plan in r.verify_plans.items() if plan == _PLAN_VERIFY_PREFILL
                             for n in range(1, r.max_num_seqs + 1)}

    def __init__(self, runner: _GemmaRunner) -> None:
        super().__init__()
        self.r = r = runner
        self.messages = self.add(self.allocate_messages, [(r, ("d_ids", "d_slot", "d_seq", "d_bt",
            "d_sidx", "d_nacc", "d_pos", "d_cu", "_graph_inputs", "verify_maps", "mtp_h"))])
        self.cache = self.add(self.allocate_cache, [(r, ("full", "sliding"))])
        self.checkpoints = self.add(self.allocate_windows, [(r, ("windows",))])
        self.support = (self.messages,)

    def allocate_cache(self, slabs: Slabs | None, blocks: int) -> None:
        r = self.r
        cfg = r.model.config
        r.full = tensor(slabs, (len(r.model.layers) - r.local_count, 2, blocks, r.block_size,
                        cfg["num_global_key_value_heads"], cfg["global_head_dim"]), st.bfloat16)
        pages = (r.max_num_seqs, min(blocks, r.ring_pages)) if r.ring_pages else (blocks,)
        r.sliding = tensor(slabs, (r.local_count, 2, *pages, r.block_size, *r.local_shape),
                           st.bfloat16)

    def allocate_windows(self, slabs: Slabs | None, slots: int) -> None:
        r = self.r
        pages = ops.kv_blocks_for(r.window - 1 + r.block_size - 1, r.block_size)
        r.windows = (tensor(slabs, (slots, r.local_count, 2, pages, r.block_size, *r.local_shape),
                            st.bfloat16) if r.ring_pages and slots else None)


class AssistantState(MtpState):
    shared_kv = True
    adaptive_sources = True

    def reserve(self, window: int) -> None:
        if window:
            raise SnowLLMError("Gemma 4 MTP uses the target layer windows and requires --mtp-window 0")
        self.messages.reserve("slots", self.runner.max_num_seqs, st.int32)
        self.messages.reserve("position", 3)


class GemmaRuntime(PagedRuntime):
    limit_prefill = reserve_head = False
    plan_query_tiles = False
    mtp_state = AssistantState

    def configure(self, runner: Runner) -> None:
        runner = cast("_GemmaRunner", runner)
        if runner.draft_geo is not None or runner.kv_int8:
            raise SnowLLMError("Gemma 4 requires BF16 KV and its matching MTP assistant")
        runner.drafting = bool(runner.num_spec)
        if runner.drafting and runner.model.mtp is None:
            raise SnowLLMError("--num-spec requires the Gemma 4 26B-A4B assistant weights")
        runner.verify_plans = {width: _PLAN_VERIFY if supports_verify(width) else _PLAN_VERIFY_PREFILL
                             for width in range(2, runner.num_spec + 2)}
        runner.roll_forward = False
        runner.slots_per_request = 1

    def setup_resources(self, runner: Runner) -> None:
        runner = cast("_GemmaRunner", runner)
        cfg = runner.model.config
        runner.window = cfg["sliding_window"]
        runner.local_shape = cfg["num_key_value_heads"], cfg["head_dim"]
        runner.local_count = sum(runner.model.local)
        # All keys for a prefill chunk are stored before its first query reads the previous window.
        ring = ops.kv_blocks_for(runner.window - 1 + max(runner.max_prefill_tokens, runner.T), runner.block_size)
        runner.ring_pages = ring if ring * runner.max_num_seqs < runner._cache_blocks() else 0
        counts = {True: 0, False: 0}
        runner.page_indices = []
        for local in runner.model.local:
            runner.page_indices.append(counts[local])
            counts[local] += 1
        runner.resources = Gemma4Resources(runner)

    def prefix_residue(self, runner: Runner) -> Residue:
        runner = cast("_GemmaRunner", runner)
        return Gemma4Window(runner.sliding, runner.windows, runner.window - 1) if runner.ring_pages else NoResidue()

    def _query_maps(self, runner: Runner, lengths: list[int],
                    inputs: HostArena | None = None) -> dict[bool, tuple[int, st.Tensor]]:
        maps = {}
        for local, (_, dim) in runner.model.kv_geometry.items():
            tile = layout(dim, len(lengths))[0]
            maps[local] = (inputs.q_plan(("gemma4_queries", dim), lengths, tile) if inputs
                           else ops.prefill_q_plan(lengths, tile))
        return maps

    def reserve_inputs(self, runner: Runner, rows: int) -> None:
        messages = runner.history_inputs = runner.inputs or HostArena(fixed=True)
        if getattr(runner.model, "visual", None) is not None:
            messages.reserve("gemma4_image_lookahead", runner.max_prefill_tokens, st.int32)
        for _, dim in runner.model.kv_geometry.values():
            tile = min(layout(dim, n)[0] for n in range(1, runner.max_num_seqs + 1))
            n = runner.max_num_seqs + (runner.max_prefill_tokens - 1) // tile
            messages.reserve(("gemma4_queries", dim), 2*n, st.int32)

    def prepare_prefill(self, runner: Runner, batch: Batch, spans: Sequence[tuple[Request, int, int]]) -> None:
        messages = runner.history_inputs
        assert messages is not None
        messages.begin()
        if batch.embeds is not None:
            from .vision import image_lookahead
            batch.image_lookahead = messages.tensor("gemma4_image_lookahead", image_lookahead(spans), st.int32)
        batch.plans = self._query_maps(runner, [hi-lo for _, lo, hi in spans], messages)

    def _verification_cases(self, runner: _GemmaRunner, rows: int) -> Iterator[ActivationProbe]:
        cases = [(PLAN_MAIN, rows), (PLAN_DECODE, runner.max_num_seqs)]
        if runner.drafting:
            # Reserve the widest execution of each attention path used by this recipe.
            widest = {plan: width for width, plan in runner.verify_plans.items()}
            cases.extend((plan, width * runner.max_num_seqs) for plan, width in widest.items())
            cases.append((PLAN_MTP_DECODE, runner.max_num_seqs))
        for key, count in cases:
            prefill = key == PLAN_MAIN
            B = min(runner.max_num_seqs, count)
            lengths = [count // B + (i < count % B) for i in range(B)]
            batch = synthetic_batch(lengths, runner.max_blocks_per_seq, last_row=[0]*B,
                                    is_prefill=prefill, chunk_decode=key in (_PLAN_VERIFY, _PLAN_VERIFY_PREFILL))
            if prefill or key == _PLAN_VERIFY_PREFILL:
                batch.plans = self._query_maps(runner, lengths)
            def walk(b: Batch = batch,
                     draft: bool = key == PLAN_MTP_DECODE) -> st.Tensor | None | tuple[st.Tensor | None, st.Tensor]:
                if draft:
                    return runner._draft_eager(runner.mtp_h[:b.batch_size], b.input_ids, b)
                return runner._forward_eager(b)
            yield ActivationProbe(key, count, walk,
                                  lifetimes="uses" if runner.plan_activations else "references")

    @contextmanager
    def _activation_scope(self, runner: Runner, rows: int) -> Iterator[ActivationReservation]:
        runner = cast("_GemmaRunner", runner)
        with ops.dry_load(), runner.resources.cache.temporary(runner.ring_pages or 1):
            yield ActivationReservation([ProbeGroup(self._verification_cases(runner, rows))])

    def context(self, runner: Runner, batch: Batch, *, draft: bool = False) -> ForwardContext:
        runner = cast("_GemmaRunner", runner)
        if draft:
            key = PLAN_MTP_DECODE
        else:
            key = (PLAN_MAIN if batch.is_prefill else
                   runner.verify_plans[batch.tokens_per_req] if batch.chunk_decode else PLAN_DECODE)
        return ForwardContext(batch, batch.num_tokens, runner.model.eps,
                              ops.Path.PREFILL if batch.is_prefill else ops.Path.DECODE,
                              cast(ops.Arena, runner.arena), key)

    def _attention_caches(self, runner: _GemmaRunner, batch: Batch) -> CacheFor:
        ring = runner.sliding.size(3) if runner.ring_pages else 0
        table, mapping = batch.block_tables, batch.slot_mapping
        cu = batch.cu_seqlens if batch.is_prefill or batch.chunk_decode else None
        # Include every key the first query in a chunk may need and its partially used first page.
        queries = batch.num_tokens if batch.is_prefill else batch.tokens_per_req
        span = runner.window - 1 + queries + runner.block_size - 1
        if ring:
            local_mapping, local_table, local_lengths = paged_ring_window(
                batch.state_indices, batch.seq_lens, cu, batch.num_tokens, ring, span, runner.block_size)
        else:
            local_mapping = mapping
            local_table, local_lengths = ops.paged_window_view(table, batch.seq_lens, 0, span,
                                                               runner.block_size, end_offset=-1)
        verify_width = queries if batch.chunk_decode and runner.verify_plans[queries] == _PLAN_VERIFY else 0
        qmaps = (runner.verify_maps[batch.batch_size, batch.tokens_per_req]
                 if batch.chunk_decode and not verify_width and not batch.plans else batch.plans or {})
        vision = ({"image_lookahead": batch.image_lookahead}
                  if batch.is_prefill and getattr(batch, "image_lookahead", None) is not None else {})
        plans = {
            True: make_plan(cu, local_lengths, local_table, runner.local_shape[1],
                            qmaps.get(True), runner.window, verify_width=verify_width, **vision),
            False: make_plan(cu, batch.seq_lens, table, runner.model.config["global_head_dim"],
                             qmaps.get(False), 0, verify_width=verify_width),
        }

        def cache_for(index: int, local: bool) -> tuple[st.Tensor, st.Tensor, AttentionPlan]:
            cache = (runner.sliding if local else runner.full)[index]
            if local and ring:
                cache = cache.flatten(1, 2)
            return cache, local_mapping if local else mapping, plans[local]

        return cache_for

    def _active_model(self, runner: Runner) -> Gemma4TextModel:
        return getattr(runner.model, "planning_model", runner.model) if ops.drying() is not None else runner.model

    @snow.rewrite
    def forward(self, runner: Runner, ctx: ForwardContext) -> ForwardResult:
        runner = cast("_GemmaRunner", runner)
        ctx.begin_plan()
        batch = ctx.batch
        pages = self._attention_caches(runner, batch)
        def cache_for(i: int, local: bool) -> tuple[st.Tensor, st.Tensor, AttentionPlan]:
            return pages(runner.page_indices[i], local)
        model = self._active_model(runner)
        hidden = model.hidden(batch.input_ids, batch.positions[0], cache_for, batch.embeds, batch.embed_rows)
        normalized = out = None
        if snow.dynamic(batch.need_logits):
            selected = ops.gather_rows(hidden, cast(st.Tensor, batch.last_row)) if batch.is_prefill else hidden
            normalized = model.normalize(selected)
            out = model.logits_from_normalized(normalized)
        return ForwardResult(out, normalized if out is not None and runner.drafting else None)

    def draft(self, runner: Runner, ctx: ForwardContext, hidden: st.Tensor,
              next_ids: st.Tensor) -> tuple[st.Tensor, st.Tensor]:
        runner = cast("_GemmaRunner", runner)
        ctx.begin_plan()
        pages = self._attention_caches(runner, ctx.batch)
        def cache_for(local: bool) -> tuple[st.Tensor, AttentionPlan]:
            cache, _, plan = pages(-1, local)
            return cache, plan
        model = self._active_model(runner)
        assert model.mtp is not None
        state, logits = model.mtp(hidden, next_ids, ctx.batch.positions[0], cache_for,
                                  model.embed_tokens, state_out=runner.mtp_h[:ctx.M])
        return logits, state

    def _pad_batch(self, runner: Runner, B: int, T: int, chunk: bool = False) -> Batch:
        batch = super()._pad_batch(runner, B, T, chunk)
        batch.state_indices = cast("_GemmaRunner", runner).d_sidx[:B]
        return batch

    @staticmethod
    def _mtp_graph_key(batch: Batch) -> tuple[str, int]:
        return "gemma4_mtp", batch.batch_size

    def _graph_key(self, runner: Runner, batch: Batch, draft: bool = False) -> tuple | None:
        if draft:
            return self._mtp_graph_key(batch)
        return super()._graph_key(runner, batch)

    def _graph_cases(self, runner: Runner, shape: DecodeShape) -> Generator[GraphCase, None, None]:
        yield from super()._graph_cases(runner, shape)
        if runner.drafting:
            batch = self._pad_batch(runner, shape.B, 1)
            h = runner.mtp_h[:shape.B]
            values = self._graph_values(runner, batch)
            values["draft_hidden"] = h
            yield GraphCase(self._mtp_graph_key(batch), f"Gemma 4 MTP B={shape.B}",
                            lambda: runner._draft_eager(h, batch.input_ids, batch),
                            GraphInputs(values), draft=True)
