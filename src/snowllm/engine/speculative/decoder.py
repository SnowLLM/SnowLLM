# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from collections.abc import Callable
from itertools import groupby
from typing import TYPE_CHECKING, Generic, NamedTuple, Protocol, TypeVar

from snowllm import tensor as st

from ... import ops, snow
from ...defaults import SPEC_MAX_STEP_ROWS
from ...ops.attention_full import prefill_q_host_map
from ..block_manager import BlockAllocator, StateSlots, Staging, TableMirror
from ..dspark_schedule import PrefixScheduler
from ..forward_context import Batch, DecodeShape
from ..host_io import SchedulerInputs
from ..request import Request

if TYPE_CHECKING:
    from ..runner import Runner
    from ..sampler import Sampler


BlockTables = Callable[[list[list[int]]], st.Tensor]
BatchStaging = Staging | SchedulerInputs


def context_len(r: Request) -> int:
    return max(r.num_cached, r.num_prefilled) if r.prefilled else r.num_prefilled


def _should_capture_depth(batch: int, depth: int) -> bool:
    return batch == 1 or depth <= 7


def spec_capture_shapes(decoder: "Decoder", max_num_seqs: int) -> list[DecodeShape]:
    shapes = decoder.decode_shapes(max_num_seqs)
    planned = []
    for batch, group in groupby(shapes, key=lambda shape: shape.B):
        eligible = [shape for shape in group if _should_capture_depth(batch, shape.T - 1)]
        planned.extend(eligible or [DecodeShape(batch, 1)])
    return planned


class Verification(NamedTuple):
    batch: Batch
    states: list[int]
    drafts: st.Tensor
    offsets: st.Tensor
    ones: st.Tensor


class Decoder:
    chunk_decode = True
    uniform_verification = True
    runner: "Runner"
    sampler: "Sampler"
    slots: StateSlots
    tables: BlockTables
    stage: BatchStaging
    window: int
    sinks: int
    d_step_table: st.Tensor | None = None
    d_step_lens: st.Tensor

    def __init__(self, runner: "Runner", sampler: "Sampler | None", slots: StateSlots | None,
                 tables: BlockTables | None, stage: BatchStaging | None) -> None:
        self.runner = runner
        self.accept_hist: list[int] = []
        # Workspace probes run before the request and KV pools are available.
        if sampler is not None:
            self.sampler = sampler
        if slots is not None:
            self.slots = slots
        if tables is not None:
            self.tables = tables
        if stage is not None:
            self.stage = stage

    def step_rows(self, n: int) -> tuple[int, ...]:
        raise NotImplementedError

    def decode_shapes(self, max_num_seqs: int) -> list[DecodeShape]:
        return [DecodeShape(n, T, self.chunk_decode)
                for n in range(1, max_num_seqs + 1) for T in self.step_rows(n)]

    def _verification_batch(self, requests: list[Request], width: int, state_rows: int, *,
                            roll_forward: bool = False,
                            save_positions: tuple[st.Tensor, st.Tensor] | None = None) -> Verification:
        count, page = len(requests), self.runner.block_size
        k = width - 1
        ids, drafts, positions, slots, states = [], [], [], [], []
        for r in requests:
            if len(r.drafts) < k:
                r.drafts += [r.last] * (k - len(r.drafts))
            proposed = r.drafts[:k]
            ids.append(r.last)
            ids.extend(proposed)
            drafts.extend(proposed)
            states.extend(self.slots.name(r, state_rows))
            for pos in range(r.num_cached, r.num_cached + width):
                positions.append(pos + r.pos_delta)
                slots.append(r.blocks[pos // page] * page + pos % page)
        offsets = list(range(0, len(ids) + 1, width))
        i64 = (ids, positions * 3, drafts)
        if save_positions is not None:
            i64 += ([r.num_cached for r in requests], [r.pos_delta for r in requests])
        ends = [r.num_cached + width for r in requests]
        tokens, pos3, proposed_ids, *extra, mapping, seq, indices, cu, ones = self.stage(
            i64, (slots, ends, states, offsets, [1] * count))
        if save_positions is not None:
            for dest, src in zip(save_positions, extra):
                ops.copy_rows(dest, src)
        batch = Batch(
            input_ids=tokens, positions=pos3.view(3, -1), slot_mapping=mapping,
            block_tables=self.tables([r.blocks for r in requests]), seq_lens=seq,
            is_prefill=False, num_tokens=len(ids), state_indices=indices, verify=True,
            num_accepted=ones if k else None, cu_seqlens=cu if k else None,
            total_q_blocks=prefill_q_host_map([width] * count)[0] if k and self.runner.plan_query_tiles else 0,
            chunk_decode=bool(k), roll_forward=roll_forward, prev_ids=self._ngram_context(requests, width),
            host_ids=ids, host_cu_seqlens=offsets if self.uniform_verification else None)
        return Verification(batch, states, proposed_ids, cu, ones)

    def _ngram_context(self, batch: list[Request], T: int) -> list[list[int]] | None:
        k = self.runner.prev_context
        if not k:
            return None
        out = []
        for r in batch:
            h = r.tail(k + 1)
            stream = h + r.drafts[:T - 1]
            at = len(h) - 1
            out += [stream[max(0, at + t - k):at + t] for t in range(T)]
        return out

    def _note_accept(self, n: int, kept: int) -> None:
        if n < 2:
            return
        if len(self.accept_hist) < n:
            self.accept_hist.extend([0] * (n - len(self.accept_hist)))
        self.accept_hist[kept - 1] += 1

    def _accept(self, r: Request, toks: list[int], kept: int) -> int:
        self._note_accept(len(toks), kept)
        emitted = 0
        for t in range(kept):
            self.sampler.append(r, toks[t])
            emitted += 1
            if r.done:
                r.drafts = []
                break
        r.n_accepted = emitted
        return emitted

    def _apply_result(self, request, width, result):
        self._note_accept(width, result.accepted)
        result.apply(request)
        request.n_accepted = len(result.tokens)
        if request.done:
            request.drafts = []
        return request.n_accepted

    def _window(self, bt: st.Tensor,
                seq_lens: st.Tensor) -> tuple[st.Tensor, st.Tensor]:
        if not self.window:
            return bt, seq_lens
        # The initial draft consumes this view before the first step rewrites it.
        out = None
        if self.d_step_table is not None:
            n = seq_lens.numel()
            out = self.d_step_table[:n], self.d_step_lens[:n]
        return ops.paged_window_view(bt, seq_lens, self.sinks, self.window,
                                     self.runner.block_size, end_offset=-1, out=out)


class ContextDraft(Protocol):
    def context_feature(self, taps: st.Tensor) -> st.Tensor: ...
    def write_context(self, feat: st.Tensor, positions: st.Tensor, slots: st.Tensor, /) -> None: ...


Draft = TypeVar("Draft", bound=ContextDraft)


class DSparkScheduling(Decoder, Generic[Draft]):
    draft: Draft
    block: int
    blocks: BlockAllocator
    draft_tables: TableMirror
    max_blocks_per_seq: int
    p_min: float
    uniform_verification = False
    windowed = False
    cache_window = 0
    sink_blocks = 0

    def rows_needed(self, rows: int) -> int:
        return rows

    def grow(self, r: Request, rows: int) -> bool:
        if self.cache_window:
            page = self.runner.block_size
            position = context_len(r)
            # Keep the just-written chunk until its intermediate checkpoints have been published.
            start = r.draft_start
            if rows:
                start = max(start, max(0, position - self.cache_window) // page)
            planned_rows = rows if r.prefilled else min(rows, self.runner.max_prefill_tokens)
            lookahead = getattr(self, 'cache_lookahead', self.block)
            end = ops.kv_blocks_for(position + planned_rows + lookahead, page)
            extra = max(0, end - len(r.draft_blocks))
            drop_from = max(self.sink_blocks, r.draft_start)
            released = r.draft_blocks[drop_from:start]
            if extra > len(self.blocks.free) + sum(self.blocks.ref[b] == 1 for b in released):
                return False
            self.blocks.release(released)
            r.draft_blocks[drop_from:start] = [-1] * len(released)
            r.draft_start = start
            if extra:
                pages = self.blocks.alloc(extra)
                assert pages is not None
                r.draft_blocks.extend(pages)
            return True
        need = (self.max_blocks_per_seq if self.windowed else
                ops.kv_blocks_for(context_len(r) + rows + getattr(self, "cache_lookahead", self.block), self.runner.block_size))
        return self.blocks.ensure(r.draft_blocks, need)

    def release(self, r: Request) -> None:
        self.blocks.release(r.draft_blocks[:min(self.sink_blocks, r.draft_start)])
        self.blocks.release(r.draft_blocks[r.draft_start:])
        r.draft_blocks = []
        r.draft_start = 0
        self.confidence.pop(r, None)
        self.scheduler.reset()

    def _draft_table(self, batch: list[Request]) -> st.Tensor:
        for r in batch:
            if not self.grow(r, 0):
                raise RuntimeError("draft KV pool exhausted")
        return self.draft_tables([r.draft_blocks for r in batch])

    def _reserve_context_inputs(self, min_rows: int = 0) -> None:
        rows = max(self.runner.max_prefill_tokens, self.runner.max_num_seqs * (self.block + 1), min_rows)
        self.d_accept = snow.empty(self.runner.max_num_seqs, dtype=st.int64, device="cuda")
        self.context_stage = Staging(2*rows + self.runner.max_num_seqs)
        self.context_slots = snow.empty(rows, dtype=st.int32, device="cuda")

    def _local_slots(self, B: int, seqs: st.Tensor, positions: st.Tensor) -> dict[str, st.Tensor]:
        return {}

    def _write_ctx(self, rows: int | list[int], seqs: list[int], cache_pos: list[int],
                   rope_pos: list[int], bt: st.Tensor) -> None:
        if not rows:
            return
        if self.windowed:
            capacity = self.max_blocks_per_seq * self.runner.block_size
            cache_pos = [p % capacity for p in cache_pos]
        gather, rope, seq, cache = self.context_stage(
            (([] if isinstance(rows, int) else rows), rope_pos), (seqs, cache_pos))
        assert self.runner.arena is not None
        with self.runner.arena.frame():
            taps = self.runner.taps
            assert taps is not None
            local = self._local_slots(bt.size(0), seq, cache)
            if isinstance(rows, int):
                selected = taps[:rows]
            elif taps.ndim == 3:
                selected = taps
                local["indices"] = gather
            else:
                assert self.runner.draft_taps is not None
                selected = ops.gather_rows(taps, gather, out=self.runner.draft_taps[:len(rows)])
            feat = self.draft.context_feature(selected)
            slots = ops.resolve_slots(bt, seq, cache, self.runner.block_size, out=self.context_slots[:seq.numel()])
            self.draft.write_context(feat, rope, slots, **local)

    def _store_proposals(self, batch: list[Request], drafts: list[list[int]],
                         confidence: list[list[float]] | None) -> None:
        for i, (r, row) in enumerate(zip(batch, drafts)):
            if r.done:
                continue
            if self.adaptive:
                assert confidence is not None
                self.confidence[r] = confidence[i]
            elif confidence is not None:
                product = 1.0
                for j, value in enumerate(confidence[i]):
                    product *= value
                    if product < self.p_min:
                        row = row[:j]
                        break
            r.drafts = row

    def _write_prefill(self, r: Request, lo: int, hi: int) -> st.Tensor:
        table = self._draft_table([r])
        self._write_ctx(hi - lo, [0] * (hi - lo), list(range(lo, hi)),
                        list(range(lo + r.pos_delta, hi + r.pos_delta)), table)
        return table

    def _write_prefixes(self, batch: list[Request], accepted: list[int], lengths: list[int]):
        rows, seqs, cache_pos, rope_pos = [], [], [], []
        live = []
        offset = 0
        for r, kept, width in zip(batch, accepted, lengths):
            start = offset
            offset += width
            if r.done:
                continue
            first = r.num_cached - kept
            rows.extend(range(start, start + kept))
            seqs.extend([len(live)] * kept)
            live.append(r)
            cache_pos.extend(range(first, r.num_cached))
            rope_pos.extend(p + r.pos_delta for p in range(first, r.num_cached))
        bt = self._draft_table(live)
        self._write_ctx(len(rows) if len(batch) == 1 else rows, seqs, cache_pos, rope_pos, bt)
        return bt

    def after_decode(self, batch: list[Request], pos: list[int]) -> None:
        bt = self._draft_table(batch)
        B = len(batch)
        self._write_ctx(B, list(range(B)), list(pos),
                        [p + r.pos_delta for p, r in zip(pos, batch)], bt)
        for r in batch:
            self.confidence.pop(r, None)
        self.scheduler.reset()

    def init_adaptive(self, adaptive, p_min, has_confidence):
        if adaptive and not has_confidence:
            raise ValueError('adaptive DSpark requires a confidence head')
        if adaptive and p_min != 0:
            raise ValueError('adaptive DSpark requires --dflash-p-min 0')
        self.adaptive = adaptive
        self.scheduler = PrefixScheduler(SPEC_MAX_STEP_ROWS)
        self.confidence = {}
        self.costs = {}
        self.verify_hist = [0] * (self.block + 1)

    def decode_shapes(self, max_num_seqs: int) -> list[DecodeShape]:
        if not self.adaptive or self.uniform_verification:
            return super().decode_shapes(max_num_seqs)
        shapes = []
        for n in range(1, max_num_seqs + 1):
            maximum = min(n * (self.block + 1), max(n, SPEC_MAX_STEP_ROWS))
            counts = {n, maximum}
            counts.update(n * t for t in range(1, self.block + 2) if n * t <= maximum)
            counts.update(1 << k for k in range(maximum.bit_length()) if n <= 1 << k <= maximum)
            for total in sorted(counts):
                q, rem = divmod(total, n)
                lengths = (q+1,) * rem + (q,) * (n-rem)
                shapes.append(DecodeShape(n, max(lengths), True, lengths))
        return shapes

    def select_lengths(self, batch: list[Request], max_model_len: int, *, remember=True) -> list[int]:
        limits = [max(0, min(len(r.drafts), max_model_len - r.num_cached - 1,
                             r.params.max_new_tokens - len(r.out) - 1)) for r in batch]
        if len(batch) == 1 and (tool_state := batch[0].tool_state) is not None:
            r = batch[0]
            width = len(tool_state.tokens(r, min(limits[0], SPEC_MAX_STEP_ROWS - 1)))
            if width >= 2:
                if remember:
                    self.scheduler.reset()
                return [width + 1]
        if not self.adaptive:
            cap = SPEC_MAX_STEP_ROWS // len(batch) - 1
            if self.uniform_verification:
                cap = min(cap, min(limits))
            return [1 + min(limit, cap) for limit in limits]
        if self.uniform_verification:
            cap = SPEC_MAX_STEP_ROWS // len(batch) - 1
            limits = [min(limit, cap) for limit in limits]
        confidence = [self.confidence.get(r, []) for r in batch]
        if not all(r in self.confidence for r in batch):
            self.scheduler.reset()
        lengths = self.scheduler.choose(batch, confidence, limits, self.costs[len(batch)],
                                         remember=remember)
        if self.uniform_verification:
            return [min(lengths) + 1] * len(batch)
        return [n + 1 for n in lengths]

    def verify_prefixes(self, batch: list[Request], lengths: list[int]):
        B, bs = len(batch), self.runner.block_size
        if len(lengths) != B or sum(lengths) > SPEC_MAX_STEP_ROWS:
            raise ValueError('invalid DSpark verification batch size')
        cu, ids, at = [0], [], []
        for r, n in zip(batch, lengths):
            if not 1 <= n <= len(r.drafts) + 1:
                raise ValueError('DSpark verification length exceeds the proposed prefix')
            ids.extend([r.last] + r.drafts[:n-1])
            at.extend((r, r.num_cached+t) for t in range(n))
            cu.append(len(ids))
        ends = [r.num_cached+n for r, n in zip(batch, lengths)]
        total, queries = prefill_q_host_map(lengths)
        d_ids, pos, slots, seq, sidx, ones, d_cu, qmap = self.stage(
            (ids, [p + r.pos_delta for r, p in at] * 3),
            ([r.blocks[p // bs] * bs + p % bs for r, p in at], ends,
             [self.slots.name(r, 1)[0] for r in batch], [1]*B, cu, queries))
        b = Batch(input_ids=d_ids, positions=pos.view(3, -1), slot_mapping=slots,
                  block_tables=self.tables([r.blocks for r in batch]), seq_lens=seq,
                  is_prefill=False, num_tokens=len(ids), state_indices=sidx,
                  num_accepted=ones, cu_seqlens=d_cu,
                  total_q_blocks=total, q_block_map=qmap, chunk_decode=True,
                  roll_forward=self.runner.roll_forward,
                  varlen_decode=self.runner.roll_forward and B > 1,
                  host_ids=ids, host_seq_lens=ends, host_cu_seqlens=cu)
        logits = self.runner.forward(b)
        rows = [r for r, n in zip(batch, lengths) for _ in range(n)]
        commit = self.sampler.commit_for(batch)
        if commit is not None:
            tokens = self.sampler.sample(logits, rows)
            commit.submit(batch, self.sampler.stop_token_ids, tokens, lengths, inputs=d_ids)
            kept = []
            for request, width, result in zip(batch, lengths, commit.read()):
                self.verify_hist[width - 1] += 1
                kept.append(self._apply_result(request, width, result))
                request.drafts = []
            return b, kept
        got = self.sampler.sample_list(logits, rows)
        kept = []
        for i, r in enumerate(batch):
            row = got[cu[i]:cu[i+1]]
            accepted = 1
            while accepted < lengths[i] and row[accepted-1] == r.drafts[accepted-1]:
                accepted += 1
            self.verify_hist[lengths[i] - 1] += 1
            kept.append(self._accept(r, row, accepted))
            r.drafts = []
        return b, kept
