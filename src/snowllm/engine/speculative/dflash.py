# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from collections import deque
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops, snow
from ...defaults import SPEC_MAX_STEP_ROWS
from ...errors import SnowLLMError
from ...ops.allocation import empty
from ..block_manager import BlockAllocator, StateSlots, TableMirror
from ..dflash_sampling import DFlashSampling
from ..dspark_schedule import InklingVerifyPolicy
from ..forward_context import i64
from ..host_io import HostArena
from ..request import Request
from ..resources import ActivationProbe, draft_table_blocks
from .decoder import BatchStaging, BlockTables, DSparkScheduling, _should_capture_depth

if TYPE_CHECKING:
    from typing import TypedDict

    from ...models.inkling2.dspark import InklingDraft
    from ...models.qwen3_5.dflash_draft import DFlashDraft
    from ...models.qwen3_5.dspark_draft import DSparkDraft
    from ..graphs import ExpertGraph
    from ..runner import Runner
    from ..sampler import Sampler

    class _LocalSlots(TypedDict, total=False):
        local_slots: st.Tensor


@dataclass(frozen=True)
class DFlashOptions:
    block: int
    p_min: float = 0.0
    adaptive: bool = False
    window: int = 0
    sinks: int = 64
    dflash_adaptive: bool = False

    def decoder(self, runner: "Runner", draft: "DFlashDraft | DSparkDraft", *, sampler: "Sampler | None" = None,
                slots: StateSlots | None = None, blocks: BlockAllocator | None = None,
                tables: BlockTables | None = None, stage: BatchStaging | None = None) -> "DFlashDecoder":
        context = runner.context_capacity.per_request if runner.context_capacity else runner.ctx_cap
        pages = draft_table_blocks(draft.geo, context, self.block, runner.block_size)
        return DFlashDecoder(runner, sampler, slots, draft, blocks, tables, stage,
                             block=self.block, max_blocks_per_seq=pages,
                             p_min=self.p_min, adaptive=self.adaptive, window=self.window,
                             sinks=self.sinks, dflash_adaptive=self.dflash_adaptive)

    def probes(self, runner, draft):
        return self.decoder(runner, draft).block_probes()


class DFlashDecoder(DSparkScheduling["DFlashDraft | DSparkDraft"]):
    local_table: st.Tensor | None = None
    block_history: dict[Request, deque[tuple[int, int]]] | None = None
    inkling_policy: InklingVerifyPolicy | None = None
    prefix_feedback: dict[Request, int] | None = None

    @property
    def adaptive_verification(self) -> bool:
        return self.block_history is not None or self.prefix_feedback is not None

    def __init__(self, runner: "Runner", sampler: "Sampler | None", slots: StateSlots | None,
                 draft: "DFlashDraft | DSparkDraft", draft_blocks: BlockAllocator | None, tables: BlockTables | None,
                 stage: BatchStaging | None, *, block: int, max_blocks_per_seq: int,
                 p_min: float = 0.0, adaptive: bool = False,
                 window: int = 0, sinks: int = 64, dflash_adaptive: bool = False) -> None:
        super().__init__(runner, sampler, slots, tables, stage)
        if draft_blocks is not None:
            self.blocks = draft_blocks
        self.draft = draft
        runtime = getattr(runner, 'runtime', None)
        self.uniform_verification = getattr(runtime, 'uniform_verification', False)
        if dflash_adaptive and draft.geo.dflash2 and self.uniform_verification:
            block = min(block, draft.geo.block_size)
            if block >= 2:
                self.block_history = {}
        self.block = block
        self.max_blocks_per_seq = max_blocks_per_seq
        H = runner.model.geo.hidden
        self.geo = draft.geo
        self.cache_window, self.sink_blocks = runner.draft_window, runner.draft_sink_blocks
        self.dspark = self.geo.dspark
        self.window, self.sinks = window, sinks
        if window and self.dspark:
            if self.geo.num_sliding_layers:
                raise SnowLLMError("--mtp-window requires a DSpark draft with full-attention layers")
            if window < block + runner.block_size - 1 or sinks < 0:
                raise SnowLLMError("DSpark needs a recent window covering its block plus page alignment and nonnegative sinks")
        self.p_min = p_min if self.dspark else 0.0
        self.init_adaptive(adaptive, p_min, self.dspark and "conf_weight" in draft.w)
        if self.geo.inkling and p_min:
            raise SnowLLMError("Inkling DSpark has no confidence head for --dflash-p-min")
        self.width = block + int(self.dspark and not self.geo.inkling)
        self.draft_width = self.geo.block_size if self.geo.inkling else self.width
        if self.geo.inkling:
            self.cache_lookahead = self.draft_width
            self.block = block = self.width - 1
        self.inkling_policy = None
        if dflash_adaptive and self.geo.inkling and block > 1 and runner.max_num_seqs == 1 and getattr(runner.model, "search_head", None) is not None:
            self.inkling_policy = InklingVerifyPolicy(self.width)
            self.short_width = 2
            self.prefix_feedback = {}
        elif self.block_history is None and dflash_adaptive and block > 2:
            self.short_width = min(3, block - 1)
            self.prefix_feedback = {}
        assert runner.taps is not None
        if self.geo.inkling and runner.taps.ndim == 3:
            if tuple(self.geo.tap_layers) != runner.tap_layers:
                raise SnowLLMError("Inkling draft visits differ from the planned target taps")
            cast("InklingDraft", self.draft).tap_slots = runner.tap_slots
        elif runner.taps.shape[1] != self.geo.num_taps * H:
            raise SnowLLMError(f"the runner was built for {self.runner.num_taps} taps, this draft "
                               f"reads {self.geo.num_taps}")
        else:
            self.runner.tap_at = {layer: j for j, layer in enumerate(self.geo.tap_layers)}

        S = runner.max_num_seqs
        M = S * self.draft_width
        self._reserve_context_inputs()
        self.d_i64 = snow.zeros(3 * M, dtype=st.int64, device="cuda")
        self.d_i32 = snow.zeros(4 * M, dtype=st.int32, device="cuda")
        self.d_len = snow.zeros(S, dtype=st.int32, device="cuda")
        self.draft_tables = TableMirror(S, max_blocks_per_seq, allow_holes=bool(self.cache_window))
        self.d_bt = self.draft_tables.dev
        self.local_table = self.ring_tables = None
        pages = getattr(runner, "draft_ring_pages", 0)
        if pages:
            physical = [[slot*pages + p%pages for p in range(max_blocks_per_seq)] for slot in range(S)]
            self.ring_tables = snow.tensor(physical,device="cuda",dtype=st.int32)
            self.local_table = snow.zeros_like(self.ring_tables)
            self.local_slots = snow.empty(max(M, self.context_slots.numel()),
                                          dtype=self.context_slots.dtype, device=self.context_slots.device)

        if self.geo.inkling:
            self.initial_zeros = snow.zeros(M, H, dtype=st.bfloat16, device="cuda")
            self.recurrent = snow.zeros(S, H, dtype=st.bfloat16, device="cuda")
            self.last_tap_row = snow.zeros(S, dtype=st.int64, device="cuda")
        self.d_draft = snow.zeros(S, block if self.dspark else max(block - 1, 1),
                                   dtype=st.int64, device="cuda")
        self.d_conf = (snow.empty(S, block, dtype=st.float32, device="cuda")
                       if self.dspark and (self.p_min > 0 or self.adaptive or self.inkling_policy is not None) else None)
        self.messages = HostArena(fixed=True)
        self.messages.reserve('draft_requests', 4*S)
        if self.local_table is not None:
            self.messages.reserve('inkling_ring_slots', S, st.int32)
        if self.geo.inkling:
            self.messages.reserve('inkling_last_taps', S)
        self.noise = snow.zeros(M, H, dtype=st.bfloat16, device="cuda")
        self.ctx_rows = (i64([i * self.draft_width + j for i in range(S) for j in range(self.width)])
                         if self.width < self.draft_width else None)
        if self.ctx_rows is not None and S > 1:
            self.ctx_metadata = tuple(snow.empty(S * self.width, dtype=dtype, device="cuda")
                                      for dtype in (st.int64, st.int32, st.int32))
        self.keep = i64([i * block + t for i in range(S) for t in range(1, block)])
        self.draft_rows = i64([i * self.width + t for i in range(S) for t in range(block)])
        self.sampling = None
        if self.geo.inkling or self.geo.dflash2 and block > 1:
            self.sampling = DFlashSampling(sampler, self.geo, S, self.width, runner.geo.vocab_size)
        if self.block_history is not None and self.sampling is not None:
            m = S * (block - 1)
            self.compact_metadata = (snow.empty_like(self.d_i64[:3*m]), snow.empty_like(self.d_i32[:4*m]),
                                     snow.empty_like(self.d_len))
            self.compact_keep = {}
            for width in range(2, block):
                self.compact_keep[width] = i64([i*width + t for i in range(S) for t in range(1, width)])
                self.sampling.reserve_width(width - 1)
        self.graphs: dict[tuple[int, bool, int], st.cuda.CUDAGraph | ExpertGraph] = {}
        self.graph_bytes: dict[tuple[int, bool, int], int] = {}

    def _draft_table(self, batch):
        table = super()._draft_table(batch)
        if self.local_table is not None:
            with self.messages.reading(reuse=True):
                ids = self.messages.tensor("inkling_ring_slots", [r.slot for r in batch], st.int32)
                ops.copy_rows(self.local_table[:len(batch)],self.ring_tables,src_index=ids)
        return table

    def _local_slots(self, B: int, seqs: st.Tensor, positions: st.Tensor) -> dict[str, st.Tensor]:
        if self.local_table is None:
            return {}
        return {"local_slots": ops.resolve_slots(self.local_table[:B], seqs, positions, self.runner.block_size,
                                                 out=self.local_slots[:seqs.numel()])}

    def _workspace_shape(self, batch, sampled, width):
        if not self.geo.inkling:
            # A compact multi-request draft repacks Q and attention outputs. A single request uses views.
            compact = self.block_history is not None and width != self.geo.block_size
            if not compact or batch > 1:
                batch = self.runner.max_num_seqs
        return batch, sampled, width

    def _block_plan_key(self, batch, sampled, width):
        batch, sampled, width = self._workspace_shape(batch, sampled, width)
        return ('draft_blocks', batch, sampled, width, self.block, self.window, self.sinks,
                self.d_conf is not None, self.block_history is not None, self.inkling_policy is not None)

    def block_probes(self):
        shapes = dict.fromkeys(self._workspace_shape(*shape) for shape in self._draft_shapes())
        for batch, sampled, width in shapes:
            yield ActivationProbe(self._block_plan_key(batch, sampled, width), batch,
                                  partial(self._blocks_dev, batch, sampled, width),
                                  lifetimes='uses' if self.runner.plan_activations else 'references')

    def verify_rows(self, n: int) -> int:
        return self.width if n * self.width <= SPEC_MAX_STEP_ROWS else 0

    def step_rows(self, n: int) -> tuple[int, ...]:
        if self.inkling_policy is not None and n == 1:
            return self.inkling_policy.widths
        rows = max(self.verify_rows(n), 1)
        if self.uniform_verification and self.adaptive:
            return tuple(range(1, min(self.width, SPEC_MAX_STEP_ROWS // n) + 1)) or (1,)
        if self.block_history is not None:
            return tuple(range(1, rows + 1))
        if self.prefix_feedback is not None and rows > 2:
            return (self.short_width, rows)
        return (rows,)

    def select_verify_rows(self, batch: list[Request]) -> int:
        if self.block_history is not None:
            return min(self.width, 1 + min(len(r.drafts) for r in batch))
        if self.inkling_policy is not None and self.d_conf is not None:
            if len(batch) == 1 and batch[0].params.temperature == 0:
                return self.inkling_policy.choose(batch[0], self.d_conf[0].tolist())
            self.inkling_policy.pending = None
            return self.width
        feedback = self.prefix_feedback
        if feedback is None:
            return self.width
        # Require a longer run of early rejections when shortening saves only one target row.
        threshold = 4 if self.width - self.short_width == 1 else 2
        if all(feedback.get(r, 0) >= threshold or
               r.params.max_new_tokens - len(r.out) <= self.short_width for r in batch):
            return self.short_width
        return self.width

    def verify_step(self, batch: list[Request], T: int | list[int]) -> None:
        policy = self.inkling_policy
        timed = policy is not None and len(batch) == 1 and batch[0].params.temperature == 0
        start = perf_counter() if timed else None
        if isinstance(T, list) and (self.uniform_verification or (not self.adaptive and min(T) == max(T))):
            T = min(T)
        if isinstance(T, list):
            b, kept = self.verify_prefixes(batch, T)
            accepted, = self.context_stage((), (kept,))
            self.runner.runtime.linear_advance(self.runner, b.state_indices, accepted, len(batch), max(T), b.cu_seqlens)
            self._propose_prefixes(batch, kept, T)
            return
        B = len(batch)
        if self.uniform_verification:
            T = min(T, 1 + min(len(r.drafts) for r in batch))
        roll = T > 1 and self.runner.roll_forward
        inputs = self._verification_batch(batch, T, 1 if roll else T, roll_forward=roll)
        b, sidx, drafted = inputs.batch, inputs.states, inputs.drafts
        logits = self.runner.forward(b)
        if T == 1:
            tv = self.sampler.sample(logits, batch).view(B, 1)
            nacc = inputs.ones
        elif self.sampling is not None:
            tv, nacc = self.sampling.verify(logits, batch, drafted.view(B, T - 1))
        else:
            tv = self.sampler.sample(logits, [r for r in batch for _ in range(T)]).view(B, T)
            nacc = ops.spec_accept(tv, drafted.view(B, T - 1), out=self.d_accept[:B])

        results = None
        commit = self.sampler.commit_for(batch)
        if commit is not None:
            commit.submit(batch, self.sampler.stop_token_ids, tv, [T] * B,
                          accepted=nacc if T > 1 else None)
            results = commit.read()
            acc = [result.accepted for result in results]
        else:
            acc, got = nacc.tolist(), tv.tolist()
        keep = []
        for i, r in enumerate(batch):
            if policy is not None:
                policy.observe(r, T, acc[i])
            kept = (self._apply_result(r, T, results[i]) if results is not None
                    else self._accept(r, got[i], acc[i]))
            keep.append(kept)
            if not roll:
                r.state_head = sidx[i * T + kept - 1]
        if b.linear_table is not None:
            slots, accepted = self.stage((), (sidx, keep))
            ops.linear_commit(b.linear_table, slots, accepted, T, per_token=True)
        elif roll:
            accepted, = self.context_stage((), (keep,))
            self.runner.runtime.linear_advance(self.runner, b.state_indices, accepted, B, T)

        self.verify_hist[T - 1] += B
        if self.adaptive_verification:
            for r, kept in zip(batch, keep):
                if r.tool_state is not None and r.tool_state.suffix is r.drafts:
                    continue
                if self.block_history is not None and self.sampling is not None:
                    if T > 1 and not r.done and self.sampling.proposals[r.slot] == tuple(r.drafts):
                        if r not in self.block_history:
                            self.block_history[r] = deque(maxlen=8)
                        self.block_history[r].append((T - 1, kept - 1))
                elif self.prefix_feedback is not None:
                    streak = self.prefix_feedback.get(r, 0)
                    self.prefix_feedback[r] = streak + 1 if kept < self.short_width else 0
        if T < self.width:
            # The draft graph reads full block strides. Move rows backwards to preserve overlapping taps.
            taps = self.runner.taps
            assert taps is not None
            for i in range(B - 1, 0, -1):
                for j in reversed(range(keep[i])):
                    taps[i * self.width + j].copy_(taps[i * T + j])
        self.propose(batch, keep)
        if start is not None and policy is not None and not batch[0].done:
            policy.times[T].append(perf_counter() - start)

    def release(self, r: Request) -> None:
        if self.inkling_policy is not None and self.inkling_policy.pending is not None and self.inkling_policy.pending[0] is r:
            self.inkling_policy.pending = None
        if self.block_history is not None:
            self.block_history.pop(r, None)
        if self.prefix_feedback is not None:
            self.prefix_feedback.pop(r, None)
        if self.sampling is not None:
            self.sampling.release(r)
        super().release(r)

    def _stage_rows(self, batch: list[Request], accepted: list[int] | None, *, width=None) -> None:
        B = len(batch)
        values=([r.num_cached for r in batch]
                +[accepted[i] if accepted is not None else 0 for i in range(B)]
                +[r.last for r in batch]+[r.pos_delta for r in batch])
        self._stage_values(B,values,width)
        if self.geo.inkling and accepted is not None:
            self._last_taps([i*self.width + max(1,k) - 1 for i,k in enumerate(accepted)])
        if self.sampling is not None and (not self.geo.inkling or self._sample_inkling(batch)):
            self.sampling.stage(batch)

    def _stage_values(self,B,values,width=None):
        with self.messages.reading(reuse=True):
            requests=self.messages.tensor('draft_requests',values,st.int64).view(4,B)
            m=B*self.draft_width
            ops.draft_metadata(requests,self.d_i64[:3*m],self.d_i32[:4*m],self.d_len[:B],
                               self.draft_width,self.geo.mask_token_id)
            if width is not None and width != self.block:
                i64_buf, i32_buf, lens = self.compact_metadata
                m = B * width
                ops.draft_metadata(requests, i64_buf[:3*m], i32_buf[:4*m], lens[:B],
                                   width, self.geo.mask_token_id)

    def _last_taps(self, rows):
        with self.messages.reading(reuse=True):
            source = self.messages.tensor("inkling_last_taps", rows, st.int64)
            ops.copy_rows(self.last_tap_row[:len(rows)], source)

    def _update_recurrent(self, B: int) -> None:
        draft = cast("InklingDraft", self.draft)
        assert self.runner.taps is not None
        if self.runner.taps.ndim == 3:
            draft.recurrent_feature(self.runner.taps, indices=self.last_tap_row[:B],
                                    out=self.recurrent[:B])
            return
        assert self.runner.draft_taps is not None
        selected = ops.gather_rows(self.runner.taps, self.last_tap_row[:B],
                                   out=self.runner.draft_taps[:B])
        draft.recurrent_feature(selected, out=self.recurrent[:B])

    def _ctx_dev(self, B: int) -> None:
        M = B * self.draft_width
        rows = B * self.width
        assert self.runner.arena is not None and self.runner.taps is not None
        with self.runner.arena.frame():
            pos, seq, cache = self.d_i64[:M], self.d_i32[:M], self.d_i32[M:2*M]
            if self.ctx_rows is not None:
                # Target taps use verification strides, while mask positions use checkpoint strides.
                if B == 1:
                    pos, seq, cache = pos[:rows], seq[:rows], cache[:rows]
                else:
                    index = self.ctx_rows[:rows]
                    pos, seq, cache = (ops.gather_rows(v, index, out=dst[:rows])
                                       for v, dst in zip((pos, seq, cache), self.ctx_metadata))
            if self.geo.inkling:
                self._update_recurrent(B)
            feat = self.draft.context_feature(self.runner.taps[:rows])
            slots = ops.resolve_slots(self.d_bt[:B], seq, cache, self.runner.block_size,
                                      out=self.context_slots[:rows])
            self.draft.write_context(feat, pos, slots, **self._local_slots(B, seq, cache))

    def _draft_shapes(self, *, capture=False):
        widths = (self.block,)
        if self.block_history is not None:
            widths = (self.block, *range(2, self.block))
        for sampled in ((False, True) if self.geo.inkling else (False,)):
            for batch in range(1, self.runner.max_num_seqs + 1):
                for width in widths:
                    depth = width if self.dspark else width - 1
                    if not capture or _should_capture_depth(batch, depth):
                        yield batch, sampled, width

    def _sample_inkling(self, batch):
        return self.geo.inkling and any(r.params.temperature > 0 for r in batch)

    def _blocks_dev(self, B: int, sampled=False, width=None) -> None:
        arena = self.runner.arena
        assert arena is not None
        width = self.block if width is None else width
        arena.planner.begin(self._block_plan_key(B, sampled, width))
        arena.reset()
        try:
            with arena.activate():
                self._blocks_forward(B, sampled, width)
        finally:
            arena.end_plan()

    def _blocks_forward(self, B: int, sampled, blk) -> None:
        if self.geo.inkling:
            draft = cast("InklingDraft", self.draft)
            width = self.draft_width
            m = B * width
            ids = self.d_i64[m:2*m].view(B,width)
            anchor = empty(B, dtype=st.int64, device="cuda")
            ops.copy_rows(anchor, ids[:,0])
            target = self.runner.model
            if ops.drying() is not None:
                target = getattr(target, "planning_model", target)
            draft.embed_block(target, anchor, self.noise[:m])
            hidden = draft.forward(self.noise[:m], self.d_i64[2*m:3*m],
                ops.resolve_slots(self.d_bt[:B], self.d_i32[2*m:3*m], self.d_i32[3*m:4*m],
                                  self.runner.block_size), self.d_bt[:B], self.d_len[:B],
                initial_zeros=self.initial_zeros[:m],
                local_table=self.local_table[:B] if self.local_table is not None else None,
                **cast("_LocalSlots", self._local_slots(B, self.d_i32[2*m:3*m], self.d_i32[3*m:4*m])))
            confidence = self.d_conf[:B] if self.inkling_policy is not None and self.d_conf is not None else None
            draft.propose_recurrent(target, hidden, anchor, self.recurrent[:B], self.d_draft[:B],
                                    self.initial_zeros, self.sampling if sampled else None, confidence)
            return
        if self.dspark:
            self._dspark_blocks(B)
            return
        if blk != self.block:
            keep = self.compact_keep[blk]
            i64_buf, i32_buf, lens = self.compact_metadata
        else:
            keep = self.keep
            i64_buf, i32_buf, lens = self.d_i64, self.d_i32, self.d_len
        M, n = B * blk, B * (blk - 1)
        getattr(self.runner.model,"model",self.runner.model).embed_tokens(i64_buf[M:2 * M], self.noise[:M])
        hid = self.draft.forward(
            self.noise[:M], i64_buf[2 * M:3 * M],
            ops.resolve_slots(self.d_bt[:B], i32_buf[2 * M:3 * M], i32_buf[3 * M:4 * M],
                              self.runner.block_size),
            self.d_bt[:B], lens[:B], attention_block=self.geo.block_size if self.block_history is not None else None)
        if not n:  # A block of one contains only the anchor.
            return
        kept = snow.cond(B == 1, lambda: hid[1:n+1], lambda: ops.gather_rows(hid, keep[:n]))
        logits = self.runner.model.lm_head(kept, self.runner.draft_logits[:n])
        if self.geo.dflash2:
            anchor=empty(B,dtype=st.int64,device="cuda")
            ops.copy_rows(anchor,i64_buf[M:2*M].view(B,blk)[:,0])
            path = self.d_draft.view(-1)[:n].view(B, blk - 1)
            if self.sampling is None:
                self.draft.propose(kept, logits, anchor, path)
            else:
                self.sampling.propose(self.draft, kept, logits, anchor, path)
        else:
            ops.copy_rows(self.d_draft[:B,:blk-1],ops.argmax(logits).view(B,blk-1))

    def _dspark_blocks(self, B: int) -> None:
        blk, width = self.block, self.width
        M, W = B * blk, B * width
        rows = self.draft_rows[:M]
        def gather(values):
            return snow.cond(B == 1, lambda: values[:M],
                             lambda: ops.gather_rows(values.view(W, 1), rows).view(M))
        ids = gather(self.d_i64[W:2*W])
        pos = gather(self.d_i64[2*W:3*W])
        seq = gather(self.d_i32[2*W:3*W])
        cache_pos = gather(self.d_i32[3*W:4*W])
        lengths = empty(B, dtype=st.int32, device="cuda")
        ops.copy_rows(lengths, self.d_len[:B])
        lengths.sub_(1)
        getattr(self.runner.model,"model",self.runner.model).embed_tokens(ids, self.noise[:M])
        # Write at absolute positions even when the proposal attends to a shorter KV view.
        slots = ops.resolve_slots(self.d_bt[:B], seq, cache_pos, self.runner.block_size)
        tables, visible = self._window(self.d_bt[:B], lengths)
        hidden = self.draft.forward(self.noise[:M], pos, slots, tables, visible)
        logits = self.runner.model.lm_head(hidden, self.runner.draft_logits[:M])
        anchor = empty(B, dtype=st.int64, device="cuda")
        ops.copy_rows(anchor, self.d_i64[W:2*W].view(B, width)[:, 0])
        confidence = self.d_conf[:B] if self.d_conf is not None else None
        draft = cast("DSparkDraft", self.draft)
        draft.propose(hidden, logits, anchor, self.d_draft[:B, :blk], confidence)

    def _proposals(self, batch: list[Request], width=None) -> None:
        width = self.block if width is None else width
        count = width if self.dspark else width - 1
        drafts = self.d_draft.view(-1)[:len(batch)*count].view(len(batch), count).tolist()
        confidence = (self.d_conf[:len(batch)].tolist()
                      if (self.p_min > 0 or self.adaptive) and self.d_conf is not None else None)
        self._store_proposals(batch, drafts, confidence)
        if self.sampling is not None:
            if self.geo.inkling and not self._sample_inkling(batch):
                for r in batch:
                    self.sampling.release(r)
            else:
                self.sampling.remember(batch, drafts)

    def _propose_prefixes(self, batch, accepted, lengths):
        live = [r for r in batch if not r.done]
        if not live:
            return
        self._write_prefixes(batch, accepted, lengths)
        self._draft_blocks(live)

    def _draft_blocks(self, batch):
        self._stage_rows(batch, None)
        sampled = self._sample_inkling(batch)
        graph = self.graphs.get((len(batch), sampled, self.block))
        if graph is None:
            self._blocks_dev(len(batch), sampled)
            self.runner.n_draft_eager += 1
        else:
            graph.replay()
            self.runner.n_draft_replays += 1
        self._proposals(batch)

    def _next_block(self, batch):
        if self.block_history is None:
            return self.block
        live = [r for r in batch if not r.done]
        cap = min(self.block - 1, max(1, min(r.params.max_new_tokens - len(r.out) - 1 for r in live)))
        history = [round_ for r in live for round_ in self.block_history.get(r, ())]
        if not history:
            return 1 + min(2, cap)
        limit = min(cap, 1 + max(k for k, _ in history))
        mean, previous, survival = 1., 1., 1.
        best, best_score = 1, 0.
        for depth in range(1, limit + 1):
            trials = [kept for offered, kept in history if offered >= depth]
            if trials:
                probability = (sum(kept >= depth for kept in trials) + 0.5**depth) / (len(trials) + 1)
                probability = min(survival, probability)
            else:
                probability = survival * survival / previous
            previous, survival = survival, probability
            mean += survival
            # Fixed-width Q3 runs put the common round cost at roughly 12 marginal verify rows.
            score = mean / (12 + depth)
            if score > best_score:
                best, best_score = depth, score
        return best + 1

    def propose(self, batch: list[Request], accepted: list[int]) -> None:
        if all(r.done for r in batch):
            if self.sampling is not None:
                # Sampled proposals and the target share a generator across requests.
                self.sampling.draw_uniforms(batch)
            return
        B = len(batch)
        self._draft_table(batch)
        width = self._next_block(batch)
        self._stage_rows(batch, accepted, width=width)
        sampled = self._sample_inkling(batch)
        g = self.graphs.get((B, sampled, width))
        # Adaptive graphs contain only the draft blocks and rely on the caller to write context.
        if g is None or self.adaptive:
            self._ctx_dev(B)
        if g is not None:
            g.replay()
            self.runner.n_draft_replays += 1
        else:
            self._blocks_dev(B, sampled, width)
            self.runner.n_draft_eager += 1
        self._proposals(batch, width)

    def after_prefill(self, r: Request, lo: int, hi: int, M: int, propose: bool) -> None:
        self._write_prefill(r, lo, hi)
        if propose:
            if self.geo.inkling:
                self._last_taps([hi - lo - 1])
                self._update_recurrent(1)
            # Only adaptive graphs omit the context write already performed above.
            if self.adaptive:
                self._draft_blocks([r])
                return
            width = self._next_block([r])
            self._stage_rows([r], None, width=width)
            self._blocks_dev(1, self._sample_inkling([r]), width)
            self._proposals([r], width)

    def after_decode(self, batch: list[Request], pos: list[int]) -> None:
        super().after_decode(batch, pos)
        if self.sampling is not None:
            for r in batch:
                self.sampling.release(r)

    def probe_graph_bytes(self, runner: "Runner", shapes) -> int:
        # With fixed weights and no prefix checkpoints the KV pool size is independent of graph bytes.
        if not runner.prefix_memory_ratio and not getattr(runner.model, '_automatic_placement', False):
            return 0
        # Target and draft coexist in one graph pool during serving.
        used = runner.budget._in_use()
        try:
            with runner.resources.graph_probe(shapes):
                runner.capture(shapes)
                self.capture(runner)
                total = max(0, runner.budget._in_use() - used)
        finally:
            self.graphs.clear()
            runner._init_graphs()
        print(f"[planner] target and draft graphs measured {total / (1<<20):.1f} MiB", flush=True)
        return total

    def capture(self, runner: "Runner") -> list[int]:
        blk = self.block
        for B, sampled, width in (() if runner.budget.full else self._draft_shapes(capture=True)):
            key = B, sampled, width
            if runner.budget.full:
                break
            if key in self.graphs or self.verify_rows(B) != self.width:
                continue
            self.d_bt[:B].zero_()
            self._stage_values(B,[blk]*B+[blk]*B+[self.geo.mask_token_id]*B+[0]*B, width)

            def walk(B=B, sampled=sampled, width=width) -> None:
                if not self.adaptive:
                    self._ctx_dev(B)
                self._blocks_dev(B, sampled, width)

            before = runner.budget.retained_bytes
            mode = "sampled draft" if sampled else "draft"
            result = runner._try_capture(f"{mode} graph B={B:2d} M={B*width:3d}", walk,
                                         self.graph_bytes.get(key, 0))
            if result is None:
                break
            self.graphs[key] = result[0]
            self.graph_bytes[key] = runner.budget.retained_bytes - before
        self.draft_tables.forget()
        return sorted({batch for batch, sampled, width in self.graphs if not sampled})
