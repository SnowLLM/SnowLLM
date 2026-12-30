# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from typing import TYPE_CHECKING, NamedTuple

from snowllm import tensor as st

from ... import ops, snow
from ...defaults import SPEC_MAX_STEP_ROWS
from ...models.geometry import DSparkGeometry
from ..block_manager import BlockAllocator, StateSlots, TableMirror
from ..graphs import ExpertGraph
from ..request import Request
from ..resources import draft_cache_window
from .decoder import BatchStaging, BlockTables, DSparkScheduling

if TYPE_CHECKING:
    from ...models.deepseek_v4.dspark import DSparkDraft
    from ..runner import Runner
    from ..sampler import Sampler


class DraftGraph(NamedTuple):
    graph: st.cuda.CUDAGraph | ExpertGraph
    output: tuple[st.Tensor, st.Tensor | None]

    def replay(self) -> tuple[st.Tensor, st.Tensor | None]:
        self.graph.replay()
        return self.output


class DSparkDecoder(DSparkScheduling["DSparkDraft"]):
    dspark = True
    sampling = None
    block_history = None

    def __init__(self, runner: "Runner", sampler: "Sampler", slots: StateSlots | None,
                 draft: "DSparkDraft | DSparkGeometry", draft_blocks: BlockAllocator | None, tables: BlockTables,
                 stage: BatchStaging, *,
                 max_blocks_per_seq: int, block: int = 0, p_min: float = 0.0,
                 adaptive: bool = False) -> None:
        super().__init__(runner, sampler, slots, tables, stage)
        if draft_blocks is not None:
            self.blocks = draft_blocks
        if isinstance(draft, DSparkGeometry):
            if ops.drying() is None:
                raise ValueError("DSpark execution requires a loaded draft")
            self.geo = draft
            confidence = adaptive or p_min > 0
        else:
            self.draft = draft
            self.geo = draft.geo
            confidence = draft.conf_proj is not None
        self.block = max(block or 0, self.geo.block_size)
        self.width = self.block + 1
        self.mask = self.geo.mask_token_id
        self.max_blocks_per_seq = max_blocks_per_seq
        self.windowed = self.geo.stack.v41
        self.cache_window = draft_cache_window(self.geo)
        self.p_min = p_min if confidence else 0.0
        self.init_adaptive(adaptive, p_min, confidence)

        S, H = runner.max_num_seqs, self.geo.stack.hidden
        M = S * self.block
        self._reserve_context_inputs(self.geo.stack.sliding_window if self.windowed else 0)
        runner.walker.tap_at = {layer: j for j, layer in enumerate(draft.tap_layers)}
        self.noise = snow.empty(M, H, dtype=st.bfloat16, device="cuda")
        self.draft_tables = TableMirror(S, max_blocks_per_seq, allow_holes=bool(self.cache_window))
        self.dlogits = snow.empty(M, self.geo.stack.vocab_size, dtype=st.float32,
                                   device="cuda")
        self.pre = (snow.empty(M, H, dtype=st.bfloat16, device="cuda")
                    if self.p_min > 0 or adaptive else None)
        self.dconf = (snow.empty(S, self.block, dtype=st.float32, device="cuda")
                      if self.p_min > 0 or adaptive else None)
        self.d_bt, self.d_conf = self.draft_tables.dev, self.dconf
        if not self.windowed:
            self.prefix_positions = snow.empty(self.width, dtype=st.int64, device="cuda")
            self.d_draft = snow.empty(1, self.block, dtype=st.int64, device="cuda")
        self.graphs: dict[int, DraftGraph] = {}

    def verify_rows(self, n: int) -> int:
        T = self.block + 1
        return T if n * T <= SPEC_MAX_STEP_ROWS else 0

    def step_rows(self, n: int) -> tuple[int, ...]:
        T = self.verify_rows(n)
        return (1, T) if T >= 2 else (1,)

    def capture(self, runner: "Runner") -> list[int]:
        if self.graphs or not runner.graphs_enabled or runner.budget.full or not self.verify_rows(1):
            return list(self.graphs)
        block = self.block
        pages = ops.kv_blocks_for(block, runner.block_size)
        if pages > self.blocks.total:
            return []
        try:
            self.draft_tables([list(range(pages))])
            self.context_stage(([0] + [self.mask] * (block - 1), list(range(block)), [0]),
                               ([0] * block, list(range(block)), [block]))
            result = runner._try_capture(f"DSpark draft B=1 M={block}", self.draft_device)
            if result is not None:
                self.graphs[1] = DraftGraph(*result)
        finally:
            self.draft_tables.forget()
        return list(self.graphs)

    def draft_inputs(self) -> dict[str, st.Tensor]:
        # The context writer shares this staging area and must finish before filling draft inputs.
        n = self.block
        ids, index = self.context_stage.i64.device, self.context_stage.i32.device
        assert ids is not None and index is not None
        return dict(input_ids=ids[:n], positions=ids[n:2*n], anchor=ids[2*n:2*n+1],
                    seq_of_row=index[:n], cache_positions=index[n:2*n], seq_lens=index[2*n:2*n+1],
                    block_tables=self.draft_tables.updates.view(1))

    def draft_device(self) -> tuple[st.Tensor, st.Tensor | None]:
        # Consume Markov IDs before the next operation reuses the activation arena.
        return self._draft_forward(**self.draft_inputs())

    def verify_step(self, batch: list[Request], T: int | list[int]) -> None:
        if isinstance(T, int):
            T = min(T, 1 + max(len(r.drafts) for r in batch))
            for r in batch:
                r.drafts += [r.last] * (T - 1 - len(r.drafts))
            T = [T]*len(batch)
        _, kept = self.verify_prefixes(batch, T)
        self.propose(batch, kept, T)

    def propose(self, batch: list[Request], kept: list[int], lengths: list[int]) -> None:
        live = [r for r in batch if not r.done]
        if not live:
            return
        bt = self._write_prefixes(batch, kept, lengths)
        self._block(live, bt)

    def after_prefill(self, r: Request, lo: int, hi: int, M: int, propose: bool) -> None:
        if self.windowed:
            if not propose:
                return
            lo = max(0, hi - self.geo.stack.sliding_window)
        bt = self._write_prefill(r, lo, hi)
        if propose and not r.done:
            self._block([r], bt)

    def _block(self, batch: list[Request], bt: st.Tensor) -> None:
        B, blk = len(batch), self.block
        c = [r.num_cached for r in batch]
        rope_pos = [c[i] + t + batch[i].pos_delta for i in range(B) for t in range(blk)]
        if self.windowed:
            page = self.runner.block_size
            first = [max(0, (p - self.geo.stack.sliding_window) // page) for p in c]
            bt = self.draft_tables([
                [r.draft_blocks[(start + j) % len(r.draft_blocks)]
                 for j in range(ops.kv_blocks_for(p - start * page + blk, page))]
                for r, p, start in zip(batch, c, first)])
            c = [p - start * page for p, start in zip(c, first)]
        ids, rope, last, seq, cache, ends = self.context_stage(
            ([t for r in batch for t in [r.last] + [self.mask] * (blk - 1)], rope_pos,
             [r.last for r in batch]),
            ([i for i in range(B) for _ in range(blk)], [p+t for p in c for t in range(blk)],
             [p+blk for p in c]))
        graph = self.graphs.get(B)
        if graph is not None and bt is self.draft_tables.updates.view(B):
            drafts, conf = graph.replay()
            self.runner.n_draft_replays += 1
        else:
            drafts, conf = self._draft_forward(ids, rope, last, seq, cache, ends, bt)
            self.runner.n_draft_eager += 1
        self._store_proposals(batch, drafts.tolist(), None if conf is None else conf.tolist())

    def _draft_forward(self, input_ids: st.Tensor, positions: st.Tensor, anchor: st.Tensor,
                       seq_of_row: st.Tensor, cache_positions: st.Tensor, seq_lens: st.Tensor,
                       block_tables: st.Tensor) -> tuple[st.Tensor, st.Tensor | None]:
        B, M = anchor.numel(), input_ids.numel()
        self.runner.model.embed(input_ids, self.noise[:M])
        slots = ops.resolve_slots(block_tables, seq_of_row, cache_positions, self.runner.block_size,
                                  out=self.context_slots[:M])
        pre = None if self.pre is None else self.pre[:M]
        hid = self.draft.forward(self.noise[:M], positions, slots, block_tables, seq_lens, pre_head=pre)
        assert self.runner.arena is not None
        base = self.draft.stack.lm_head(hid, self.dlogits, arena=self.runner.arena)
        conf = None if self.dconf is None else self.dconf[:B]
        drafts = self.draft.markov(base, anchor, self.block, pre, conf)
        return drafts, conf
