# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops, snow
from ...defaults import SPEC_MAX_STEP_ROWS
from ...models.geometry import DSparkGeometry
from ..block_manager import BlockAllocator, StateSlots, TableMirror
from ..request import Request
from ..resources import draft_cache_window
from .decoder import BatchStaging, BlockTables, DSparkScheduling

if TYPE_CHECKING:
    from ...models.deepseek_v4.dspark import DSparkDraft
    from ..runner import Runner
    from ..sampler import Sampler


class DSparkDecoder(DSparkScheduling["DSparkDraft"]):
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

    def verify_rows(self, n: int) -> int:
        T = self.block + 1
        return T if n * T <= SPEC_MAX_STEP_ROWS else 0

    def step_rows(self, n: int) -> tuple[int, ...]:
        T = self.verify_rows(n)
        return (1, T) if T >= 2 else (1,)

    def capture(self, runner: "Runner") -> list[int]:
        return []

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
        M = B * blk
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
        self.runner.model.embed(ids, self.noise[:M])
        slots = ops.resolve_slots(bt, seq, cache, self.runner.block_size, out=self.context_slots[:M])
        pre = None if self.pre is None else self.pre[:M]
        hid = self.draft.forward(self.noise[:M], rope, slots, bt, ends, pre_head=pre)
        assert self.runner.arena is not None
        base = self.draft.stack.lm_head(hid, self.dlogits, arena=self.runner.arena)
        conf = None if self.dconf is None else self.dconf[:B]
        drafts = self.draft.markov(base, last, blk, pre, conf)
        self._store_proposals(batch, drafts.tolist(), None if conf is None else conf.tolist())
