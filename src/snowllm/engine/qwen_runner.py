# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import contextlib
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

from .. import ops
from .._capi import SnowLLMError
from ..trace import span
from .forward_context import (PLAN_DECODE, PLAN_MAIN, PLAN_MTP, PLAN_MTP_DECODE,
                              PLAN_MTP_SELECTED, Batch, DecodeShape, ForwardContext, i64)
from .graphs import GraphCase, GraphInputs
from .resources import ActivationProbe, ActivationReservation, PoolPlan, ProbeGroup, draft_pool_bytes
from .inputs import synthetic_batch
from .runner import ForwardResult, GraphRunner

if TYPE_CHECKING:
    from .prefix_cache import Residue


_UNPREPARED_DECODE = (*PLAN_DECODE, "unprepared")


class QwenRunner(GraphRunner):
    tunable_rope = True
    defer_model_end = True
    GRAPH_FIELDS = (*GraphRunner.GRAPH_FIELDS, 'q_block_map')

    @property
    def host_messages(self) -> bool:
        # Draft/verify inputs remain live across asynchronous forwards.
        return not (self.num_spec or self.num_taps)

    def prefix_residue(self) -> "Residue":
        from .prefix_cache import LinearResidue, NoResidue
        return LinearResidue(self.linear_mods) if self.linear_mods else NoResidue()


    def _configure(self):
        self.tap_at = {layer:j for j,layer in enumerate(self.tap_layers)}
        self.drafting = self.model.mtp is not None or bool(self.tap_layers)
        self.roll_forward = bool(self.tap_layers)
        self._plan_short_drafts = self.roll_forward and ops.paged_attention_uses_prepared(
            self.max_num_seqs, self.num_spec + 1, False)
        if self.num_spec and not self.drafting:
            raise SnowLLMError('num_spec > 0 needs an MTP head or a draft checkpoint')
        self.slots_per_request = 1 if self.roll_forward else self.num_spec+1

    def _setup_resources(self):
        from .cache_resources import QwenResources
        self.draft_block_bytes = draft_pool_bytes(self.draft_geo, 1, self.block_size)
        self.decode_rows = self.max_num_seqs*self.T
        self.attn_q_tokens = min(self.T, ops.PAGED_DECODE_MAX_Q_TOKENS)
        self.mtp_layer = len(self.model.layers) if self.model.mtp is not None else None
        self.resources = QwenResources(self)
        self.arena = ops.Arena()

    def _alloc_activations(self, rows: int) -> None:
        self._alloc_hidden(rows)
        self.taps = (torch.zeros(rows, self.num_taps * self.geo.hidden,
                                 dtype=torch.bfloat16, device="cuda") if self.num_taps else None)
        self.draft_taps = (torch.empty(self.decode_rows, self.draft_geo.fc_k,
                                      dtype=torch.bfloat16, device='cuda')
                           if getattr(self.draft_geo, 'dspark', False) else None)

    def _alloc_hidden(self, rows: int) -> None:
        self.x = torch.zeros(rows, self.geo.hidden, dtype=torch.bfloat16, device="cuda")

    def _alloc_mtp_hidden(self) -> None:
        self.mtp_h = torch.zeros(self.max_num_seqs, self.geo.hidden,
                                 dtype=torch.bfloat16, device="cuda")

    def _mtp_input(self, rows: int) -> torch.Tensor:
        return self.x[:rows]

    def _checkpoint_bytes(self):
        return self.resources.checkpoints.bytes_for(1) + self._draft_checkpoint_bytes()

    def _cache_bytes(self, blocks):
        return (self.resources.cache.bytes_for(blocks)
                + draft_pool_bytes(self.draft_geo, self._draft_pool_blocks(blocks), self.block_size))

    def _pool_plan(self, graph_bytes):
        each = self._checkpoint_bytes() if self.prefix_memory_ratio else 0
        return PoolPlan(self._cache_bytes, self.max_blocks_per_seq, requested=self._cache_blocks(),
                        checkpoint_bytes=each, future_bytes=graph_bytes,
                        minimum_snapshots=2*self.max_num_seqs, slab_sizes=self.resources.cache.slab_sizes)

    def _allocate_pools(self, blocks):
        self.num_kv_blocks = blocks
        self.resources.checkpoints.allocate(self.prefix_slots)
        self.resources.cache.allocate(blocks)
        self.kv_bytes = self.resources.cache.slabs.committed()
        self.draft_blocks = blocks if self.draft_geo is not None else 0

    def _ctx(self, b: Batch, plan_key: tuple = PLAN_MAIN) -> ForwardContext:
        M = b.input_ids.numel()
        if not b.is_prefill:
            if plan_key is PLAN_MTP:
                plan_key = PLAN_MTP_DECODE if b.last_row is None else PLAN_MTP_SELECTED
            else:
                plan_key = self._decode_plan_key(b)
        return ForwardContext(
            batch=b, M=M, eps=self.model.eps,
            path=ops.Path.PREFILL if b.is_prefill else ops.Path.DECODE,
            arena=self.arena, plan_key=plan_key,
            decode_plan=self.decode_plan, decode_ws=self.decode_ws,
            num_slots=ops.paged_decode_num_slots(b.batch_size),
            decode_ws_bytes=self.decode_ws_bytes,
            block_size=self.block_size,
            kv_int8=self.kv_int8, mscale=self.d_mscale, tap_at=self.tap_at,
            x=self.x[:M],
            taps=self.taps[:M] if self.taps is not None else None,
        )

    def _decode_plan_key(self, batch):
        if self._plan_short_drafts and not ops.paged_attention_uses_prepared(
                batch.batch_size, batch.tokens_per_req, batch.varlen_attn):
            return _UNPREPARED_DECODE
        return PLAN_DECODE

    def _act_statics(self, rows: int) -> int:
        return self.resources.outputs.bytes_for(max(rows, self.decode_rows))

    def fixed_bytes(self, chunk: int = 0) -> int:
        return (self.resources.states.bytes_for() + self.resources.statics.bytes_for()
                + self.resources.messages.bytes_for()
                + self._cache_bytes(self._cache_blocks())
                + (self._checkpoint_bytes() * 2*self.max_num_seqs
                   if self.prefix_memory_ratio else 0))

    @contextlib.contextmanager
    def _probe_pools(self) -> Iterator[None]:
        with self.resources.cache.temporary(0):
            yield

    def _probe_batch(self, rows, prefill):
        B = 1 if prefill else self.max_num_seqs
        lengths = [rows//B]*B
        total, qmap = ops.prefill_q_plan(lengths)
        return synthetic_batch(lengths, self.max_blocks_per_seq,
            state_indices=[0]*(B if prefill or self.roll_forward else rows),
            has_state=[0]*B, num_accepted=None if prefill else [1]*B,
            last_row=[0] if prefill else None, total_q_blocks=total, q_block_map=qmap,
            chunk_decode=not prefill and bool(self.num_spec),
            roll_forward=self.roll_forward and not prefill, is_prefill=prefill, need_logits=False)

    @contextlib.contextmanager
    def _activation_scope(self, rows):
        with self._probe_pools(), self.resources.planning():
            yield ActivationReservation([ProbeGroup(self._activation_cases(rows, self.decode_rows))],
                                        zero=True)

    def _unprepared_probe(self, decode):
        return decode, True

    def _activation_cases(self, chunk, decode):
        modes = [(PLAN_MAIN, chunk, True, False), (PLAN_DECODE, decode, False, False)]
        if self.model.mtp is not None:
            modes += [(PLAN_MTP_DECODE, decode, False, True), (PLAN_MTP, chunk, True, True)]
            if self.num_spec:
                modes.append((PLAN_MTP_SELECTED, decode, False, True))
        ragged = False
        if self._plan_short_drafts:
            rows, ragged = self._unprepared_probe(decode)
            modes.append((_UNPREPARED_DECODE, rows, False, False))
        for key, rows, prefill, draft in modes:
            batch = self._probe_batch(rows, prefill)
            batch.varlen_decode = key is _UNPREPARED_DECODE and ragged
            batch.greedy_draft = draft
            if key is PLAN_MTP_SELECTED:
                batch.last_row = i64(list(range(0, rows, batch.tokens_per_req)))
            def walk():
                return (self.mtp_draft(self._mtp_input(rows), batch.input_ids, batch) if draft
                        else self._forward_eager(batch))
            yield ActivationProbe(key, rows, walk,
                lifetimes='uses' if self.plan_activations else 'references')

    linear_table = linear_heads = None

    def _defer_snapshots(self, batch):
        return (self.linear_heads is not None and not batch.is_prefill
                and batch.input_ids.numel() <= self.resources.linear_retain_rows
                and ops.linear_defer_snapshots(batch.tokens_per_req))

    def _prepare_batch(self, batch):
        if self._defer_snapshots(batch):
            # Graphs for these widths keep only the inputs needed to replay accepted rows.
            if not batch.verify:
                return batch, None
            batch.linear_table = self.linear_table
        return super()._prepare_batch(batch)

    def _graph_key(self, b: Batch, draft=False):
        if b.is_prefill or draft:
            return None
        B, M = b.batch_size, b.input_ids.numel()
        if b.roll_forward and b.host_cu_seqlens is not None:
            return (B, M, b.total_q_blocks, 'prefix')
        return (B, M // B) if M % B == 0 else None

    def _model_hidden(self, ctx):
        x = self.model(ctx)
        if ctx.batch.is_prefill:
            last = ctx.arena.new(self.max_num_seqs, self.geo.hidden)
            last = ops.gather_rows(x, ctx.batch.last_row, out=last[:ctx.batch.last_row.numel()])
        else:
            last = x
        return last, x

    def _execute(self, ctx):
        b = ctx.batch
        if b.linear_table is not None:
            # Gather once inside the graph. QSA and PLE still need the complete slot table.
            b.linear_start = b.state_indices[:1] if b.batch_size == 1 else ops.copy_tensor(
                self.linear_heads[:b.batch_size], b.state_indices[::b.tokens_per_req])
        self._plan_attn(ctx)
        last, hidden = self._model_hidden(ctx)
        out = self.logits[:last.shape[0]]
        scratch = ctx.arena.workspace(ops.lm_head_scratch_bytes(last.shape[0]))
        if ctx.batch.need_logits or ops.tracing() is not None:
            with span("lm_head"):
                out = self.model.lm_head(last, self.logits,scratch=scratch)
        return ForwardResult(out, hidden)

    def _draft_context(self, batch, next_ids):
        return self._ctx(batch, PLAN_MTP)

    def _draft_hidden(self, ctx, hidden, next_ids):
        x = self.model.mtp(ctx, self.model, hidden, next_ids)
        rows = ctx.batch.last_row
        if rows is not None:
            out = None if ctx.batch.is_prefill else self.mtp_h[:rows.numel()]
            x = ops.gather_rows(x, rows, out=out)
        return x, x

    def _execute_draft(self, ctx, hidden, next_ids):
        self._plan_attn(ctx)
        head, state = self._draft_hidden(ctx, hidden, next_ids)
        if not ctx.batch.need_logits and ops.tracing() is None:
            return None, state
        with span("mtp lm_head"):
            q2 = getattr(self.model.mtp, 'shortlist_q2', None)
            if q2 is not None and ctx.batch.greedy_draft:
                logits = self.draft_logits[:head.shape[0]]
                target = self.model.lm_head.w
                need = ops.mtp_head_q2_bytes(head.shape[1], logits.shape[1], target.fmt, workspace=True)
                ops.mtp_head_q2(head, q2, target, logits, ctx.arena.workspace(need))
                return logits, state
            proxy = getattr(self.model.mtp, 'shortlist_head', None)
            if proxy is not None and ctx.batch.greedy_draft:
                logits = proxy(head, self.draft_logits)
                target = self.model.lm_head.w
                need = ops.mtp_head_refine_bytes(head.shape[1], logits.shape[1], target.fmt)
                ops.mtp_head_refine(head, target, logits, ctx.arena.workspace(need))
                return logits, state
            return self.model.lm_head(head, self.draft_logits), state

    def linear_advance(self, state_indices: torch.Tensor, num_accepted: torch.Tensor, B: int,
                       T: int, cu_seqlens: torch.Tensor | None = None) -> None:
        if self.linear_table is not None and self.roll_forward:
            ops.linear_commit(self.linear_table, state_indices, num_accepted, T,
                              per_token=False, cu_seqlens=cu_seqlens)
            return
        for _, attn in self.linear_mods:
            ops.linear_attn_advance(attn.retain, attn.w, state_indices, num_accepted, *attn.state,
                                    B, T, cu_seqlens)

    def _plan_attn(self, ctx: ForwardContext) -> None:
        b = ctx.batch
        if not b.varlen_attn and not ops.paged_attention_uses_prepared(
                b.batch_size,b.tokens_per_req,b.varlen_attn):
            with span("attn_plan"):
                ops.paged_attn_decode_plan(ctx.batch.seq_lens, ctx.decode_plan,
                                           ctx.num_slots, ctx.block_size)

    def _graph_cases(self, shape: DecodeShape):
        B, T = shape.B, shape.T
        if shape.lengths:
            total, qmap = ops.prefill_q_plan(list(shape.lengths))
            b = synthetic_batch(shape.lengths, self.max_blocks_per_seq,
                block_tables=self.d_bt[:B], state_indices=list(range(B)), num_accepted=[1]*B,
                total_q_blocks=total, q_block_map=qmap, roll_forward=True, chunk_decode=True,
                varlen_decode=B > 1)
            inputs = GraphInputs(GraphInputs.batch_values(b, self.GRAPH_FIELDS))
            yield GraphCase(self._graph_key(b), f'prefix graph B={B:2d} M={b.num_tokens:3d}',
                            lambda: self._forward_eager(b), inputs)
            return
        M = B * T
        if M not in self.d_pos:
            self.d_pos[M] = (torch.zeros(3,M,dtype=torch.int64,device="cuda")
                if self._graph_inputs is None else
                self._graph_inputs.tensor(("positions",M),[0]*(3*M)).view(3,M))
        if T > 1:
            self.d_seq[:B] = T
        b = self._pad_batch(B, T, shape.chunk if T > 1 else False)
        if self._defer_snapshots(b):
            b.linear_table = self.linear_table
        fields = ('input_ids', 'positions', 'slot_mapping', 'block_tables', 'seq_lens',
                  'state_indices', 'num_accepted')
        inputs = GraphInputs(GraphInputs.batch_values(b, fields), self._graph_inputs)
        yield GraphCase((B,T), f'decode graph B={B:2d} T={T} M={M:3d}',
                        lambda: self._forward_eager(b), inputs)

    def _pad_batch(self, B, T, chunk=False):
        M = B*T
        if T > 1 and (B, T) not in self.d_cu:
            self.d_cu[(B, T)] = torch.tensor([i*T for i in range(B+1)], dtype=torch.int32, device='cuda')
        return synthetic_batch([T]*B, self.max_blocks_per_seq,
            input_ids=self.d_ids[:M], positions=self.d_pos[M], slot_mapping=self.d_slot[:M],
            block_tables=self.d_bt[:B], seq_lens=self.d_seq[:B],
            state_indices=self.d_sidx[:B if self.roll_forward or T == 1 else M],
            roll_forward=self.roll_forward if T > 1 else False,
            num_accepted=self.d_nacc[:B] if T > 1 else None,
            cu_seqlens=self.d_cu[(B,T)] if T > 1 else None,
            total_q_blocks=ops.prefill_q_plan([T]*B)[0] if T > 1 and self.plan_query_tiles else 0,
            chunk_decode=chunk if T > 1 else False)

    def set_rope(self, inv_freq: torch.Tensor, mscale: float) -> None:
        self.model.inv_freq.copy_(inv_freq)
        self.d_mscale.fill_(mscale)
