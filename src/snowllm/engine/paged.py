# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import contextlib
from typing import TYPE_CHECKING

from snowllm import tensor as st

from .. import ops, snow
from .._capi import SnowLLMError
from ..ops.attention_full import prefill_q_host_map
from ..trace import span
from .forward_context import (PLAN_DECODE, PLAN_MAIN, PLAN_MTP, PLAN_MTP_DECODE,
                              PLAN_MTP_SELECTED, Batch, DecodeShape, ForwardContext, i64)
from .graphs import GraphCase, GraphInputs
from .resources import ActivationProbe, ActivationReservation, ProbeGroup
from .inputs import synthetic_batch
from .runtime import ForwardResult, ModelRuntime

if TYPE_CHECKING:
    from .prefix_cache import Residue


_UNPREPARED_DECODE = (*PLAN_DECODE, "unprepared")


class PagedRuntime(ModelRuntime):
    defer_model_end = True
    GRAPH_FIELDS = (*ModelRuntime.GRAPH_FIELDS, 'q_block_map')

    def supports_device_decode(self, runner):
        # Specialized paged runtimes opt in after validating their cache layout.
        if type(self) is not PagedRuntime:
            return False
        return runner.draft_options is not None if runner.draft_geo is not None else not runner.num_spec

    def device_draft_target(self, runner, messages):
        from .speculative.device_draft_model import DraftTarget
        return DraftTarget(runner)

    def prefix_residue(self, runner) -> "Residue":
        from .prefix_cache import LinearResidue, NoResidue
        if not runner.linear_mods and not runner.conv_mods:
            return NoResidue()
        return LinearResidue(runner.linear_mods, ((m.state, m.ckpt) for _, m in runner.conv_mods))

    def configure(self, runner):
        runner.tap_at = {layer:j for j,layer in enumerate(runner.tap_layers)}
        runner.drafting = getattr(runner.model, "mtp", None) is not None or bool(runner.tap_layers)
        runner.roll_forward = bool(runner.tap_layers)
        runner._variable_decode = runner.roll_forward
        if runner.num_spec and not runner.drafting:
            raise SnowLLMError('num_spec > 0 needs an MTP head or a draft checkpoint')
        runner.slots_per_request = 1 if runner.roll_forward else runner.num_spec+1

    def setup_resources(self, runner):
        from .cache_resources import PagedResources
        runner.attn_q_tokens = min(runner.T, ops.PAGED_DECODE_MAX_Q_TOKENS)
        runner.resources = PagedResources(runner)
        if runner.conv_mods and runner.num_spec and not getattr(runner.draft_geo, 'dspark', False):
            raise SnowLLMError('LFM speculative decoding requires a matching DSpark draft')
        runner._plan_short_drafts = (runner._variable_decode and not runner.resources.qsa_only
                                   and ops.paged_attention_uses_prepared(runner.max_num_seqs, runner.T, False))

    def _alloc_activations(self, runner, rows: int) -> None:
        self._alloc_hidden(runner, rows)
        runner.taps = (snow.zeros(rows, runner.num_taps * runner.geo.hidden,
                                 dtype=st.bfloat16, device="cuda") if runner.num_taps else None)
        runner.draft_taps = (snow.empty(runner.decode_rows, runner.draft_geo.fc_k,
                                      dtype=st.bfloat16, device='cuda')
                           if getattr(runner.draft_geo, 'dspark', False) else None)

    def _alloc_hidden(self, runner, rows: int) -> None:
        runner.x = snow.zeros(rows, runner.geo.hidden, dtype=st.bfloat16, device="cuda")

    def _alloc_mtp_hidden(self, runner) -> None:
        runner.mtp_h = snow.zeros(runner.max_num_seqs, runner.geo.hidden,
                                 dtype=st.bfloat16, device="cuda")

    def _mtp_input(self, runner, rows: int) -> st.Tensor:
        return runner.x[:rows]

    def _plan_key(self, runner, batch: Batch, draft: bool) -> tuple:
        if batch.is_prefill:
            return PLAN_MTP if draft else PLAN_MAIN
        if draft:
            return PLAN_MTP_DECODE if batch.last_row is None else PLAN_MTP_SELECTED
        key = self._decode_plan_key(runner, batch)
        if runner.conv_mods and runner.roll_forward and not batch.roll_forward:
            return (*key, "single_token")
        return key

    def context(self, runner, batch: Batch, *, draft: bool = False) -> ForwardContext:
        assert runner.arena is not None
        M = batch.input_ids.numel()
        plan_key = self._plan_key(runner, batch, draft)
        return ForwardContext(
            batch=batch, M=M, eps=runner.model.eps,
            path=ops.Path.PREFILL if batch.is_prefill else ops.Path.DECODE,
            arena=runner.arena, plan_key=plan_key,
            decode_plan=runner.decode_plan,
            num_slots=ops.paged_decode_num_slots(batch.batch_size),
            decode_ws_bytes=runner.decode_ws_bytes,
            block_size=runner.block_size,
            kv_int8=runner.kv_int8, mscale=runner.d_mscale, tap_at=runner.tap_at,
            taps=runner.taps[:M] if runner.taps is not None else None,
        )

    def _decode_plan_key(self, runner, batch):
        if runner._plan_short_drafts and not ops.paged_attention_uses_prepared(
                batch.batch_size, batch.tokens_per_req, batch.varlen_attn):
            return _UNPREPARED_DECODE
        return PLAN_DECODE

    def _probe_batch(self, runner, rows, prefill):
        B = 1 if prefill else runner.max_num_seqs
        lengths = [rows//B]*B
        total, qmap = ops.prefill_q_plan(lengths)
        return synthetic_batch(lengths, runner.max_blocks_per_seq,
            state_indices=[0]*(B if prefill or runner.roll_forward else rows),
            has_state=[0]*B, num_accepted=None if prefill else [1]*B,
            last_row=[0] if prefill else None, total_q_blocks=total, q_block_map=qmap,
            chunk_decode=not prefill and bool(runner.num_spec),
            roll_forward=runner.roll_forward and not prefill, is_prefill=prefill, need_logits=False)

    @contextlib.contextmanager
    def _activation_scope(self, runner, rows):
        with runner.resources.cache.temporary(0):
            yield ActivationReservation([ProbeGroup(self._activation_cases(runner, rows, runner.decode_rows))],
                                        zero=True)

    def _unprepared_probe(self, runner, decode: int) -> tuple[int, bool]:
        return decode, True

    def _activation_cases(self, runner, chunk, decode):
        modes = [(PLAN_MAIN, chunk, True, False), (PLAN_DECODE, decode, False, False)]
        if getattr(runner.model, "mtp", None) is not None:
            modes += [(PLAN_MTP_DECODE, decode, False, True), (PLAN_MTP, chunk, True, True)]
            if runner.num_spec:
                modes.append((PLAN_MTP_SELECTED, decode, False, True))
        ragged = False
        if runner._plan_short_drafts:
            rows, ragged = self._unprepared_probe(runner, decode)
            modes.append((_UNPREPARED_DECODE, rows, False, False))
        lifetimes = 'uses' if runner.plan_activations else 'references'
        for key, rows, prefill, draft in modes:
            batch = self._probe_batch(runner, rows, prefill)
            batch.varlen_decode = key is _UNPREPARED_DECODE and ragged
            batch.greedy_draft = draft
            if key is PLAN_MTP_SELECTED:
                batch.last_row = i64(list(range(0, rows, batch.tokens_per_req)))
            def walk():
                return (runner.mtp_draft(self._mtp_input(runner, rows), batch.input_ids, batch) if draft
                        else runner._forward_eager(batch))
            yield ActivationProbe(key, rows, walk, lifetimes=lifetimes)
        if runner.conv_mods and runner.roll_forward:
            # A single decode step updates convolution history directly, without verification scratch.
            single = synthetic_batch([1] * runner.max_num_seqs, runner.max_blocks_per_seq, cu_seqlens=None)
            yield ActivationProbe(self._plan_key(runner, single, False), runner.max_num_seqs,
                                  lambda: runner._forward_eager(single), lifetimes=lifetimes)

    def _defer_snapshots(self, runner, batch):
        return (runner.linear_heads is not None and not batch.is_prefill
                and batch.input_ids.numel() <= runner.resources.linear_retain_rows
                and ops.linear_defer_snapshots(batch.tokens_per_req))

    def _prepare_batch(self, runner, batch):
        if self._defer_snapshots(runner, batch):
            # Graphs for these widths keep only the inputs needed to replay accepted rows.
            if not batch.verify:
                return batch, None
            batch.linear_table = runner.linear_table
        return batch, self._graph_key(runner, batch)

    def _graph_key(self, runner, batch: Batch, draft: bool = False) -> tuple | None:
        if batch.is_prefill or draft:
            return None
        B, M = batch.batch_size, batch.input_ids.numel()
        if batch.roll_forward and batch.host_cu_seqlens is not None:
            return (B, M, batch.total_q_blocks, 'prefix')
        return (B, M // B) if M % B == 0 else None

    def _model_hidden(self, runner, ctx):
        x = runner.model(ctx, out=runner.x[:ctx.M])
        if snow.static(ctx.batch.is_prefill):
            capacity = snow.minimum(snow.rows(x.shape[0]), runner.max_num_seqs)
            last = ctx.arena.new(capacity, runner.geo.hidden)
            last = ops.gather_rows(x, ctx.batch.last_row, out=last[:ctx.batch.last_row.numel()])
        else:
            last = x
        return last, x

    def _logits(self, runner, ctx, last):
        rows = last.shape[0]
        if ctx.batch.is_prefill and ops.planning():
            rows = min(ctx.M, runner.max_num_seqs)
        with span("lm_head"):
            scratch = ctx.arena.workspace(ops.lm_head_scratch_bytes(rows))
            return runner.model.lm_head(last, runner.logits, scratch=scratch)

    @snow.rewrite
    def forward(self, runner, ctx):
        b = ctx.batch
        if b.linear_table is not None:
            # Gather once inside the graph. QSA and PLE still need the complete slot table.
            assert b.state_indices is not None and runner.linear_heads is not None
            b.linear_start = b.state_indices[:1] if b.batch_size == 1 else ops.copy_tensor(
                runner.linear_heads[:b.batch_size], b.state_indices[::b.tokens_per_req])
        self._plan_attn(runner, ctx)
        last, hidden = self._model_hidden(runner, ctx)
        out = runner.logits[:last.shape[0]]
        if snow.dynamic(ctx.batch.need_logits):
            out = self._logits(runner, ctx, last)
        return ForwardResult(out, hidden)

    def _draft_hidden(self, runner, ctx, hidden, next_ids):
        x = runner.model.mtp(ctx, runner.model, hidden, next_ids, out=runner.x[:ctx.M])
        rows = ctx.batch.last_row
        if rows is not None:
            if ctx.batch.is_prefill:
                capacity = snow.minimum(snow.rows(x.shape[0]), runner.max_num_seqs)
                out = ctx.arena.new(capacity, x.shape[-1], dtype=x.dtype)
            else:
                out = runner.mtp_h
            x = ops.gather_rows(x, rows, out=out[:rows.numel()])
        return x, x

    @snow.rewrite
    def draft(self, runner, ctx, hidden, next_ids):
        self._plan_attn(runner, ctx)
        head, state = self._draft_hidden(runner, ctx, hidden, next_ids)
        logits = None
        if snow.dynamic(ctx.batch.need_logits):
            logits = self._draft_logits(runner, ctx, head)
        return logits, state

    def _draft_logits(self, runner, ctx, head):
        with span("mtp lm_head"):
            def full():
                return runner.model.lm_head(head, runner.draft_logits)

            q2 = getattr(runner.model.mtp, 'shortlist_q2', None)
            proxy = getattr(runner.model.mtp, 'shortlist_head', None)
            if q2 is None and proxy is None:
                return full()

            def shortlist():
                target = runner.model.lm_head.w
                if q2 is not None:
                    logits = runner.draft_logits[:head.shape[0]]
                    need = ops.mtp_head_q2_bytes(head.shape[1], logits.shape[1], target.fmt, workspace=True)
                    ops.mtp_head_q2(head, q2, target, logits, ctx.arena.workspace(need))
                else:
                    assert proxy is not None
                    logits = proxy(head, runner.draft_logits)
                    need = ops.mtp_head_refine_bytes(head.shape[1], logits.shape[1], target.fmt)
                    ops.mtp_head_refine(head, target, logits, ctx.arena.workspace(need))
                return logits

            return snow.cond(ctx.batch.greedy_draft, shortlist, full)

    def linear_advance(self, runner, state_indices: st.Tensor, num_accepted: st.Tensor, B: int,
                       T: int, cu_seqlens: st.Tensor | None = None) -> None:
        for _, conv in runner.conv_mods:
            conv.advance(state_indices[:B], num_accepted[:B])
        if runner.linear_table is not None and runner.roll_forward:
            ops.linear_commit(runner.linear_table, state_indices, num_accepted, T,
                              per_token=False, cu_seqlens=cu_seqlens)
            return
        for _, attn in runner.linear_mods:
            assert attn.state is not None and attn.retain is not None
            conv, recurrent = attn.state
            ops.linear_attn_advance(attn.retain, attn.w, state_indices, num_accepted,
                                    conv, recurrent, B, T, cu_seqlens)

    def _plan_attn(self, runner, ctx: ForwardContext) -> None:
        if ctx.decode_plan is None:
            return
        b = ctx.batch
        if not b.varlen_attn and not ops.paged_attention_uses_prepared(
                b.batch_size,b.tokens_per_req,b.varlen_attn):
            with span("attn_plan"):
                ops.paged_attn_decode_plan(ctx.batch.seq_lens, ctx.decode_plan,
                                           ctx.num_slots, ctx.block_size)

    def _prefix_batch(self, runner, shape, *, staged=False):
        B = shape.B
        if staged:
            # Uncaptured adaptive depths only need the inputs for one profiling step.
            total, queries = prefill_q_host_map(shape.lengths)
            cu = [0]
            for n in shape.lengths:
                cu.append(cu[-1] + n)
            rows = cu[-1]
            ids, pos, slots, lens, states, accepted, offsets, qmap = runner.prefill_inputs(
                ([0] * rows, [0] * (3 * rows)),
                ([0] * rows, list(shape.lengths), list(range(B)), [1] * B, cu, queries))
            return synthetic_batch(shape.lengths, runner.max_blocks_per_seq,
                input_ids=ids, positions=pos, slot_mapping=slots, block_tables=runner.d_bt[:B],
                seq_lens=lens, state_indices=states, num_accepted=accepted, cu_seqlens=offsets,
                total_q_blocks=total, q_block_map=qmap, roll_forward=True, chunk_decode=True,
                varlen_decode=B > 1)
        total, qmap = ops.prefill_q_plan(list(shape.lengths))
        return synthetic_batch(shape.lengths, runner.max_blocks_per_seq,
            block_tables=runner.d_bt[:B], state_indices=list(range(B)), num_accepted=[1]*B,
            total_q_blocks=total, q_block_map=qmap, roll_forward=True, chunk_decode=True,
            varlen_decode=B > 1)

    def reserve_graph_inputs(self, runner, shapes):
        runner._prefix_batches = {}
        for shape in shapes:
            if shape.lengths:
                runner._prefix_batches[shape] = self._prefix_batch(runner, shape)
            else:
                self._reserve_cu(runner, shape.T)

    def _graph_cases(self, runner, shape: DecodeShape):
        B, T = shape.B, shape.T
        if shape.lengths:
            batches = getattr(runner, '_prefix_batches', None)
            b = batches.get(shape) if batches is not None else None
            if b is None:
                b = self._prefix_batch(runner, shape, staged=batches is not None)
            inputs = GraphInputs(GraphInputs.batch_values(b, self.GRAPH_FIELDS))
            key = self._graph_key(runner, b)
            assert key is not None
            yield GraphCase(key, f'prefix graph B={B:2d} M={b.num_tokens:3d}',
                            lambda: runner._forward_eager(b), inputs)
            return
        M = B * T
        if T > 1:
            runner.d_seq[:B] = T
        b = self._pad_batch(runner, B, T, shape.chunk if T > 1 else False)
        if self._defer_snapshots(runner, b):
            b.linear_table = runner.linear_table
        fields = ('input_ids', 'positions', 'slot_mapping', 'block_tables', 'seq_lens',
                  'state_indices', 'num_accepted')
        inputs = GraphInputs(GraphInputs.batch_values(b, fields), runner._graph_inputs)
        yield GraphCase((B,T), f'decode graph B={B:2d} T={T} M={M:3d}',
                        lambda: runner._forward_eager(b), inputs, linear_table=b.linear_table, decode_batch=b)

    def _reserve_cu(self, runner, T):
        if T > 1 and T not in runner.d_cu:
            # Cumulative lengths are immutable and shared across graph batch sizes.
            runner.d_cu[T] = snow.arange(0, (runner.max_num_seqs + 1) * T, T,
                                        dtype=st.int32, device='cuda')

    def _pad_batch(self, runner, B, T, chunk=False):
        M = B*T
        self._reserve_cu(runner, T)
        return synthetic_batch([T]*B, runner.max_blocks_per_seq,
            input_ids=runner.d_ids[:M], positions=runner.d_pos[:3*M], slot_mapping=runner.d_slot[:M],
            block_tables=runner.d_bt[:B], seq_lens=runner.d_seq[:B],
            state_indices=runner.d_sidx[:B if runner.roll_forward or T == 1 else M],
            roll_forward=runner.roll_forward if T > 1 else False,
            num_accepted=runner.d_nacc[:B] if T > 1 else None,
            cu_seqlens=runner.d_cu[T][:B+1] if T > 1 else None,
            total_q_blocks=prefill_q_host_map([T]*B)[0] if T > 1 and runner.plan_query_tiles else 0,
            chunk_decode=chunk if T > 1 else False)
