# SPDX-License-Identifier: Apache-2.0
import os
import weakref

import torch

from .. import ops
from ..ops.attention_full import prefill_q_host_map
from .forward_context import Batch
from .graphs import GraphCase, GraphInputs
from .inputs import i32
from .mtp_adaptive import AdaptiveMtpDecoder, MtpDepth


class Qwen4ExpSpecDecoder(AdaptiveMtpDecoder):
    def __init__(self, runner, sampler, slots, tables, stage, **kwargs):
        super().__init__(runner, sampler, slots, tables, stage, **kwargs)
        if runner.geo.hidden == 2048:
            self.max_native_depth = 7
        self.indexer = getattr(runner.model.mtp.layer.attn, 'indexer', None)
        if self.indexer is not None:
            self.messages.reserve('draft_states', runner.max_num_seqs, torch.int32)
        first_scratch = runner.dummy_slot + 1
        self.scratch_states = i32(list(range(first_scratch, first_scratch + runner.max_num_seqs)))
        self.selected_states = torch.empty_like(self.scratch_states)
        self.use_graphs = os.environ.get('SNOWLLM_MTP_DRAFT_GRAPH', '1') != '0' and not self.window
        if self.use_graphs:
            batch, rows = runner.max_num_seqs, runner.max_num_seqs * (self.num_spec + 1)
            self.graph_pos = torch.zeros(3 * rows, dtype=torch.int64, device='cuda')
            self.graph_seq = torch.ones(batch, dtype=torch.int32, device='cuda')
            self.graph_cu = torch.zeros(batch + 1, dtype=torch.int32, device='cuda')
            self.graph_states = torch.arange(rows, dtype=torch.int32, device='cuda')
        if ops.drying() is None:
            runner.mtp_proposer = weakref.proxy(self)

    @staticmethod
    def graph_key(batch, width, depth=None):
        key = ('mtp-proposals', batch, width)
        return key if depth is None or depth == width - 1 else (*key, depth)

    def _graph_depths(self, batch, width):
        depth = width - 1
        if depth > self._native_limit(depth):
            # Long copied spans resume with one learned proposal.
            return (1,) if batch == 1 else ()
        if self.adaptive and batch == 1:
            return (depth, *(d for d in (1, 2) if d < depth))
        return (depth,)

    def graph_cases(self, shape):
        if not self.use_graphs or shape.lengths or shape.T <= 1:
            return
        batch, width = shape.B, shape.T
        depths = self._graph_depths(batch, width)
        if not depths:
            return
        rows = batch * width
        self.d_tokens.zero_()
        self.d_accept.fill_(1)
        self.graph_seq.fill_(width)
        self.graph_cu[:batch + 1].copy_(torch.arange(batch + 1, dtype=torch.int32, device='cuda') * width)
        pos = self.graph_pos[:3 * rows].view(3, rows)
        seq, table, cu = self.graph_seq[:batch], self.runner.d_bt[:batch], self.graph_cu[:batch + 1]
        states = self.graph_states[:rows]
        inputs = GraphInputs(dict(positions=pos, seq_lens=seq, block_tables=table, cu_seqlens=cu,
                                  state_indices=states))
        total = prefill_q_host_map([width] * batch)[0]
        for depth in depths:
            yield GraphCase(self.graph_key(batch, width, depth),
                            f'MTP proposals graph B={batch} T={width} K={depth}',
                            lambda depth=depth: self._run_proposals(batch, width, depth, pos, cu,
                                                                   total, seq, table, states),
                            inputs, draft=True)

    def _run_proposals(self, batch, width, draft_k, pos, cu, total, seq, table, states):
        rows = batch * width
        self._bt = table
        tokens, accepted = self.d_tokens[:rows].view(batch, width), self.d_accept[:batch]
        ids, mapping, selected = self._first_metadata(tokens, accepted)
        bt, seq = self._window(table, seq)
        mb = Batch(input_ids=ids, positions=pos, slot_mapping=mapping, block_tables=bt,
                   seq_lens=seq, is_prefill=False, num_tokens=rows,
                   state_indices=states, cu_seqlens=cu,
                   total_q_blocks=total, chunk_decode=True)
        hidden = self._first_proposal(mb, self.runner._mtp_input(rows), selected)
        if draft_k > 1:
            live = ops.gather_rows(states, selected, out=self.selected_states[:batch])
            self._scratch = self._copy_carry(live, batch)
            self._propose_rest_dev(batch, hidden, draft_k, accepted)

    def _copy_carry(self, states, batch):
        if self.indexer is None:
            return self.slots.dummy_indices(batch)
        end = self.runner.dummy_slot + 1
        for field in (self.indexer.carry, self.indexer.carry_pos):
            ops.copy_rows(field[end:end + batch].flatten(1), field[:end].flatten(1),
                          src_index=states)
        return self.scratch_states[:batch]

    def _draft_states(self, batch):
        if self.indexer is None:
            return self.slots.dummy_indices(len(batch))
        with self.messages.reading(reuse=True):
            states = self.messages.tensor('draft_states', [r.state_head for r in batch], torch.int32)
            return self._copy_carry(states, len(batch))

    def _first_proposal(self, batch, source, selected):
        batch.last_row = selected
        batch.greedy_draft = True
        logits, hidden = self.runner.mtp_draft(source, batch.input_ids, batch)
        B = batch.batch_size
        self._store_draft_tokens(logits, self.d_drafts[:B, 0])
        ops.copy_rows(self.runner.mtp_h[:B], hidden)
        return self.runner.mtp_h[:B]

    @staticmethod
    def _prompt_ends(request):
        if len(request.out) < 4 or len(request.drafts) < 2:
            return
        prefix = request.out[-4:] + request.drafts[:2]
        yield from MtpDepth._passage_ends(request.prompt, len(request.prompt), 4096, prefix, 0)

    @classmethod
    def _greedy_prompt_match(cls, request, cap):
        end = next(cls._prompt_ends(request), None)
        return end is not None and end + cap - 2 <= len(request.prompt)

    def _guarded_proposals(self, batch, pos, cu, total, k, tv, nacc, seq, states, cap):
        history = tuple(self.adaptive.samples.get(batch[0], ()))
        stable = k == cap and cap >= 7 and history[-2:] == ((cap, cap), (cap, cap))
        depth = cap if stable else 2
        self.propose_first(batch, pos, cu, total, k, tv, nacc, seq, states, depth)
        if stable or k < 2 or (history and history[-1][1] < 2):
            return depth, nacc.tolist()
        request = batch[0]
        if not history and (k != 2 or cap != self.max_native_depth or self.lookups is None
                            or request.tool_draft is not None):
            return depth, nacc.tolist()
        copied = False
        if k == 2:
            remaining = request.params.max_new_tokens - len(request.out)
            if not history:
                remaining -= k + 1
            if remaining < 2 * (cap + 1):
                return depth, nacc.tolist()
            if history and (len(history) < 6 or any(kept < 2 for _, kept in history[-6:])):
                copied = self._greedy_prompt_match(request, cap)
                if not copied:
                    return depth, nacc.tolist()
        count, gap = self._second_draft_margin(nacc)
        confident = count == 3 and gap >= 6.
        if not history:
            # The first short match needs the newly committed prefix and the new drafts.
            if confident:
                self._prompt_probe_depth = cap
            return depth, [count]
        if copied and confident:
            depth = cap
        else:
            depth = self.adaptive.extend(k, count - 1, history, gap, cap)
        if depth > 2:
            if request.tool_draft is None and self.lookups is not None and request in self.lookups:
                # Lookup needs only the first draft and the committed target prefix.
                self._deferred_depth = depth
                return 2, [count]
            self._extend_drafts(request, depth)
        return depth, [count]

    def verify_step(self, batch, T, draft_limit=None):
        self._deferred_depth = 0
        self._prompt_probe_depth = 0
        super().verify_step(batch, T, draft_limit)
        depth = self._deferred_depth or self._prompt_probe_depth
        if not depth or batch[0].done:
            return
        request = batch[0]
        lookup = self.lookups[request]
        if self._prompt_probe_depth:
            if lookup.suffix is request.drafts:
                return
            ends = self._prompt_ends(request)
            end = next(ends, None)
            if end is None or end + depth - 2 > len(request.prompt):
                return
            if next(ends, None) is None:
                # Keep both MTP drafts and verify the copied tail as a lookup proposal.
                request.drafts.extend(request.prompt[end:end + depth - 2])
                lookup.suffix = request.drafts
                return
        lookup.native_depth = depth
        if lookup.suffix is not request.drafts:
            self._extend_drafts(request, depth)
            request.drafts.extend(self.d_drafts[0, 2:depth].tolist())

    def _extend_drafts(self, request, depth):
        with self.runner._input_scope():
            # A replay updated the device buffers but left the Python views from graph capture.
            self._bt = self.tables([request.blocks])
            self._scratch = self.scratch_states[:1] if self.indexer is not None else self.slots.dummy_indices(1)
            self._propose_rest_dev(1, self.runner.mtp_streams[:1], depth, self.d_accept[:1], start=2)

    def _second_draft_margin(self, nacc):
        logits = self.runner.draft_logits[0]
        token = self.d_drafts[0, 1:2]
        # B=1 uses the spare logits row for the return message and the native argmax for second place.
        result = self.runner.draft_logits[1, :3]
        torch.gather(logits, 0, token, out=result[1:2])
        logits.index_fill_(0, token, -float('inf'))
        try:
            second = ops.argmax(logits.view(1, -1), out=self.d_argmax[:1])
            torch.gather(logits, 0, second, out=result[2:])
        finally:
            logits.index_copy_(0, token, result[1:2])
        result[:1].copy_(nacc)
        count, first, second = result.tolist()
        return int(count), first - second

    def propose_first(self, batch, pos, cu, total_q_blocks, k, tokens, accepted, seq,
                      states, draft_k):
        B, width = len(batch), k + 1
        graph = (self.runner.graphs.get(self.graph_key(B, width, draft_k))
                 if self.use_graphs else None)
        with self.runner._input_scope():
            rows = tokens.numel()
            if tokens.data_ptr() != self.d_tokens.data_ptr():
                ops.copy_rows(self.d_tokens[:rows], tokens.reshape(-1))
            if accepted.data_ptr() != self.d_accept.data_ptr():
                ops.copy_rows(self.d_accept[:B], accepted)
            table = self.tables([r.blocks for r in batch])
            if graph is None:
                return self._run_proposals(B, width, draft_k, pos, cu,
                                           total_q_blocks or prefill_q_host_map([width] * B)[0],
                                           seq, table, states)
            graph.replay(dict(positions=pos, seq_lens=seq, block_tables=table, cu_seqlens=cu,
                              state_indices=states))
        self.runner.n_draft_replays += 1
