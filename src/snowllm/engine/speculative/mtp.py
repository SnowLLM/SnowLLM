# SPDX-License-Identifier: Apache-2.0
import os
import weakref
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Iterator

from ... import ops, snow, tensor as st
from ...defaults import SPEC_MAX_STEP_ROWS
from ...ops.attention_full import prefill_q_host_map
from ..block_manager import StateSlots
from ..forward_context import Batch, DecodeShape
from ..graphs import GraphCase, GraphInputs
from ..host_io import HostArena
from ..mtp_lookup import MtpLookup
from ..mtp_tool import ToolDraft
from ..request import Request
from .adaptive import MtpDepth
from .decoder import BatchStaging, BlockTables, Decoder
from .verify_inputs import DeviceVerifyInputs

if TYPE_CHECKING:
    from ..runner import Runner
    from ..sampler import Sampler


class MtpDecoder(Decoder):
    greedy_io: DeviceVerifyInputs | None = None
    joint_replays = 0

    def __init__(self, runner: "Runner", sampler: "Sampler", slots: StateSlots | None,
                 tables: BlockTables, stage: BatchStaging, *,
                 num_spec: int, window: int = 0, sinks: int = 64, adaptive: bool = False,
                 prompt_lookup: bool = False) -> None:
        super().__init__(runner, sampler, slots, tables, stage)
        self.num_spec = num_spec
        self.verify_hist = [0] * (num_spec + 1)
        self.window, self.sinks = window, sinks
        self.messages = HostArena(fixed=True)

        S = runner.max_num_seqs
        for name in ('cached', 'delta', 'first', 'accepted'):
            self.messages.reserve(name, S)
        self.messages.reserve('mtp_next', max(S, runner.max_prefill_tokens))
        self.d_drafts = snow.zeros(S, max(num_spec, 1), dtype=st.int64, device="cuda")
        self.d_c = snow.zeros(S, dtype=st.int64, device="cuda")
        self.d_pd = snow.zeros(S, dtype=st.int64, device="cuda")
        M = S * (num_spec + 1)
        self.d_tokens = snow.empty(M, dtype=st.int64, device="cuda")
        self.d_accept = snow.empty(S, dtype=st.int64, device="cuda")
        self.d_next = snow.empty(M, dtype=st.int64, device="cuda")
        self.d_mapping = snow.empty(M, dtype=st.int32, device="cuda")
        self.d_rows = snow.empty(S, dtype=st.int64, device="cuda")
        self.d_argmax = snow.empty(M, dtype=st.int64, device="cuda")
        self.d_step_ids = snow.empty(S, dtype=st.int64, device="cuda")
        self.d_step_pos = snow.empty(3*S, dtype=st.int64, device="cuda")
        self.d_step_slots = snow.empty(S, dtype=st.int32, device="cuda")
        self.d_step_lens = snow.empty(S, dtype=st.int32, device="cuda")
        self.d_step_ends = snow.empty(S, dtype=st.int64, device="cuda")
        width = ops.spec_step_table_width(sinks, window, runner.block_size)
        self.d_step_table = snow.empty(S, width, dtype=st.int32, device="cuda") if width else None

        self.state = runner.runtime.mtp_state(runner, self.messages, window)
        self.prefix_lookahead = int(not self.state.shared_kv)
        self.adaptive_sources = adaptive and self.state.adaptive_sources
        self.probe_margin = self.state.probe_margin
        self.max_native_depth = self.state.max_native_depth
        self.adaptive = MtpDepth() if adaptive else None
        self.lookups = weakref.WeakKeyDictionary() if self.adaptive_sources and prompt_lookup else None
        self.tool_states = weakref.WeakKeyDictionary()
        self.use_graphs = (self.state.proposal_graphs and not window
                           and os.environ.get("SNOWLLM_MTP_DRAFT_GRAPH", "1") != "0")
        if (self.use_graphs and self.adaptive_sources and self.probe_margin and self._native_limit(num_spec) > 2
                and self.state.graph_presence is not None and sampler is not None
                and runner.slots_per_request > 1 and st.cuda.gpu_scheduler_enabled()):
            width = self._native_limit(num_spec) + 1
            self.presence_capacity = min(sampler._penalty_limit, runner.max_prefill_tokens)
            self.greedy_io = DeviceVerifyInputs(self.messages, width, runner.block_size)
        if self.use_graphs:
            self.graph_pos = snow.zeros(3 * M, dtype=st.int64, device="cuda")
            self.graph_seq = snow.ones(S, dtype=st.int32, device="cuda")
            self.graph_cu = snow.zeros(S + 1, dtype=st.int32, device="cuda")
            self.graph_states = snow.arange(M, dtype=st.int32, device="cuda")
            if ops.drying() is None:
                runner.mtp_proposer = weakref.proxy(self)

    def verify_rows(self, n: int) -> int:
        k = max(0, min(self.num_spec, SPEC_MAX_STEP_ROWS // n - 1))
        return k + 1 if k >= 1 else 0

    def step_rows(self, n: int) -> tuple[int, ...]:
        T = self.verify_rows(n)
        if self.adaptive:
            return tuple(range(1, max(T, 1) + 1))
        return (max(T, 1),)

    def rows_needed(self, rows: int) -> int:
        return rows if self.state.shared_kv else 2 * rows - 2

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

    def graph_cases(self, shape: DecodeShape) -> Iterator[GraphCase]:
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
        ops.fill_ranges_([(self.graph_cu[:batch + 1], 0, width)])
        pos = self.graph_pos[:3 * rows].view(3, rows)
        seq, table, cu = self.graph_seq[:batch], self.runner.d_bt[:batch], self.graph_cu[:batch + 1]
        states = self.graph_states[:rows]
        inputs = GraphInputs(dict(positions=pos, seq_lens=seq, block_tables=table, cu_seqlens=cu,
                                  state_indices=states))
        total = prefill_q_host_map([width] * batch)[0]
        for depth in depths:
            yield GraphCase(self.graph_key(batch, width, depth),
                            f'MTP proposals graph B={batch} T={width} K={depth}',
                            lambda depth=depth: self._run_proposals(
                                [], depth, pos, cu, total, seq, table, states,
                                self.d_tokens[:rows].view(batch, width), self.d_accept[:batch]),
                            inputs, draft=True)

    def greedy_shapes(self, shapes):
        if self.greedy_io is not None:
            for shape in shapes:
                if not shape.lengths and shape.B == 1 and 2 in self._graph_depths(1, shape.T):
                    yield shape

    def greedy_cases(self, shape: DecodeShape) -> Iterator[GraphCase]:
        width = shape.T
        target = self.runner.graphs.get((1, width))
        if target is None or not isinstance(target.graph, st.cuda.CUDAGraph):
            return
        for case in self.runner.runtime._graph_cases(self.runner, shape):
            if case.key == (1, width):
                yield self._greedy_case(case, width, prefill_q_host_map([width])[0])
                return

    def _greedy_case(self, case, width, total):
        assert self.greedy_io is not None
        result = self.greedy_io.result
        dst = case.inputs.tensors
        table = dst['block_tables']
        positions, seq, states = dst['positions'], dst['seq_lens'], dst['state_indices']
        cu = self.runner.d_cu[width][:2]
        stage_inputs = self.greedy_io.capture(dst, self.d_c[:1], self.d_pd[:1])
        batch = Batch(dst['input_ids'], positions, dst['slot_mapping'], table, seq, False, width,
                      states, dst['num_accepted'], cu_seqlens=cu, total_q_blocks=total,
                      chunk_decode=True, verify=True, host_cu_seqlens=[0, width])

        self.sampler.stage_presence(None, width, self.presence_capacity)
        prepare_inputs = self.runner.runtime.capture_greedy_inputs(self.runner, width)

        def run():
            stage_inputs()
            prepare_inputs()
            logits = case.run()
            self.sampler.captured_presence(logits, self.presence_capacity, self.state.graph_presence)
            tokens = self.sampler.select(logits, out=self.d_tokens[:width]).view(1, width)
            accepted = ops.spec_accept(tokens, batch.input_ids[1:].view(1, -1), out=self.d_accept[:1])
            self._run_proposals([], 2, positions, cu, total, seq, table, states, tokens, accepted)
            out = result.device
            ops.copy_batch([out[:1], out[1:1+width], out[1+width:3+width]],
                           [accepted, tokens[0], self.d_drafts[0, :2]])
            return batch, result.host[:width+3]

        return GraphCase(('mtp-greedy', 1, width), f'MTP greedy graph B=1 T={width} K=2',
                         run, GraphInputs(dict(block_tables=table)), draft=True)

    def _greedy_graph(self, batch, width, draft_limit):
        if (self.greedy_io is None or not self.use_graphs or len(batch) != 1 or draft_limit is None
                or self._native_limit(draft_limit) <= 2):
            return None
        record = self.runner.graphs.get(('mtp-greedy', 1, width))
        if record is None:
            return None
        r = batch[0]
        p = r.params
        if (len(r.drafts) < width - 1 or not (p.temperature <= 0) or p.no_repeat_ngram_size
                or p.constraint is not None or p.frequency_penalty or p.repetition_penalty != 1.
                or p.presence_penalty not in (0., self.state.graph_presence)
                or (p.presence_penalty and len(r.out) + width - 1 > self.presence_capacity)
                or self._may_finish(r, width - 1)):
            return None
        tool = self.tool_states.get(r)
        lookup = self.lookups.get(r) if self.lookups else None
        if ((tool is not None and tool.suffix is r.drafts)
                or (lookup is not None and (lookup.suffix is r.drafts or lookup.guard is r.drafts))):
            return None
        history = tuple(self.adaptive.samples.get(r, ()))
        if self._stable_depth(history, width - 1, self._native_limit(draft_limit)):
            return None
        return record

    def _replay_greedy(self, batch, T, combined):
        k = T - 1
        r = batch[0]
        assert self.greedy_io is not None
        ids = [r.last, *r.drafts[:k]]
        sidx = self.slots.name(r, T)
        self.greedy_io.write(r, ids, sidx)
        self.sampler.stage_presence(r, T, self.presence_capacity)
        template, result = combined.output
        b = replace(template, block_tables=self.tables([r.blocks]), host_ids=ids,
                    prev_ids=self._ngram_context(batch, T))
        runner = self.runner
        with runner.runtime.batch_scope(runner, b):
            prepared, key = runner.runtime._prepare_batch(runner, b, joint=True)
            if key != (1, T):
                raise ops.SnowLLMError("unexpected verification graph shape")
            runner._replay(prepared, combined)
            combined.graph.wait_for_host()
        self.runner.n_draft_replays += 1
        self.joint_replays += 1
        return b, sidx, result.tolist()

    def _verify_step(self, batch: list[Request], T: int, draft_limit: int | None = None) -> None:
        k, B = T - 1, len(batch)
        state_rows = 1 if self.runner.slots_per_request == 1 else T
        combined = self._greedy_graph(batch, T, draft_limit)
        commit = self.sampler.commit_for(batch)
        results = None
        if combined is not None:
            b, sidx, values = self._replay_greedy(batch, T, combined)
            if commit is not None:
                commit.submit(batch, self.sampler.stop_token_ids, self.d_tokens[:T], [T],
                              accepted=self.d_accept[:1])
            self.verify_hist[k] += 1
            r = batch[0]
            history = tuple(self.adaptive.samples.get(r, ()))
            next_k, acc = self._after_proposals(r, k, self.d_accept[:1], self._native_limit(draft_limit),
                                                history, known=values[:1])
            self.adaptive.observe(batch, k, acc)
            got = [values[1:1+T]]
            drafted = [values[-2:]] if next_k == 2 else self.d_drafts[:1, :next_k].tolist()
        else:
            inputs = self._verification_batch(batch, T, state_rows, save_positions=(self.d_c[:B], self.d_pd[:B]))
            b, sidx = inputs.batch, inputs.states
            if k:
                ops.copy_rows(self.d_drafts[:B, :k], inputs.drafts.view(B, k))
            tv = self.sampler.sample(self.runner.forward(b),
                                     [r for r in batch for _ in range(T)], out=self.d_tokens[:B*T]).view(B, T)
            nacc = (ops.spec_accept(tv, self.d_drafts[:B, :k], out=self.d_accept[:B])
                    if k else self.d_accept[:B].fill_(1))
            may_finish = all(self._may_finish(r, k) for r in batch)
            if commit is not None:
                commit.submit(batch, self.sampler.stop_token_ids, tv, [T] * B, accepted=nacc)
                results = commit.read() if may_finish else None
                terminal = results is not None and all(result.reason for result in results)
            else:
                got = tv.tolist() if may_finish else None
                terminal = got is not None and all(self._ends_request(r, row) for r, row in zip(batch, got))
            next_k, acc = self._propose_verified(batch, b.positions, inputs.offsets, b.total_q_blocks,
                                                 k, tv, nacc, b.seq_lens, b.state_indices, draft_limit,
                                                 terminal=terminal)
            if commit is None and got is None:
                got = tv.tolist()
            drafted = self.d_drafts[:B, :next_k].tolist() if next_k else None
        if commit is not None and results is None:
            results = commit.read()
        for i, r in enumerate(batch):
            kept = (self._apply_result(r, T, results[i]) if results is not None
                    else self._accept(r, got[i], acc[i]))
            r.state_head = sidx[i * state_rows + min(kept, state_rows) - 1]
            r.drafts = drafted[i] if drafted is not None and not r.done else []
        if b.linear_table is not None:
            # Stop tokens and length limits can truncate the GPU's accepted prefix.
            slots, kept_rows = self.stage((), (sidx, [r.n_accepted for r in batch]))
            ops.linear_commit(b.linear_table, slots, kept_rows, T, per_token=True)

    def _may_finish(self, r, k):
        if len(r.out) + k + 1 >= r.params.max_new_tokens:
            return True
        drafts = r.drafts[:k]
        closing = getattr(r.tool_draft, 'closing', None)
        return ((closing is not None and (r.last == closing or closing in drafts))
                or any(self.sampler.is_stop(r, t) for t in drafts))

    def _ends_request(self, r, tokens):
        remaining = r.params.max_new_tokens - len(r.out)
        for i, token in enumerate(tokens):
            if i + 1 >= remaining or self.sampler.is_stop(r, token):
                return True
            # A target correction is committed, but the following verification rows are discarded.
            if i + 1 < len(tokens) and token != r.drafts[i]:
                break
        return False

    def _native_limit(self, limit):
        if self.adaptive and self.max_native_depth is not None:
            return min(limit, self.max_native_depth)
        return limit

    def _native_rest(self, batch, h, k):
        self._propose_rest(batch, h, self._native_limit(k))

    def release_lookup(self, request):
        if self.lookups is not None:
            self.lookups.pop(request, None)

    def tool_stats(self, request):
        state = self.tool_states.get(request)
        return {name: getattr(state, name, 0) for name in ('rounds', 'proposed', 'verified', 'accepted')}

    def _offer_tool_draft(self, request, cap):
        limit = min(cap, request.params.max_new_tokens - len(request.out) - 1)
        if limit < 2:
            return False
        state = self.tool_states.get(request)
        if state is None:
            state = self.tool_states[request] = ToolDraft(request.tool_draft)
        return state.propose(request, limit)

    def propose_rest(self, batch, h, k):
        if (self.adaptive_sources and len(batch) == 1 and batch[0].tool_draft is not None
                and self._offer_tool_draft(batch[0], self.verify_rows(1) - 1)):
            return
        self._native_rest(batch, h, k)

    def verify_step(self, batch, T, draft_limit=None):
        self._deferred_depth = 0
        self._prompt_probe_depth = 0
        if not self.adaptive_sources:
            return self._verify_step(batch, T, draft_limit)
        self._verify_sources(batch, T, draft_limit)
        depth = self._deferred_depth or self._prompt_probe_depth
        if not depth or batch[0].done:
            return
        request = batch[0]
        assert self.lookups is not None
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

    def _verify_sources(self, batch, T, draft_limit=None):
        request = batch[0]
        tool = len(batch) == 1 and request.tool_draft is not None
        if draft_limit is None or (not tool and self.lookups is None):
            return self._verify_step(batch, T, draft_limit)
        lookup = self.lookups.get(request) if self.lookups is not None else None
        previous = request.drafts if T > 1 and lookup is not None else None
        state = self.tool_states.get(request)
        used_tool = T > 1 and state is not None and state.suffix is request.drafts
        self._verify_step(batch, T, draft_limit)
        if len(batch) > 1 or request.done:
            for row in batch:
                self.release_lookup(row)
            return
        limit = min(draft_limit, request.params.max_new_tokens - len(request.out) - 1)
        if tool and self._offer_tool_draft(request, limit):
            return
        if self.lookups is not None:
            if lookup is None and limit >= 3:
                lookup = self.lookups[request] = MtpLookup(request, self.runner.geo.vocab_size)
            if lookup is not None:
                lookup.propose(request, limit, previous, T - 1)
        if used_tool and state is not None and limit >= 2 and len(request.drafts) == 1:
            # The committed MTP head already produced the first native token and its hidden state.
            self._native_rest(batch, self.runner.mtp_h[:1], min(state.native_depth, limit))

    def _propose_verified(self, batch, pos, cu, total, k, tv, nacc, seq, states, draft_limit,
                          *, terminal=False):
        self.verify_hist[k] += len(batch)
        if draft_limit is None:
            if terminal:
                return 0, nacc.tolist()
            self.propose_first(batch, pos, cu, total, tv, nacc, seq, states, k)
            return k, nacc.tolist()
        if not self.adaptive_sources:
            accepted = nacc.tolist()
            if terminal:
                return 0, accepted
            # Acceptance counts include the target correction.
            depth = min(draft_limit, min(accepted))
            self.propose_first(batch, pos, cu, total, tv, nacc, seq, states, depth)
            return depth, accepted
        assert self.adaptive is not None
        draft_limit = self._native_limit(draft_limit)
        greedy_single = len(batch) == 1 and batch[0].params.temperature <= 0
        sources = {}
        if k and (self.tool_states or self.lookups):
            for request in batch:
                state = self.tool_states.get(request)
                if state is not None and state.suffix is request.drafts:
                    sources[request] = state
                    continue
                source = self.lookups.get(request) if self.lookups else None
                if source and (source.suffix is request.drafts or source.guard is request.drafts):
                    sources[request] = source
                    if greedy_single:
                        self.adaptive.samples.pop(request, None)
        if terminal:
            draft_k, acc = 0, nacc.tolist()
        elif greedy_single and draft_limit > 2 and not sources:
            draft_k, acc = self._guarded_proposals(batch, pos, cu, total, k, tv, nacc, seq, states,
                                                   draft_limit)
        else:
            if sources and len(batch) == 1 and sources[batch[0]].suffix is batch[0].drafts:
                draft_k = min(1, draft_limit)
            elif greedy_single and sources:
                # Resume at K=2 after the single-token guard left by the final lookup.
                draft_k = min(2, draft_limit)
            else:
                previous = (min(sources[r].native_depth if r in sources else k for r in batch)
                            if sources else k)
                draft_k = self.adaptive.select(batch, previous, draft_limit)
            self.propose_first(batch, pos, cu, total, tv, nacc, seq, states, draft_k)
            acc = nacc.tolist()
        if sources:
            for request, count in zip(batch, acc):
                source = sources.get(request)
                if isinstance(source, ToolDraft):
                    source.rounds += 1
                    source.verified += k
                    source.accepted += count - 1
                elif source is None:
                    self.adaptive.observe([request], k, [count])
        else:
            self.adaptive.observe(batch, k, acc)
        return draft_k, acc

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

    @staticmethod
    def _stable_depth(history, k, cap):
        return k == cap and cap >= 7 and history[-2:] == ((cap, cap), (cap, cap))

    def _guarded_proposals(self, batch, pos, cu, total, k, tv, nacc, seq, states, cap):
        assert self.adaptive is not None
        if not self.probe_margin:
            depth = self.adaptive.select(batch, k, cap)
            self.propose_first(batch, pos, cu, total, tv, nacc, seq, states, depth)
            return depth, nacc.tolist()
        history = tuple(self.adaptive.samples.get(batch[0], ()))
        if self._stable_depth(history, k, cap):
            self.propose_first(batch, pos, cu, total, tv, nacc, seq, states, cap)
            return cap, nacc.tolist()
        self.propose_first(batch, pos, cu, total, tv, nacc, seq, states, 2)
        return self._after_proposals(batch[0], k, nacc, cap, history)

    def _after_proposals(self, request, k, nacc, cap, history, *, known=None):
        depth = 2
        if k < 2 or (history and history[-1][1] < 2):
            return depth, known if known is not None else nacc.tolist()
        if not history and (k != 2 or cap != self.max_native_depth or self.lookups is None
                            or request.tool_draft is not None):
            return depth, known if known is not None else nacc.tolist()
        copied = False
        if k == 2:
            remaining = request.params.max_new_tokens - len(request.out)
            if not history:
                remaining -= k + 1
            if remaining < 2 * (cap + 1):
                return depth, known if known is not None else nacc.tolist()
            if history and (len(history) < 6 or any(kept < 2 for _, kept in history[-6:])):
                copied = self._greedy_prompt_match(request, cap)
                if not copied:
                    return depth, known if known is not None else nacc.tolist()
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

    def _extend_drafts(self, request, depth):
        with self.runner._input_scope():
            # A replay updated the device buffers but left the Python views from graph capture.
            self._bt = self.tables([request.blocks])
            self._scratch, hidden = self.state.resume()
            self._propose_rest_dev(1, hidden, depth, self.d_accept[:1], start=2)

    def _second_draft_margin(self, nacc):
        logits = self.runner.draft_logits[0]
        token = self.d_drafts[0, 1:2]
        # B=1 uses the spare logits row for the return message and the native argmax for second place.
        result = self.runner.draft_logits[1, :3]
        st.gather(logits, 0, token, out=result[1:2])
        logits.index_fill_(0, token, -float('inf'))
        try:
            second = ops.argmax(logits.view(1, -1), out=self.d_argmax[:1])
            st.gather(logits, 0, second, out=result[2:])
        finally:
            logits.index_copy_(0, token, result[1:2])
        result[:1].copy_(nacc)
        count, first, second = result.tolist()
        return int(count), first - second

    def propose_first(self, batch: list[Request], pos: st.Tensor, cu: st.Tensor, total_q_blocks: int,
                      tokens: st.Tensor, accepted: st.Tensor, seq: st.Tensor, states: st.Tensor,
                      draft_k: int) -> None:
        B, width = tokens.shape
        if self.state.shared_kv and not draft_k:
            return
        if not self.state.proposal_graphs:
            scope = self.messages.reading(reuse=True) if self.state.live_only or self.state.shared_kv else nullcontext()
            with scope:
                self._run_proposals(batch, draft_k, pos, cu, total_q_blocks, seq,
                                    self.tables([r.blocks for r in batch]), states, tokens, accepted)
            return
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
                return self._run_proposals(batch, draft_k, pos, cu,
                                           total_q_blocks or prefill_q_host_map([width] * B)[0],
                                           seq, table, states, tokens, accepted)
            graph.replay(dict(positions=pos, seq_lens=seq, block_tables=table, cu_seqlens=cu,
                              state_indices=states))
        self.runner.n_draft_replays += 1

    def _run_proposals(self, requests: list[Request], draft_k: int, pos: st.Tensor, cu: st.Tensor,
                       total: int, seq: st.Tensor, table: st.Tensor, states: st.Tensor,
                       tokens: st.Tensor, accepted: st.Tensor) -> None:
        batch, width = tokens.shape
        rows = batch * width
        self._bt = table
        ids, mapping, selected = self._first_metadata(tokens, accepted)
        if self.state.shared_kv:
            ids = ops.gather_rows(tokens.reshape(-1), selected, out=self.d_step_ids[:batch])
            hidden = ops.gather_rows(self.state.target_hidden, selected, out=self.runner.mtp_h[:batch])
            position, mapping, _, lengths = self._step_metadata(batch, accepted, 1)
            # The seed sits one position past the last committed target KV entry.
            lengths.sub_(1)
            mb = Batch(ids, position, mapping, table, lengths, False, batch, self.state.slots(requests))
            self.anchor = mb
        else:
            bt, lengths = self._window(table, seq)
            mb = Batch(ids, pos, mapping, bt, lengths, False, rows, states, last_row=selected,
                       cu_seqlens=cu, total_q_blocks=total, chunk_decode=True, greedy_draft=True)
            hidden = self.state.prepare(requests, mb, accepted)
        logits, hidden = self.runner.mtp_draft(hidden, ids, mb)
        self._store_draft_tokens(logits, self.d_drafts[:batch, 0])
        if draft_k > 1:
            if not self.state.shared_kv:
                self._scratch = self.state.scratch(requests, mb)
            self._propose_rest_dev(batch, hidden, draft_k, accepted)

    def _propose_rest_dev(self, B: int, h: st.Tensor, k: int, nacc: st.Tensor | None,
                          *, start: int = 1) -> None:
        for step in range(start, k):
            ids = self.d_drafts[:B, step - 1]
            if not ids.is_contiguous():
                ops.copy_rows(self.d_step_ids[:B], ids)
                ids = self.d_step_ids[:B]
            if self.state.shared_kv:
                batch = self.anchor
            else:
                assert nacc is not None
                pos, slots, table, lengths = self._step_metadata(B, nacc, step)
                batch = Batch(ids, pos, slots, table, lengths, False, B, self._scratch,
                              carry_source_offset=self.state.first_step_offset if step == 1 else 0,
                              greedy_draft=True)
            logits, h = self.runner.mtp_draft(h, ids, batch)
            self._store_draft_tokens(logits, self.d_drafts[:B, step])

    def _store_draft_tokens(self, logits: st.Tensor | None, out: st.Tensor) -> None:
        assert logits is not None
        if out.is_contiguous():
            ops.argmax(logits, out=out)
        else:
            ids = ops.argmax(logits, out=self.d_argmax[:logits.shape[0]])
            ops.copy_rows(out, ids)

    def _first_metadata(self, tokens: st.Tensor, accepted: st.Tensor):
        b, t = tokens.shape
        return ops.spec_first_metadata(tokens, accepted, self.d_c[:b], self._bt, self.runner.block_size,
            out=(self.d_next[:b*t], self.d_mapping[:b*t], self.d_rows[:b]))

    def _step_metadata(self, b: int, accepted: st.Tensor, step: int):
        table = self._bt if self.d_step_table is None else self.d_step_table[:b]
        return ops.spec_step_metadata(self.d_c[:b], accepted, self.d_pd[:b], self._bt,
            step, self.runner.block_size, self.sinks, self.window,
            out=(self.d_step_pos[:3*b].view(3, b), self.d_step_slots[:b], self.d_step_lens[:b],
                 self.d_step_ends[:b], table))

    def _propose_rest(self, batch: list[Request], h: st.Tensor, k: int) -> None:
        B = len(batch)
        with self.messages.reading(reuse=True):
            ops.copy_rows(self.d_drafts[:B, 0], self.messages.tensor("first", [r.drafts[0] for r in batch]))
            accepted = None
            if not self.state.shared_kv:
                self._scratch = self.state.scratch(batch)
                self._bt = self.tables([r.blocks for r in batch])
                ops.copy_rows(self.d_c[:B], self.messages.tensor("cached", [r.num_cached-1 for r in batch]))
                ops.copy_rows(self.d_pd[:B], self.messages.tensor("delta", [r.pos_delta for r in batch]))
                accepted = self.messages.tensor("accepted", [1] * B)
            self._propose_rest_dev(B, h, k, accepted)
        for r, drafts in zip(batch, self.d_drafts[:B, :k].tolist()):
            r.drafts = drafts

    def after_decode(self, requests: list[Request], target: Batch) -> None:
        if self.state.shared_kv or all(r.done for r in requests):
            return
        hidden = self.state.target_hidden
        with self.messages.reading(reuse=True):
            if self.state.live_only:
                live = [i for i, r in enumerate(requests) if not r.done]
                requests = [requests[i] for i in live]
                hidden = self.state.gather_hidden(live)
                assert target.host_seq_lens is not None
                n = len(live)
                self._bt = self.tables([r.blocks for r in requests])
                cached = [target.host_seq_lens[i] - 2 for i in live]
                ops.copy_rows(self.d_c[:n], self.messages.tensor("cached", cached))
                ops.copy_rows(self.d_pd[:n], self.messages.tensor("delta", [r.pos_delta for r in requests]))
                accepted = self.messages.tensor("accepted", [1] * n)
                pos, mapping, table, lens = self._step_metadata(n, accepted, 1)
                ids = self.messages.tensor("mtp_next", [r.last for r in requests])
                batch = Batch(ids, pos, mapping, table, lens, False, n, self.state.slots(requests),
                              need_logits=False)
            else:
                table, lengths = self._window(target.block_tables, target.seq_lens)
                next_ids = [r.last for r in requests]
                ids = self.messages.tensor("mtp_next", next_ids)
                batch = replace(target, input_ids=ids, host_ids=next_ids, block_tables=table,
                                seq_lens=lengths, need_logits=False)
            self.runner.mtp_draft(hidden, ids, batch)

    def propose_after_prefill(self, r: Request, b: Batch, lo: int, hi: int, M: int,
                              sampled: int | None = None) -> tuple[st.Tensor | None, st.Tensor] | None:
        with self.messages.reading(reuse=True):
            if self.state.shared_kv:
                if sampled is None:
                    return None
                ids = self.messages.tensor("mtp_next", [sampled])
                position = self.messages.tensor("position", [hi + r.pos_delta] * 3).view(3, 1)
                batch = Batch(ids, position, b.slot_mapping[-1:], b.block_tables, b.seq_lens, False,
                              1, b.state_indices)
                self.anchor = batch
                hidden = self.runner.mtp_h[:1]
                ops.copy_rows(hidden, self.state.target_hidden)
            else:
                # Each persistent row pairs hidden[t] with token[t+1], including chunk boundaries.
                nxt = r.tokens[lo + 1:hi] + [sampled] if sampled is not None else r.tokens[lo + 1:hi + 1]
                ids = self.messages.tensor("mtp_next", nxt + [0] * (M - len(nxt)))
                batch = replace(b, input_ids=ids, need_logits=sampled is not None)
                self.state.prefill(r, batch)
                hidden = self.state.target_hidden
            return self.runner.mtp_draft(hidden, ids, batch)
