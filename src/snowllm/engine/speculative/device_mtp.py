# SPDX-License-Identifier: Apache-2.0
from collections import deque
import ctypes as ct

from ... import ops, tensor as st
from ...ops._common import _p, _stream
from ...ops.attention_full import prefill_q_host_map
from ...tensor import scheduling
from ..device_decode import DecodeControl
from ..forward_context import DecodeShape
from ..graphs import GraphInputs
from ..mtp_tool import MtpToolFormat, ToolDraft
from .device_loop import SpeculativeLoop, StepOp


class _State(DecodeControl):
    _fields_ = [
        *((key, ct.c_int) for key in (
            'prompt', 'prior', 'head', 'base', 'delta', 'lookup', 'source', 'tail_size',
            'native_depth', 'has_lookup', 'events', 'accepted', 'depth', 'rounds', 'extensions', 'hits',
            'tool_opening', 'tool_hit', 'size')),
        ('widths', ct.c_int * 8), ('kept', ct.c_int * 8), ('tail', ct.c_int * 31),
        ('verified', ct.c_int * 32), ('accepted_hist', ct.c_int * 32),
    ]


class _Step(ct.Structure):
    _fields_ = [
        *((key, ct.c_void_p) for key in (
            'state', 'tokens', 'progress', 'previous', 'latest', 'counts', 'drafts', 'sample',
            'accepted', 'draft_logits', 'cached', 'delta', 'ids', 'positions', 'slots', 'length',
            'states', 'nacc', 'table')),
        ('width', ct.c_int), ('page', ct.c_int), ('vocab', ct.c_int),
    ]


class DeviceMtp(SpeculativeLoop):
    graph_count = 31 + 2
    state_type = _State
    # The final native verification may use seven drafts and generate six further KV rows.
    lookahead = 7 + 6

    def __init__(self, vocab, capacity):
        super().__init__(vocab, capacity)
        self.drafts = self.messages.reserve('drafts', 31, st.int64)
        self.extensions = self.tool_yields = 0

    def stats(self):
        return dict(super().stats(), device_mtp_extensions=self.extensions, device_mtp_lookup_hits=self.hits,
                    device_mtp_tool_yields=self.tool_yields)

    def _capture(self, runner, sampler, spec):
        if (not spec.adaptive_sources or not spec.use_graphs or spec.max_native_depth != 7
                or runner.budget.full or runner.device_ple is None or runner.roll_forward
                or getattr(runner.cache, 'history', None) is not None
                or any((1, t) not in runner.graphs for t in range(2, 33))):
            return
        self.tool_states = spec.tool_states
        fn = scheduling.mtp_step(_Step)
        graphs = []
        table = runner.d_bt[:1]

        def schedule(op, logits=None):
            scheduling.check(fn(step, ct.sizeof(step), ct.sizeof(_State), op, _p(logits), _stream()))

        for width in range(2, 33):
            shape = DecodeShape(1, width, True)
            case = next(c for c in runner.runtime._graph_cases(runner, shape) if c.key == (1, width))
            dst = case.inputs.tensors
            cu = runner.d_cu[width][:2]
            total = prefill_q_host_map([width])[0]
            fields = ('input_ids', 'positions', 'slot_mapping', 'seq_lens', 'state_indices', 'num_accepted')
            tensors = (self.control.device, self.tokens.device, self.progress.device,
                       self.previous.device, self.latest.device, self.counts, spec.d_drafts,
                       spec.d_tokens, spec.d_accept, runner.draft_logits, spec.d_c, spec.d_pd,
                       *(dst[key] for key in fields), table)
            step = _Step(*(t.data_ptr() for t in tensors), width, runner.block_size, self.vocab)
            prepare = runner.device_ple.capture_mtp(runner, dst['input_ids'], self.tokens.device, spec.d_c[:1])

            def verify():
                schedule(StepOp.PREPARE)
                prepare()
                logits = case.run()
                schedule(StepOp.PENALIZE, logits)
                tokens = sampler.select(logits, out=spec.d_tokens[:width]).view(1, width)
                accepted = ops.spec_accept(tokens, dst['input_ids'][1:].view(1, -1), out=spec.d_accept[:1])
                spec._run_proposals([], 2, dst['positions'], cu, total, dst['seq_lens'], table,
                                    dst['state_indices'], tokens, accepted)
                schedule(StepOp.COMMIT)
                if case.linear_table is not None:
                    # The scheduler clips acceptance at EOS and publishes the exact prefix to commit.
                    ops.linear_commit(case.linear_table, dst['state_indices'], dst['num_accepted'],
                                      width, per_token=True)

            capture = runner._try_capture(f'GPU-scheduled MTP T={width}', verify)
            if capture is None:
                return
            graphs.append(capture[0])

        for depth in (4, 7):
            def extend():
                spec._bt = table
                spec._scratch, hidden = spec.state.resume()
                spec._propose_rest_dev(1, hidden, depth, spec.d_accept[:1], start=2)
                schedule(StepOp.DRAFT_READY)

            capture = runner._try_capture(f'GPU-scheduled MTP extend K={depth}', extend)
            if capture is None:
                return
            graphs.append(capture[0])
        self._install(runner, graphs, GraphInputs(dict(block_tables=table)))

    def eligible(self, request):
        greedy = request.params.temperature <= 0
        if not greedy or not 1 <= len(request.drafts) <= 31 or not super().eligible(request):
            return False
        if request.tool_draft is None:
            return True
        if not isinstance(request.tool_draft, MtpToolFormat):
            return False
        tool = self.tool_states.get(request)
        if tool is None:
            tool = self.tool_states[request] = ToolDraft(request.tool_draft)
        # Prefill or a host-scheduled batch may already have started a call.
        tool.sync(request)
        return tool.parser.phase == 'outside' and tool.suffix is not request.drafts

    def _prepare(self, spec, request, state):
        state.prompt, state.prior = len(request.prompt), len(request.out)
        state.base, state.head = request.slot * 32, request.state_head
        state.tool_opening = request.tool_draft.opening if request.tool_draft is not None else -1
        state.depth = len(request.drafts)
        state.delta, state.selector = request.pos_delta, state.depth - 1
        drafts = self.drafts.write(request.drafts, fixed=True)
        spec.d_drafts[0, :state.depth].copy_(drafts)
        history = spec.adaptive.samples.get(request, ())
        for i, (width, kept) in enumerate(history):
            state.widths[i], state.kept[i] = width, kept
        state.size = len(history)
        lookup = self._seed_history(request, state, spec.lookups)
        if lookup is None:
            return None
        state.has_lookup = request in spec.lookups
        state.native_depth = lookup.native_depth
        if lookup.suffix is request.drafts:
            state.source = 1
        elif lookup.guard is request.drafts:
            state.source = 2
            if lookup.tail:
                state.tail_size = len(lookup.tail)
                state.tail[:state.tail_size] = lookup.tail
        return lookup

    def _restore(self, spec, request, state, lookup):
        request.n_accepted = state.accepted
        request.state_head = state.head
        if request.done:
            request.drafts.clear()
            return
        request.drafts = spec.d_drafts[0, :state.depth].tolist()
        if state.size:
            spec.adaptive.samples[request] = deque(zip(state.widths[:state.size], state.kept[:state.size]), maxlen=8)
        else:
            spec.adaptive.samples.pop(request, None)
        if lookup is not None and state.has_lookup:
            spec.lookups[request] = lookup
            lookup.suffix = request.drafts if state.source == 1 else None
            lookup.guard = request.drafts if state.source == 2 else None
            lookup.native_depth = state.native_depth
            lookup.tail = state.tail[:state.tail_size] or None

    def run(self, engine, request, limit):
        runner, spec = engine.runner, engine.spec
        state = self._seed(request, engine.stop_token_ids, limit)
        runner.device_ple.prepare(request)
        lookup = self._prepare(spec, request, state)
        start = state.prompt + state.prior
        with self.inputs.staged(dict(block_tables=engine.tables([request.blocks]))):
            emitted = self._stream_rounds(request, start, limit)
        self._finish(engine, request, emitted, limit, state.rounds)
        self._restore(spec, request, state, lookup)
        if state.tool_hit and not request.done:
            self.tool_yields += 1
            if not spec._offer_tool_draft(request, 31) and lookup is not None:
                lookup.offer_candidate(request, min(31, limit - emitted - 1))
        self.extensions += state.extensions
        self._record_stats(spec, state)
        runner.n_draft_replays += state.rounds + state.extensions
        runner.commit([request])
        return emitted, state.rounds
