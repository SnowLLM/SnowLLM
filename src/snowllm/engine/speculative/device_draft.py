# SPDX-License-Identifier: Apache-2.0
import ctypes as ct

from ... import snow, tensor as st
from ...errors import SnowLLMError
from ...ops._common import _p, _stream
from ...tensor import scheduling
from ..device_decode import DecodeControl
from ..graphs import GraphInputs
from ..mtp_tool import MtpToolFormat
from .device_draft_policy import DeviceDraftPolicy
from .device_draft_sampling import DeviceDraftSampling
from .device_loop import SpeculativeLoop, StepOp


class _State(DecodeControl):
    _fields_ = [
        *((name, ct.c_int) for name in (
            'initial', 'head', 'base', 'delta', 'lookup', 'opening', 'sampled', 'inkling', 'adaptive_block',
            'events', 'rounds', 'accepted', 'hits', 'changed', 'yield_tool', 'count')),
        *((name, ct.c_int * 32) for name in ('verify_graph', 'draft_graph', 'verified', 'accepted_hist')),
    ]


class _Step(ct.Structure):
    _fields_ = [
        *((name, ct.c_void_p) for name in (
            'state', 'policy', 'tokens', 'progress', 'previous', 'latest', 'counts', 'drafts', 'metadata',
            'last_tap', 'confidence', 'ids', 'positions', 'slots', 'length', 'states', 'nacc', 'table')),
        *((name, ct.c_int) for name in ('width', 'page', 'vocab', 'capacity', 'snapshots')),
    ]


def _widths(spec):
    if spec.adaptive or spec.p_min or spec.uniform_verification:
        return range(1, spec.width + 1)
    return spec.step_rows(1)


class DeviceDraft(SpeculativeLoop):
    state_type = _State

    def __init__(self, runner, capacity):
        super().__init__(runner.geo.vocab_size, capacity)
        self.lookahead = runner.T - 1
        self.proposals = self.messages.reserve('proposals', self.lookahead, st.int64)
        self.metadata = snow.zeros(4, 1, dtype=st.int64, device='cuda')
        self.target = runner.runtime.device_draft_target(runner, self.messages)
        self.inkling = getattr(runner.draft_geo, "inkling", False)
        self.policy = DeviceDraftPolicy(self.messages)
        self.sampling = DeviceDraftSampling(self.vocab, runner.T)
        self.proposed = 0
        self.verify = {}
        self.draft = {}

    def graph_count_for(self, spec):
        drafts = spec.block-1 if spec.block_history is not None else 1
        return drafts + len(_widths(spec)) * (1 if self.inkling else 2)

    def stats(self):
        return dict(super().stats(), device_draft_graphs=self.proposed, device_draft_lookup_hits=self.hits)

    def _capture(self, runner, sampler, spec):
        if runner.budget.full or spec.width > runner.T or not self.target.bind(spec):
            return
        fn = scheduling.draft_step(_Step)
        if fn is None:
            return
        target = self.target
        self.metadata.zero_()
        spec.d_bt[:1].zero_()
        self.verify, self.draft = {}, {}
        graphs = []
        table = target.table
        offset = _State.changed.offset // 4
        changed = self.control.device[offset:offset+1]
        common = (self.control.device, self.policy.device, self.tokens.device, self.progress.device,
                  self.previous.device, self.latest.device, self.counts, spec.d_draft, self.metadata,
                  getattr(spec, 'last_tap_row', None), spec.d_conf)

        def bind(width, dst=None, nacc=None):
            names = ('input_ids', 'positions', 'slot_mapping', 'seq_lens', 'state_indices')
            fields = [dst[name] if dst is not None else None for name in names]
            step = _Step(*map(_p, (*common, *fields, nacc, table)), width, runner.block_size, self.vocab,
                         self.tokens.capacity, target.snapshots)

            def schedule(op, a=None, b=None):
                scheduling.check(fn(step, ct.sizeof(step), ct.sizeof(_State), self.policy.device.nbytes,
                                    op, _p(a), _p(b), _stream()))
            return schedule

        for block in (range(2, spec.block+1) if spec.block_history is not None else (spec.block,)):
            schedule = bind(block if spec.dspark else block-1)

            def propose():
                target.propose(self.metadata, block)
                schedule(StepOp.DRAFT_READY)

            capture = runner._try_capture(f'GPU-scheduled proposal B=1 block={block}', propose)
            if capture is None:
                return
            self.draft[block] = len(graphs)
            graphs.append(capture[0])

        for sampled in (False, True):
            if sampled and sampler.native_rng:
                break
            begin = len(graphs)
            mode = 'sampled' if sampled else 'greedy'
            branches = {}
            for width in _widths(spec):
                dst, nacc, forward, commit = target.verification(width, self.tokens.device, self.metadata[0])
                schedule = bind(width, dst, nacc)

                def verify():
                    schedule(StepOp.PREPARE)
                    logits = forward()
                    if logits.dtype != st.float32 or logits.shape != (width, self.vocab):
                        raise SnowLLMError("unexpected draft verification logits")
                    schedule(StepOp.PENALIZE, logits)
                    drafts = dst['input_ids'][1:] if width > 1 else None
                    tokens, accepted = self.sampling.verify(
                        sampler, spec.sampling, logits, drafts, sampled=sampled, lookup=changed,
                        adaptive_block=spec.block_history is not None)
                    schedule(StepOp.COMMIT, tokens, accepted)
                    commit()

                capture = runner._try_capture(f'GPU-scheduled {mode} verification T={width}', verify)
                if capture is None:
                    if not sampled:
                        return
                    del graphs[begin:]
                    break
                branches[width] = len(graphs)
                graphs.append(capture[0])
            else:
                self.verify[sampled] = branches
        spec.draft_tables.forget()
        self._install(runner, graphs, GraphInputs(dict(block_tables=table)))

    def eligible(self, request):
        params = request.params
        sampled = params.temperature > 0
        if not super().eligible(request) or sampled not in self.verify or not request.out:
            return False
        spec = self.target.spec
        if not self.policy.eligible(spec, request):
            return False
        if not (spec.adaptive or spec.p_min or spec.uniform_verification) and len(request.drafts) < spec.width-1:
            return False
        width = len(request.drafts)+1
        if spec.uniform_verification:
            width = min(width, params.max_new_tokens-len(request.out), self.tokens.capacity-request.num_cached)
        if not self.sampling.eligible(spec.sampler, spec.sampling, request, width,
                                      adaptive_block=spec.block_history is not None):
            return False
        if request.tool_state is not None:
            if not isinstance(request.tool_draft, MtpToolFormat):
                return False
            request.tool_state.sync(request)
            if request.tool_state.parser.phase != 'outside' or request.tool_state.suffix is request.drafts:
                return False
        return True

    def reserve(self, engine, request, remaining):
        # Check raw KV capacity before reserving draft and compressed pages.
        page = engine.runner.block_size
        end = request.num_cached + remaining + self.lookahead
        pages = (end + page-1) // page
        if engine.blocks.ring:
            pages = min(pages, engine.blocks.ring)
        if (pages > len(request.blocks) + len(engine.blocks.free)
                or not self.target.reserve_chain(request, remaining, self.lookahead)):
            return False
        return super().reserve(engine, request, remaining)

    def _restore(self, request, state):
        spec = self.target.spec
        request.n_accepted, request.state_head = state.accepted, state.head
        if request.done:
            request.drafts.clear()
        else:
            request.drafts = spec.d_draft[0, :state.count].tolist()
            if spec.sampling is not None:
                if self.inkling:
                    spec.sampling.release(request)
                else:
                    spec.sampling.remember([request], [request.drafts])
            pages = (request.num_cached + getattr(spec, 'cache_lookahead', spec.block)
                     + spec.runner.block_size - 1) // spec.runner.block_size
            if pages < len(request.draft_blocks):
                spec.blocks.release(request.draft_blocks[pages:])
                request.draft_blocks = request.draft_blocks[:pages]
        self.policy.restore(spec, request)
        self.target.restore(request)
        self._record_stats(spec, state)
        proposals = state.events-state.rounds
        self.proposed += proposals
        spec.runner.n_draft_replays += proposals

    def run(self, engine, request, limit):
        spec = self.target.spec
        state = self._seed(request, engine.stop_token_ids, limit)
        spec._draft_table([request])
        self.target.prepare(request)
        state.initial = request.num_cached + 1
        state.base, state.head = request.slot * engine.runner.slots_per_request, request.state_head
        state.opening = request.tool_draft.opening if request.tool_state is not None else -1
        state.delta = request.pos_delta
        state.inkling = self.inkling
        state.adaptive_block = spec.block_history is not None
        sampled = request.params.temperature > 0
        state.sampled = sampled and spec.sampling is not None
        self._seed_history(request, state, engine._prompt_lookups if engine.mtp_prompt_lookup else None)
        width = self.policy.prepare(spec, request, engine.max_model_len)
        state.count = len(request.drafts)
        if state.count:
            spec.d_draft[0, :state.count].copy_(self.proposals.write(request.drafts, fixed=True))
        branches = self.verify[sampled]
        state.selector = branches[width]
        state.verify_graph[:] = [branches.get(i, -1) for i in range(1, 33)]
        state.draft_graph[:] = [self.draft.get(i, -1) for i in range(1, 33)]
        with self.inputs.staged(dict(block_tables=engine.tables([request.blocks]))):
            self.sampling.seed(engine.sampler, spec.sampling, request)
            try:
                emitted = self._stream_rounds(request, state.initial, limit)
            finally:
                self.sampling.finish(engine.sampler)
        self._finish(engine, request, emitted, limit, state.rounds)
        self._restore(request, state)
        engine.runner.commit([request])
        return emitted, state.rounds
