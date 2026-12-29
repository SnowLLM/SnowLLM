# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from functools import cached_property
import os

from .. import ops, snow, tensor as st
from .._capi import SnowLLMError
from ..ops._common import _stream
from ..tensor import scheduling
from .forward_context import DecodeShape
from .host_io import HostArena
from .token_commit import finish_request


def device_decode_enabled(runner):
    if (not st.cuda.gpu_scheduler_enabled()
            or not runner.graphs_enabled or not runner.allow_device_decode
            or getattr(runner.model, 'moe_offload_plan', None) is not None):
        return False
    if runner.draft_geo is not None:
        if not 2 <= runner.T <= 32:
            return False
    elif runner.num_spec and os.getenv('SNOWLLM_MTP_DRAFT_GRAPH', '1') == '0':
        return False
    return runner.runtime.supports_device_decode(runner)


def reserve_decode(runner, context):
    if not device_decode_enabled(runner):
        return None
    if (runner.ple_mods or runner.prev_context) and getattr(runner, 'device_ple', None) is None:
        return None
    if runner.draft_geo is not None:
        from .speculative.device_draft import DeviceDraft
        return DeviceDraft(runner, context)
    if runner.num_spec:
        from .speculative.device_mtp import DeviceMtp
        return DeviceMtp(runner.geo.vocab_size, context)
    return DeviceDecode(runner.geo.vocab_size, context)


# The first eight words are shared by all decode kernels (DecodeControl in decode.hpp).
class DecodeControl(ct.Structure):
    _fields_ = [
        ('selector', ct.c_int32), ('emitted', ct.c_int32), ('limit', ct.c_int32),
        ('reason', ct.c_int32), ('interrupt', ct.c_int32),
        ('presence', ct.c_float), ('frequency', ct.c_float), ('repetition', ct.c_float),
    ]


class DeviceLoop:
    state_type: type[DecodeControl]
    lookahead = 0

    def __init__(self, vocab, capacity):
        self.vocab = vocab
        self.messages = HostArena(fixed=True)
        self.control = self.messages.reserve('control', ct.sizeof(self.state_type) // 4, st.int32)
        self.tokens = self.messages.reserve('tokens', capacity, st.int32)
        self.initial = self.messages.reserve('initial', vocab, st.int32)
        self.counts = snow.zeros(vocab, dtype=st.int32, device='cuda')
        self.plan = self.inputs = None
        self.starts = self.steps = self.events = 0
        self.on_output = None

    @cached_property
    def state(self):
        return self.state_type.from_buffer(self.control.host.numpy())

    def eligible(self, request):
        params = request.params
        return (self.plan is not None and params.constraint is None and not params.no_repeat_ngram_size
                and len(request.out) < params.max_new_tokens)

    def graph_count_for(self, spec):
        return self.graph_count

    def reserve(self, engine, request, remaining):
        return engine.blocks.grow(request, remaining + self.lookahead)

    def stats(self):
        plan = self.plan
        stats = dict(device_decode_starts=self.starts, device_decode_steps=self.steps,
                     device_decode_events=self.events,
                     device_decode_level=st.cuda.GRAPH_BACKENDS.index(plan.backend) if plan else None,
                     device_decode_backend=plan.backend if plan else None,
                     device_decode_host_launches=plan.launches if plan else 0)
        if plan and plan.wait_policy is not None:
            stats['device_decode_wait'] = plan.wait_policy
        return stats

    def reset(self):
        if self.plan is not None:
            self.plan.reset()
        self.plan = self.inputs = None

    def capture(self, runner, sampler, spec):
        eager, draft = runner.n_eager_forwards, runner.n_draft_eager
        previous = runner.last_hidden
        try:
            self.control.host.zero_()
            self._capture(runner, sampler, spec)
        finally:
            runner.n_eager_forwards, runner.n_draft_eager = eager, draft
            runner.last_hidden = previous

    def _install(self, runner, graphs, inputs):
        if not runner.budget.room(runner.gpu_util, len(runner.graphs), estimate=0):
            return
        ple = getattr(runner, 'device_ple', None)
        self.plan = scheduling.dispatch(graphs, self.control)
        self.inputs = inputs
        if not runner.budget.charge(runner.gpu_util) or (ple is not None and not ple.load()):
            self.reset()

    def _seed(self, request, stop_ids, limit):
        import numpy as np
        params = request.params
        self.control.host.zero_()
        state = self.state
        state.limit = limit
        state.presence = params.presence_penalty
        state.frequency = params.frequency_penalty
        state.repetition = params.repetition_penalty
        # Two high bits encode EOS and prompt/output membership. Lower bits count generated tokens.
        counts = self.initial.host.numpy().view(np.uint32)
        counts.fill(0)
        if params.repetition_penalty != 1.0:
            counts[[t for t in request.prompt if 0 <= t < self.vocab]] = 1 << 30
        if request.out:
            counts[request.out] |= 1 << 30
            np.add.at(counts, request.out, 1)
        for token in (*stop_ids, *params.stop_token_ids):
            if 0 <= token < self.vocab:
                counts[token] |= 1 << 31
        self.counts.copy_(self.initial.host, non_blocking=True)
        return state

    def _stream(self, request, output, limit, *, progress=None, rng=None):
        if self.on_output is None:
            self.plan.replay(limit)
            emitted = self.state.emitted
            if not 0 <= emitted <= len(output):
                raise SnowLLMError("invalid decode progress")
            request.out.extend(output[:emitted].tolist())
            self.starts += 1
            if rng is not None:
                rng.set_offset(rng.get_offset() + emitted)
            return emitted
        completed = emitted = 0
        finished = False
        self.plan.start(limit)
        self.starts += 1
        try:
            while not finished:
                completed, finished = self.plan.wait_progress(completed)
                self.events += 1
                end = int(progress[completed-1]) if progress is not None and completed else completed
                if not emitted <= end <= len(output):
                    raise SnowLLMError("invalid decode progress")
                if end > emitted:
                    request.out.extend(output[emitted:end].tolist())
                    emitted = end
                    if self.on_output is not None and self.on_output(request):
                        self.interrupt()
        finally:
            if not finished and not getattr(self.plan, 'failed', False):
                self.interrupt()
                completed, _ = self.plan.wait_progress(0xffffffff)
            if rng is not None:
                rng.set_offset(rng.get_offset() + completed)
        return emitted

    def _finish(self, engine, request, emitted, limit, rounds):
        page = engine.runner.block_size
        reason = self.state.reason
        if reason not in (1, 2, 3) or not 0 < emitted <= limit or self.state.emitted != emitted:
            raise SnowLLMError("GPU-scheduled decode stopped without a valid result")
        finish_request(request, reason)
        if reason == 3:
            # Release unwritten pages on yield. A fresh list invalidates the table mirror.
            keep = ops.kv_blocks_for(request.num_cached, page)
            pages = request.blocks
            if keep < len(pages):
                engine.blocks.release(pages[keep:engine.blocks.ring or None])
                request.blocks = pages[:keep]
        engine.runner.n_graph_replays += rounds
        self.steps += rounds

    def interrupt(self):
        self.state.interrupt = 1


class _SamplingControl(DecodeControl):
    _fields_ = [('top_k', ct.c_int32), ('top_p', ct.c_float), ('temperature', ct.c_float)]


class DeviceDecode(DeviceLoop):
    graph_count = 2
    state_type = _SamplingControl

    def __init__(self, vocab, capacity):
        super().__init__(vocab, capacity)
        self.sample = snow.zeros(1, dtype=st.int64, device='cuda')
        self.sampled = False

    def _capture(self, runner, sampler, spec):
        if (runner.budget.full or (1, 1) not in runner.graphs or
                getattr(runner.cache, 'history', None) is not None):
            return
        ple = getattr(runner, 'device_ple', None)
        case = next(c for c in runner.runtime._graph_cases(runner, DecodeShape(1, 1)) if c.key == (1, 1))
        dst = case.inputs.tensors
        before = ple.capture(runner, dst['input_ids']) if ple is not None else None
        penalty, advance = scheduling.decode()
        state = self.state
        state.top_k = 1
        state.top_p = state.temperature = 1.
        sampling = self.control.device[_SamplingControl.top_k.offset // 4:]
        parameters = (sampling[:1], sampling[1:2].view(st.float32), sampling[2:].view(st.float32),
                      min(self.vocab, ops.SAMPLING_MAX_K))
        uniform = sampler.uniforms[:1]
        ctrl = self.control.device.data_ptr()
        counts = self.counts.data_ptr()
        fields = ('input_ids', 'positions', 'slot_mapping', 'seq_lens', 'block_tables')
        args = [ctrl, self.tokens.device.data_ptr(), counts, self.sample.data_ptr(),
                *(dst[k].data_ptr() for k in fields), runner.block_size, self.vocab]

        def walk(sampled):
            if before is not None:
                before()
            logits = case.run()
            if logits.dtype != st.float32 or logits.shape != (1, self.vocab):
                raise SnowLLMError("unexpected GPU-scheduled decode logits")
            draws = self.tokens.device.data_ptr() if sampled else None
            scheduling.check(penalty(logits.data_ptr(), counts, ctrl, self.vocab, draws, uniform.data_ptr(), _stream()))
            sampler.select(logits, out=self.sample, parameters=parameters if sampled else None, uniform=uniform)
            scheduling.check(advance(*args, _stream()))

        graphs = []
        for mode in ('greedy', 'sampled'):
            if mode == 'sampled' and (sampler.native_rng or runner.budget.full):
                break
            capture = runner._try_capture(f'GPU-scheduled {mode} decode B=1', lambda: walk(mode == 'sampled'))
            if capture is None:
                break
            graphs.append(capture[0])
        if not graphs:
            return
        self.sampled = len(graphs) == 2
        self._install(runner, graphs, case.inputs)

    def eligible(self, request):
        return super().eligible(request) and (request.params.temperature <= 0 or self.sampled)

    def run(self, engine, request, limit):
        runner = engine.runner
        state = self._seed(request, engine.stop_token_ids, limit)
        ple = getattr(runner, 'device_ple', None)
        if ple is not None:
            ple.prepare(request)
        params = request.params
        state.top_k = params.kernel_top_k()
        state.selector = int(state.top_k > 1)
        state.top_p = params.top_p
        state.temperature = params.kernel_temperature()
        rng = engine.sampler.prepare_draws(params, self.tokens.device[:limit].view(st.float32))
        output = self.tokens.host.numpy()
        p, page = request.num_cached, runner.block_size
        with runner._input_scope():
            ids, pos, slots, lens, states = engine.stage(
                ([request.last], [p + request.pos_delta] * 3),
                ([request.blocks[p // page] * page + p % page], [p + 1], engine.slots.name(request, 1)))
            values = dict(input_ids=ids, positions=pos.view(3, 1), slot_mapping=slots, seq_lens=lens,
                          state_indices=states, block_tables=engine.tables([request.blocks]))
            with self.inputs.staged(values):
                emitted = self._stream(request, output[:limit], limit, rng=rng)
        self._finish(engine, request, emitted, limit, emitted)
        request.drafts.clear()
        return emitted, emitted
