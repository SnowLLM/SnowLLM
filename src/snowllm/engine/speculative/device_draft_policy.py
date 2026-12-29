# SPDX-License-Identifier: Apache-2.0
from collections import deque
import ctypes as ct
from functools import cache

from ... import tensor as st
from ...errors import SnowLLMError


_MAX_WIDTH = 32
_MAX_DRAFTS = _MAX_WIDTH - 1


class _Prefix(ct.Structure):
    _fields_ = [('size', ct.c_int), ('head', ct.c_int), ('length', ct.c_int * 3),
                ('scores', ct.c_float * _MAX_DRAFTS * 3), ('cost', ct.c_double * _MAX_WIDTH)]


class _Blocks(ct.Structure):
    _fields_ = [('size', ct.c_int), ('skip', ct.c_int), ('offered', ct.c_int * 8), ('kept', ct.c_int * 8)]


class _Timing(ct.Structure):
    _fields_ = [('size', ct.c_int), ('next', ct.c_int), ('samples', ct.c_double * 21),
                ('ordered', ct.c_double * 21)]


class _Inkling(ct.Structure):
    _fields_ = [('size', ct.c_int), ('widths', ct.c_int * 6), ('timed', ct.c_int),
                ('pending', ct.c_int), ('buckets', ct.c_int * _MAX_DRAFTS),
                ('total', ct.c_int * 2 * 10), ('depth', ct.c_int * 2 * 10 * _MAX_DRAFTS),
                ('start', ct.c_uint64), ('seconds_per_tick', ct.c_double), ('times', _Timing * 6)]


class _Policy(ct.Structure):
    _fields_ = [*((name, ct.c_int) for name in (
        'width', 'block', 'count', 'uniform', 'adaptive', 'dynamic_block', 'short_width', 'streak', 'error')),
        ('p_min', ct.c_double), ('prefix', _Prefix), ('blocks', _Blocks), ('inkling', _Inkling)]


@cache
def _seconds_per_tick(device):
    from ..._hip_memory import runtime_library
    rate = ct.c_int()
    # hipDeviceAttributeWallClockRate reports kHz on AMD HIP.
    get = runtime_library().hipDeviceGetAttribute
    if get(ct.byref(rate), 10017, device) or rate.value <= 0:
        return 0.
    return 1. / (1000 * rate.value)


def _timed(spec, request):
    return getattr(spec, 'inkling_policy', None) is not None and request.params.temperature == 0


def _width(spec):
    return getattr(spec, 'width', spec.block + 1)


def _import_prefix(prefix, spec, request):
    prefix.cost[:_width(spec)] = [spec.costs[1](n) for n in range(1, _width(spec) + 1)]
    history = spec.scheduler.history
    prefix.size = prefix.head = len(history)
    for i, row in enumerate([*(h[0] for h in history), spec.confidence.get(request, ())]):
        prefix.length[i] = len(row)
        prefix.scores[i][:len(row)] = row


def _restore_prefix(prefix, spec, request):
    scheduler = spec.scheduler
    scheduler.cohort = (request,)
    scheduler.history.clear()
    for j in range(prefix.size):
        i = (prefix.head - prefix.size + j) % 3
        scheduler.history.append((tuple(prefix.scores[i][:prefix.length[i]]),))
    if not request.done:
        spec.confidence[request] = prefix.scores[prefix.head][:prefix.length[prefix.head]]


def _import_inkling(state, policy):
    state.seconds_per_tick = _seconds_per_tick(st.cuda.current_device())
    state.size = len(policy.widths)
    state.widths[:state.size] = policy.widths
    for i, width in enumerate(policy.widths):
        samples = list(policy.times[width])
        t = state.times[i]
        t.size = len(samples)
        t.next = t.size % len(t.samples)
        t.samples[:t.size], t.ordered[:t.size] = samples, sorted(samples)
    for bucket, pair in enumerate(policy.by_confidence):
        state.total[bucket][:] = pair
    for d, bins in enumerate(policy.by_depth):
        for bucket, pair in enumerate(bins):
            state.depth[d][bucket][:] = pair
    if policy.pending is not None:
        _, drafts, scores = policy.pending
        state.pending = min(len(drafts), len(scores))
        state.buckets[:state.pending] = [min(9, max(0, int(s * 10))) for s in scores[:state.pending]]
        policy.pending = None


def _restore_inkling(state, policy):
    for i, width in enumerate(policy.widths):
        t = state.times[i]
        values = policy.times[width]
        values.clear()
        values.extend(t.samples[(t.next - t.size + j) % len(t.samples)] for j in range(t.size))
    for bucket, pair in enumerate(policy.by_confidence):
        pair[:] = state.total[bucket][:]
    for d, bins in enumerate(policy.by_depth):
        for bucket, pair in enumerate(bins):
            pair[:] = state.depth[d][bucket][:]
    policy.pending = None


class DeviceDraftPolicy:
    def __init__(self, messages):
        self._buffer = messages.reserve('draft_policy', ct.sizeof(_Policy) // 8, st.int64)
        self.device = self._buffer.device

    @property
    def _state(self):
        return _Policy.from_address(self._buffer.host.data_ptr())

    @property
    def count(self):
        return self._state.count

    @staticmethod
    def eligible(spec, request):
        width = _width(spec)
        if not 1 <= width <= _MAX_WIDTH or len(request.drafts) >= width:
            return False
        if spec.adaptive and (1 not in spec.costs or len(spec.confidence.get(request, ())) >= width):
            return False
        if _timed(spec, request) and not _seconds_per_tick(st.cuda.current_device()):
            return False
        return True

    def prepare(self, spec, request, max_model_len):
        p = self._state
        ct.memset(ct.addressof(p), 0, ct.sizeof(p))
        p.width, p.block, p.count = _width(spec), spec.block, len(request.drafts)
        p.uniform, p.adaptive, p.p_min = spec.uniform_verification, spec.adaptive, spec.p_min
        if getattr(spec, 'block_history', None) is not None:
            p.dynamic_block = 1
            history = spec.block_history.get(request, ())
            p.blocks.size = len(history)
            for i, (offered, kept) in enumerate(history):
                p.blocks.offered[i], p.blocks.kept[i] = offered, kept
            p.blocks.skip = spec.sampling.proposals[request.slot] != tuple(request.drafts)
        if getattr(spec, 'prefix_feedback', None) is not None:
            p.short_width = spec.short_width
            p.streak = spec.prefix_feedback.get(request, 0)
        if p.adaptive or p.p_min > 0.:
            # Commit this proposal on observe(), so yielding before verification leaves no duplicate.
            width, = spec.select_lengths([request], max_model_len, remember=False)
            if p.adaptive:
                _import_prefix(p.prefix, spec, request)
            return width
        width = p.width
        if getattr(spec, 'adaptive_verification', False):
            width = spec.select_verify_rows([request])
            if _timed(spec, request):
                _import_inkling(p.inkling, spec.inkling_policy)
            elif getattr(spec, 'inkling_policy', None) is not None:
                p.short_width = 0
        if p.uniform:
            width = min(width, request.params.max_new_tokens - len(request.out))
        return min(width, p.count + 1, max_model_len - request.num_cached)

    def restore(self, spec, request):
        p = self._state
        if p.error:
            raise SnowLLMError('invalid DSpark confidence' if p.error == 2 else 'invalid device proposal width')
        if p.adaptive:
            _restore_prefix(p.prefix, spec, request)
        if p.dynamic_block and p.blocks.size:
            history = zip(p.blocks.offered[:p.blocks.size], p.blocks.kept[:p.blocks.size])
            spec.block_history[request] = deque(history, maxlen=8)
        if p.short_width:
            spec.prefix_feedback[request] = p.streak
        if p.inkling.size:
            _restore_inkling(p.inkling, spec.inkling_policy)
