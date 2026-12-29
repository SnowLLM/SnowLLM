# SPDX-License-Identifier: Apache-2.0
import ctypes as ct

from ... import ops, snow, tensor as st
from ...errors import SnowLLMError
from ...ops._common import _chk, _p, _stream
from ...ops.sampling import probabilities
from ...tensor import scheduling
from ..host_io import MappedBuffer


class _Control(ct.Structure):
    _fields_ = [
        ('seed', ct.c_uint64), ('offset', ct.c_uint64), ('top_k', ct.c_int),
        ('top_p', ct.c_float), ('temperature', ct.c_float), ('slot', ct.c_int), ('valid', ct.c_int),
    ]


class _Stage(ct.Structure):
    _fields_ = [
        *((name, ct.c_void_p) for name in (
            'control', 'top_k', 'top_p', 'temperature', 'uniform', 'slot', 'valid', 'lookup',
            'draft_temperature', 'draft_uniform', 'draft_slot', 'ids', 'q', 'short_ids', 'short_q')),
        ('rows', ct.c_int), ('length', ct.c_int), ('candidates', ct.c_int),
    ]


class DeviceDraftSampling:
    def __init__(self, vocab, block):
        self.vocab, self.block = vocab, block
        self.control = MappedBuffer(st.int64)
        self.control.reserve(ct.sizeof(_Control) // 8)
        if ops.drying() is None:
            self.control.host.zero_()
        fields = snow.empty(3 * block + 2, dtype=st.int32, device='cuda')
        self.k = fields[:block]
        self.p = fields[block:2*block].view(st.float32)
        self.temperature = fields[2*block:3*block].view(st.float32)
        self.slot, self.valid = fields[-2:-1], fields[-1:]
        outputs = snow.ones(2 * block + 2, dtype=st.int64, device='cuda')
        self.tokens, self.greedy = outputs[:block], outputs[block:2*block]
        self.accepted, self.one = outputs[-2:-1], outputs[-1:]
        self._stage = None

    def _can_draw(self, sampler, sampling, request):
        if sampler.native_rng:
            return False
        # At most one round per remaining token, each with both verification and proposal draws.
        remaining = request.params.max_new_tokens - len(request.out)
        stride = self.block + (sampling.length if sampling is not None else 0)
        return 0 <= sampler.rng.get_offset() < (1 << 64) - stride * remaining

    def eligible(self, sampler, sampling, request, width, *, adaptive_block=False):
        if not 1 <= width <= self.block <= 256:
            return False
        if request.params.temperature > 0 and not self._can_draw(sampler, sampling, request):
            return False
        if sampling is None:
            return True
        if not 0 <= request.slot < len(sampling.proposals):
            return False
        if request.params.temperature <= 0 or width == 1 or not sampling.valid(request):
            return True
        # A host batch may have proposed a longer block than the first captured verification.
        return len(request.drafts) == (width - 1 if adaptive_block else sampling.length)

    def seed(self, sampler, sampling, request):
        params = request.params
        if sampling is not None and not 0 <= request.slot < len(sampling.proposals):
            raise SnowLLMError("draft sampling slot out of range")
        if params.temperature <= 0:
            if sampling is not None:
                sampling.stage([request])
            return
        if not self._can_draw(sampler, sampling, request):
            raise SnowLLMError("GPU draft sampling requires an available tensor random stream")
        ctrl = _Control.from_address(self.control.host.data_ptr())
        ctrl.seed, ctrl.offset = sampler.rng.get_state()
        ctrl.top_k = params.kernel_top_k()
        ctrl.top_p, ctrl.temperature = params.top_p, params.kernel_temperature()
        ctrl.slot = request.slot if sampling is not None else 0
        ctrl.valid = int(sampling is not None and sampling.valid(request))

    def finish(self, sampler):
        ctrl = _Control.from_address(self.control.host.data_ptr())
        if ctrl.top_k:
            sampler.rng.set_offset(ctrl.offset)
            ctrl.top_k = 0

    def _prepare(self, sampling, uniform, lookup, adaptive_block):
        if self._stage is None:
            self._stage, self._resolve = scheduling.draft_sampling(_Stage)
        rows = uniform.numel()
        if lookup is not None:
            _chk(lookup, "lookup flag", st.int32, 1)
        draft = (None, None, None)
        length = candidates = 0
        source = short = (None, None)
        pool = None
        if sampling is not None:
            draft = sampling.temperature, sampling.uniform, sampling.slots
            length = sampling.length
            if rows > 1:
                if adaptive_block or rows - 1 == length:
                    pool = sampling.pools[rows - 1]
                else:
                    if sampling.short is None or rows - 1 > length:
                        raise SnowLLMError("missing short verification proposal buffer")
                    source, short = sampling.pools[length], sampling.short
                    candidates = sampling.q.size(2)
                    pool = tuple(t[:, :rows-1] for t in short)
        fields = (self.control.device, self.k, self.p, self.temperature, uniform, self.slot,
                  self.valid, lookup, *draft, *source, *short)
        step = _Stage(*map(_p, fields), rows, length, candidates)
        scheduling.check(self._stage(step, ct.sizeof(step), _stream()))
        return pool

    def verify(self, sampler, sampling, logits, drafts, *, sampled, lookup=None, adaptive_block=False):
        rows = logits.size(0)
        if (not 1 <= rows <= self.block <= 256 or logits.size(1) != self.vocab
                or (sampling is not None and rows > sampling.block)):
            raise SnowLLMError("invalid draft verification dimensions")
        tokens = self.tokens[:rows]
        if rows > 1:
            drafts = drafts.view(1, rows - 1)
        if not sampled:
            sampler.select(logits, out=tokens)
        else:
            uniform = sampler.uniforms[:rows]
            pool = self._prepare(sampling, uniform, lookup, adaptive_block)
            width = min(self.vocab, ops.SAMPLING_MAX_K)
            params = self.k[:rows], self.p[:rows], self.temperature[:rows], width
            if pool is None:
                sampler.select(logits, out=tokens, parameters=params, uniform=uniform)
                ids, values = tokens, None
            else:
                values = sampling.p[:rows*width].view(rows, width)
                ids = sampling.p_ids[:rows*width].view(rows, width)
                with sampler._workspace_scope() as workspace:
                    probabilities(logits, *params, values, ids, workspace)
            # As in Sampler._resolve_greedy_rows, top_k=1 must break ties before softmax.
            sampler.select(logits, out=self.greedy[:rows])
            scheduling.check(self._resolve(_p(self.k), _p(self.greedy), _p(ids), _p(values),
                                           rows, width if pool is not None else 1, _stream()))
            if pool is not None:
                return ops.dflash.reject(values, ids, drafts, *pool, self.slot, self.valid,
                                         uniform.view(1, rows), tokens.view(1, rows), self.accepted)
        tokens = tokens.view(1, rows)
        accepted = self.one if rows == 1 else ops.spec_accept(tokens, drafts, out=self.accepted)
        return tokens, accepted
