# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from enum import IntEnum

from ... import tensor as st
from ...errors import SnowLLMError
from ..device_decode import DeviceLoop
from ..mtp_lookup import MtpLookup


class StepOp(IntEnum):
    PREPARE = 0
    PENALIZE = 1
    COMMIT = 2
    DRAFT_READY = 3


class SpeculativeLoop(DeviceLoop):
    def __init__(self, vocab, capacity):
        super().__init__(vocab, capacity)
        self.previous = self.messages.reserve('previous', capacity, st.int32)
        self.latest = self.messages.reserve('latest', vocab, st.int32)
        self.progress = self.messages.reserve('progress', 2 * capacity, st.int32)
        self.hits = 0

    def eligible(self, request):
        return super().eligible(request) and not request.lookup_passages

    def _seed_history(self, request, state, lookups):
        if lookups is None:
            self.tokens.write(request.tokens, fixed=True)
            return None
        state.lookup = 1
        lookup = lookups.get(request) or MtpLookup(request, self.vocab)
        lookup.candidate(request, 0)
        for dst, src in ((self.tokens, lookup.tokens), (self.previous, lookup.previous), (self.latest, lookup.latest)):
            ptr, size = src.buffer_info()
            if src.itemsize != 4 or size > dst.capacity:
                raise SnowLLMError('prompt lookup exceeds device input capacity')
            ct.memmove(dst.host.data_ptr(), ptr, 4 * size)
        return lookup

    def _stream_rounds(self, request, start, limit):
        output = self.tokens.host.numpy()[start:start + limit]
        # A round can launch a proposal graph and a verification graph.
        return self._stream(request, output, 2 * limit, progress=self.progress.host.numpy())

    def _record_stats(self, spec, state):
        self.hits += state.hits
        for index, count in enumerate(state.verified):
            if not count:
                continue
            spec.verify_hist[index] += count
            # Width one verifies no drafts and contributes no acceptance samples.
            width = index + 1
            if width > 1 and width > len(spec.accept_hist):
                spec.accept_hist.extend([0] * (width - len(spec.accept_hist)))
        for index in range(len(spec.accept_hist)):
            spec.accept_hist[index] += state.accepted_hist[index]
