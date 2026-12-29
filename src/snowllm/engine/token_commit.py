# SPDX-License-Identifier: Apache-2.0
from typing import NamedTuple

from .. import tensor as st
from ..errors import SnowLLMError
from ..ops._common import _chk, _p, _stream
from ..tensor import scheduling
from .host_io import HostArena


class TokenResult(NamedTuple):
    tokens: list[int]
    accepted: int
    reason: int

    def apply(self, request):
        request.out.extend(self.tokens)
        finish_request(request, self.reason)


def finish_request(request, reason):
    if reason in (1, 2):
        request.done = True
        request.finish_reason = 'stop' if reason == 1 else 'length'


class TokenCommit:
    def __init__(self, requests, rows, vocab):
        self.messages = HostArena(fixed=True)
        self.vocab = vocab
        # Each row holds offset, width, remaining, accepted, emitted, reason, then stop bits.
        self.stride = 6 + (vocab + 31) // 32
        self.rows = self.messages.reserve('rows', requests * self.stride, st.int32)
        self.output = self.messages.reserve('tokens', rows, st.int32)
        self.pending = self._launch = None

    def submit(self, batch, stops, tokens, widths, *, accepted=None, inputs=None):
        if self.pending is not None or st.cuda.is_current_stream_capturing():
            raise SnowLLMError('GPU token commit requires an idle buffer outside graph capture')
        n, total = len(batch), sum(widths)
        if (not n or len(widths) != n or min(widths) < 1 or total > self.output.capacity
                or n * self.stride > self.rows.capacity or tokens.numel() != total
                or (accepted is not None and inputs is not None)
                or (accepted is None and inputs is None and total != n)):
            raise SnowLLMError('invalid GPU token commit dimensions')
        _chk(tokens, 'sampled tokens', st.int64)
        if accepted is not None:
            _chk(accepted, 'accepted prefix lengths', st.int64, n)
        if inputs is not None:
            _chk(inputs, 'verification inputs', st.int64, total)
        if self._launch is None:
            self._launch = scheduling.commit_rows()
        with self.messages.reading(reuse=True):
            rows = self.rows.host.numpy().reshape(-1, self.stride)[:n]
            masks = rows[:, 6:].view('uint32')
            masks.fill(0)
            begin = 0
            for row, mask, request, width in zip(rows, masks, batch, widths):
                row[:3] = begin, width, min(width + 1, request.params.max_new_tokens - len(request.out))
                for token in (*stops, *request.params.stop_token_ids):
                    if 0 <= token < self.vocab:
                        mask[token >> 5] |= 1 << (token & 31)
                begin += width
            scheduling.check(self._launch(_p(tokens), _p(accepted), _p(inputs), _p(self.rows.device),
                                          _p(self.output.device), n, self.vocab, _stream()))
        # Keep the GPU inputs alive until the completion fence.
        self.pending = rows, tokens, accepted, inputs

    def read(self):
        if self.pending is None:
            raise SnowLLMError('no pending GPU token commit')
        self.messages.begin()
        rows = self.pending[0]
        self.pending = None
        output = self.output.host.numpy()
        results = []
        for begin, width, _, accepted, emitted, reason in rows[:, :6].tolist():
            if reason not in (0, 1, 2) or not 1 <= emitted <= accepted <= width:
                raise SnowLLMError('invalid GPU token commit result')
            results.append(TokenResult(output[begin:begin+emitted].tolist(), accepted, reason))
        return results
