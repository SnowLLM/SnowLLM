# SPDX-License-Identifier: Apache-2.0
from collections import Counter
import array
import ctypes
import contextlib

from snowllm import tensor as st

from .. import ops, snow
from ..trace import span
from ..errors import SnowLLMError
from ..ngram import banned_ngram_tokens
from ..ops.sampling import penalties, probabilities, sample_workspace_bytes
from .host_io import HostArena, MappedBuffer
from .request import Request
from .token_commit import TokenCommit


def _request_rows(rows, include):
    groups = {}
    for i, request in enumerate(rows):
        if include(request.params):
            groups.setdefault(id(request), (request, []))[1].append(i)
    return groups.values()


class Sampler:
    commit: TokenCommit | None = None

    def __init__(self, stop_token_ids, seed=None, *, native_rng=False):
        self.stop_token_ids = stop_token_ids
        self.native_rng = native_rng
        if ops.drying() is None:
            self._init_rng(seed)
        self.inputs = HostArena()
        self.output = MappedBuffer(st.int64)

    def _init_rng(self, seed):
        self.rng = st.Generator(device="cuda")
        if seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(seed)

    def _uniform(self, n: int) -> st.Tensor:
        out = self.uniforms[:n] if hasattr(self, "uniforms") else snow.empty(n, dtype=st.float32, device="cuda")
        return self.draw_uniforms(out)

    def draw_uniforms(self, out: st.Tensor) -> st.Tensor:
        if self.native_rng:
            from ..ops.sampling import uniform_
            return uniform_(out, self.rng)
        return snow.rand(generator=self.rng, out=out)

    def reserve(self, rows, vocab, *, max_tokens=None, max_requests=None, arena=None):
        self.reserve_device(rows, vocab,arena=arena)
        self.output.reserve(rows)
        self.inputs.fixed = True
        for name, dtype in (("top_k", st.int32), ("top_p", st.float32),
                            ("temperature", st.float32)):
            self.inputs.reserve(name, rows, dtype)
        limit = vocab if max_tokens is None else min(vocab, max_tokens)
        requests = rows if max_requests is None else max_requests
        if not 0 < requests <= rows or limit <= 0:
            raise SnowLLMError('invalid penalty buffer dimensions')
        if st.cuda.gpu_scheduler_enabled():
            self.commit = TokenCommit(requests, rows, vocab)
        # IDs are shared by verification rows of the same request. Counts
        # remain distinct until all asynchronous penalty kernels finish.
        self._penalty_rows, self._penalty_requests, self._penalty_limit = rows,requests,limit
        self._penalty_id_bytes = requests*limit*8
        self._penalty_slab = MappedBuffer(st.uint8)
        penalty_bytes = self._penalty_id_bytes + rows*limit*4
        self._penalty_slab.reserve(max(penalty_bytes, rows*vocab), exact=True)
        assert self._penalty_slab.device is not None
        storage = self._penalty_slab.device[:penalty_bytes]
        self._penalty_ids = storage[:self._penalty_id_bytes].view(st.int64).view(requests,limit)
        self._penalty_counts = storage[self._penalty_id_bytes:].view(st.int32).view(rows,limit)

    def reserve_device(self, rows, vocab, *, arena=None):
        self.uniforms = snow.empty(rows,dtype=st.float32,device="cuda")
        self.arena = arena
        self._workspace_bytes = sample_workspace_bytes(rows,vocab,min(vocab,ops.SAMPLING_MAX_K), reserve=True)
        self.workspace = (None if arena is not None else
                          snow.empty(self._workspace_bytes,dtype=st.uint8,device='cuda'))

    @contextlib.contextmanager
    def _workspace_scope(self):
        arena = getattr(self,'arena',None)
        if arena is None:
            yield getattr(self,'workspace',None)
        else:
            with arena.frame():
                arena.at = max(arena.at,arena.tail_high)
                yield arena.workspace(self._workspace_bytes,'workspace:sampling')

    def _parameters(self, rows, vocab):
        ks = [r.params.kernel_top_k() for r in rows]
        top_k = self.inputs.tensor("top_k", ks, st.int32)
        top_p = self.inputs.tensor("top_p", [r.params.top_p for r in rows], st.float32)
        temp = self.inputs.tensor("temperature", [r.params.kernel_temperature() for r in rows],
                                  st.float32)
        return top_k, top_p, temp, min(max(ks), vocab)

    def _resolve_greedy_rows(self, logits, rows, ids, values=None):
        for i, request in enumerate(rows):
            # Softmax can round distinct logits to a tie before top-k selection.
            if request.params.kernel_top_k() == 1:
                self.select(logits[i:i + 1], out=ids[i, :1])
                if values is not None:
                    values[i, :1].fill_(1.)

    def _filter(self, logits, rows):
        penalized = any(r.params.penalized() for r in rows)
        if penalized:
            self._penalize(logits, rows, prepared=True)
        ngrams = any(r.params.no_repeat_ngram_size for r in rows)
        if not ngrams and not any(r.params.constraint is not None for r in rows):
            return
        import numpy as np
        # Finish all penalty reads before reusing the shared slab for token masks.
        if penalized:
            self.inputs.used()
            self.inputs.begin()
        slab = self._penalty_slab
        assert slab.host is not None and slab.device is not None
        host = slab.host[:logits.numel()].view(logits.shape).numpy()
        device = slab.device[:logits.numel()].view(st.bool).view(logits.shape)
        if ngrams:
            for r, indices in _request_rows(rows, lambda p: p.no_repeat_ngram_size):
                for depth, i in enumerate(indices):
                    banned = banned_ngram_tokens(r.tokens + r.drafts[:depth], r.params.no_repeat_ngram_size)
                    if banned:
                        host[i].fill(0)
                        host[i, [t for t in banned if 0 <= t < logits.shape[1]]] = 1
                        logits[i].masked_fill_(device[i], float("-inf"))
        for r, indices in _request_rows(rows, lambda p: p.constraint is not None):
            if r.params.no_repeat_ngram_size:
                raise SnowLLMError('no_repeat_ngram_size conflicts with constrained tool calls')
            constraint = r.params.constraint
            for i, bias in zip(indices, constraint.masks(r.drafts[:len(indices)-1])):
                if bias is None:
                    for token in constraint.eos:
                        logits[i, token].fill_(float("-inf"))
                    continue
                n = min(len(bias), logits.shape[1])
                np.equal(np.frombuffer(bias, dtype=np.uint8, count=n), 0, out=host[i, :n])
                host[i, n:] = 1
                logits[i].masked_fill_(device[i], float("-inf"))

    def select(self, logits, *, out=None, parameters=None, uniform=None):
        if parameters is None:
            return ops.argmax(logits, out=out)
        with self._workspace_scope() as workspace:
            return ops.sample(logits, *parameters, uniform=uniform, out=out, workspace=workspace)

    def prepare_draws(self, params, draws):
        if params.temperature <= 0:
            return None
        if params.kernel_top_k() > 1:
            # A stopped segment consumes only its published prefix of the random stream.
            snow.rand(generator=st.Generator(device='cuda').set_state(self.rng.get_state()), out=draws)
        return self.rng

    def sample(self, logits, rows, *, out=None):
        if out is None and self.output.device is not None:
            out = self.output.device[:len(rows)]
        with span("sample"):
            self.inputs.begin()
            try:
                self._filter(logits, rows)
                if all(r.params.temperature <= 0 for r in rows):
                    return self.select(logits, out=out)
                parameters = self._parameters(rows, logits.shape[1])
                uniform = self._uniform(len(rows))
                if parameters[-1] == 1:
                    return self.select(logits, out=out)
                tokens = self.select(logits, out=out, parameters=parameters, uniform=uniform)
                self._resolve_greedy_rows(logits, rows, tokens.view(-1, 1))
                return tokens
            finally:
                self.inputs.used()

    def probabilities(self, logits, rows, out, indices):
        with self.inputs.reading(reuse=True):
            self._filter(logits, rows)
            top_k, top_p, temp, width = self._parameters(rows, logits.shape[1])
            n = len(rows) * width
            values, ids = out[:n].view(-1, width), indices[:n].view(-1, width)
            with self._workspace_scope() as workspace:
                probabilities(logits, top_k, top_p, temp, width, values, ids, workspace)
            self._resolve_greedy_rows(logits, rows, ids, values)
        return values, ids

    def _read_tokens(self, logits, rows=None):
        n = logits.shape[0]
        if not n:
            return []
        self.inputs.begin()
        if self.inputs.fixed and n > self.output.capacity:
            raise SnowLLMError("sampling batch exceeds its planned capacity")
        self.output.reserve(n)
        assert self.output.device is not None and self.output.host is not None
        out = self.output.device[:n]
        try:
            if rows is None:
                try:
                    self.select(logits, out=out)
                finally:
                    self.inputs.used()
            else:
                self.sample(logits,rows,out=out)
        finally:
            # The sampling fence protects parameters and publishes the result;
            # no second event or device-to-host copy is necessary.
            self.inputs.begin()
        return list((ctypes.c_int64*n).from_address(self.output.host.data_ptr()))

    def greedy_list(self, logits):
        return self._read_tokens(logits)

    def sample_list(self, logits, rows):
        return self._read_tokens(logits,rows)

    def _penalize(self, logits, rows, *, prepared=False):
        if not prepared:
            self.inputs.begin()
        try:
            self._penalize_rows(logits,rows)
        finally:
            if not prepared:
                self.inputs.used()

    def _penalty_write(self, values, code, offset):
        if len(values)>self._penalty_limit:
            raise SnowLLMError('penalty token capacity exceeded')
        data = array.array(code,values)
        if data:
            assert self._penalty_slab.host is not None
            ctypes.memmove(self._penalty_slab.host.data_ptr()+offset,
                           data.buffer_info()[0],len(data)*data.itemsize)

    def stage_presence(self, request, width, capacity):
        if (not 0 < width <= self._penalty_rows or not 0 < capacity <= self._penalty_limit
                or (request is not None and request.params.presence_penalty
                    and len(request.out) + width - 1 > capacity)):
            raise SnowLLMError("presence penalty exceeds the captured capacity")
        self.inputs.begin()
        ptr = self._penalty_slab.host.data_ptr()
        ctypes.memset(ptr, 0xff, 8 * capacity)
        if request is None or not request.params.presence_penalty:
            return
        # Presence only depends on generated tokens, including earlier drafts in this row.
        tokens = dict.fromkeys(request.out)
        present = array.array('i', [1]) * (len(tokens) + width - 1)
        for row in range(width):
            if row:
                tokens[request.drafts[row - 1]] = None
            counts = ptr + self._penalty_id_bytes + row * self._penalty_limit * 4
            ctypes.memmove(counts, present.buffer_info()[0], len(tokens) * 4)
            ctypes.memset(counts + len(tokens) * 4, 0, (width - 1 - row) * 4)
        self._penalty_write(tokens, 'q', 0)

    def captured_presence(self, logits, capacity, presence):
        for i in range(logits.shape[0]):
            penalties(logits[i], self._penalty_ids[0, :capacity], self._penalty_counts[i, :capacity],
                      presence, 0., 1.)

    def _penalize_rows(self, logits, rows):
        if len(rows)>self._penalty_rows:
            raise SnowLLMError('penalty row capacity exceeded')
        groups = _request_rows(rows, lambda p: p.penalized())
        if len(groups)>self._penalty_requests:
            raise SnowLLMError('penalty request capacity exceeded')
        for slot,(r,indices) in enumerate(groups):
            if not hasattr(r,'_sample_prompt_tokens'):
                r._sample_prompt_tokens=set(r.prompt)
            counts=Counter(r.out)
            tokens=sorted(r._sample_prompt_tokens | counts.keys())
            seen=set(tokens)
            ends=[len(tokens)]
            # New draft IDs are appended in first-occurrence order. Each row's
            # prefix view excludes tokens appearing only in future draft rows.
            for token in r.drafts[:len(indices)-1]:
                if token not in seen:
                    tokens.append(token)
                    seen.add(token)
                ends.append(len(tokens))
            self._penalty_write(tokens,'q',slot*self._penalty_limit*8)
            p=r.params
            for depth,i in enumerate(indices):
                if depth and depth<=len(r.drafts):
                    counts[r.drafts[depth-1]]+=1
                n=ends[min(depth,len(ends)-1)]
                values=[counts.get(t,0) for t in tokens[:n]]
                self._penalty_write(values,'i',self._penalty_id_bytes+i*self._penalty_limit*4)
                penalties(logits[i],self._penalty_ids[slot,:n],self._penalty_counts[i,:n],
                          p.presence_penalty,p.frequency_penalty,p.repetition_penalty)

    def __del__(self):
        if hasattr(self, "inputs"):
            self.inputs.begin()

    def commit_for(self, batch):
        if self.commit is not None and all(r.params.constraint is None for r in batch):
            return self.commit
        return None

    def emit(self, logits: st.Tensor | None, batch: list[Request]) -> None:
        if logits is None:
            raise SnowLLMError("Sampling requires model logits")
        if batch and (commit := self.commit_for(batch)) is not None:
            tokens = self.sample(logits, batch)
            commit.submit(batch, self.stop_token_ids, tokens, [1] * len(batch))
            for r, result in zip(batch, commit.read()):
                result.apply(r)
            return
        for r, tok in zip(batch, self.sample_list(logits, batch)):
            self.append(r, tok)

    def is_stop(self, r: Request, tok: int) -> bool:
        return tok in self.stop_token_ids or tok in r.params.stop_token_ids

    def append(self, r: Request, tok: int) -> None:
        constraint = r.params.constraint
        if constraint is not None and not constraint.advance(tok):
            r.done, r.finish_reason = True, "error"
            return
        r.out.append(tok)
        if self.is_stop(r, tok) or (constraint is not None and constraint.complete()):
            r.done, r.finish_reason = True, "stop"
        elif len(r.out) >= r.params.max_new_tokens:
            r.done, r.finish_reason = True, "length"
