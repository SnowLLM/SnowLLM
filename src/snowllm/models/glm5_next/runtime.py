# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterator, Sequence
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import SnowLLMError
from ...engine.cache import CacheStorage, RequestState
from ...engine.cache_resources import pooled_modules
from ...engine.forward_context import Batch, Glm5NextContext
from ...engine.graphs import GraphCase, GraphInputs
from ...engine.host_io import HostArena
from ...engine.inputs import synthetic_batch
from ...engine.resources import (
    ActivationProbe,
    ActivationReservation,
    ProbeGroup,
    ResourceSet,
)
from ...engine.runtime import ForwardResult, ModelRuntime
from ...engine.speculative.state import MtpState
from ...snow.storage import buffer
from .layers import LinearAttention, SparseAttention, gather_rows

if TYPE_CHECKING:
    from ...engine.forward_context import DecodeShape, ForwardContext
    from ...engine.prefix_cache import RecurrentResidue
    from ...engine.request import Request
    from ...engine.runner import Runner


class NextNState(MtpState):
    live_only = True

    def reserve(self, window: int) -> None:
        if window:
            raise SnowLLMError("GLM MTP uses its learned sparse selection; mtp_window must be 0")
        self.first_step_offset = -self.runner.max_num_seqs
        self.messages.reserve("slots", self.runner.max_num_seqs, st.int32)
        self.messages.reserve("scratch", self.runner.max_num_seqs, st.int32)
        self.messages.reserve("mtp_last", 1)
        self.messages.reserve("hidden_rows", self.runner.max_num_seqs)

    def gather_hidden(self, rows: list[int]) -> st.Tensor:
        ids = self.messages.tensor("hidden_rows", rows)
        # The target head has consumed this scratch before NextN gathers live requests.
        out = self.runner.head_hidden[:len(rows)] if self.runner.plan_activations else None
        return gather_rows(self.target_hidden, ids, out=out)

    def prepare(self, requests: list[Request], batch: Batch, accepted: st.Tensor) -> st.Tensor:
        batch.state_indices = self.slots(requests)
        batch.num_accepted = accepted
        batch.chunk_decode = batch.greedy_draft = False
        return self.target_hidden

    def scratch(self, requests: list[Request], batch: Batch | None = None) -> st.Tensor:
        return self.messages.tensor("scratch", [r.slot + self.runner.max_num_seqs for r in requests], st.int32)

    def prefill(self, request: Request, batch: Batch) -> None:
        batch.state_indices = self.slots([request])
        batch.chunk_decode = False
        batch.last_row = self.messages.tensor("mtp_last", [batch.num_tokens - 1])


class GlmRuntime(ModelRuntime):
    mtp_state = NextNState
    # The embedding kernel produces GLM's per-row query map.
    plan_query_tiles = False

    def configure(self, runner: Runner) -> None:
        runner.graphs_enabled = runner.plan_activations
        runner.host_messages = True
        if runner.draft_geo is not None or runner.tap_layers:
            raise SnowLLMError("GLM5-Next currently supports its own MTP head")
        if runner.num_spec and runner.model.mtp is None:
            raise SnowLLMError("load the GLM checkpoint with mtp=True before requesting drafts")
        if runner.kv_int8:
            raise SnowLLMError("GLM5-Next currently needs bf16 latent caches")
        runner.slots_per_request = runner.num_spec+1

    def setup_resources(self, runner: Runner) -> None:
        # Startup graph capture can reuse request slots before serving begins.
        runner.dummy_slot = 0
        runner.resources = GlmResources(runner)
        if not runner.plan_activations:
            runner.arena = None
        runner.num_kv_blocks = runner._want_blocks
        runner.kv_bytes, runner.act_bytes = 0, 0

    def prefix_residue(self, runner: Runner) -> RecurrentResidue:
        from ...engine.prefix_cache import RecurrentResidue
        return RecurrentResidue([((a.history, a.state), a.ckpt)
                                 for layer in runner.model.layers
                                 if isinstance(a := layer.attention, LinearAttention)])

    @staticmethod
    def _plan_key(batch: Batch, draft: bool = False) -> tuple[bool, bool, bool]:
        return (draft,batch.is_prefill,batch.last_row is not None)

    def _probe_batch(self, runner: Runner, rows: int, prefill: bool, last: bool, draft: bool) -> Batch:
        B = min(rows, runner.max_num_seqs)
        lengths = [rows//B + (i < rows % B) for i in range(B)]
        return synthetic_batch(lengths, runner.max_blocks_per_seq,
            is_prefill=prefill, state_indices=[0]*(rows if not prefill and runner.num_spec and not draft else B),
            last_row=[0]*B if last else None,
            chunk_decode=not prefill and bool(runner.num_spec) and not draft,
            need_logits=last or not prefill, host_seq_lens=[runner.ctx_cap]*B)

    def _activation_cases(self, runner: Runner, rows: int) -> Iterator[ActivationProbe]:
        for draft in ((False, True) if runner.num_spec else (False,)):
            for prefill in (True, False):
                width = rows if prefill else runner.decode_rows
                for last in (False, True):
                    batch = self._probe_batch(runner, width, prefill, last, draft)
                    walk = (lambda: runner._draft_eager(runner.hidden[:width], batch.input_ids, batch)
                            if draft else runner._forward_eager(batch))
                    yield ActivationProbe(self._plan_key(batch, draft), width, walk,
                        lifetimes='uses' if runner.plan_activations else 'references')

    @contextlib.contextmanager
    def _activation_scope(self, runner: Runner, rows: int) -> Iterator[ActivationReservation]:
        resources = runner.resources
        assert isinstance(resources, GlmResources) and resources.outputs is not None
        allocation = ActivationReservation([ProbeGroup(self._activation_cases(runner, rows))])
        with (ops.dry_load(), resources.states.temporary(), resources.cache.temporary(1),
              resources.outputs.temporary(rows), resources.workspace.temporary(0)):
            yield allocation
            if not runner.plan_activations:
                assert resources.ws is not None
                allocation.outside_bytes = resources.ws.nbytes
                resources.scratch_sizes[rows] = allocation.outside_bytes

    def forward(self, runner: Runner, ctx: ForwardContext) -> ForwardResult:
        return ForwardResult(*runner.model(
            ctx, hidden_out=getattr(runner, "hidden", None),
            head_input=getattr(runner, "head_hidden", None), logits_out=getattr(runner, "logits", None)))

    def context(self, runner: Runner, batch: Batch, *, draft: bool = False) -> Glm5NextContext:
        resources = runner.resources
        assert isinstance(resources, GlmResources)
        arena = runner.arena or resources.eager_arena
        assert arena is not None
        planned = runner.plan_activations and not ops.planning()
        if planned:
            decode = runner.decode_rows
            capacity = runner.max_prefill_tokens if batch.is_prefill else decode
            m = batch.input_ids.numel()
            selected = batch.last_row.numel() if batch.last_row is not None else m
            if (m > capacity or batch.batch_size > min(m, runner.max_num_seqs)
                    or (batch.last_row is not None and selected > min(capacity, runner.max_num_seqs))
                    or (batch.need_logits and selected > decode)):
                raise SnowLLMError("GLM batch exceeds its startup activation capacity")
        # Host lengths are already known to the scheduler; avoid reading GPU
        # metadata back merely to upload five derived tensors on every forward.
        if batch.is_prefill:
            lens = batch.host_seq_lens
            if lens is None:
                lens = batch.seq_lens.tolist()  # Direct Batch callers outside Engine.
            longest = max(lens, default=0)
            if longest > runner.ctx_cap:
                raise SnowLLMError("GLM prefill exceeds the context capacity used to plan sparse attention")
            max_pools = longest // runner.geo.index_ratio
        else:
            max_pools = min(runner.ctx_cap,batch.block_tables.shape[1]*runner.block_size)//runner.geo.index_ratio
        return Glm5NextContext(
            batch=batch, M=batch.input_ids.numel(), eps=runner.geo.eps,
            path=ops.Path.PREFILL if batch.is_prefill else ops.Path.DECODE,
            arena=arena, plan_key=self._plan_key(batch, draft),
            num_spec=runner.num_spec, max_pools=max_pools,
            require_plan=planned,
            plan_workspace=runner.plan_activations,
            scratch=resources.scratch)

    def draft(self, runner: Runner, ctx: ForwardContext, hidden: st.Tensor,
              next_ids: st.Tensor) -> tuple[st.Tensor | None, st.Tensor]:
        return runner.model.mtp(ctx, runner.model, hidden, next_ids,
                                hidden_out=getattr(runner, "mtp_h", None),
                                logits_out=getattr(runner, "logits", None))

    def _graph_key(self, runner: Runner, batch: Batch,
                   draft: bool = False) -> tuple[bool, int, int, bool, bool, int, bool, bool, bool] | None:
        if batch.is_prefill or (batch.last_row is not None and not draft) or batch.has_state is not None or batch.ckpt_n:
            return None
        return (draft,batch.batch_size,batch.input_ids.numel(),batch.chunk_decode,batch.num_accepted is not None,
                batch.carry_source_offset,batch.need_logits,batch.cu_seqlens is not None,batch.last_row is not None)

    def _static_batch(self, runner: Runner, b: int, t: int, draft: bool = False, *, accepted: bool = False,
                      offset: int = 0, logits: bool = True, messages: HostArena | None = None) -> tuple[Batch, HostArena]:
        messages = messages or HostArena()
        messages.begin()
        m = b*t
        accepted_rows = messages.tensor('accepted', [t]*b, st.int64) if accepted else [1]*b if not draft and t>1 else None
        batch = synthetic_batch([t]*b, runner.max_blocks_per_seq, tensor=messages.tensor,
            slot_mapping=[-1]*m,
            state_indices=([runner.max_num_seqs+i for i in range(b)] if draft else
                           [i for i in range(b) for _ in range(t)]),
            cu_seqlens=[i*t for i in range(b+1)] if t>1 else None,
            chunk_decode=not draft and t>1, num_accepted=accepted_rows,
            last_row=[(i+1)*t-1 for i in range(b)] if draft and accepted else None,
            carry_source_offset=offset, need_logits=logits)
        return batch,messages

    def _variants(self, runner: Runner, t: int):
        variants = [(False,t,False,0,True)]
        if t>1:
            variants.append((False,1,False,0,True))
        if runner.num_spec:
            variants += [(True,t,True,0,True),(True,1,False,0,False)]
            if runner.num_spec>1:
                variants.append((True,1,False,-runner.max_num_seqs,True))
            if runner.num_spec>2:
                variants.append((True,1,False,0,True))
        return variants

    def reserve_graph_inputs(self, runner: Runner, shapes) -> None:
        runner._graph_messages = {}
        for shape in shapes:
            for variant in self._variants(runner, shape.T):
                key = (shape.B, *variant)
                if key in runner._graph_messages:
                    continue
                draft, width, accepted, offset, logits = variant
                _, messages = self._static_batch(runner, shape.B, width, draft, accepted=accepted,
                                                 offset=offset, logits=logits)
                messages.fixed = True
                runner._graph_messages[key] = messages

    def _graph_cases(self, runner: Runner, shape: DecodeShape) -> Generator[GraphCase, None, None]:
        b = shape.B
        for variant in self._variants(runner, shape.T):
            draft, width, accepted, offset, logits = variant
            reserved = runner._graph_messages
            messages = reserved[(b, *variant)] if reserved is not None else None
            batch,messages = self._static_batch(runner, b,width,draft,accepted=accepted,offset=offset,
                                                logits=logits, messages=messages)
            hidden = runner.draft_graph_input[:b*width] if draft else None
            if hidden is not None:
                hidden.zero_()
            def walk() -> st.Tensor | None | tuple[st.Tensor | None, st.Tensor]:
                return runner._draft_eager(hidden,batch.input_ids,batch) if draft else runner._forward_eager(batch)
            values = self._graph_values(runner, batch)
            if hidden is not None:
                values['draft_hidden'] = hidden
            key = self._graph_key(runner, batch, draft)
            assert key is not None
            yield GraphCase(key,
                f"GLM {'MTP' if draft else 'decode'} B={b} T={width}",
                walk, GraphInputs(values,messages), draft,
                decode_batch=batch if not draft and width == 1 and not runner.num_spec else None)


class GlmResources(ResourceSet):
    def __init__(self, runner: Runner) -> None:
        super().__init__()
        self.r = r = runner
        self.linear = [a for _, a in pooled_modules(r.model, lambda m: isinstance(m, LinearAttention))]
        self.sparse = [layer.attention for layer in r.model.layers if isinstance(layer.attention, SparseAttention)]
        self.sparse += [r.model.mtp.attention] if r.num_spec else []
        self.states = self.add(self.allocate_states, [(a, ('history', 'state')) for a in self.linear])
        self.cache = self.add(self.allocate_cache,
            [(a, ('bs', 'kv', 'index', 'carry_k', 'carry_g', 'sinks')) for a in self.sparse]
            + [(r, ('cache',))])
        self.checkpoints = self.add(self.allocate_checkpoints, [(a, ('ckpt',)) for a in self.linear])
        self.outputs = self.add(self.allocate_outputs,
            [(r, ('hidden', 'logits', 'mtp_h', 'draft_graph_input', 'head_hidden'))])
        self.eager_arena = None if r.plan_activations else r.arena
        self.ws: st.Tensor | None = None
        self.scratch_sizes: dict[int, int] = {}
        self.workspace = self.add(self.allocate_workspace, [(self, ('ws',))])
        self.support = (self.states,)

    def prepare(self, rows: int) -> None:
        if self.r.plan_activations:
            super().prepare(rows)

    @contextlib.contextmanager
    def graph_probe(self, shapes: Sequence[DecodeShape]) -> Iterator[None]:
        r = self.r
        blocks = max(r.PROBE_BLOCKS, ops.kv_blocks_for(max(s.T for s in shapes), r.block_size))
        with self.cache.temporary(blocks):
            yield

    @property
    def future_workspace(self) -> int:
        r = self.r
        return max(0, r.act_bytes_for(r.max_prefill_tokens) - (self.ws.nbytes if self.ws is not None else 0))

    def checkpoint_bytes(self, rows: int = 1) -> int:
        return self.checkpoints.bytes_for(rows)

    def allocate_pools(self, blocks: int, snapshots: int) -> tuple[int, int]:
        _, size = super().allocate_pools(blocks, snapshots)
        r = self.r
        if not r.plan_activations:
            r.act_bytes = r.act_bytes_for(r.max_prefill_tokens)
            self.workspace.allocate(self.scratch_sizes[r.max_prefill_tokens])
        return blocks, size - self.cache.bytes_for(0)

    def probe_units(self) -> int:
        return self.r.PROBE_BLOCKS

    def allocate_states(self, slabs: ops.Slabs) -> RequestState:
        for a in self.linear:
            a.allocate(self.r.max_num_seqs*self.r.slots_per_request, slabs)
        return RequestState([t for a in self.linear for t in (a.history, a.state)])

    def allocate_cache(self, slabs: ops.Slabs, blocks: int) -> CacheStorage:
        r = self.r
        for a in self.sparse:
            slots = (2*r.max_num_seqs if a is getattr(r.model.mtp, 'attention', None)
                     else r.max_num_seqs*r.slots_per_request)
            a.allocate(blocks, r.block_size, slots, slabs)
        r.cache = CacheStorage(list(self.sparse), r.block_size, slabs=slabs, state=self.states.value)
        return r.cache

    def allocate_checkpoints(self, slabs: ops.Slabs, rows: int) -> None:
        for a in self.linear:
            if rows:
                a.allocate_checkpoint(rows, slabs)
            else:
                a.ckpt = None

    def allocate_outputs(self, slabs: ops.Slabs, rows: int) -> None:
        r = self.r
        decode, h = r.decode_rows, r.geo.hidden
        r.hidden = snow.empty(max(rows, decode), h, dtype=st.bfloat16, device="cuda")
        r.logits = snow.empty(decode, r.geo.vocab_size, dtype=st.float32, device="cuda")
        if r.num_spec:
            r.mtp_h = snow.empty_like(r.hidden)
            r.draft_graph_input = snow.empty(decode, h, dtype=st.bfloat16, device="cuda")
            r.head_hidden = snow.empty(r.max_num_seqs, h, dtype=st.bfloat16, device="cuda")

    def allocate_workspace(self, slabs: ops.Slabs, size: int) -> None:
        self.ws = slabs.take(size).span()

    def scratch(self, size: int) -> st.Tensor:
        if self.ws is None or self.ws.numel() < size:
            self.ws = buffer(size)
        return self.ws
