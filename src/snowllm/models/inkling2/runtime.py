# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import ABI_VERSION
from ...engine.cache import tensor
from ...engine.cache_resources import allocate_messages
from ...engine.forward_context import Batch, ForwardContext
from ...engine.inputs import synthetic_batch
from ...engine.paged import PagedRuntime
from ...engine.prefix_cache import Residue, copy_window
from ...engine.resources import (
    ActivationProbe,
    ActivationReservation,
    ProbeGroup,
    ResourceSet,
)
from ...engine.runtime import ForwardResult
from ...errors import SnowLLMError
from ...ops.inkling import batch_metadata, converted

if TYPE_CHECKING:
    from ...engine.request import Request
    from ...engine.runner import Runner
    from ..geometry import DFlashGeometry
    from .model import InklingTextModel

    class _InklingRunner(Runner):
        model: InklingTextModel
        channels: tuple[int, int, int, int]
        history_rows: int
        window: int
        kv_shape: tuple[int, int]
        local_count: int
        page_indices: list[int]
        pages: InklingPages
        history: st.Tensor
        verify_history: st.Tensor
        verify_inputs: st.Tensor
        draft_ring: st.Tensor | None
        saved: st.Tensor | None
        saved_windows: st.Tensor | None
        draft_windows: st.Tensor | None


@dataclass
class InklingPages:
    full: st.Tensor
    sliding: st.Tensor | None = None


class InklingResidue(Residue):
    mid_walk = False

    def __init__(self, history: st.Tensor, checkpoints: st.Tensor | None, sliding: st.Tensor | None,
                 windows: st.Tensor | None, *, draft_ring: st.Tensor | None = None,
                 draft_windows: st.Tensor | None = None, page_size: int = 0, draft_lookback: int = 0) -> None:
        self.history, self.checkpoints = history, checkpoints
        self.sliding, self.windows = sliding, windows
        self.draft_ring, self.draft_windows = draft_ring, draft_windows
        self.page_size, self.draft_lookback = page_size, draft_lookback
        self.positions: dict[int, int] = {}
        self.copy = st.Tensor.copy_ if history.device.type == "cpu" else ops.copy_tensor

    def _window(self, i: int, slot: int, position: int, restore: bool) -> None:
        if self.windows is not None:
            assert self.sliding is not None
            source = self.sliding[:, :, slot].flatten(2, 3)
            snapshot = self.windows[i]
            count = min(position, snapshot.size(2))
            copy_window(source, snapshot, position-count, count, restore, self.copy)
        if self.draft_windows is not None:
            # Draft K and V have distinct layouts within a page, so copy whole pages.
            assert self.draft_ring is not None and self.page_size > 0
            end = (position + self.page_size - 1) // self.page_size
            start = max(0, position - self.draft_lookback) // self.page_size
            copy_window(self.draft_ring[:, :, slot], self.draft_windows[i], start, end-start, restore, self.copy)

    def bytes_each(self) -> int:
        return self.history[0].nbytes + sum(x[0].nbytes for x in (self.windows,self.draft_windows) if x is not None)

    def save(self, i: int, slot: int, m: int, r: Request) -> bool:
        assert self.checkpoints is not None
        self.copy(self.checkpoints[i], self.history[slot])
        self._window(i, slot, m, False)
        self.positions[i] = m
        return True

    def load(self, i: int, slot: int, raw_blocks: list[int] | None = None, held: object = None) -> None:
        assert self.checkpoints is not None
        self.copy(self.history[slot], self.checkpoints[i])
        self._window(i, slot, self.positions[i], True)

    def drop(self, i: int) -> None:
        self.positions.pop(i, None)


class InklingResources(ResourceSet):
    def __init__(self, runner: _InklingRunner) -> None:
        super().__init__()
        self.r = r = runner
        self.messages = self.add(lambda slabs: allocate_messages(r, slabs), [(r, ('d_ids', 'd_slot', 'd_seq', 'd_bt',
            'd_sidx', 'd_nacc', 'd_pos', 'd_cu', '_graph_inputs'))])
        self.states = self.add(self.allocate_history, [(r, ('history', 'verify_history', 'verify_inputs', 'draft_ring'))])
        self.cache = self.add(self.allocate_cache, [(r, ('pages',))])
        self.checkpoints = self.add(self.allocate_checkpoints, [(r, ('saved', 'saved_windows', 'draft_windows'))])
        if r.num_taps:
            self.outputs = self.add(self.allocate_taps, [(r, ('taps', 'draft_taps'))])
        self.support = (self.states, self.messages)

    def allocate_history(self, slabs: ops.Slabs) -> None:
        r = self.r
        r.history = self.history_tensor(slabs, r.max_num_seqs)
        r.draft_ring = (self.draft_pages(slabs, (r.max_num_seqs,r.draft_ring_pages))
                        if r.draft_ring_pages else None)
        if r.roll_forward:
            r.verify_history = self.history_tensor(slabs, r.max_num_seqs)
            r.verify_inputs = tensor(slabs, (r.decode_rows, len(r.model.visits), sum(r.channels)), st.bfloat16)

    def allocate_taps(self, slabs: ops.Slabs, rows: int) -> None:
        r = self.r
        if ABI_VERSION >= 103:
            assert r.tap_at is not None
            # Keep each plane contiguous for the next layer's residual mixing and convolution.
            r.taps = tensor(slabs, (len(r.tap_at), max(rows, r.decode_rows), r.geo.hidden),
                            st.bfloat16).transpose(0, 1)
            r.draft_taps = None
            return
        width = r.num_taps * r.geo.hidden
        r.taps = tensor(slabs, (max(rows, r.decode_rows), width), st.bfloat16)
        r.draft_taps = tensor(slabs, (r.decode_rows, width), st.bfloat16)

    def draft_pages(self, slabs: ops.Slabs, dims: tuple[int, ...], checkpoints: tuple[int, ...] = ()) -> st.Tensor:
        r, g = self.r, cast("DFlashGeometry", self.r.draft_geo)
        return tensor(slabs, (*checkpoints,g.num_sliding_layers,2,*dims,r.block_size*g.kv_dim), st.bfloat16)

    def allocate_checkpoints(self, slabs: ops.Slabs, rows: int) -> None:
        r = self.r
        r.saved = self.history_tensor(slabs, rows) if rows else None
        r.draft_windows = None
        if rows and r.draft_ring_pages:
            geo = cast("DFlashGeometry", r.draft_geo)
            pages = ops.kv_blocks_for(geo.sliding_window-1+r.block_size-1,r.block_size)
            r.draft_windows = self.draft_pages(slabs, (pages,),checkpoints=(rows,))
        r.saved_windows = (tensor(slabs, (rows, r.local_count, 2, r.window - 1, *r.kv_shape), st.bfloat16)
                           if rows and r.ring_pages else None)

    def history_tensor(self, slabs: ops.Slabs | None, rows: int) -> st.Tensor:
        r = self.r
        shape = (rows, len(r.model.visits), r.history_rows, sum(r.channels))
        return tensor(slabs, shape, st.bfloat16)

    def allocate_cache(self, slabs: ops.Slabs, blocks: int) -> None:
        r = self.r
        n = len(r.model.visits)
        groups = n - r.local_count if r.ring_pages else n
        full = tensor(slabs, (groups, 2, blocks, r.block_size, *r.kv_shape), st.bfloat16)
        sliding = None
        if r.ring_pages:
            count = min(r.ring_pages, blocks)
            sliding = tensor(slabs, (r.local_count, 2, r.max_num_seqs, count, r.block_size, *r.kv_shape),
                             st.bfloat16)
        r.pages = InklingPages(full, sliding)


def _target_key(batch: Batch) -> tuple[str, bool, bool, bool]:
    # Single-token decoding and verification use different convolution and attention inputs.
    decode = not batch.is_prefill
    return ('inkling', batch.is_prefill, decode and batch.roll_forward, decode and batch.num_tokens == batch.batch_size)


class InklingRuntime(PagedRuntime):
    limit_prefill = reserve_head = False
    plan_query_tiles = False

    def supports_device_decode(self, runner: Runner) -> bool:
        return runner.draft_geo is not None and runner.draft_options is not None

    def configure(self, runner: Runner) -> None:
        if runner.kv_int8 or (runner.draft_geo is not None or runner.num_spec) and not getattr(runner.draft_geo, 'inkling', False):
            raise SnowLLMError("Inkling requires BF16 KV and its paired DSpark draft for speculation")
        if ABI_VERSION >= 103:
            runner.tap_at, runner.tap_slots = runner.model.tap_layout(runner.tap_layers)
        else:
            runner.tap_at = {visit: idx for idx, visit in enumerate(runner.tap_layers)}
        runner.drafting = runner.roll_forward = bool(runner.tap_layers)

    def _draft_ring_size(self, runner: Runner) -> int:
        if runner.draft_geo is None:
            return 0
        geo = cast("DFlashGeometry", runner.draft_geo)
        tokens = geo.sliding_window-1 + max(geo.block_size, runner.max_prefill_tokens)
        pages = ops.kv_blocks_for(tokens,runner.block_size)
        return pages if runner.max_num_seqs*pages < runner._draft_pool_blocks(runner._cache_blocks()) else 0

    def setup_resources(self, runner: Runner) -> None:
        runner = cast("_InklingRunner", runner)
        runner.draft_ring_pages = self._draft_ring_size(runner)
        cfg = runner.model.config
        width = cfg['num_key_value_heads'] * cfg['head_dim']
        runner.channels = (width, width, runner.geo.hidden, runner.geo.hidden)
        runner.history_rows = cfg['sconv_kernel_size'] - 1
        runner.window = cfg['sliding_window']
        runner.kv_shape = (cfg['num_key_value_heads'], cfg['head_dim'])
        local = [runner.model.layers[i].local for i in runner.model.visits]
        runner.local_count = sum(local)
        # Storing a prefill chunk must leave the first query's visible window intact.
        ring = ops.kv_blocks_for(runner.window - 1 + max(runner.max_prefill_tokens,runner.T), runner.block_size)
        runner.ring_pages = ring if ring * runner.max_num_seqs < runner._cache_blocks() else 0
        runner.page_indices = []
        counts = [0, 0]
        for sliding in local:
            runner.page_indices.append(counts[sliding])
            counts[sliding] += 1
        runner.resources = InklingResources(runner)

    @contextmanager
    def _activation_scope(self, runner: Runner, rows: int) -> Iterator[ActivationReservation]:
        yield ActivationReservation([ProbeGroup(self._target_cases(runner, rows))])

    def prefix_residue(self, runner: Runner) -> InklingResidue:
        runner = cast("_InklingRunner", runner)
        geo = cast("DFlashGeometry | None", runner.draft_geo)
        return InklingResidue(runner.history, runner.saved, runner.pages.sliding, runner.saved_windows,
                              draft_ring=runner.draft_ring, draft_windows=runner.draft_windows,
                              page_size=runner.block_size,
                              draft_lookback=geo.sliding_window - 1 if runner.draft_ring_pages and geo else 0)

    def _target_cases(self, runner: Runner, rows: int) -> Iterator[ActivationProbe]:
        runner = cast("_InklingRunner", runner)
        resources = cast(InklingResources, runner.resources)
        model = getattr(runner.model, 'planning_model', runner.model)
        modes = [(rows, True, False), (runner.max_num_seqs, False, False)]
        if runner.roll_forward:
            modes.append((runner.max_num_seqs, False, True))
        if runner.decode_rows > runner.max_num_seqs:
            modes.append((runner.decode_rows, False, runner.roll_forward))
        history = resources.history_tensor(None, runner.max_num_seqs)
        verify = (resources.history_tensor(None, runner.max_num_seqs),
                  snow.empty(runner.decode_rows, len(model.visits), sum(runner.channels),
                             device="meta", dtype=st.bfloat16)) if runner.roll_forward else ()
        with resources.cache.temporary(runner.ring_pages or 1):
            pages = runner.pages
        for tokens, prefill, roll in modes:
            b = min(tokens, runner.max_num_seqs)
            lengths = [tokens // b + (i < tokens % b) for i in range(b)]
            last = [sum(lengths[:i+1])-1 for i in range(b)]
            batch = synthetic_batch(lengths, runner.max_blocks_per_seq, last_row=last,
                                    is_prefill=prefill, roll_forward=roll)
            taps = None
            if runner.num_taps:
                assert resources.outputs is not None
                with resources.outputs.temporary(tokens):
                    taps = runner.taps
            def walk(batch: Batch = batch, taps: st.Tensor | None = taps) -> st.Tensor | None:
                return self._run(runner, model, batch, history, pages, taps=taps, verify=verify)
            yield ActivationProbe(_target_key(batch), tokens, walk,
                lifetimes='uses' if runner.plan_activations else 'references')

    def _run(self, runner: _InklingRunner, model: InklingTextModel, batch: Batch, history: st.Tensor,
             pages: InklingPages, *, taps: st.Tensor | None = None,
             verify: tuple[()] | tuple[st.Tensor, st.Tensor] = ()) -> st.Tensor | None:
        retained = None
        if batch.roll_forward and runner.roll_forward:
            assert verify
            scratch, retained = verify
            ops.copy_tensor(scratch, history)
            history = scratch
            retained = retained[:batch.num_tokens]
        sliding = pages.sliding
        width = sliding.size(3) if sliding is not None else 0
        position, seq, mapping, local_mapping, local_table = batch_metadata(batch, width, runner.block_size)
        plan = (seq, position, batch.cu_seqlens, batch.state_indices)
        table = converted(batch.block_tables, st.int32)
        def visit_inputs(i: int) -> tuple[SimpleNamespace, st.Tensor, st.Tensor]:
            index = runner.page_indices[i] if sliding is not None else i
            if sliding is not None and model.layers[model.visits[i]].local:
                assert local_table is not None and local_mapping is not None
                k, v = sliding[index].flatten(1, 2).unbind()
                table_i, mapping_i = local_table, local_mapping
            else:
                k, v = pages.full[index].unbind()
                table_i, mapping_i = table, mapping
            state = SimpleNamespace(k=k, v=v, history=history[:, i].split(runner.channels, dim=-1))
            if retained is not None:
                state.retain = retained[:,i].split(runner.channels, dim=-1)
            return state, table_i, mapping_i
        if taps is not None:
            planes = taps[:batch.num_tokens]
            taps = planes.view(batch.num_tokens, runner.num_taps, -1) if planes.ndim == 2 else planes
        hidden = model.hidden(batch.input_ids, position, seq, visit_inputs, plan, batch.is_prefill,
                              taps=taps,
                              tap_at=runner.tap_at, embeds=batch.embeds, embed_rows=batch.embed_rows)
        if batch.is_prefill:
            assert batch.last_row is not None
            hidden = ops.gather_rows(hidden, batch.last_row)
        return snow.when(batch.need_logits, model.logits, hidden)

    def context(self, runner: Runner, batch: Batch, *, draft: bool = False) -> ForwardContext:
        assert runner.arena is not None
        return ForwardContext(batch=batch, M=batch.num_tokens, eps=runner.model.config["rms_norm_eps"],
                              path=ops.Path.PREFILL if batch.is_prefill else ops.Path.DECODE,
                              arena=runner.arena, plan_key=_target_key(batch))

    def forward(self, runner: Runner, ctx: ForwardContext) -> ForwardResult:
        runner = cast("_InklingRunner", runner)
        ctx.begin_plan(required=runner.plan_activations and ctx.arena.buf is not None)
        out = self._run(runner, runner.model, ctx.batch, runner.history, runner.pages,
                        taps=getattr(runner, 'taps', None),
                        verify=(runner.verify_history, runner.verify_inputs) if runner.roll_forward else ())
        return ForwardResult(out, None)

    def linear_advance(self, runner: Runner, state_indices: st.Tensor, num_accepted: st.Tensor, B: int, T: int,
                       cu_seqlens: st.Tensor | None = None) -> None:
        from ...ops.inkling import commit_history
        runner = cast("_InklingRunner", runner)
        commit_history(runner.verify_inputs, runner.history, state_indices, num_accepted, T, cu_seqlens)
