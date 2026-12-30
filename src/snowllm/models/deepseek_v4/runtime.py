# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterator, Sequence
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import SnowLLMError
from ...engine.cache import tensor
from ...engine.forward_context import (
    Batch,
    DecodeShape,
    Dsv4Context,
    Dsv4Walker,
)
from ...engine.graphs import GraphCase, GraphInputs
from ...engine.host_io import HostArena, host_view
from ...engine.inputs import warm_batch
from ...engine.resources import (
    ActivationProbe,
    ActivationReservation,
    ProbeGroup,
    ResourceSet,
)
from ...engine.runtime import ForwardResult, ModelRuntime
from ...ops._common import dry_alloc
from ...trace import span

if TYPE_CHECKING:
    from ...engine.cache import CacheStorage
    from ...engine.forward_context import ForwardContext
    from ...engine.graphs import GraphInputKey
    from ...engine.prefix_cache import Residue
    from ...engine.request import Request
    from ...engine.runner import Runner


class _DeepSeekGraphCase(GraphCase):
    def bind_decode(self, stage):
        b = self.decode_batch
        assert b is not None
        # Both verification layouts start with IDs and the first position axis, and slots at i32 offset zero.
        rows = b.num_tokens
        ids, pos, slots = stage(([0]*rows, [0]*rows), ([0]*rows,))
        # Preserve the warm batch's live KV slots and positions for capture only.
        ops.copy_batch((ids, pos, slots), (b.input_ids, b.positions, b.slot_mapping))
        b.input_ids, b.positions, b.slot_mapping = ids, pos, slots
        self.inputs.scheduler_fields = ("input_ids", "positions", "slot_mapping")
        self.inputs.tensors.update(input_ids=ids, positions=pos, slot_mapping=slots)


class DeepSeekRuntime(ModelRuntime):
    cache_in_tokens = True
    # Compression builds the query map from the final sequence spans.
    plan_query_tiles = False

    def supports_device_decode(self, runner: Runner) -> bool:
        return (runner.draft_geo is not None and not runner.geo.v41 and not runner.geo.engram_layer_ids
                and runner.draft_geo.windowed_only)

    def device_draft_target(self, runner: Runner, messages: HostArena):
        from .device_target import DeepSeekTarget
        return DeepSeekTarget(runner, messages)

    def reserve_inputs(self, runner: Runner, rows: int) -> None:
        assert runner.cache is not None and runner.cache.plan is not None
        runner.history_inputs = runner.cache.plan.create_inputs(rows)

    @contextlib.contextmanager
    def batch_scope(self, runner: Runner, batch: Batch) -> Iterator[None]:
        assert runner.cache is not None
        plan = runner.cache.plan
        messages = runner.history_inputs
        assert plan is not None and messages is not None
        inputs = runner.inputs.reading() if runner.inputs is not None else contextlib.nullcontext()
        with inputs, messages.reading(reuse=True):
            plan.messages = messages
            try:
                yield
            finally:
                plan.messages = None

    def configure(self, runner: Runner) -> None:
        runner.graphs_enabled = getattr(runner.model, 'moe_cache_store', None) is None
        runner.prefetch_engram = bool(runner.geo.engram_layer_ids)
        if runner.geo.v41:
            if runner.max_num_seqs != 1:
                raise SnowLLMError("DeepSeek V4.1 currently requires --max-num-seqs 1")
            if (runner.num_spec or runner.tap_layers) and not getattr(getattr(runner.draft_geo, "stack", None), "v41", False):
                raise SnowLLMError("DeepSeek V4.1 speculation requires its native DSpark towers")
            if any(i < max(runner.geo.kv_source_layers) or i >= runner.geo.num_layers for i in runner.tap_layers):
                raise SnowLLMError("DeepSeek V4.1 DSpark taps must be decoder layer inputs")
        if runner.num_spec and not runner.tap_layers:
            raise SnowLLMError(
                f"num_spec={runner.num_spec}: this checkpoint ships no MTP head of its own. Its drafter "
                f"is DSpark, which arrives as a separate dspark-*.gguf beside the model and reads "
                f"{len(runner.tap_layers) or 'no'} taps out of the target.")
        if runner.kv_int8:
            raise SnowLLMError(
                "kv_int8 has nothing to quantize here: the MLA latent already carries an fp8 tail "
                "of its own (dsv4_fp8_kv_quantize), and the int8 paged kernels are the other "
                "geometry's.")

    def setup_resources(self, runner: Runner) -> None:
        runner.walker = Dsv4Walker(runner.arena, runner.decode_rows)
        runner.roll_forward = False
        runner.resources = Dsv4Resources(runner)

    @contextlib.contextmanager
    def _probe_cache(self, runner: Runner, chunk: int, sweep: int = 1) -> Iterator["CacheStorage"]:
        was, arena = runner.walker.tap_at, runner.walker.arena
        assert runner.arena is not None
        runner.walker.arena = runner.arena
        if runner.tap_layers:
            runner.walker.tap_at = {layer: j for j, layer in enumerate(runner.tap_layers)}
        try:
            tokens = max(chunk + sweep, 3 * chunk, runner.geo.sliding_window) if runner.geo.v41 else chunk + sweep
            with runner.resources.cache.temporary(tokens, chunk, sweep, probe=True):
                assert runner.cache is not None
                yield runner.cache
        finally:
            runner.walker.tap_at, runner.walker.arena = was, arena

    def _ring_blocks(self, runner: Runner, chunk: int) -> int:
        # Every row is written before the earliest query reads its sliding window.
        rows = max(chunk, runner.T)
        return ops.dsv4_mla_raw_ring_blocks(runner.geo.sliding_window, rows, runner.block_size)

    @contextlib.contextmanager
    def _activation_scope(self, runner: Runner, rows: int) -> Iterator[ActivationReservation]:
        widths = runner.walker.plan_widths(runner.decode_rows, v41=runner.geo.v41)
        with self._probe_cache(runner, rows, self.DECODE_PHASE_STEPS * sum(widths) + 1) as cache:
            yield ActivationReservation(self._activation_groups(runner, cache, rows, widths))

    DECODE_PHASE_STEPS = 64
    DECODE_PHASE_PATIENCE = 8

    def _activation_groups(self, runner: Runner, cache: CacheStorage, chunk: int, widths: tuple[int, ...]
                           ) -> Iterator[ProbeGroup]:
        plan = cache.plan
        assert plan is not None
        pos = 0

        def probes(rows: int, steps: int, picked: st.Tensor | None = None, stage: str = "full", *,
                   prefill: bool = True) -> Iterator[ActivationProbe]:
            nonlocal pos
            for _ in range(steps):
                b = plan.batch(snow.zeros(rows, dtype=st.int64, device='cuda'),
                    snow.arange(pos, pos+rows, dtype=st.int64, device='cuda'),
                    [pos], [rows], [0], last_row=picked, is_prefill=prefill)
                b.ced_stage = stage
                ctx = runner.walker.context(runner.model, b, cache)
                pos += rows
                yield ActivationProbe(ctx.plan_key, rows, lambda: runner.model(ctx),
                    lifetimes='uses' if runner.plan_activations else 'references')
        picked = snow.full((runner.max_num_seqs,), chunk-1, dtype=st.int32, device='cuda')
        for last in (None, picked):
            cache.reset(0)
            pos = 0
            yield ProbeGroup(probes(chunk, 3 if runner.geo.v41 else 1, last,
                                    "encoder" if runner.geo.v41 else "full"))
        if runner.geo.v41:
            cache.reset(0)
            last = runner.geo.sliding_window - 1
            plan.batch(snow.zeros(last, dtype=st.int64, device="cuda"),
                snow.arange(last, dtype=st.int64, device="cuda"), [0], [last], [0])
            pos = last
            yield ProbeGroup(probes(1, 1, snow.zeros(1, dtype=st.int32, device="cuda"), "encoder"))
            for rows in (1, runner.geo.sliding_window):
                cache.reset(0)
                pos = 0
                selected = snow.full((1,), rows - 1, dtype=st.int32, device="cuda")
                yield ProbeGroup(probes(rows, 1, selected, "replay"))
            cache.reset(0)
            plan.batch(snow.zeros(chunk, dtype=st.int64, device="cuda"),
                snow.arange(chunk, dtype=st.int64, device="cuda"), [0], [chunk], [0])
        pos = chunk
        for rows in widths:
            yield ProbeGroup(probes(rows, self.DECODE_PHASE_STEPS if runner.plan_activations else 1,
                                    prefill=False),
                             self.DECODE_PHASE_PATIENCE)
        cache.reset(0)

    def prefix_residue(self, runner: Runner) -> "Residue":
        from ...engine.prefix_cache import SnapshotResidue
        assert runner.cache is not None and runner.cache.history is not None
        # V4.1 rebuilds the windowed draft KV from target replay taps after prefill.
        return SnapshotResidue(runner.cache, runner.checkpoint_buffer, runner.cache.history.align,
                               replay_draft=runner.geo.v41)

    def prepare_prefill(self, runner: Runner, batch: Batch, spans: Sequence[tuple[Request, int, int]]) -> None:
        if runner.geo.v41 and spans[0][0].embed_rows:
            from .image_processing import image_ranges
            batch.image_ranges = image_ranges(spans[0][0].embed_rows)

    def _prepare_batch(self, runner: Runner, b: Batch) -> tuple[Batch, tuple | None]:
        firsts, lens, slots = self._spans(runner, b)
        n = sum(lens)
        width = 1 if b.is_prefill else max(lens)
        if width > runner.T:
            raise SnowLLMError(f"a verify step of {width} rows exceeds the compressor capacity of {runner.T}")
        assert runner.cache is not None and runner.cache.plan is not None
        db = runner.cache.plan.batch(b.input_ids[:n], b.positions[0][:n], firsts, lens, slots,
                                     b.block_tables, b.slot_mapping[:n], b.last_row, spec=width > 1,
                                     is_prefill=b.is_prefill)
        db.need_logits = b.need_logits
        db.host_ids = b.host_ids
        if runner.geo.v41 and b.is_prefill:
            db.ced_stage = "encoder"
            if not b.image_ranges:
                db.ple_lookahead = b.ple_lookahead
            db.embeds, db.embed_rows, db.image_ranges = b.embeds, b.embed_rows, b.image_ranges
        if b.is_prefill:
            return db, None
        return db, (len(lens), n, db.total_q_blocks,
                    tuple((pl.n_new, int(pl.keep_dst is not None))
                          for _, pl in sorted(db.plans.items())))

    def context(self, runner: Runner, batch: Batch, *, draft: bool = False) -> Dsv4Context:
        assert runner.cache is not None
        return runner.walker.context(runner.model, batch, runner.cache)

    def forward(self, runner: Runner, ctx: ForwardContext) -> ForwardResult:
        assert isinstance(ctx, Dsv4Context)
        if runner.plan_activations:
            runner.walker.plan_for(runner.model, ctx, runner.arena_after)
        hidden = runner.model(ctx)
        if ctx.batch.ced_stage == "encoder" and ctx.batch.need_logits:
            assert ctx.cache is not None and ctx.cache.plan is not None
            ctx = self.context(runner, ctx.cache.plan.ced.batch(ctx.batch))
            if runner.plan_activations:
                runner.walker.plan_for(runner.model, ctx, runner.arena_after)
            hidden = runner.model(ctx)
        out = runner.logits[:hidden.shape[0]]
        if ctx.batch.need_logits:
            with span("lm_head"):
                out = runner.model.lm_head(hidden, runner.logits, arena=runner.arena)
        return ForwardResult(out, hidden)

    _RAW_FIELDS = ("input_ids", "positions", "block_tables", "slot_mapping", "last_row")
    GRAPH_FIELDS = (*_RAW_FIELDS, "seq_of_row", "cu_seqlens", "seq_lens", "q_block_map")

    def _graph_values(self, runner: Runner, batch: Batch) -> dict[GraphInputKey, st.Tensor]:
        values = super()._graph_values(runner, batch)
        assert batch.plans is not None
        for ratio, plan in batch.plans.items():
            values.update({(ratio, name): value for name, value in vars(plan).items()
                           if isinstance(value, st.Tensor)})
        if runner.geo.v41 and runner.model.engram is not None:
            rows = batch.engram_inputs or runner.model.engram.decode_inputs(self.context(runner, batch))
            values.update({('engram', i): row for i, row in enumerate(rows)})
        return values

    def reserve_graph_inputs(self, runner: Runner, shapes) -> None:
        if not shapes:
            return
        # Replays share leading rows of the same fixed-stride table across decode shapes.
        assert runner.cache is not None and runner.cache.plan is not None
        width = runner.cache.plan.raw_table_cap
        batch = max(s.B for s in shapes)
        rows = max(sum(s.lengths) if s.lengths else s.B * s.T for s in shapes)
        messages = HostArena(fixed=True)
        if runner.inputs is not None:
            for name, dtype in (('input_ids', st.int64), ('positions', st.int64), ('slot_mapping', st.int32)):
                messages.reserve(name, rows, dtype)
            table = messages.reserve('block_tables', batch * width, st.int32)
            assert table.device is not None
            runner._graph_table = table.device.view(batch, width)
        else:
            runner._graph_table = snow.empty(batch, width, dtype=st.int32, device='cuda')
        if runner.geo.v41 and runner.model.engram is not None:
            for i, (count, size) in enumerate(runner.model.engram.decode_shapes(rows)):
                messages.reserve(('engram', i), count * size, st.uint8)
        runner._graph_inputs = messages if messages.buffers else None

    def _freeze_graph_inputs(self, runner: Runner, batch: Batch) -> HostArena | None:
        messages = runner._graph_inputs
        if runner.inputs is not None:
            fields = self._RAW_FIELDS
            if runner._graph_table is not None:
                fields = tuple(name for name in fields if name != 'block_tables')
            messages = GraphInputs.freeze_batch(batch, fields, messages)
        if runner.geo.v41 and runner.model.engram is not None:
            # Warmups and capture reuse the same rows without advancing token history again.
            messages = messages or HostArena()
            frozen = []
            for i, row in enumerate(runner.model.engram.decode_inputs(self.context(runner, batch))):
                buffer = messages.reserve(('engram', i), row.numel(), row.dtype)
                buffer.host[:row.numel()].copy_(row.flatten())
                frozen.append(buffer.device[:row.numel()].view_as(row))
            batch.engram_inputs = tuple(frozen)
        return messages

    def _spans(self, runner: Runner, b: Batch) -> tuple[list[int], list[int], list[int]]:
        state = b.state_indices[:b.batch_size]
        host = host_view(state)
        slots = (state if host is None else host).tolist()
        bad = [s for s in slots if not 0 <= s < runner.max_num_seqs]
        if bad:
            raise SnowLLMError(f"state slot {bad[0]} is outside [0, {runner.max_num_seqs}); this "
                               f"runner keys the compressors' carries by it")
        ends = b.host_seq_lens if b.host_seq_lens is not None else b.seq_lens.tolist()
        cu = b.host_cu_seqlens
        if cu is None and b.cu_seqlens is not None:
            host = host_view(b.cu_seqlens)
            cu = (b.cu_seqlens if host is None else host).tolist()
        if cu is not None:
            lens = [cu[i + 1] - cu[i] for i in range(len(ends))]
        else:
            lens = [b.input_ids.numel() // len(ends)] * len(ends)
        return [e - n for e, n in zip(ends, lens)], lens, slots

    def _graph_cases(self, runner: Runner, shape: DecodeShape) -> Generator[GraphCase, None, None]:
        B, T = shape.B, shape.T
        cache = runner.cache
        assert cache is not None and cache.plan is not None and cache.history is not None
        pages = min(runner.ring_blocks, cache.plan.raw_blocks // B, runner.max_blocks_per_seq)
        c = min(runner.block_size, runner.max_prefill_tokens, pages * runner.block_size - T)
        if c < 1:
            return
        nb = ops.kv_blocks_for(c + T, runner.block_size)
        bt = [list(range(i * nb, (i + 1) * nb)) for i in range(B)]
        try:
            for i in range(B):
                cache.reset(i)
                if not cache.history.reserve(i, c + T):
                    return
            stride = max(1, runner.max_prefill_tokens // c)
            for lo in range(0, B, stride):
                hi = min(B, lo + stride)
                runner.forward(self._warm_prefill(runner, lo, c, bt[lo:hi]))
            warm = self._warm_decode(runner, B, T, c, bt, shape.lengths)
            if runner._graph_inputs is not None:
                runner._graph_inputs.begin()
            if runner._graph_table is not None:
                table = runner._graph_table[:B]
                ops.copy_rows(table, warm.block_tables)
                warm.block_tables = table
            # Capture the same history, range and mask buffers that compression fills before replay.
            with self.batch_scope(runner, warm):
                db, key = self._prepare_batch(runner, warm)
                assert key is not None
                messages = self._freeze_graph_inputs(runner, db)
                inputs = GraphInputs(self._graph_values(runner, db), messages)
                yield _DeepSeekGraphCase(key, f'decode graph B={B:2d} T={T} M={db.num_tokens:3d}',
                                         lambda: runner._forward_eager(db), inputs, decode_batch=db)
        finally:
            for i in range(B):
                cache.reset(i)
            runner.n_eager_forwards = 0

    def _warm_prefill(self, runner: Runner, slot: int, c: int, bt: list[list[int]]) -> Batch:
        return warm_batch(runner, slot, 0, [c] * len(bt), bt, need_logits=runner.geo.v41)

    def _warm_decode(self, runner: Runner, B: int, T: int, c: int, bt: list[list[int]],
                     lengths: Sequence[int] = ()) -> Batch:
        return warm_batch(runner, 0, c, list(lengths) if lengths else [T] * B, bt, need_logits=True)


class Dsv4Resources(ResourceSet):
    def __init__(self, runner: Runner) -> None:
        super().__init__()
        self.r = r = runner
        self.cache = self.add(self.allocate_cache, [(r, ('cache',))])
        self.outputs = self.add(self.allocate_outputs,
            [(r, ('logits', 'draft_taps', 'taps')),
             (r.walker, ('taps',))])
        self.checkpoints = self.add(self.allocate_checkpoints, [(r, ('checkpoint_buffer',))])
        self.support = ()

    def prepare(self, rows: int) -> None:
        self.r.ring_blocks = cast(DeepSeekRuntime, self.r.runtime)._ring_blocks(self.r, rows)
        super().prepare(rows)

    def probe_units(self) -> int:
        return self.r.max_num_seqs * (self.r.block_size + self.r.T)

    def allocate_pools(self, tokens: int, snapshots: int) -> tuple[int, int]:
        self.r.tokens = tokens
        cache = self.cache.allocate(tokens)
        self.checkpoints.allocate(snapshots)
        return cache.plan.raw_blocks, cache.bytes()

    def checkpoint_bytes(self, rows: int = 1) -> int:
        with dry_alloc(), self.cache.temporary(self.r.ctx_cap):
            return self.checkpoints.bytes_for(rows)

    def allocate_cache(self, slabs: ops.Slabs, tokens: int, chunk: int | None = None, sweep: int = 0,
                       probe: bool = False) -> CacheStorage:
        from .pools import make_cache
        r = self.r
        chunk = r.max_prefill_tokens if chunk is None else chunk
        ring = cast(DeepSeekRuntime, r.runtime)._ring_blocks(r, chunk)
        r.cache = make_cache(r.geo, tokens, r.block_size, r.max_num_seqs,
            raw_blocks=(ops.kv_blocks_for(tokens, r.block_size) if probe else r.max_num_seqs*ring),
            slabs=slabs, spec_rows=1 if probe else r.T, ctx_cap=max(r.ctx_cap, tokens) if probe else r.ctx_cap)
        return r.cache

    def allocate_checkpoints(self, slabs: ops.Slabs, rows: int) -> None:
        cache = self.r.cache
        assert cache is not None and cache.snapshots is not None
        self.r.checkpoint_buffer = cast(st.Tensor, cache.snapshots.allocate(rows, slabs, packed=True))

    def allocate_outputs(self, slabs: ops.Slabs, chunk: int) -> None:
        r = self.r
        r.logits = tensor(slabs, (r.decode_rows, r.geo.vocab_size), st.float32)
        # V4.1 replays the full retained tail even when prefill chunks are shorter.
        tap_rows = max(r.geo.sliding_window if r.geo.v41 else chunk, r.decode_rows)
        r.taps = r.walker.taps = (tensor(slabs, (tap_rows, r.num_taps*r.geo.hidden), st.bfloat16)
                         if r.num_taps else None)
        from ..geometry import DSparkGeometry
        r.draft_taps = None
        if isinstance(r.draft_geo, DSparkGeometry):
            g = r.draft_geo
            r.draft_taps = tensor(slabs, (r.max_num_seqs*r.T, g.fc_k), st.bfloat16)
