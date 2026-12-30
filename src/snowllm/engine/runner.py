# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import gc
import itertools
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .. import tensor as st

from ..errors import CapacityError
from ..defaults import DEFAULT_GPU_UTIL, DEFAULT_MAX_NUM_SEQS, MAX_NUM_SEQS, DEFAULT_PREFILL_CHUNK

from .. import device_alloc, ops, snow, term
from .._capi import SnowLLMError
from .._platform import gpu_mem_info, prepare_gpu_commit, release_device_cache
from ..models.geometry import DFlashGeometry, DSparkGeometry
from ..trace import span
from .runtime import ModelRuntime
from .paged import PagedRuntime
from .host_io import HostArena, SchedulerInputs
from .inputs import prefill_batch
from .graphs import CapturedGraph, ExpertGraph, GraphBudget, capture_graph
from .resources import (ActivationLayout, ActivationReservation, DraftWorkspace, PoolPlan, ProbeGroup, ResourceSet,
                        draft_pool_bytes, draft_table_blocks,
                        draft_cache_policy, plan_activations)
from .forward_context import (
    Batch,
    DecodeShape,
    ForwardContext,
)


if TYPE_CHECKING:
    from ..models.attention import PagedAttention
    from ..models.lfm2.layers import ShortConv
    from ..models.qwen3_5.layers import GatedDeltaNet
    from ..models.qwen4exp.layers import Ple
    from ..models.qwen4exp.ple import PleTable
    from ..models.qwen4exp.runtime import QsaMetadata
    from ..models.qwen4exp.device_ple import DevicePle
    from .block_manager import BlockAllocator
    from .cache import CacheStorage
    from .forward_context import Dsv4Walker
    from .speculative.decoder import Decoder
    from .speculative.mtp import MtpDecoder
    from .prefix_cache import PrefixStore
    from .request import Request

DraftGeometry = DFlashGeometry | DSparkGeometry | None


def runtime_for(model) -> ModelRuntime:
    factory = getattr(model, 'runtime', PagedRuntime)
    return factory()


class Runner:
    tokens: int
    graphs_enabled = True
    tunable_rope = False
    auto_yarn = False
    prev_context = 0
    ring_blocks = 0
    tap_at: dict[int, int] | None = None
    tap_layers: tuple[int, ...] = ()
    num_taps = 0
    reserve_bytes = 0
    draft_blocks = 0
    PROBE_BLOCKS = 8
    draft_geo: DraftGeometry = None
    prefix_slots = 0

    graphs: dict

    cache: "CacheStorage | None" = None
    ring_pages = 0
    runtime: ModelRuntime
    resources: ResourceSet
    draft_ring_pages = 0
    slots_per_request = 1
    arena: ops.Arena | None
    walker: "Dsv4Walker"
    roll_forward: bool
    taps: st.Tensor | None
    tap_slots: tuple[int, ...]
    draft_taps: st.Tensor | None
    draft_logits: st.Tensor
    logits: st.Tensor
    hidden: st.Tensor
    draft_graph_input: st.Tensor
    num_kv_blocks: int | None
    conv_mods: Sequence[tuple[int, "ShortConv"]] = ()
    drafting: bool
    _variable_decode: bool
    _plan_short_drafts: bool
    attn_q_tokens: int
    decode_ws_bytes: int
    decode_plan: st.Tensor | None
    checkpoint_buffer: st.Tensor | None
    ple_table: "PleTable | None"
    device_ple: "DevicePle | None" = None
    _graph_inputs: HostArena | None = None
    _graph_messages: dict[tuple, HostArena] | None = None
    _graph_table: st.Tensor | None = None
    _prefix_batches: dict[DecodeShape, Batch]
    d_seq: st.Tensor
    d_mscale: st.Tensor
    d_bt: st.Tensor
    mtp_h: st.Tensor
    head_hidden: st.Tensor
    mtp_proposer: "MtpDecoder | None" = None
    vision_bytes = 0
    host_messages = True
    prefetch_engram = False
    full_mods: list[tuple[int, "PagedAttention"]]
    _qsa_metadata: "QsaMetadata | None"
    ple_mods: Sequence["Ple"] = ()
    ple_emb: st.Tensor
    ple_gather_buffer: st.Tensor | None
    ple_fresh: st.Tensor
    ple_going: st.Tensor
    plan_query_tiles = True
    inputs: SchedulerInputs | None = None
    history_inputs: HostArena | None = None
    linear_table: st.Tensor | None = None
    linear_heads: st.Tensor | None = None
    linear_mods: list[tuple[int, "GatedDeltaNet"]]
    trunk_streams: st.Tensor | None = None
    mtp_streams: st.Tensor | None = None

    max_num_seqs: int
    gpu_util: float

    def __init__(self, model, num_kv_blocks, max_blocks_per_seq,
                 max_num_seqs=DEFAULT_MAX_NUM_SEQS, max_prefill_tokens: int | str = DEFAULT_PREFILL_CHUNK, num_spec=0,
                 kv_int8=False, block_size=None, gpu_memory_utilization=DEFAULT_GPU_UTIL,
                 reserve_bytes=0, tap_layers=(), draft_geo=None, prefix_memory_ratio=0.,
                 plan_activations=True, load_peak_bytes=0, draft_workspace: DraftWorkspace | None = None,
                 context_capacity=None, mtp_window=0, mtp_sinks=64, kv_cache_dtype=None, batch_prefill=False,
                 draft_scratch_bytes=0, draft_options=None, allow_device_decode=True):
        self._check_seqs(max_num_seqs)
        if num_spec < 0:
            raise SnowLLMError('num_spec must be nonnegative')
        self.model, self.geo = model, model.geo
        self.runtime = runtime_for(model)
        self.tunable_rope = getattr(model, 'tunable_rope', False)
        self.auto_yarn = self.runtime.auto_yarn
        self.plan_query_tiles = self.runtime.plan_query_tiles
        self.batch_prefill = batch_prefill and max_num_seqs > 1 and not num_spec
        self.max_num_seqs, self.max_blocks_per_seq = max_num_seqs, max_blocks_per_seq
        self.block_size = self._pick_block_size(block_size)
        self.ctx_cap = max_blocks_per_seq * self.block_size
        self.context_capacity = context_capacity
        visual = getattr(model, 'visual', None)
        image_budget = getattr(visual, 'request_bytes', None)
        self.vision_bytes = (image_budget(context_capacity.per_request if context_capacity else self.ctx_cap,
                                          max_num_seqs) if image_budget else getattr(visual, 'streamed_weight_bytes', 0))
        self.total_kv_blocks = (max_blocks_per_seq if context_capacity is None else
                                ops.kv_blocks_for(context_capacity.tokens, self.block_size))
        if context_capacity is not None:
            self.auto_yarn = self.tunable_rope and context_capacity.auto_yarn
        self.num_spec = num_spec
        self.allow_device_decode = allow_device_decode
        self.kv_cache_dtype = kv_cache_dtype or ("int8" if kv_int8 else "bf16")
        if self.kv_cache_dtype == "auto":
            self.kv_cache_dtype = "bf16"
        if self.kv_cache_dtype not in ("bf16", "int8", "nvfp4") or (kv_int8 and self.kv_cache_dtype != "int8"):
            raise SnowLLMError(f"Invalid KV cache configuration: {self.kv_cache_dtype}, kv_int8={kv_int8}")
        qsa = self.runtime.qsa and self.geo.index_topk > 0
        if self.kv_cache_dtype == "nvfp4" and not qsa:
            raise SnowLLMError("NVFP4 KV requires Qwen3.8-Flash-Next or Qwen4-35B-A3B")
        # GQA stores scales separately. QSA stores them inline for both packed formats.
        self.kv_int8 = self.kv_cache_dtype == "int8" and not qsa
        self.qsa_format = ({"int8": ops.KV_QSA_INT8, "nvfp4": ops.KV_NVFP4}.get(self.kv_cache_dtype, 0)
                           if qsa else 0)
        if self.qsa_format:
            ops.check_qsa_format(self.qsa_format)
        self.plan_activations = plan_activations
        self.gpu_util, self.reserve_bytes = gpu_memory_utilization, int(reserve_bytes)
        from ..host_alloc import enabled
        if enabled():
            self.gpu_util = 1.
        self.load_peak_bytes = int(load_peak_bytes)
        self.draft_scratch_bytes = draft_scratch_bytes
        self.prefix_memory_ratio, self.prefix_slots = prefix_memory_ratio, 0
        self.tap_layers, self.draft_geo = tuple(tap_layers), draft_geo
        self.draft_window, self.draft_sink_blocks = draft_cache_policy(
            draft_geo, mtp_window, mtp_sinks, self.block_size, self.ctx_cap)
        self.draft_workspace = draft_workspace
        self.draft_options = draft_options
        self.num_taps = len(self.tap_layers)
        self._want_blocks = None if num_kv_blocks is None else int(num_kv_blocks)
        self._act = {}
        self.max_prefill_tokens = self._prefill_chunk(max_prefill_tokens)
        self.T = self.num_spec + 1
        self._configure()
        self.dummy_slot = max_num_seqs * self.slots_per_request
        self._init_stats()
        self._init_graphs()
        previous = getattr(model, "runtime_resources", None)
        if previous is not None:
            previous.close()
            model.runtime_resources = model.kv_slabs = None
            del previous
            gc.collect()
            release_device_cache()
        try:
            self._initialize()
        except BaseException:
            self._discard_pools()
            raise

    def _configure(self) -> None:
        # Speculative readers can outlive forward, so prefill and verification use separate mapped inputs.
        self.host_messages = not (self.num_spec or self.num_taps)
        self.runtime.configure(self)

    def _setup_resources(self) -> None:
        self.decode_rows = self.max_num_seqs * self.T
        self.arena = ops.Arena()
        self.runtime.setup_resources(self)

    def _pool_plan(self, graph_bytes: int) -> PoolPlan:
        unit = self.block_size if self.runtime.cache_in_tokens else 1
        if not self.plan_activations:
            graph_bytes += self.resources.future_workspace
        return PoolPlan(self._cache_bytes, self.max_blocks_per_seq * unit,
                        requested=self._cache_blocks() * unit, future_bytes=graph_bytes,
                        checkpoint_bytes=self._checkpoint_bytes(1), minimum_snapshots=2*self.max_num_seqs)

    def _allocate_pools(self, units: int, *, probe: bool = False) -> None:
        self.num_kv_blocks, self.kv_bytes = self.resources.allocate_pools(units, self.prefix_slots)
        geo = self.draft_geo
        if geo is not None:
            blocks = ops.kv_blocks_for(units, self.block_size) if self.runtime.cache_in_tokens else units
            if probe and not (isinstance(geo, DSparkGeometry) and geo.stack.v41):
                self.draft_blocks = blocks
            else:
                self.draft_blocks = self._draft_pool_blocks(blocks, prefix_slots=self.prefix_slots)

    def _cache_bytes(self, units: int, rows: int | None = None) -> int:
        if self.runtime.cache_in_tokens:
            size = self.resources.cache.bytes_for(units, self.max_prefill_tokens if rows is None else rows)
            blocks = ops.kv_blocks_for(units, self.block_size)
        else:
            size = self.resources.cache.bytes_for(units)
            blocks = units
        if self.draft_geo is None:
            return size
        return size + draft_pool_bytes(self.draft_geo, self._draft_pool_blocks(blocks), self.block_size,
                                       separate_sliding=bool(self.draft_ring_pages))

    def fixed_bytes(self, rows: int) -> int:
        units = self._cache_blocks() * (self.block_size if self.runtime.cache_in_tokens else 1)
        return (self.resources.fixed_bytes(rows) + self._cache_bytes(units, rows)
                + self._checkpoint_bytes(2*self.max_num_seqs))

    def _initialize(self):
        startup = getattr(self.model, '_startup_storage', None)
        self._startup_layout = vars(self.model).pop('_activation_layout', None)
        self._setup_resources()
        if self.arena is not None and ops.drying() is None:
            from ..workspace import current_workspace
            self.shared_workspace = current_workspace()
        self.model.runtime_resources = self.resources
        self.resources.add(lambda slabs: self,
            [(self, ('graphs', 'last_hidden', 'inputs', 'prefill_inputs', 'history_inputs', '_prefix_batches',
                     '_graph_inputs', '_graph_messages', '_graph_table'))],
            dispose=lambda r: r.arena.release() if r.arena is not None else None).allocate()
        self.slabs = self.model.kv_slabs = self.resources
        self._allow = self._allowance()
        persistent = sum(part.bytes_for() for part in self.resources.support)
        self.support_host_bytes = sum(part.host_bytes_for() for part in self.resources.support)
        if ops.drying() is None and startup is None:
            self._persistent_capacity(persistent)
        for part in self.resources.support:
            part.allocate()
        chunk = self.max_prefill_tokens
        self.resources.output_bytes(chunk)
        self.resources.prepare(chunk)
        outputs = self.resources.outputs
        self.support_pageable = 0
        if outputs is not None and outputs.live:
            self.support_pageable = getattr(outputs.value, 'pageable_bytes', 0)
            self.support_host_bytes += outputs.host_bytes_for(chunk) + self.support_pageable
        if ops.drying() is None and self.support_host_bytes:
            reserve = getattr(self.model, '_placement_host_reserve', 0)
            self.model._placement_host_reserve = max(0, reserve - self.support_host_bytes)
            pageable = getattr(self.model, '_placement_pageable', 0)
            self.model._placement_pageable = max(0, pageable - self.support_pageable)
        if self.arena is not None:
            self._reserve_activations(chunk)
        else:
            self.act_bytes = self.act_bytes_for(chunk)
        if startup is not None:
            self.prefix_slots = startup.layout.snapshots
            self._allocate_pools(startup.layout.units)
            return
        plan = self._pool_plan(0)
        plan.future_bytes += self._loading_extra(chunk)
        if ops.drying() is None:
            self._pool_capacity(plan)
        self._allocate_pools(self.resources.probe_units(), probe=True)

    def create_inputs(self):
        rows = max(self.max_prefill_tokens, self.max_num_seqs * self.T)
        if self.host_messages:
            stage = self.inputs = self.prefill_inputs = SchedulerInputs(self.max_num_seqs, self.max_blocks_per_seq)
            stage.fixed = True
            capacity = 8 * rows + 4 * self.max_num_seqs
            stage.reserve('stage64', capacity)
            stage.reserve('stage32', capacity, st.int32)
            tables = stage.tables
            if getattr(self, 'batch_prefill', False):
                visual = getattr(self.model, 'visual', None)
                if visual is not None and hasattr(visual, 'reserve_workspace'):
                    images = self.max_num_seqs * visual.max_images
                    count = min(self.max_prefill_tokens, images * visual.max_tokens)
                    stage.embeds = snow.empty(count, visual.out_hidden, dtype=st.bfloat16, device="cuda")
        else:
            from .block_manager import Staging, TableMirror
            self.inputs = None
            # Verification can retain the preceding prefill batch.
            self.prefill_inputs = Staging(5 * rows + 4 * self.max_num_seqs + 1)
            self.prefill_inputs.tables = TableMirror(self.max_num_seqs, self.max_blocks_per_seq)
            stage = Staging(8 * self.max_num_seqs * self.T + 4 * self.max_num_seqs)
            tables = TableMirror(self.max_num_seqs, self.max_blocks_per_seq)
        self.runtime.reserve_inputs(self, rows)
        return tables, stage

    def _input_scope(self):
        messages = self.inputs or self.history_inputs
        return messages.reading() if messages is not None else contextlib.nullcontext()

    def prefill_batch(self, spans, slots, *, checkpoints=()) -> Batch:
        batch = prefill_batch(spans, slots, self.block_size, self.prefill_inputs, self.prev_context,
                              plan_query_tiles=self.plan_query_tiles, checkpoints=checkpoints)
        self.runtime.prepare_prefill(self, batch, spans)
        return batch

    def _init_stats(self) -> None:
        self.n_graph_replays = 0
        self.n_eager_forwards = 0
        self.n_draft_replays = 0
        self.n_draft_eager = 0

    def _discard_pools(self):
        resources = getattr(self, "resources", None)
        if resources is not None:
            resources.close()

    def reserve_history(self, slot: int, length: int, covered: int = 0) -> bool:
        history = self.cache.history if self.cache is not None else None
        return history is None or history.reserve(slot, length, covered)

    def release(self, slot: int) -> None:
        if self.cache is not None and self.cache.history is not None:
            self.cache.reset(slot)

    def commit(self, batch: "list[Request]") -> None:
        if self.cache is not None and self.cache.plan is not None:
            for r in batch:
                self.cache.plan.commit(r.slot, r.num_cached)

    def prefix_store(self, alloc: "BlockAllocator",
                     draft: "BlockAllocator | None" = None, *,
                     lookahead: int = 0) -> "PrefixStore":
        from .prefix_cache import BlockPages, HistoryPages, PrefixStore, WithDraft
        history = self.cache.history if self.cache is not None else None
        pages = HistoryPages(history) if history is not None else BlockPages(alloc, self.block_size)
        residue = self.runtime.prefix_residue(self)
        if draft is not None and not residue.replay_draft:
            pages = WithDraft(pages, draft, self.block_size, self.draft_window, self.draft_sink_blocks)
        return PrefixStore(pages, residue, self.prefix_slots, lookahead=lookahead)

    def _allowance(self, util: float | None = None) -> int:
        model = getattr(self, 'model', None)
        pending = getattr(model, '_placement_host_reserve', 0) - getattr(model, '_placement_pageable', 0)
        free, total = gpu_mem_info(host_change=max(0, pending))
        return (int(total * (self.gpu_util if util is None else util)) - (total - free)
                - self.reserve_bytes - self.vision_bytes)

    def _persistent_capacity(self, required):
        from ..models.placement import ensure_room
        while required > self._allow:
            if not ensure_room(self.model, required - self._allow):
                from ..memory_report import current, size
                short = required - self._allow
                if (report := current()) is not None:
                    report.shortfall(short)
                raise CapacityError(f'the runtime memory budget is short by {size(short)}; '
                                    'reduce the context or offload more weights', gpu_shortfall=short)
            self._allow = self._allowance()

    def ensure_capacity(self, graph_bytes=0):
        from ..capacity import memory_shortage
        from ..models.placement import ensure_room
        release_device_cache()
        while True:
            room = self._allowance()
            shortage = graph_bytes - room
            if shortage <= 0:
                return
            if not ensure_room(self.model, shortage):
                if room >= 0:
                    return
                shortage = -room
                from ..memory_report import current
                if (report := current()) is not None:
                    report.shortfall(shortage)
                raise memory_shortage(shortage)
            release_device_cache()

    def _pool_capacity(self, plan, *, prefix_budget=0):
        release_device_cache()
        from ..host_alloc import enabled
        from ..models.placement import ensure_room
        floor = plan.units

        pool_bytes = plan.bytes_for(floor)
        required = pool_bytes + plan.snapshot_floor + plan.future_bytes

        room = self._allowance()
        while required > room and ensure_room(self.model, required - room):
            room = self._allowance()
        try:
            units, snapshots = plan.choose(room, prefix_budget)
        except ValueError as exc:
            from ..capacity import memory_shortage
            from ..memory_report import current
            if floor < plan.minimum or (plan.maximum is not None and floor > plan.maximum):
                raise CapacityError(
                    f'{type(self).__name__}: the requested KV pool cannot carry one sequence '
                    f'at max_model_len={self.ctx_cap}, or exceeds the supported pool capacity') from exc
            missing = max(0, required - room)
            report = current()
            if report is not None:
                report.shortfall(missing)
                from .capacity import suggest_context
                suggest_context(self,plan,
                    lambda n:plan.bytes_for(n)+plan.snapshot_floor+plan.future_bytes<=room,floor-1)
            raise CapacityError(
                f'{type(self).__name__}: '
                f'{memory_shortage(missing, target="host" if enabled() else "GPU")}',
                gpu_shortfall=0 if enabled() else missing) from exc
        future = plan.future_bytes + snapshots * plan.checkpoint_bytes
        prepare_gpu_commit(plan.bytes_for(units) + future)
        return units, snapshots

    def _cache_blocks(self):
        # All request slots share this total KV pool.
        return (getattr(self, 'total_kv_blocks', self.max_blocks_per_seq)
                if self._want_blocks is None else self._want_blocks)

    def _draft_pool_blocks(self, blocks: int, *, prefix_slots: int = 0) -> int:
        geo = self.draft_geo
        if geo is None:
            return 0
        if isinstance(geo, DSparkGeometry) and geo.stack.v41:
            return self.max_num_seqs * draft_table_blocks(geo, self.ctx_cap, self.num_spec, self.block_size)
        width = self.num_spec if isinstance(geo, DSparkGeometry) else self.T
        if getattr(geo, "inkling", False):
            width = geo.block_size
        if not self.draft_window:
            return max(blocks, ops.kv_blocks_for(self.ctx_cap + width, self.block_size))
        history = min(self.draft_window + self.draft_sink_blocks * self.block_size, self.ctx_cap)
        each = ops.kv_blocks_for(history + self.T + width + self.block_size - 1, self.block_size)
        active = self.max_num_seqs * each + ops.kv_blocks_for(self.max_prefill_tokens, self.block_size)
        return active + prefix_slots * ops.kv_blocks_for(history, self.block_size)

    def _checkpoint_bytes(self, count: int) -> int:
        if not self.prefix_memory_ratio:
            return 0
        size = self.resources.checkpoint_bytes(count)
        if self.draft_window:
            base = draft_pool_bytes(self.draft_geo, self._draft_pool_blocks(0), self.block_size)
            blocks = self._draft_pool_blocks(0, prefix_slots=1)
            size += count * (draft_pool_bytes(self.draft_geo, blocks, self.block_size) - base)
        return size

    def _prepare_pools(self):
        self.resources.checkpoints.release()
        self.resources.cache.release()

    def finish_pools(self, graph_bytes=0):
        blocks = self._finish_pools(graph_bytes)
        assert blocks is not None
        if self.prefix_memory_ratio and not self.ring_pages and getattr(self.model, "retain_prefix_pages", False):
            self.prefix_slots = max(1, int(blocks * self.prefix_memory_ratio))
        return blocks

    def _finish_pools(self, graph_bytes):
        if getattr(self.model, '_startup_storage', None) is not None:
            return self.num_kv_blocks
        try:
            plan = self._pool_plan(graph_bytes)
            self._prepare_pools()
            while True:
                try:
                    units, self.prefix_slots = self._pool_capacity(
                        plan, prefix_budget=self._prefix_budget(plan))
                except CapacityError:
                    if not graph_bytes:
                        raise
                    # Optional graphs must not displace the minimum KV and checkpoint pools.
                    graph_bytes = 0
                    plan = self._pool_plan(0)
                    continue
                self._allocate_pools(units)
                release_device_cache()
                shortage = graph_bytes - self._allowance()
                if shortage <= 0:
                    break
                # Measure allocator/driver overhead of the actual pools before graph capture.
                self._prepare_pools()
                plan.future_bytes += shortage
            return self.num_kv_blocks
        except BaseException:
            self._discard_pools()
            raise

    def _prefix_budget(self, plan):
        floor = plan.units
        ratio = self.prefix_memory_ratio
        if not 0 <= ratio < 1:
            raise SnowLLMError('--prefix-memory-ratio must be in [0, 1)')
        return int(plan.bytes_for(floor) * ratio)

    def _prefill_chunk(self, requested: int | str) -> int:
        chunk = min(DEFAULT_PREFILL_CHUNK if requested == 'auto' else int(requested), self.ctx_cap)
        if chunk <= 0:
            raise SnowLLMError("prefill chunk must be positive")
        if self.runtime.limit_prefill and chunk > (limit := ops.paged_prefill_max_tokens()):
            raise ValueError(f"max_prefill_tokens={chunk} exceeds this kernel's {limit}-token ceiling")
        return chunk

    def _loading_extra(self, rows: int) -> int:
        if not self.load_peak_bytes or 0 < self.draft_scratch_bytes <= getattr(self, 'arena_bytes', 0):
            return 0
        extra = self.load_peak_bytes - self.reserve_bytes - self.vision_bytes
        if self.runtime.cache_in_tokens:
            extra += self.resources.cache.bytes_for(self.resources.probe_units(), rows) - self.fixed_bytes(rows)
        return max(0, extra)

    def minimum_bytes(self, rows: int) -> int:
        return self.fixed_bytes(rows) + self._loading_extra(rows)

    def act_bytes_for(self, rows: int) -> int:
        if rows not in self._act:
            self._act[rows] = self._measure_activations(rows) + self.resources.output_bytes(rows)
        return self._act[rows]

    def _measure_activations(self, rows: int) -> int:
        previous, hidden = self.arena, getattr(self, 'last_hidden', None)
        eager, draft = self.n_eager_forwards, self.n_draft_eager
        try:
            arena = self.arena = ops.Arena()
            with ops.dry_load():
                allocation = self._trace_activations(rows)
            return arena.bytes_after(allocation.extra_bytes) + allocation.outside_bytes
        finally:
            self.arena, self.last_hidden = previous, hidden
            self.n_eager_forwards, self.n_draft_eager = eager, draft
            release_device_cache()

    def _trace_activations(self, rows: int) -> ActivationReservation:
        from ..ops.disk_moe import plan_expert_workspace
        store = getattr(getattr(self, 'model', None), 'moe_offload_plan', None)
        with plan_expert_workspace(store), self.runtime._activation_scope(self, rows) as allocation:
            self._plan_activations(rows, allocation)
        return allocation

    def _plan_activations(self, rows: int, allocation: ActivationReservation) -> None:
        from ..ops.sampling import sample_workspace_bytes
        decode, vocab = self.max_num_seqs * self.T, self.geo.vocab_size
        sampling = sample_workspace_bytes(decode, vocab, min(vocab, ops.SAMPLING_MAX_K), reserve=True)
        head = ops.lm_head_scratch_bytes(decode, reserve=True) if self.runtime.reserve_head else 0
        allocation.extra_bytes = max(allocation.extra_bytes, sampling, head)
        assert self.arena is not None
        groups = allocation.groups
        if self.draft_workspace is not None:
            probes = self.draft_workspace.probes(self.arena, rows, self.max_num_seqs,
                self.num_spec, self.block_size, decode, runner=self)
            groups = itertools.chain(groups, (ProbeGroup(probes),))
        plan_activations(self.arena, groups, after=allocation.extra_bytes)

    def _pick_block_size(self, block_size: int | None) -> int:
        if block_size is None:
            return ops.KV_BLOCK_SIZES[0]
        if block_size not in ops.KV_BLOCK_SIZES:
            raise ValueError(f"block_size={block_size}: this build has KV cache kernels for "
                             f"{', '.join(str(n) for n in ops.KV_BLOCK_SIZES)}")
        return block_size

    def _check_seqs(self, max_num_seqs: int) -> None:
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if max_num_seqs > MAX_NUM_SEQS:
            raise ValueError(f"max_num_seqs={max_num_seqs} > {MAX_NUM_SEQS}, this engine's "
                             f"policy cap (runner.py). No kernel stops there; the state pool is "
                             f"what does, at this many requests x (num_spec + 1) state slots.")

    def _freeze_arena(self, extra: int = 0) -> int:
        startup = getattr(getattr(self, 'model', None), '_startup_storage', None)

        def check(buffer):
            if startup is None or buffer is not startup.shared_buffer:
                device_alloc.ensure_resident(buffer, stage='during activation workspace setup')

        a = self.arena
        assert a is not None
        a.shared_workspace = getattr(self, 'shared_workspace', None)
        if startup is not None and a.shared_workspace is not None:
            required = max(a.required_bytes, a.bytes_after(extra))
            if required > a.shared_workspace.nbytes:
                from ..ops.trace import PlanMismatch
                raise PlanMismatch(f'activation workspace needs {required} bytes, '
                                   f'reserved {a.shared_workspace.nbytes}')
        n = a.freeze(a.bytes_after(extra), validate=check if ops.drying() is None else None)
        if self.plan_activations:
            a.planner.buf = a.buf
        release_device_cache()
        return n

    def _activation_key(self, rows):
        return (type(self.runtime), type(self.model), self.geo, ops.geometry_id(), rows,
                self.max_num_seqs, self.max_blocks_per_seq, self.block_size, self._want_blocks,
                self.context_capacity, self.kv_cache_dtype, self.batch_prefill, self.prefix_memory_ratio,
                self.num_spec, self.slots_per_request, getattr(self.model, 'mtp', None) is not None,
                self.tap_layers, self.draft_geo, self.draft_window, self.draft_sink_blocks,
                getattr(self, 'draft_options', None),
                self.draft_workspace.layout_token if self.draft_workspace is not None else None)

    def _reserve_activations(self, rows=None):
        assert self.arena is not None
        rows = self.max_prefill_tokens if rows is None else rows
        layout, self._startup_layout = getattr(self, '_startup_layout', None), None
        if self.plan_activations and layout is not None and layout.key == self._activation_key(rows):
            self.arena.planner.plans.update(layout.plans)
            self.arena.high, self.arena.tail_high = layout.high, layout.tail_high
            allocation = ActivationReservation(extra_bytes=layout.extra_bytes, zero=layout.zero)
            if layout.buffer is not None and layout.buffer.nbytes == self.arena.bytes_after(allocation.extra_bytes):
                self.arena.buf = layout.buffer
        else:
            del layout
            allocation = self._trace_activations(rows)
        self._init_stats()
        self.arena_after = allocation.extra_bytes
        self.arena_bytes = self._freeze_arena(self.arena_after)
        self.arena_zero = allocation.zero
        if allocation.zero:
            assert self.arena.buf is not None
            self.arena.buf[:self.arena_bytes].zero_()
        self.act_bytes = self._act[rows] = self.arena_bytes + allocation.outside_bytes + self.resources.output_bytes(rows)
        if self.plan_activations and ops.drying() is not None:
            self._save_activation_layout(rows, allocation.zero)
        return self.arena_bytes

    def _save_activation_layout(self, rows, zero):
        assert self.arena is not None
        # Only the offset plans survive startup. The arena and probes bind the dry model.
        self.model._activation_layout = ActivationLayout(
            self._activation_key(rows), self.arena.planner.plans.copy(),
            self.arena.high, self.arena.tail_high, self.arena_after, zero, self.arena_bytes)

    def set_rope(self, inv_freq: st.Tensor, mscale: float) -> None:
        if not self.tunable_rope:
            raise SnowLLMError("This model does not support changing its RoPE table")
        if mscale != 1.0 and not self.supports_scaled_rope:
            raise SnowLLMError('Flash-Next YaRN needs kernels with scaled QSA key support. '
                               'Rebuild SnowLLM-Kernels and set SNOWLLM_LIB to that library.')
        self.model.inv_freq.copy_(inv_freq)
        self.d_mscale.fill_(mscale)

    @property
    def supports_scaled_rope(self) -> bool:
        return getattr(self.runtime, 'supports_scaled_rope', self.tunable_rope)

    @property
    def prefetch_ple(self) -> bool:
        return self.prefetch_engram or bool(self.ple_mods)

    def _init_graphs(self) -> None:
        self.graphs = {}
        self.budget = GraphBudget()
        self.graph_tensor_bytes = 0
        self.last_hidden = None
        self._said_miss = False

    def forward(self, batch: Batch) -> st.Tensor | None:
        with self.runtime.batch_scope(self, batch):
            prepared, key = self.runtime._prepare_batch(self, batch)
            record = self.graphs.get(key) if key is not None else None
            if record is not None:
                if not record.inputs.accepts_batch(prepared):
                    return self._forward_eager(prepared)
                return self._replay(prepared, record)
            if not batch.is_prefill:
                self._miss((batch.batch_size, batch.input_ids.numel()))
            return self._forward_eager(prepared)

    @contextlib.contextmanager
    def _execution(self, ctx: ForwardContext):
        ctx.defer_end = self.runtime.defer_model_end
        try:
            with ctx.arena.activate() if ctx.arena is not None else contextlib.nullcontext():
                yield
        finally:
            # Paged models share the plan with row selection and the output head.
            if ctx.defer_end:
                ctx.defer_end = False
                ctx.end_plan()

    def _forward_eager(self, batch):
        ctx = self.runtime.context(self, batch)
        self.n_eager_forwards += 1
        with self._execution(ctx):
            with span(f"forward {'prefill' if batch.is_prefill else 'decode'} M={ctx.M}"):
                result = self.runtime.forward(self, ctx)
            self.last_hidden = result.hidden
            if ctx.arena is not None and result.hidden is not None:
                ctx.arena.retain(result.hidden)
            return result.output

    def mtp_draft(self, hidden, next_ids, batch):
        if getattr(self.model, "mtp", None) is None:
            raise SnowLLMError("MTP drafting requires a checkpoint with an MTP head")
        with self._input_scope():
            key = self.runtime._graph_key(self, batch, draft=True)
            record = self.graphs.get(key) if key is not None else None
            if record is not None:
                return self._replay(batch, record, draft=True,
                                    extra={"input_ids": next_ids, "draft_hidden": hidden})
            return self._draft_eager(hidden, next_ids, batch)

    def _draft_eager(self, hidden, next_ids, batch):
        ctx = self.runtime.context(self, batch, draft=True)
        self.n_draft_eager += 1
        with self._execution(ctx), span(f"mtp draft M={ctx.M}"):
            return self.runtime.draft(self, ctx, hidden, next_ids)

    def _replay(self, batch, record, *, draft=False, extra=None):
        values = self.runtime._graph_values(self, batch)
        if extra is not None:
            values.update(extra)
        with span(f"{'mtp' if draft else 'decode'} graph replay M={batch.input_ids.numel()}"):
            output = record.replay(values)
        if draft:
            self.n_draft_replays += 1
        else:
            self.n_graph_replays += 1
            self.last_hidden = record.hidden
        return output

    def capture(self, shapes: Sequence[DecodeShape], *, require_targets=False, stage=None) -> list[int]:
        if not self.graphs_enabled:
            return []
        self._arm()
        got = set()
        drafts = []
        for shape in shapes:
            if self.budget.full:
                break
            if self._capture_shape(shape, defer_drafts=drafts, stage=stage):
                got.add(shape.B)
        if require_targets and shapes and (self.budget.full or not got):
            raise SnowLLMError(
                f'decode graph capture incomplete ({len(self.graphs)} captured). '
                'Free GPU memory, offload more weights, or explicitly select --enforce-eager.')
        # Draft capture shares the budget but can fall back to eager execution.
        for shape in drafts:
            if self.budget.full:
                break
            self._capture_shape(shape, drafts_only=True)
        # Optional joint captures must not displace ordinary proposal graphs.
        proposer = self.mtp_proposer
        if proposer is not None:
            for shape in proposer.greedy_shapes(drafts):
                if self.budget.full:
                    break
                self._capture_shape(shape, cases=proposer.greedy_cases(shape))
        self._report()
        return sorted(got)

    def probe_graph_bytes(self, shapes: Sequence[DecodeShape]) -> tuple[int, int]:
        if not self.graphs_enabled:
            return 0, 0
        with self.resources.graph_probe(shapes):
            return self._probe_graph_bytes(shapes)

    def _probe_graph_bytes(self, shapes):
        self._arm()
        widest = max(shapes)
        each = 0
        for _ in range(2):
            was = self.budget._used = self.budget._in_use()
            if not self._capture_shape(widest):
                break
            each = max(0, self.budget._in_use() - was)
            self.graphs.clear()
            self.last_hidden = None
            gc.collect()
        print(f"{term.stamp(time.strftime('%H:%M:%S'))}   a decode graph costs "
              f"{each >> 20} MiB, {len(shapes)} of them to capture", flush=True)
        self._init_graphs()
        return each, len(shapes)

    def capture_shapes(self, spec: "Decoder | None", *, reserve: bool) -> list[DecodeShape]:
        from .forward_context import plain_decode_shapes
        from .speculative.decoder import spec_capture_shapes
        shapes = (spec_capture_shapes(spec, self.max_num_seqs) if spec is not None
                  else plain_decode_shapes(self.max_num_seqs))
        if reserve and self.graphs_enabled:
            self.runtime.reserve_graph_inputs(self, shapes)
        return shapes

    def _graph_cases(self, shape):
        yield from self.runtime._graph_cases(self, shape)
        proposer = self.mtp_proposer
        if proposer is not None:
            yield from proposer.graph_cases(shape)

    def _capture_shape(self, shape, *, defer_drafts=None, drafts_only=False, cases=None, stage=None):
        eager, draft = self.n_eager_forwards, self.n_draft_eager
        captured = False
        try:
            with contextlib.closing(self._graph_cases(shape) if cases is None else cases) as stream:
                for case in stream:
                    if case.draft and defer_drafts is not None:
                        if not defer_drafts or defer_drafts[-1] != shape:
                            defer_drafts.append(shape)
                        continue
                    if drafts_only and not case.draft:
                        continue
                    if case.key in self.graphs:
                        captured = True
                        continue
                    if stage is not None and case.decode_batch is not None:
                        case.bind_decode(stage)
                    result = self._try_capture(case.label, case.run)
                    if result is None:
                        break
                    graph, out = result
                    self.graphs[case.key] = CapturedGraph(
                        graph, case.inputs, out, None if case.draft else self.last_hidden)
                    captured = True
        except (st.OutOfMemoryError, device_alloc.SegmentError) as exc:
            device_alloc.check_optional_failure(exc)
            self.budget.full = True
            release_device_cache()
        finally:
            self.n_eager_forwards, self.n_draft_eager = eager, draft
        return captured

    def _report(self) -> None:
        print(f"{term.stamp(time.strftime('%H:%M:%S'))}   {len(self.graphs)} decode graphs, "
              f"{self.budget.measured >> 20} MiB apiece", flush=True)

    def _arm(self) -> None:
        if self.cache is not None and self.cache.plan is not None:
            self.cache.plan.arm()

    def _try_capture(self, label, walk, estimate=None):
        if not self.budget.room(self.gpu_util, len(self.graphs), estimate):
            return None
        previous_hidden = self.last_hidden
        try:
            graph, out = self._capture(label, walk)
            if self.budget.charge(self.gpu_util):
                return graph, out
            print(f'{term.stamp()} discarding {label}: measured usage exceeds graph budget', flush=True)
            del graph, out
        except (st.OutOfMemoryError, device_alloc.SegmentError) as exc:
            device_alloc.check_optional_failure(exc)
            self.budget.full = True
        self.last_hidden = previous_hidden
        release_device_cache()
        return None

    @property
    def _graphs_full(self) -> bool:
        return self.budget.full

    def _capture(self, label: str,
                 walk: Callable[[], object]) -> tuple[st.cuda.CUDAGraph | ExpertGraph, object]:
        t0 = time.time()
        cur = st.cuda.current_stream()
        side = st.cuda.Stream()
        side.wait_stream(cur)
        with st.cuda.stream(side):
            for _ in range(2):
                walk()
        cur.wait_stream(side)
        st.cuda.synchronize()
        store = getattr(self.model, "moe_offload_plan", None)
        g = ExpertGraph(store) if store is not None and store.active else st.cuda.CUDAGraph()
        with capture_graph(g):
            out = walk()
        st.cuda.synchronize()
        print(f"{term.stamp(time.strftime('%H:%M:%S'))}   capture {label}  "
              f"{(time.time() - t0) * 1e3:5.0f} ms", flush=True)
        return g, out

    def _miss(self, key: tuple[int, int]) -> None:
        if self._graphs_full or self._said_miss or not self.graphs:
            return
        self._said_miss = True
        print(f"{term.stamp()} {term.paint('no graph', term.YELLOW)} for decode shape {key}; "
              f"it and every step like it run eager.",
              flush=True)
