# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import weakref

from .. import tensor as st
from ..checkpoint.weight_pool import WEIGHT_ALIGN
from ..errors import CapacityError
from ..models.geometry import DFlashGeometry
from ..ops._common import dry_alloc
from ..ops.trace import ALIGN, PlanMismatch
from .resources import allocate_draft_pool

if TYPE_CHECKING:
    from ..checkpoint.loader import _LoadPlan
    from ..ops._common import DryLoad
    from ..workspace import SharedWorkspace
    from .runner import Runner


def windows_driver_costs(*, graphs: bool, disk: bool) -> tuple[int, int]:
    from .. import _platform
    if not _platform.WINDOWS:
        return 0, 0
    from .host_io import pinned_tensor
    from .graphs import _capture_stream

    if graphs:
        _capture_stream(st.cuda.Stream, st.cuda.current_device())
    # Small pinned messages can open a much larger HIP pool on WDDM.
    probe = pinned_tensor((1,), st.int32)
    transfer = st.cuda.Stream() if disk else None
    both = _platform.device_memory_snapshot().resident
    del transfer
    pinned = _platform.device_memory_snapshot().resident if disk else both
    del probe
    idle = _platform.device_memory_snapshot().resident
    return max(0, pinned - idle), max(0, both - pinned)


def estimate_disk_offload_graph_bytes(layers: int) -> int:
    from .. import _platform
    if not _platform.WINDOWS or not layers:
        return 0
    from .graphs import _capture_stream
    cuda = st.cuda
    compute = _capture_stream(cuda.Stream, cuda.current_device())
    transfer = cuda.Stream()
    fork, join = cuda.Event(), cuda.Event()
    work = st.empty(2, dtype=st.int32, device='cuda')
    ptr = work.data_ptr()
    graph = cuda.CUDAGraph()
    before = _platform.device_memory_snapshot().resident
    try:
        # The disk proxy forks and rejoins the transfer stream once per routed layer.
        with cuda.graph(graph, stream=compute):
            for _ in range(layers):
                cuda.memset(ptr, 0, 8)
                fork.record(compute)
                transfer.wait_event(fork)
                cuda.memset(ptr, 0, 4)
                with cuda.stream(transfer):
                    cuda.memset(ptr + 4, 0, 4)
                join.record(transfer)
                compute.wait_event(join)
                cuda.memset(ptr, 0, 8)
        return max(0, _platform.device_memory_snapshot().resident - before)
    finally:
        graph.reset()


def preload_operators(runner: Runner, dry: DryLoad) -> None:
    from .._capi import check, lib
    load = getattr(lib, 'snowllm_preload_operator', None)
    operators = getattr(runner.arena, 'operators', None)
    if load is None or not operators:
        return
    check(load(b'startup', 0), 'initialize device runtime')
    for name in sorted(operators):
        check(load(name.encode(), 0), f'preload {name}')
    formats = dry.projection_formats.copy()
    if runner.draft_geo is not None or not formats:
        formats.add(0)
    for fmt in sorted(formats):
        check(load(None, int(fmt)), 'preload projection')


@dataclass
class StartupLayout:
    weights: int
    draft: int
    workspace: int
    units: int
    snapshots: int
    sizes: tuple[int, ...]
    scratch: int
    draft_scratch: int = 0
    minimum: StartupLayout | None = None
    shared_bytes: int = 0

    def __post_init__(self) -> None:
        self.slots: defaultdict[int, list[int]] = defaultdict(list)
        self.size: int = self.weights
        self.draft_offset: int = self._append(self.draft, WEIGHT_ALIGN)
        for n in self.sizes:
            if n:
                self.slots[n].append(self._append(n, ALIGN))
        self.padding: int = self.size - self.weights - self.draft - sum(self.sizes)
        self.total: int = self.size + self.workspace
        self.growth: int = self.workspace if self.workspace > self.shared_bytes else 0
        # Only the target loader can borrow the future draft, state and KV regions.
        self.scratch_offset: int = self.weights + (-self.weights % ALIGN)
        tail = self.size - self.scratch_offset
        self.borrow_tail: bool = 0 < self.scratch <= tail
        # The shared activation arena must exist before any checkpoint reads.
        # Target and draft packing are sequential, so a single extra buffer
        # suffices even when neither temporary fits in the shared arena.
        available = max(self.shared_bytes, self.workspace)
        self.target_extra = self.scratch if not self.borrow_tail and self.scratch > available else 0
        self.packing = max(self.target_extra, self.draft_scratch if self.draft_scratch > available else 0)
        self.draft_extra = self.packing if self.draft_scratch > available else 0
        self.load_extra = self.growth + self.packing
        self.load_peak = self.size + self.load_extra
        self.runtime_peak = self.size + self.growth + self.draft_extra

    def _append(self, n: int, alignment: int) -> int:
        if n:
            self.size += -self.size % alignment
        offset = self.size
        self.size += n
        return offset


@dataclass(frozen=True)
class RuntimeBudget:
    runtime: int
    arena: int
    resident: int
    external: int
    driver: int
    graph: int
    disk: bool

    def fit(self, memory, kv, plan, weights, load_peak, host_peak, host_resident, *, prepare=None):
        from ..defaults import DEFAULT_GPU_UTIL
        from ..workspace import current_workspace
        shared = current_workspace()
        shared_bytes = shared.nbytes if shared is not None else 0
        existing = self.arena if shared_bytes >= self.arena else 0
        loaded = kv.get('loaded_weight_bytes') is not None
        credit = int(kv.get('loaded_weight_bytes') or 0)
        limit = int(memory.total * float(kv.get('util') or DEFAULT_GPU_UTIL))
        load_room = memory.allowance(limit, host_change=host_peak) + credit
        if self.disk:
            load_room -= self.driver
        # The main reader closes before inference. Persistent mappings remain.
        change = host_resident + kv.get('aux_mapped_peak', 0) - kv.get('reader_bytes', 0)
        room = memory.allowance(limit, host_change=change) + credit - self.driver - self.graph
        if plan is not None:
            plan.runtime_bytes = self.runtime + self.resident - existing
        if prepare is not None:
            layout = prepare(plan, load_room, room - self.external, shared_bytes)
            plan.startup = layout
            plan.workspace_bytes = layout.workspace
            load_peak = layout.load_peak
            shortage = layout.runtime_peak + self.external - room
        else:
            if plan is not None and (scratch := plan.weights.scratch_bytes):
                # Borrow an existing arena or reserve new scratch during loading only.
                plan.workspace_bytes = 0
                for size in (self.arena, scratch):
                    growth = 0 if shared_bytes >= size else size
                    if size >= scratch and weights + growth <= load_room:
                        plan.workspace_bytes = size
                        load_peak = weights + growth
                        break
            shortage = weights + self.runtime + self.resident - existing - room
        loading = 0 if loaded else max(0, load_peak - load_room)
        return max(loading, shortage), load_peak, load_room, room + existing

    def report(self, report, startup):
        if startup is not None:
            report.startup_layout(startup, self.external)
        report.values['startup_driver_bytes'] = self.driver
        report.values['graph_reserve_bytes'] = self.graph


def plan_startup(r: Runner, plan: _LoadPlan, kv: Mapping[str, Any], dry: DryLoad,
                 start: int, auxiliary: Sequence[int], load_room: int, room: int,
                 shared_bytes: int) -> StartupLayout:
    pools = r._pool_plan(0)
    units = pools.units
    if units < pools.minimum or (pools.maximum is not None and units > pools.maximum):
        raise CapacityError('the requested KV pool cannot carry one sequence or exceeds the supported capacity')
    r._prepare_pools()
    assert r.arena is not None
    fixed = dry.device_sizes(start, exclude=r.arena.buf) + tuple(auxiliary)
    minimum = pools.minimum_snapshots if pools.checkpoint_bytes else 0

    def pool_sizes(count):
        with dry_alloc() as cache:
            r.prefix_slots = count
            r._allocate_pools(units)
            if r.draft_geo is not None:
                local = [None] * r.draft_geo.num_sliding_layers if r.draft_ring_pages and isinstance(r.draft_geo, DFlashGeometry) else None
                _draft = allocate_draft_pool(r.draft_geo, r.draft_blocks, r.block_size, r.resources.cache.slabs,
                                             sliding_pools=local)
            sizes = cache.device_sizes()
        return sizes

    # Weight offsets can change without changing any activation or KV shapes.
    # Keep size tuples, never an allocated pool. An unseen optional prefix
    # count needs only the pool metadata, not another model or forward trace.
    checkpoint = pools.checkpoint_bytes
    prefix_budget = r._prefix_budget(pools) if checkpoint else 0
    floor = pools.snapshot_floor
    arena = r.arena_bytes
    draft = kv.get('draft_resident', 0)
    draft_scratch = kv.get('draft_scratch_bytes', 0)
    recorded = {minimum: pool_sizes(minimum)}
    optional = pool_sizes if checkpoint and prefix_budget >= floor + checkpoint else None

    def cached_sizes(count):
        if count not in recorded:
            from .. import ops
            assert optional is not None
            with contextlib.nullcontext() if ops.drying() is not None else ops.dry_load():
                recorded[count] = optional(count)
        return recorded[count]

    def fit(plan, load_room, room, shared_bytes):
        def layout(count):
            return StartupLayout(plan.weights.device, draft, arena,
                                 units, count, fixed + cached_sizes(count), plan.weights.scratch_bytes,
                                 draft_scratch, shared_bytes=shared_bytes)

        result = layout(minimum)
        if checkpoint and result.runtime_peak < room:
            budget = min(prefix_budget, floor + room - result.runtime_peak)
            count = budget // checkpoint
            while count > minimum:
                candidate = layout(count)
                shortage = max(candidate.runtime_peak - room, candidate.load_peak - load_room)
                if shortage <= 0:
                    candidate.minimum = result
                    return candidate
                count -= max(1, shortage // checkpoint)
        return result

    plan.fit_startup = fit
    return fit(plan, load_room, room, shared_bytes)


def reserve_startup(layout: StartupLayout, room: int, *, host_change: int, util: float) -> StartupStorage:
    from .. import device_alloc
    from .._platform import gpu_memory_snapshot
    from ..capacity import memory_shortage

    def remaining() -> int:
        memory = gpu_memory_snapshot()
        return memory.allowance(int(memory.total * util), host_change=host_change)

    while True:
        if layout.load_peak <= room:
            try:
                storage = StartupStorage(layout)
            except (st.OutOfMemoryError, CapacityError) as exc:
                if layout.minimum is None:
                    if isinstance(exc, st.OutOfMemoryError):
                        # A rejected reservation reports the size of the whole model.
                        exc.placement_shortfall = max(1, layout.size - remaining())
                    raise
                device_alloc.check_optional_failure(exc)
            else:
                free = remaining()
                after = free - layout.load_extra
                if after >= 0:
                    return storage
                del storage
                if layout.minimum is None:
                    raise memory_shortage(-after)
            room = remaining()
        if layout.minimum is None:
            raise memory_shortage(layout.load_peak - room)
        # Drop optional prefix checkpoints before moving weights to another tier.
        layout = layout.minimum


class StartupStorage:
    def __init__(self, layout: StartupLayout) -> None:
        self.layout = layout
        self.buffer: st.Tensor = st.empty(layout.size, dtype=st.uint8, device='cuda')
        self.slots: dict[int, list[int]] = {n: offsets.copy() for n, offsets in layout.slots.items()}

        self.draft_workspace = None
        self.shared_buffer = None

    def weight_scratch(self, shared: SharedWorkspace) -> st.Tensor | None:
        from .. import device_alloc
        from ..snow import storage

        layout = self.layout
        packing = storage.buffer(layout.packing) if layout.packing else None

        def check(arena):
            device_alloc.ensure_resident(self.buffer, packing, arena, stage='before weight loading')

        # Validate before publishing a new arena to any already running model.
        if layout.workspace or shared.buffer is not None:
            self.shared_buffer = shared.reserve(layout.workspace, storage.buffer, validate=check)
        else:
            check(None)
        if layout.draft_extra:
            self.draft_workspace = packing[:layout.draft_scratch]
        if not layout.scratch or layout.borrow_tail:
            return self.region(layout.scratch_offset, layout.scratch)
        if layout.target_extra:
            return packing[:layout.scratch]
        return self.shared_buffer[:layout.scratch]

    def seal(self) -> None:
        unused = sum(n * len(slots) for n, slots in self.slots.items())
        if unused:
            raise PlanMismatch(f'{unused} bytes of planned runtime storage were not bound')
        self.slots.clear()

    def region(self, offset: int, n: int) -> st.Tensor | None:
        if not n:
            return None
        if offset < 0 or offset + n > self.buffer.nbytes:
            raise PlanMismatch('startup region exceeds its reserved GPU buffer')
        return st.from_pointer(self.buffer.data_ptr() + offset, (n,), st.uint8, self.buffer.device,
                               owner=self.buffer)

    def provide(self, n: int, dev: st.device) -> st.core.Storage | None:
        offsets = self.slots.get(n)
        if not offsets:
            return None
        if dev != self.buffer.device:
            raise PlanMismatch('startup layout spans multiple devices')
        offset = offsets.pop()
        block = st.core.Storage(self.buffer.data_ptr() + offset, n, dev, owner=self.buffer)
        # An ephemeral tensor of the same size may precede its persistent counterpart.
        cleanup = weakref.finalize(block, offsets.append, offset)
        cleanup.atexit = False
        return block
