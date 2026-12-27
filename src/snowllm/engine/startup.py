# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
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
    defer_workspace: bool = False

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
        self.load_extra: int = 0
        if not self.borrow_tail and self.scratch > self.shared_bytes:
            self.load_extra = self.scratch if self.defer_workspace else max(self.workspace, self.scratch)
        self.load_peak: int = self.size + self.load_extra
        self.draft_extra: int = self.draft_scratch if self.draft_scratch > max(self.shared_bytes, self.workspace) else 0
        self.runtime_peak: int = self.size + self.growth + self.draft_extra

    def fit_load(self, room: int) -> StartupLayout:
        # Reader mappings may leave room for scratch only until the weights finish loading.
        if self.load_peak > room and self.load_extra > self.scratch:
            return replace(self, defer_workspace=True)
        return self

    def _append(self, n: int, alignment: int) -> int:
        if n:
            self.size += -self.size % alignment
        offset = self.size
        self.size += n
        return offset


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

    def layout(count: int) -> StartupLayout:
        with dry_alloc() as cache:
            r.prefix_slots = count
            r._allocate_pools(units)
            if r.draft_geo is not None:
                local = [None] * r.draft_geo.num_sliding_layers if r.draft_ring_pages and isinstance(r.draft_geo, DFlashGeometry) else None
                _draft = allocate_draft_pool(r.draft_geo, r.draft_blocks, r.block_size, r.resources.cache.slabs,
                                             sliding_pools=local)
            sizes = cache.device_sizes()
        return StartupLayout(plan.weights.device, kv.get('draft_resident', 0), r.arena_bytes,
                             units, count, fixed + sizes, plan.weights.scratch_bytes,
                             kv.get('draft_scratch_bytes', 0), shared_bytes=shared_bytes).fit_load(load_room)

    result = layout(minimum)
    room -= kv.get('graph_estimate', 0)
    if pools.checkpoint_bytes and result.runtime_peak < room:
        budget = min(r._prefix_budget(pools), pools.snapshot_floor + room - result.runtime_peak)
        count = budget // pools.checkpoint_bytes
        while count > minimum:
            candidate = layout(count)
            shortage = max(candidate.runtime_peak - room, candidate.load_peak - load_room)
            if shortage <= 0:
                candidate.minimum = result
                return candidate
            count -= max(1, shortage // pools.checkpoint_bytes)
    return result


def reserve_startup(layout: StartupLayout, room: int, *, host_change: int, util: float) -> StartupStorage:
    from .. import device_alloc
    from .._platform import gpu_memory_snapshot
    from ..capacity import memory_shortage

    def remaining() -> int:
        memory = gpu_memory_snapshot()
        return memory.allowance(int(memory.total * util), host_change=host_change)

    while True:
        layout = layout.fit_load(room)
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
                storage.layout = layout = layout.fit_load(layout.size + free)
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

    def weight_scratch(self, shared: SharedWorkspace) -> st.Tensor | None:
        from .. import device_alloc
        from ..snow import storage

        def check(scratch: st.Tensor | None) -> None:
            device_alloc.ensure_resident(self.buffer, scratch, stage='before weight loading')

        layout = self.layout
        if not layout.scratch or layout.borrow_tail:
            check(None)
            return self.region(layout.scratch_offset, layout.scratch)
        if layout.defer_workspace or layout.load_extra > layout.workspace:
            scratch = storage.buffer(layout.scratch)
            check(scratch)
            return scratch
        workspace = shared.reserve(max(layout.load_extra, layout.scratch), storage.buffer, validate=check)
        assert workspace is not None
        return workspace[:layout.scratch]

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
