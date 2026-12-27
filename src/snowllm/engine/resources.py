# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import contextlib
import copy
import itertools

from snowllm import tensor as st

from .. import ops
from ..errors import SnowLLMError
from ..ops._common import dry_alloc


class Resource:
    def __init__(self, allocate, bindings=(), dispose=None):
        self.build = allocate
        self.dispose = dispose
        self.bindings = tuple((obj, tuple(names)) for obj, names in bindings)
        self.slabs = ops.Slabs()
        self.live = False
        self.value = None
        self._sizes = {}

    def allocate(self, *args, **kwargs):
        self.release()
        self.live = True
        try:
            self.value = self.build(self.slabs, *args, **kwargs)
            return self.value
        except BaseException:
            self.release()
            raise

    def release(self):
        if self.value is not None and self.dispose is not None:
            self.dispose(self.value)
        elif close := getattr(self.value, 'close', None):
            close()
        self.value = None
        if self.live:
            for obj, names in self.bindings:
                for name in names:
                    setattr(obj, name, None)
            self.live = False
        self.slabs.release()

    @contextlib.contextmanager
    def preserve(self):
        saved = [(obj, {n: getattr(obj, n, None) for n in names})
                 for obj, names in self.bindings]
        try:
            yield
        finally:
            for obj, values in saved:
                for name, value in values.items():
                    setattr(obj, name, value)

    @contextlib.contextmanager
    def temporary(self, *args, **kwargs):
        probe = Resource(self.build, self.bindings, self.dispose)
        with self.preserve():
            try:
                probe.allocate(*args, **kwargs)
                yield probe
            finally:
                probe.release()

    def _layout(self, args, kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        if key not in self._sizes:
            with dry_alloc() as dry, self.temporary(*args, **kwargs):
                self._sizes[key] = dry.device, dry.pinned_host
        return self._sizes[key]

    def bytes_for(self, *args, **kwargs):
        return self._layout(args, kwargs)[0]

    def host_bytes_for(self, *args, **kwargs):
        return self._layout(args, kwargs)[1]


class ResourceSet:
    support: tuple[Resource, ...] = ()
    cache: Resource
    checkpoints: Resource
    outputs: Resource | None = None

    def prepare(self, rows: int) -> None:
        if self.outputs is not None:
            self.outputs.allocate(rows)

    def probe_units(self) -> int:
        return 1

    def output_bytes(self, rows: int) -> int:
        return self.outputs.bytes_for(rows) if self.outputs is not None else 0

    @property
    def future_workspace(self) -> int:
        return 0

    def fixed_bytes(self, rows: int) -> int:
        return sum(part.bytes_for() for part in self.support)

    def checkpoint_bytes(self, rows: int = 1) -> int:
        return rows * self.checkpoints.bytes_for(1)

    def graph_probe(self, shapes) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def allocate_pools(self, blocks: int, snapshots: int, /) -> tuple[int, int]:
        self.checkpoints.allocate(snapshots)
        self.cache.allocate(blocks)
        return blocks, self.cache.slabs.committed()

    def __init__(self):
        self.parts = []

    def add(self, allocate, bindings=(), dispose=None):
        part = Resource(allocate, bindings, dispose)
        self.parts.append(part)
        return part

    def release(self):
        for part in reversed(self.parts):
            part.release()

    def close(self):
        self.release()
        for part in self.parts:
            part.build, part.bindings = None, ()
        self.parts.clear()

    def committed(self):
        return sum(part.slabs.committed() for part in self.parts)


def draft_table_blocks(geo, context, block, block_size):
    from ..models.geometry import DSparkGeometry
    if isinstance(geo, DSparkGeometry) and geo.stack.v41:
        # A page-aligned history can start before the sliding window's first token.
        context = geo.stack.sliding_window + block_size - 1
    if getattr(geo, "inkling", False):
        block = geo.block_size
    return ops.kv_blocks_for(context + block, block_size)


def draft_cache_window(geo):
    from ..models.geometry import DSparkGeometry
    if isinstance(geo, DSparkGeometry):
        return geo.stack.sliding_window if geo.windowed_only and not geo.stack.v41 else 0
    if geo is not None and geo.num_sliding_layers == geo.num_layers:
        return geo.sliding_window
    return 0


def draft_cache_policy(geo, window, sinks, block_size, context):
    if window and getattr(geo, 'dspark', False) and not geo.num_sliding_layers:
        sink_blocks = ops.kv_blocks_for(sinks, block_size)
        if sink_blocks + ops.kv_blocks_for(window, block_size) >= ops.kv_blocks_for(context, block_size):
            return 0, 0
        return window, sink_blocks
    return draft_cache_window(geo), 0


def allocate_draft_pool(geo, blocks, block_size, slabs, *, sliding_pools=None):
    from ..models.geometry import DSparkGeometry
    if isinstance(geo, DSparkGeometry):
        from ..models.deepseek_v4.pools import create_cache
        return create_cache(geo.stack, blocks, {}, block_size, slabs=slabs)
    local = iter(sliding_pools) if sliding_pools is not None else None
    def pair():
        size = blocks * block_size * geo.kv_dim * 2
        return tuple(slabs.take(size).span().view(st.bfloat16) for _ in range(2))
    return [next(local) if local is not None and geo.sliding(i) else pair() for i in range(geo.num_layers)]


def draft_pool_bytes(geo, blocks, block_size, *, separate_sliding=False):
    if geo is None:
        return 0
    local = [None]*geo.num_sliding_layers if separate_sliding else None
    resource = Resource(lambda slabs: allocate_draft_pool(geo, blocks, block_size, slabs, sliding_pools=local))
    return resource.bytes_for()


@dataclass
class ActivationProbe:
    key: tuple
    rows: int
    run: Callable
    retain_inputs: bool = False
    lifetimes: str = 'references'


@dataclass
class ProbeGroup:
    probes: Iterable[ActivationProbe]
    patience: int = 0


class DraftWorkspace:
    def __init__(self, draft):
        self.draft = draft
        self.layout_token = object()

    def context_rows(self, rows):
        return rows

    def probes(self, arena, context_rows, slots, num_spec, block_size, decode_rows, *, runner=None):
        draft = copy.copy(self.draft)
        context_rows = self.context_rows(context_rows)
        with ops.dry_load():
            self.prepare(draft, arena, context_rows, slots, num_spec, block_size, decode_rows)
            probes = list(self.cases(draft, context_rows, slots, num_spec, block_size, decode_rows))
            options = getattr(runner, 'draft_options', None)
            if options is not None:
                probes.extend(options.probes(runner, draft))
            return probes

    def prepare(self, draft, arena, context_rows, slots, num_spec, block_size, decode_rows):
        raise NotImplementedError

    def cases(self, draft, context_rows, slots, num_spec, block_size, decode_rows):
        raise NotImplementedError


@dataclass
class ActivationReservation:
    groups: Iterable[ProbeGroup] = ()
    extra_bytes: int = 0
    outside_bytes: int = 0
    zero: bool = False


@dataclass(frozen=True)
class ActivationLayout:
    key: tuple
    plans: dict
    high: int
    tail_high: int
    extra_bytes: int
    zero: bool
    arena_bytes: int
    buffer: st.Tensor | None = None


def plan_activations(arena, groups, *, after=0):
    if not groups:
        return
    paths = _activation_paths(arena, groups)
    if arena.planner.plans:
        with ops.dry_load():
            pending = next(paths, None)
        if pending is None:
            return
        paths = itertools.chain((pending,), paths)
    arena.plan_paths(paths, after=after)


def _activation_paths(arena, groups):
    known = dict(arena.planner.plans)
    for group in groups:
        stale = 0
        for probe in group.probes:
            if probe.lifetimes not in ('references', 'uses'):
                raise ValueError('lifetimes must be references or uses')
            have = known.get(probe.key)
            if have is not None and have.lifetimes != probe.lifetimes:
                raise SnowLLMError('changing lifetime mode requires rebuilding the activation arena and graphs')
            if probe.retain_inputs or probe.rows > (have.rows if have is not None else 0):
                if not probe.retain_inputs:
                    known[probe.key] = probe
                stale = 0
                yield probe
            else:
                stale += 1
            if group.patience and stale >= group.patience:
                break


@dataclass
class PoolPlan:
    bytes_for: Callable[[int], int]
    minimum: int
    requested: int | None = None
    maximum: int | None = None
    checkpoint_bytes: int = 0
    future_bytes: int = 0
    minimum_snapshots: int = 1

    @property
    def units(self) -> int:
        return self.minimum if self.requested is None else self.requested

    @property
    def snapshot_floor(self):
        return self.checkpoint_bytes * self.minimum_snapshots

    def choose(self, available, prefix_budget):
        room = available - self.future_bytes
        floor = self.units
        if (floor < self.minimum or (self.maximum is not None and floor > self.maximum)
                or self.bytes_for(floor) + self.snapshot_floor > room):
            raise ValueError('the requested cache cannot hold one context within the budget')
        snapshots = (max(self.snapshot_floor, min(prefix_budget, room - self.bytes_for(floor)))
                     // self.checkpoint_bytes) if self.checkpoint_bytes else 0
        return floor, snapshots
