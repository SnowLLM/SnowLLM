# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

import contextlib
import dataclasses
import weakref
from collections import defaultdict
from typing import TYPE_CHECKING, cast

from .. import ops
from .._capi import SnowLLMError
from ..weight_map import GROUPS, LAYERED, PROJECTIONS, WeightMap

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator
    from typing import Protocol

    from ..tensor import core as st

    Allocation = tuple[weakref.ReferenceType[st.Storage], str, int | None]
    LayerSizes = dict[str, dict[int, int]]

    class PlacedModel(Protocol):
        device_map: DeviceMap
        _placement_allocations: list[Allocation]
        _initial_host_bytes: int

# EMPIRICAL, not derived: (GiB moved to host, % added to a decode step), measured per group
COST = {
    "experts": ((1.81, 0.77), (5.44, 1.41), (10.89, 1.75)),
    "dense": ((4.97, 3.09),),
    "shared": ((0.74, 3.6),),
    "head": ((0.28, 3.6),),
}
GIB = 1 << 30
_scope = None


def current_placement() -> tuple[str, int | None] | None:
    return _scope


@contextlib.contextmanager
def capture_allocations() -> Iterator[list[Allocation]]:
    from ..ops._common import observe_allocations
    allocations: list[Allocation] = []
    def observe(tensor: st.Tensor) -> None:
        if _scope is not None and not ops.host_mapped(tensor):
            allocations.append((weakref.ref(tensor.untyped_storage()), *_scope))
    with observe_allocations(observe):
        yield allocations


def _move_sources(allocations: list[Allocation], dmap: DeviceMap) -> dict[int, st.Tensor]:
    from snowllm import tensor as st
    sources = {}
    for ref, group, layer in allocations:
        storage = ref()
        if storage is not None and storage._cdata not in sources and dmap.on_host(group, layer):
            # A surviving view may cover only part of the original allocation.
            sources[storage._cdata] = st.Tensor(storage, (storage.nbytes(),), (1,), st.uint8)
    return sources


def apply_device_map(model: PlacedModel, allocations: list[Allocation], dmap: DeviceMap) -> None:
    _move_weights(model, _move_sources(allocations, dmap))


def _move_weights(model: PlacedModel, sources: dict[int, st.Tensor]) -> None:
    from snowllm import tensor as st
    moved = {}
    for key, tensor in sources.items():
        with ops.host_memory():
            host = ops.empty_bytes(tensor.nbytes)
        host.copy_(tensor.reshape(-1).view(st.uint8))
        moved[key] = host
    memo: dict[int, object] = {}
    def replace(obj: object) -> object:
        if id(obj) in memo:
            return memo[id(obj)]
        if isinstance(obj, st.Tensor):
            host = moved.get(obj.untyped_storage()._cdata)
            result = (obj if host is None else host.view(obj.dtype).as_strided(
                      obj.shape, obj.stride(), obj.storage_offset()))
            memo[id(obj)] = result
            return result
        memo[id(obj)] = obj
        if isinstance(obj, dict):
            for key, value in obj.items():
                obj[key] = replace(value)
        elif isinstance(obj, list):
            obj[:] = [replace(value) for value in obj]
        elif isinstance(obj, tuple):
            values = tuple(replace(value) for value in obj)
            if any(a is not b for a, b in zip(obj, values)):
                memo[id(obj)] = cast("Callable[..., tuple]", type(obj))(*values) if hasattr(obj, '_fields') else values
        elif isinstance(obj, st.nn.Module) or type(obj).__module__.startswith('snowllm.'):
            for key, value in vars(obj).items():
                updated = replace(value)
                if updated is not value:
                    setattr(obj, key, updated)
        return memo[id(obj)]
    try:
        replace(model)
        # Pointer tables may refer to weights in a different branch of the model.
        for obj in memo.values():
            if hasattr(type(obj), 'refresh_weight_pointers'):
                getattr(obj, 'refresh_weight_pointers')()
        st.cuda.synchronize()
    finally:
        memo.clear()
        moved.clear()


def host_budget(model: PlacedModel) -> int:
    have = model.device_map.host_bytes
    reserve = getattr(model, '_placement_host_reserve', 0)
    pageable = getattr(model, '_placement_pageable', 0)
    return have + max(0, auto_budget(minimum=reserve, pageable=pageable) - reserve)


@dataclasses.dataclass
class LoadPlacement:
    host: int = 0
    host_limit: int = 0
    max_host: int | None = None
    disk: int = 0
    experts: bool = False
    layouts: dict = dataclasses.field(default_factory=dict, repr=False)
    weight_plans: dict = dataclasses.field(default_factory=dict, repr=False)
    weights_started: bool = False

    def next_target(self, model: PlacedModel | None, kv: dict, required: int) -> tuple[str, int] | None:
        initial = self.host
        if model is not None:
            store = getattr(model, 'moe_offload_plan', None)
            self.disk = store.disk_saved_bytes if store else 0
            self.experts = bool(getattr(model, 'config', {}).get('num_experts_per_tok'))
            if not self.disk and kv.get('host_offload_allowed') and getattr(model, '_automatic_placement', False):
                initial = model._initial_host_bytes
                self.host = model.device_map.host_bytes
                self.host_limit = host_budget(model)
        # A disk plan has already exhausted the initial host placement.
        if not self.disk and kv.get('host_offload_allowed'):
            from .. import device_alloc
            # Moved weights can still occupy their original segments until we reload.
            base = initial if device_alloc.routing() else self.host
            target = min(max(self.host, base + required), self.host_limit)
            if self.max_host is not None:
                target = min(target, self.max_host)
            if kv.get('minimum_host_savings', 0) <= initial < target:
                return 'host', target
        target = self.disk + required
        if (self.experts and kv.get('minimum_disk_savings', 0) <= self.disk
                and target <= (kv.get('max_disk_bytes') or 0)):
            return 'disk', target


def ensure_room(model: PlacedModel, shortage: int, *, budget: int | None = None) -> bool:
    if shortage <= 0 or not getattr(model, '_automatic_placement', False):
        return False
    current = model.device_map
    budget = host_budget(model) if budget is None else budget
    sizes, by = getattr(model, '_placement_eligibility', (current.sizes, current.per_layer))
    from ..ops._common import _host_buffer_size
    have, limit = current.host_bytes, budget
    while True:
        revised = plan(sizes, limit, have + shortage, by, previous=current,
                       frozen=getattr(model, '_placement_frozen_groups', ()))
        revised = dataclasses.replace(revised, sizes=current.sizes, per_layer=current.per_layer)
        check_budget(revised, budget)
        if revised.host_bytes <= have:
            return False
        sources = _move_sources(model._placement_allocations, revised)
        # GPU savings exclude the per-storage padding charged to the host.
        cost = sum(_host_buffer_size(t.nbytes) for t in sources.values())
        if cost <= budget - have:
            break
        limit = min(limit, revised.host_bytes) - 1
        if limit <= have:
            return False
    _move_weights(model, sources)
    del sources
    model.device_map = revised
    from .. import device_alloc, term
    # Replacing the active pool strands freed weight blocks in segments with live neighbors.
    if not device_alloc.routing():
        device_alloc.trim()
    print(f'{term.stamp()} measured placement adjustment: {revised.describe()}', flush=True)
    return True


@contextlib.contextmanager
def place(dmap: "DeviceMap | None", group: str,
          layer: int | None = None) -> "Iterator[None]":
    global _scope
    previous_scope, _scope = _scope, (group, layer)
    # Scope still identifies the allocation. The storage plan owns the device,
    # even when an individual layer omitted its device_map.
    from ..ops._common import _weight_provider
    host = _weight_provider.get() is None and dmap is not None and dmap.on_host(group, layer)
    dry = ops.drying()
    previous = None if dry is None else dry.placement
    if dry is not None:
        dry.placement = (group, layer)
    try:
        if host and dry is None:
            from ..ops._common import mapped_weights
            with mapped_weights():
                yield
        else:
            with contextlib.nullcontext() if dmap is None else ops.host_memory(host):
                yield
    finally:
        _scope = previous_scope
        if dry is not None:
            dry.placement = previous


def measure_weights(build: "Callable[[DeviceMap], object]"
                    ) -> tuple[int, dict[str, int], dict[str, dict[int, int]]]:
    print('[planner] measuring model weights', flush=True)
    with ops.dry_load() as dry:
        model = build(DeviceMap(frozenset(GROUPS), {}))
        measured = weight_sizes(dry.device + dry.host, dry.placed_bytes())
    del model
    return measured


def weight_sizes(total: int, placed: dict[tuple[str, int | None], int]) -> tuple[int, dict[str, int], LayerSizes]:
    sizes = dict.fromkeys(GROUPS, 0)
    by = {g: {} for g in LAYERED}
    for (group, layer), nbytes in placed.items():
        sizes[group] += nbytes
        if group in by and layer is not None:
            by[group][layer] = by[group].get(layer, 0) + nbytes
    return total, sizes, by


def cost_of(group: str, nbytes: int) -> float:
    group = PROJECTIONS.get(group, group)
    gib = nbytes / GIB
    if gib <= 0:
        return 0.0
    pts = COST[group]
    x0 = y0 = 0.0
    for x1, y1 in pts:
        if gib <= x1:
            return y0 + (y1 - y0) * (gib - x0) / (x1 - x0)
        x0, y0 = x1, y1
    px, py = (pts[-2] if len(pts) > 1 else (0.0, 0.0))
    return y0 + (y0 - py) * (gib - x0) / (x0 - px)


def auto_budget(*, minimum: int = 0, pageable: int = 0) -> int:
    from ..capacity import host_room
    return host_room(ops.host_pinned_bytes(), minimum=minimum, pageable=pageable)


@dataclasses.dataclass(frozen=True)
class DeviceMap:
    host: frozenset[str]
    sizes: dict[str, int]
    layers: dict[str, frozenset[int]] = dataclasses.field(default_factory=dict)
    per_layer: dict[str, dict[int, int]] = dataclasses.field(default_factory=dict)
    short: int = 0
    total_bytes: int | None = None
    disk_savings: int = 0
    disk_layers: frozenset[int] | None = None

    def on_disk(self, layer: int) -> bool:
        return self.disk_layers is None or layer in self.disk_layers

    def on_host(self, group: str, layer: int | None = None) -> bool:
        selected = group if group in self.host else PROJECTIONS.get(group, group)
        if selected not in self.host:
            return False
        pick = self.layers.get(selected)
        return pick is None or layer is None or layer in pick

    def group_host_bytes(self, group: str) -> int:
        if not self.on_host(group):
            return 0
        by = self.per_layer.get(group, {})
        if not by:
            return self.sizes.get(group, 0)
        return sum(n for i, n in by.items() if self.on_host(group, i))

    @property
    def host_bytes(self) -> int:
        return sum(self.group_host_bytes(g) for g in GROUPS)

    @property
    def device_bytes(self) -> int:
        total = sum(self.sizes.values()) if self.total_bytes is None else self.total_bytes
        return total - self.host_bytes - self.disk_savings

    @property
    def slowdown(self) -> float:
        return 1.0 + sum(cost_of(parent, sum(self.group_host_bytes(g) for g in GROUPS
            if PROJECTIONS.get(g, g) == parent)) for parent in COST) / 100.0

    def _row(self, g: str) -> str:
        pick = self.layers.get(g if g in self.host else PROJECTIONS.get(g, g))
        n = f" x{len(pick)}" if pick is not None else ""
        return f"{g}{n} {self.group_host_bytes(g) / GIB:.2f} GiB"

    def describe(self) -> str:
        if not self.host:
            return "device map: no model weights in host memory"
        rows = ", ".join(self._row(g) for g in GROUPS if self.group_host_bytes(g))
        out = (f"device map: {rows} in pinned host memory, freeing "
               f"{self.host_bytes / GIB:.2f} GiB of carve-out for "
               f"{(self.slowdown - 1) * 100:.1f}% a step")
        if self.short:
            out += (f" -- {self.short / GIB:.2f} GiB short of the estimate, which is deliberately "
                    f"pessimistic; the runner will say so if the context really does not fit")
        return out


def take(g: str, sizes: dict[str, int], per_layer: dict[str, dict[int, int]], room: int,
         need: int) -> tuple[frozenset[int] | None, int]:
    whole = sizes.get(g, 0)
    if whole <= 0 or room <= 0:
        return None, 0
    if whole <= room and whole <= need:
        return None, whole
    by = per_layer.get(g) or {}
    if not by:
        return (None, whole) if whole <= room else (None, 0)
    pick, took = [], 0
    for i in sorted(by, key=lambda i: (-by[i], i)):
        if took >= need:
            break
        if took + by[i] > room:
            continue
        pick.append(i)
        took += by[i]
    if took != need and need <= room:
        # Refine successful greedy picks too, without worsening the fallback at the search limit.
        sums = {0: ()}
        best = (took, tuple(pick)) if took >= need else None
        for i in sorted(by, key=lambda i: (-by[i], i)):
            more = {}
            for total, chosen in sums.items():
                value = total + by[i]
                if value > room or (best is not None and value >= best[0]):
                    continue
                if value >= need:
                    best = value, chosen + (i,)
                elif value not in sums and value not in more:
                    more[value] = chosen + (i,)
            sums.update(more)
            # Bound planning work for checkpoints with many distinct layer sizes.
            if len(sums) > 65536:
                break
        if best is not None:
            took, pick = best
    return frozenset(pick), took


def plan(sizes: dict[str, int], budget: int, need: int = 0,
         per_layer: dict[str, dict[int, int]] | None = None, *,
         previous: DeviceMap | None = None, frozen: Collection[str] = ()) -> DeviceMap:
    per_layer = per_layer or {}
    host, layers, used = set(), {}, 0
    available, remaining = {}, {}
    family_bytes = dict.fromkeys(COST, 0)
    for g in GROUPS:
        by = per_layer.get(g, {})
        picked = frozenset(i for i in by if previous is not None and previous.on_host(g, i))
        placed = (sum(by[i] for i in picked) if by else
                  sizes.get(g, 0) if previous is not None and previous.on_host(g) else 0)
        if placed:
            host.add(g)
            if by:
                layers[g] = picked
        family_bytes[PROJECTIONS.get(g, g)] += placed
        used += placed
        available[g] = sizes.get(g, 0) - placed
        remaining[g] = {i: n for i, n in by.items() if i not in picked}
    pool = [g for g in GROUPS if available[g] and g not in frozen]
    while used < need and pool:
        bids: list[tuple[float, int, str, frozenset[int] | None]] = []
        for g in pool:
            pick, took = take(g, available, remaining, budget - used, need - used)
            if took:
                already = family_bytes[PROJECTIONS.get(g, g)]
                bids.append((cost_of(g, already+took)-cost_of(g, already), took, g, pick))
        if not bids:
            break
        enough = [b for b in bids if b[1] >= need - used]
        cost, took, g, pick = min(enough) if enough else min(bids, key=lambda b: b[0] / b[1])
        host.add(g)
        if remaining[g]:
            picked = frozenset(remaining[g]) if pick is None else pick
            layers[g] = layers.get(g, frozenset()) | picked
        used += took
        family_bytes[PROJECTIONS.get(g, g)] += took
        pool.remove(g)
    return DeviceMap(frozenset(host), dict(sizes), layers, per_layer, max(0, need - used),
                     previous.total_bytes if previous is not None else None,
                     previous.disk_savings if previous is not None else 0)


def plan_moe(sizes: dict[str, int], budget: int, need: int, per_layer: LayerSizes) -> DeviceMap:
    folded = dict(sizes)
    by = dict(per_layer)
    by['experts'] = _layer_sizes('experts', per_layer)
    folded['experts'] = sum(by['experts'].values())
    for group, parent in PROJECTIONS.items():
        if parent == 'experts':
            folded[group], by[group] = 0, {}
    result = plan(folded, budget, need, by)
    return dataclasses.replace(result, sizes=dict(sizes), per_layer=per_layer)


def max_host_bytes(dmap: DeviceMap, eligibility: tuple[dict[str, int], LayerSizes] | None = None, *,
                   frozen: Collection[str] = ()) -> int:
    sizes, by = eligibility if eligibility is not None else (dmap.sizes, dmap.per_layer)
    ceiling = sum(sizes.values()) + dmap.host_bytes
    return plan(sizes, ceiling, ceiling, by, previous=dmap, frozen=frozen).host_bytes


def _layer_sizes(group: str, per_layer: LayerSizes) -> dict[int, int]:
    by = dict(per_layer.get(group, {}))
    for part, parent in PROJECTIONS.items():
        if parent == group:
            for layer, size in per_layer.get(part, {}).items():
                by[layer] = by.get(layer, 0) + size
    return by


def fits_in(group: str, per_layer: dict[str, dict[int, int]], budget: int) -> int:
    by = per_layer.get(group) or {}
    n = took = 0
    for i in sorted(by, key=lambda i: (-by[i], i)):
        if took + by[i] > budget:
            break
        took += by[i]
        n += 1
    return n


def check_budget(dmap: DeviceMap, budget: int) -> DeviceMap:
    want = dmap.host_bytes
    if want <= budget:
        return dmap
    named = [g for g in GROUPS if dmap.group_host_bytes(g)]
    hint = ""
    if len(named) == 1 and dmap.per_layer.get(named[0]):
        n = fits_in(named[0], dmap.per_layer, budget)
        if n:
            hint = f"`{named[0]}:{n}` is what fits, or "
    raise SnowLLMError(
        f"--device-map asks to pin {want / GIB:.2f} GiB of host memory and only "
        f"{budget / GIB:.2f} GiB remains within the host memory budget and available RAM. "
        f"{hint}`auto` sizes itself from what the KV pools and the prefill chunk are short of at "
        f"your --max-model-len.")


def _explicit_map(mapping: WeightMap, sizes: dict[str, int], per_layer: LayerSizes,
                  disk_candidates: Collection[int] | None) -> DeviceMap:
    groups = defaultdict(list)
    for rule in mapping.rules:
        groups[rule.group].append(rule)
    host, layers, disk = set(), {}, set()
    for group, rules in groups.items():
        by = _layer_sizes(group, per_layer)
        assigned = set()
        # Reserve exact IDs first, then satisfy counts in input order, then the group default.
        for rule in sorted(rules, key=lambda r: (r.span is None, r.count is None)):
            available = (set(disk_candidates) if rule.tier == 'disk' and disk_candidates is not None
                         else set(by))
            available -= assigned
            if rule.span:
                start, end = rule.span
                pick = {i for i in available if start <= i <= end}
                if len(pick) != end - start + 1:
                    missing = next(i for i in range(start, end + 1) if i not in pick)
                    raise SnowLLMError(f'--device-map: {group} at layer {missing} is unavailable for {rule.tier}')
            elif rule.count is not None:
                pick = sorted(available, key=lambda i: (-by.get(i, 0), i))[:rule.count]
            else:
                pick = available
            assigned.update(pick)
            if rule.tier == 'disk':
                disk.update(pick)
            elif rule.tier == 'host':
                if pick:
                    host.add(group)
                    layers.setdefault(group, set()).update(pick)
                elif not by and rule.span is None and rule.count is None:
                    host.add(group)
    return DeviceMap(frozenset(host), dict(sizes), {g: frozenset(v) for g, v in layers.items()},
                     per_layer, disk_layers=frozenset(disk))


def parse(spec: str, sizes: dict[str, int], budget: int | None = None, need: int = 0,
          per_layer: dict[str, dict[int, int]] | None = None, *,
          disk_candidates: Collection[int] | None = None) -> DeviceMap:
    spec = (spec or "").strip()
    per_layer = per_layer or {}
    explicit = WeightMap.parse(spec)
    if explicit is not None:
        return _explicit_map(explicit, sizes, per_layer, disk_candidates)
    if not spec or spec in ("off", "none", "device"):
        return DeviceMap(frozenset(), dict(sizes), {}, per_layer)
    if spec in ("auto", "all"):
        budget = auto_budget() if budget is None else budget
        if spec == "auto":
            return plan(sizes, budget, need, per_layer)
        return dataclasses.replace(plan(sizes, budget, budget, per_layer), short=0)
    host, layers = [], {}
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        g, _, n = part.partition(":")
        g = g.strip()
        if g not in GROUPS:
            raise SnowLLMError(
                f"--device-map names {g}, which is not a weight group. The groups are "
                f"{', '.join(GROUPS)}, or one of auto / all / off.")
        host.append(g)
        if not n:
            continue
        if not n.strip().isdigit():
            raise SnowLLMError(f"--device-map {part}: the count after ':' must be a number of "
                               f"layers, so that {g} moves a layer at a time")
        by = _layer_sizes(g, per_layer)
        if g not in LAYERED or not by:
            raise SnowLLMError(f"--device-map {part}: {g} is not split by layer, so it moves "
                               f"whole or not at all")
        layers[g] = frozenset(sorted(by, key=lambda i: (-by[i], i))[:int(n)])
    return DeviceMap(frozenset(host), dict(sizes), layers, per_layer)
