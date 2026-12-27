# SPDX-License-Identifier: Apache-2.0
from bisect import bisect_right
from functools import cache
from itertools import pairwise

from ..memory_plan import Buffer, _align, allocate
from ._core import PlanError


@cache
def _backend():
    try:
        import minimalloc
    except ModuleNotFoundError as exc:
        if exc.name != "minimalloc":
            raise
        return None
    return minimalloc


_LIMIT = (1 << 63) - 1


def lifetimes(records):
    spans = {}
    previous = -1
    for row in records:
        try:
            t, tid, size, align = row
        except (TypeError, ValueError) as exc:
            raise PlanError("expected a (t, tid, size, align) record") from exc
        if (not all(type(n) is int for n in (t, tid, size, align)) or t < previous or t < 0
                or t >= _LIMIT or not 0 <= tid <= _LIMIT or not 0 <= size <= _LIMIT
                or not 0 < align <= _LIMIT or align & (align - 1)):
            raise PlanError("invalid (t, tid, size, align) trace")
        first, _, cap, alignment = spans.get(tid, (t, t, size, align))
        spans[tid] = (first, t, max(cap, size), max(alignment, align))
        previous = t
    return spans


def _solve(mm, buffers, *, joint=False, after=0, alignment=1) -> tuple[dict[int, int], int, int] | None:
    real = [b for b in buffers if b.size]
    if not real:
        return {b.key: 0 for b in buffers}, 0, 0
    # Give each exit its own tick so post-stage scratch never conflicts with the last op.
    stride = 2 if joint else 1
    high = sum(b.size + b.alignment - 1 for b in real)
    if high > _LIMIT or any(b.last + 1 > _LIMIT // stride or
                            (b.last + 1 - b.first) * b.size > _LIMIT // stride for b in real):
        if joint:
            return None
        raise PlanError("trace exceeds MiniMalloc's signed 64-bit range")
    entries = []
    for b in real:
        stop = b.last * stride + (stride if b.retained else 1)
        entries.append(mm.Buffer(str(b.key), mm.Lifespan(b.first * stride, stop), b.size, b.alignment))
    problem = mm.Problem(entries, high)
    unit = min(b.alignment for b in real)
    padding = [-b.size % unit for b in real]
    padded = [b.size + p for b, p in zip(real, padding)]
    problem.capacity = max(sum(padded[i] for i in active) - max(padding[i] for i in active)
                           for active in mm.sweep(problem).sections if active)
    if joint:
        # Retained buffers ending at the same tick must fit together below the aligned tail.
        ends = {}
        for b in real:
            if b.retained:
                ends[b.last] = ends.get(b.last, 0) + _align(b.size, min(unit, alignment))
        if ends:
            capacity = max(problem.capacity, _align(max(ends.values()), alignment) + after)
            if capacity > _LIMIT:
                return None
            limit = (capacity - after) // alignment * alignment
            if limit < capacity:
                # Pin each path's post-stage region at the top of the candidate capacity.
                entries.extend(mm.Buffer(f"post:{t}", mm.Lifespan(2*t + 1, 2*t + 2), capacity - limit,
                                         alignment, offset=limit) for t in ends)
            problem = mm.Problem(entries, capacity)
    params = mm.SolverParams()
    # Bound startup search for large model traces. Never install an unchecked placement.
    params.timeout = 0.1
    solution = mm.Solver(params).solve(problem)
    if solution is None and not joint and high <= _LIMIT // 2:
        problem.capacity = high
        params.minimize_capacity = True
        solution = mm.Solver(params).solve(problem)
    if solution is None:
        return None
    if mm.validate(problem, solution) != mm.ValidationResult.GOOD:
        raise PlanError("MiniMalloc returned an invalid placement")
    offsets = {b.key: 0 for b in buffers if not b.size}
    offsets.update((b.key, off) for b, off in zip(real, solution.offsets[:len(real)], strict=True))
    height = max(offsets[b.key] + b.size for b in real)
    tail = max((offsets[b.key] + b.size for b in real if b.retained), default=0)
    return offsets, height, tail


def _place(mm, buffers, after, alignment):
    candidate = _solve(mm, buffers) if mm is not None else None
    if candidate is not None:
        _, high, tail = candidate
        if not after or _align(tail, alignment) + after <= high:
            return (*candidate, "minimalloc", "validated")
    # A post-stage allocation must start above every retained result, not just avoid overlaps.
    fallback = allocate(buffers, after=after, after_alignment=alignment)
    if candidate is not None:
        def score(layout):
            _, high, tail = layout
            return max(high, _align(tail, alignment) + after), high, tail
        if score(candidate) <= score(fallback):
            return (*candidate, "minimalloc", "validated")
        return (*fallback, "interval", "smaller retained output and post-stage footprint")
    return (*fallback, "interval", "minimalloc unavailable" if mm is None else "no solution within search budget")


def _paths(buffers, stops):
    if any(type(stop) is not int or stop < prev for prev, stop in pairwise((0, *stops))):
        raise PlanError("path stops must be nondecreasing exclusive tensor IDs")
    paths = [[] for _ in stops]
    for b in buffers:
        if b.key >= stops[-1]:
            raise PlanError("path stops do not cover all tensor IDs")
        paths[bisect_right(stops, b.key)].append(b)
    last = -1
    for path in paths:
        if path:
            if path[0].first <= last:
                raise PlanError("mutually exclusive paths must have disjoint time ranges")
            last = max(b.last for b in path)
            yield path


def place(records, *, retained=(), after=0, alignment=1, stops=()) -> tuple[dict[int, int], int, int, str, str]:
    if type(after) is not int or after < 0:
        raise PlanError("post-stage size must be a nonnegative integer")
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise PlanError("post-stage alignment must be a positive power of two")
    spans = lifetimes(records)
    buffers = [Buffer(i, size, start, end, align, i in retained)
               for i, (start, end, size, align) in spans.items()]
    mm = _backend()
    stops = tuple(stops)
    paths = list(_paths(buffers, stops)) if stops else []
    if len(paths) < 2:
        return _place(mm, buffers, after, alignment)
    if mm is not None:
        candidate = _solve(mm, buffers, joint=True, after=after, alignment=alignment)
        if candidate is not None:
            return (*candidate, "minimalloc", "validated at joint lower bound")
    # Independent paths may need different heuristics to reach their previous capacities.
    offsets, high, tail, solvers = {}, 0, 0, set()
    for path in paths:
        placed, height, live, solver, _ = _place(mm, path, after, alignment)
        offsets.update(placed)
        high, tail = max(high, height), max(tail, live)
        solvers.add(solver)
    return offsets, high, tail, "+".join(sorted(solvers)), "placed independent paths"


def pack(records):
    offsets, high, *_ = place(records)
    return offsets, high
