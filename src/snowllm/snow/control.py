# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

from snowllm import tensor as st

from ._core import PlanError, _active
from .dim import DynInt, Flag, _ranges, _UnknownFlag, bounds, join_dim, split
from .storage import active_arena

PREFILL = "prefill"
DECODE = "decode"


@dataclass
class Block:
    start: int
    stop: int = 0
    events: list = field(default_factory=list)


@dataclass
class Branch:
    site: str | None
    start: int
    yes: Block | None
    no: Block | None
    stop: int


@dataclass
class Constant:
    site: str | None
    start: int
    value: object


@dataclass
class Chunks:
    start: int
    rows: int
    width: int
    body: Block
    site: None = None


class Capture:
    tracing = symbolic = True

    def __init__(self, trace, rows):
        self.trace = trace
        self.rows = DynInt(1, rows) if rows else None
        self.block = Block(len(trace.owned))

    @contextmanager
    def scope(self):
        token = _active.set(self)
        try:
            yield self
            self.block.stop = len(self.trace.owned)
            self.trace.control = self.block
        finally:
            _active.reset(token)

    def constant(self, value, site):
        self.block.events.append(Constant(site, len(self.trace.owned), value))
        return value

    def arm(self, fn, env):
        if env is None:
            return None, None
        outer, self.block = self.block, Block(len(self.trace.owned))
        token = _ranges.set(env)
        try:
            value = fn()
            self.block.stop = len(self.trace.owned)
            return self.block, value
        finally:
            _ranges.reset(token)
            self.block = outer

    def branch(self, condition, yes, no, site):
        left, right = split(condition)
        start = len(self.trace.owned)
        a, x = self.arm(yes, left)
        b, y = self.arm(no, right)
        self.block.events.append(Branch(site, start, a, b, len(self.trace.owned)))
        if a is None or b is None:
            if a is b:
                raise PlanError(f"no feasible branch at {site}")
            return x if a is not None else y
        return self.merge(x, y, left, right)

    def chunks(self, total, width, fn):
        start = len(self.trace.owned)
        body, _ = self.arm(lambda: fn(slice(0, width)), _ranges.get())
        self.block.events.append(Chunks(start, total, width, body))

    def merge(self, x, y, left, right):
        if x is None or y is None:
            return y if x is None else x
        if x is y:
            return x
        if isinstance(x, st.Tensor) and isinstance(y, st.Tensor):
            if x.dtype != y.dtype or x.ndim != y.ndim:
                raise PlanError("branch tensors need matching ranks and dtypes")
            if x.is_cpu != y.is_cpu:
                raise PlanError("branch tensors need matching devices")
            shape = tuple(max(a, b) for a, b in zip(x.shape, y.shape))
            # Both input storages must survive until the last use of this joined view.
            out = st.empty(shape, dtype=x.dtype, device="meta_cpu" if x.is_cpu else "meta")
            self.trace.join(out, x, y)
            return out
        if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
            return tuple(self.merge(a, b, left, right) for a, b in zip(x, y))
        if all(type(i) is int or isinstance(i, DynInt) for i in (x, y)):
            return join_dim(x, y, left, right)
        raise PlanError("incompatible dynamic branch results")


class Playback:
    def __init__(self, planner, block):
        self.planner, self.block, self.pc = planner, block, 0

    def next(self, kind, site):
        if self.pc == len(self.block.events):
            raise PlanError(f"unexpected Snow control flow at {site}")
        event = self.block.events[self.pc]
        if not isinstance(event, kind) or event.site != site or event.start != self.planner.seq:
            raise PlanError(f"expected {event.site} at allocation {event.start}, got {site} at {self.planner.seq}")
        self.pc += 1
        return event

    def constant(self, value, site):
        expected = self.next(Constant, site).value
        if type(expected) is not type(value) or expected != value:
            raise PlanError(f"snow.static changed at {site} from {expected!r} to {value!r}")
        return expected

    def check_allocation(self, index):
        end = self.block.events[self.pc].start if self.pc < len(self.block.events) else self.block.stop
        if index >= end:
            raise PlanError(f"allocation {index} crosses a Snow branch boundary")

    def finish(self):
        if self.pc != len(self.block.events) or self.planner.seq != self.block.stop:
            raise PlanError(f"Snow path ended at allocation {self.planner.seq}, expected {self.block.stop}")

    def branch(self, condition, yes, no, site):
        branch = self.next(Branch, site)
        block, fn = (branch.yes, yes) if condition else (branch.no, no)
        if block is None:
            raise PlanError(f"unplanned Snow branch at {site}")
        result = self.run(block, fn)
        self.planner.seq = branch.stop
        return result

    def chunks(self, total, width, fn):
        loop = self.next(Chunks, None)
        if total > loop.rows or width > loop.width:
            raise PlanError("chunk shape exceeds the planned range")
        for start in range(0, total, width):
            self.run(loop.body, partial(fn, slice(start, min(total, start + width))))

    def run(self, block, fn):
        outer = self.block, self.pc
        self.block, self.pc = block, 0
        self.planner.seq = block.start
        try:
            result = fn()
            self.finish()
            return result
        finally:
            self.block, self.pc = outer


def _state():
    state = _active.get()
    if state is not None:
        return state
    arena = active_arena()
    return arena.planner.playback if arena is not None else None


def rows(value):
    state = _active.get()
    if state is None or state.rows is None:
        return value
    if value != state.rows.upper and value != state.rows._b:
        raise PlanError("snow.rows must refer to the leading row count of this activation plan")
    return state.rows


def dynamic(predicate, /):
    raise PlanError("use if snow.dynamic(...) inside @snow.plan or @snow.rewrite")


def _constant(value, site):
    if type(value) not in (bool, int, str, type(None)):
        raise PlanError("snow.static requires a fixed host scalar")
    state = _state()
    return value if state is None else state.constant(value, site)


def static(value, /):
    return _constant(value, None)


def _dynamic(test, yes, no, site):
    state = _state()
    try:
        flag = test()
    except _UnknownFlag:
        if _active.get() is None:
            raise
        flag = Flag()
    if _active.get() is None and type(flag) not in (bool, int):
        raise PlanError("expected a host condition")
    if state is None:
        return yes() if flag else no()
    return state.branch(flag, yes, no, site)


def cond(predicate, yes, no, /, *args, **kwargs):
    return _dynamic(lambda: predicate, partial(yes, *args, **kwargs),
                    partial(no, *args, **kwargs), None)


def when(predicate, fn, /, *args, **kwargs):
    return cond(predicate, fn, lambda *a, **kw: None, *args, **kwargs)


def repeat(count, fn, /, *args, limit, **kwargs):
    lo, hi = bounds(count)
    if not 0 <= lo <= hi <= limit:
        raise PlanError("loop count exceeds its declared limit")
    for i in range(limit):
        when(i < count, fn, i, *args, **kwargs)


def for_chunks(total, width, fn):
    # Each iteration writes into a preallocated destination. Scratch cannot escape the frame.
    if not 0 < width <= total:
        raise PlanError("expected a positive chunk width within the row count")
    state, arena = _state(), active_arena()
    def body(chunk):
        if arena is None:
            return fn(chunk)
        with arena.frame():
            if fn(chunk) is not None:
                raise PlanError("chunk bodies must write into the caller's output")
    if state is not None:
        return state.chunks(total, width, body)
    for start in range(0, total, width):
        body(slice(start, min(total, start + width)))


def plan(*, stage):
    from .syntax import rewrite
    def decorate(fn):
        result = rewrite(fn)
        result.__snow_stage__ = stage
        return result
    return decorate


conf = cond
dyn_if = dynamic
constexpr = static
