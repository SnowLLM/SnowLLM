# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import contextlib
import copy
import itertools
import operator
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..checkpoint.reader import FileReader

from snowllm import tensor as st

from ..snow import storage
from ..snow.control import Capture
from .._capi import SnowLLMError
from ._common import dry_alloc
from .trace import Planner, PlanMismatch, dummy_run, own, pack, planning, tracing

_reports = itertools.count()


class Arena:
    vision_reader: "FileReader | None"
    ALIGN = 512

    def __init__(self) -> None:
        self.buf = None
        self.at = 0
        self.high = 0
        self.tail_high = 0
        self.planner = Planner()
        self.shared_workspace = None
        self.operators = set()
        self.required_bytes = 0

    def reset(self) -> None:
        self.at = 0

    def activate(self):
        from .allocation import activate
        return activate(self)

    def execute(self, key, rows, fn, *, admit=None, lifetimes='uses'):
        def walk():
            self.planner.begin(key)
            self.reset()
            try:
                with self.activate():
                    return fn()
            finally:
                self.end_plan()
        self.plan(key,rows,walk,lifetimes=lifetimes)
        if admit is not None:
            admit(self.planner.high)
        self.freeze(self.planner.high)
        self.planner.buf = self.buf
        return walk()

    def _placed(self, n, dtype, sig, shape):
        width = dtype.itemsize
        buf = self.planner.buf
        off = self.planner.take_offset(n * width, sig)
        # A shared arena may be a slice of a larger allocation. Check the slice before using its storage.
        if buf.dtype != st.uint8 or buf.stride() != (1,) or off < 0 or off + n * width > buf.shape[0]:
            raise PlanMismatch('activation placement exceeds the contiguous workspace')
        start = buf.storage_offset() + off
        if start % width:
            raise PlanMismatch(f'activation placement at byte {start} is misaligned for {dtype}')
        strides = (1,) if len(shape) == 1 else st.core._dense(shape)
        out = st.Tensor(buf.untyped_storage(), shape, strides, dtype, start // width)
        return own(out, "plan", sig)

    def flat(self, n: int, dtype: st.dtype, sig: tuple = (), *, name: str | None = None) -> st.Tensor:
        n = operator.index(n)
        if n < 0:
            raise ValueError(f"negative allocation size {n}")
        if self.planner.active is not None:
            return self._placed(n, dtype, sig, (n,))
        nbytes = n * dtype.itemsize
        off, self.at = self.at, self.at + -(-nbytes // self.ALIGN) * self.ALIGN
        self.high = max(self.high, self.at)
        if self.buf is None or planning():
            out = own(storage.device_empty((n,), dtype), name or f"arena@{off}", sig)
            trace = tracing()
            if trace is not None and dtype==st.uint8 and not sig:
                for tag in trace._tags(out):
                    trace.metadata[tag]['kind'] = 'workspace'
            return out
        if self.at > self.buf.numel():
            raise SnowLLMError(
                f"the activation arena holds {self.buf.numel() >> 20} MiB and this walk wants "
                f"{self.at >> 20}. It is sized at startup by walking one full prefill chunk, so a "
                f"walk wider than that chunk is the only way here -- check max_num_batched_tokens "
                f"against the rows this forward was handed")
        return own(self.buf[off:off + nbytes].view(dtype), f"arena@{off}", sig)

    def new(self, *shape: int, dtype: st.dtype = st.bfloat16, name: str | None = None) -> st.Tensor:
        shape = tuple(operator.index(storage.materialize(s)) for s in shape)
        n = 1
        for s in shape:
            if s < 0:
                raise ValueError(f"negative dimension in {shape}")
            n *= s
        sig = (dtype, len(shape))
        if self.planner.active is not None:
            return self._placed(n, dtype, sig, shape)
        out = self.flat(n, dtype, sig, name=name).view(shape)
        trace = tracing()
        if trace is not None:
            for tag in trace._tags(out):
                trace.metadata[tag]['shape'] = list(shape)
        return out

    def like(self, t: st.Tensor, dtype: st.dtype | None = None) -> st.Tensor:
        return self.new(*t.shape, dtype=dtype or t.dtype)

    def workspace(self, n: int, name: str = 'workspace') -> st.Tensor:
        n = storage.materialize(n)
        out = self.flat(n,st.uint8,name=name)
        trace = tracing()
        if trace is not None:
            for tag in trace._tags(out):
                trace.metadata[tag]['kind'] = 'workspace'
        return out

    def copy(self, t: st.Tensor, dtype: st.dtype | None = None) -> st.Tensor:
        from .metadata import copy_tensor
        out = self.like(t, dtype)
        copy_tensor(out, t)
        return out

    def dense(self, t: st.Tensor, dtype: st.dtype | None = None) -> st.Tensor:
        if t.is_contiguous() and (dtype is None or t.dtype == dtype):
            return t
        return self.copy(t, dtype)

    @contextlib.contextmanager
    def frame(self) -> Iterator[None]:
        at, t = self.at, tracing()
        mark = None if t is None else t.mark()
        try:
            yield
        finally:
            self.at = at
            if t is not None:
                t.release(mark)

    @contextlib.contextmanager
    def operation(self, name: str, *, reads=(), writes=(), workspace: int = 0, stream=0):
        if workspace < 0:
            raise ValueError('workspace size must be nonnegative')
        trace = tracing()
        if st.cuda.is_initialized():
            physical = st.cuda.current_stream().cuda_stream
            if trace is not None:
                trace.check_stream(physical)
            else:
                self.planner.check_stream(physical)
        scope = (trace.operation(name,reads=reads,writes=writes,stream=stream)
                 if trace is not None else contextlib.nullcontext())
        # Outputs are allocated before this scope; its new allocations are operator scratch.
        with self.frame(), scope:
            scratch = self.flat(workspace,st.uint8,name=f'workspace:{name}') if workspace else None
            if trace is not None and scratch is not None:
                for tag in trace._tags(scratch):
                    trace.metadata[tag]['kind'] = 'workspace'
            yield scratch

    def retain(self, value) -> None:
        trace = tracing()
        if trace is not None:
            trace.retain(value)

    def end_plan(self) -> None:
        self.at = max(self.at, self.planner.end())

    def plan(self, key: tuple, rows: int, walk: Callable[[], object], after: int = 0,
             *, lifetimes: str = 'references') -> bool:
        """Trace a wider walk and install it if it fits the frozen arena."""
        planner = self.planner
        have = planner.plans.get(key)
        if have is not None and have.lifetimes != lifetimes:
            raise SnowLLMError('changing lifetime mode requires rebuilding the activation arena and graphs')
        if rows <= 0 or (have is not None and rows <= have.rows and have.lifetimes == lifetimes):
            return False
        trace, held = self.trace(walk, lifetimes=lifetimes, rows=rows)
        plan = pack(trace, rows, after=after)
        del held
        if planner.buf is not None and max(plan.high, plan.live_high + after) > planner.buf.numel():
            planner.plans.pop(key, None)
            return False
        planner.install(key, plan)
        self.tail_high = max(self.tail_high,plan.live_high,
                             self.at if lifetimes=='references' else 0)
        self._report(plan)
        return True

    def plan_paths(self, paths, *, after=0):
        trace, _ = self.trace(paths=paths)
        self.operators.update(trace.calls)
        if trace.paths:
            rows = max(path.rows for path in trace.paths)
            plan = pack(trace, rows, after=max(after, trace.post_bytes))
            if self.planner.buf is not None and max(plan.high, plan.live_high + plan.after) > self.planner.buf.numel():
                raise SnowLLMError('workspace paths exceed the frozen activation arena')
            self.planner.plans.update(plan.entries())
            self.tail_high = max(self.tail_high, plan.live_high)
            self._report(plan)
        if trace.post_bytes:
            self.high = max(self.high, self.tail_high + trace.post_bytes)

    @staticmethod
    def _report(plan):
        import os
        destination = os.environ.get('SNOWLLM_MEMORY_TRACE')
        if destination:
            from pathlib import Path
            folder = Path(destination)
            folder.mkdir(parents=True,exist_ok=True)
            plan.write_report(folder/f'{os.getpid()}-{next(_reports)}-{plan.rows}.json')

    def trace(self, walk=None, *, lifetimes='references', rows=None, paths=None):
        with dummy_run(lifetimes=lifetimes) as trace, dry_alloc():
            if paths is None:
                return trace, self._capture(trace, walk, rows)
            for path in paths:
                if tracing() is not trace:
                    raise SnowLLMError('an activation probe cannot span a nested dry run')
                if path.retain_inputs:
                    self._measure_post(trace, path.run)
                    continue
                self.reset()
                trace.lifetimes = path.lifetimes
                held = self._capture(trace, path.run, path.rows)
                trace.close_path(path.key, path.rows)
                if path.lifetimes == 'references':
                    self.tail_high = max(self.tail_high, self.at)
                del held
                trace.lifetimes = lifetimes
            return trace, None

    def _capture(self, trace, walk, rows):
        at,high = self.at,self.high
        try:
            with self.activate(), Capture(trace, rows).scope():
                held = walk()
            if trace.lifetimes == 'uses':
                trace.retain(held)
                trace.validate_escapes()
            return held
        finally:
            if trace.lifetimes == 'uses':
                self.at,self.high = at,high

    def _measure_post(self, trace, run):
        # Context writes use linear scratch above the target's retained outputs.
        self.planner.end()
        at, high = self.at, self.high
        self.at = self.high = 0
        trace.linear = True
        try:
            with self.frame():
                run()
            trace.post_bytes = max(trace.post_bytes, self.high)
        finally:
            trace.linear = False
            self.at, self.high = at, high

    def bytes_after(self, extra: int = 0) -> int:
        return max(self.high, self.planner.high, self.tail_high + extra)

    def freeze(self, planned: int = 0, *, validate=None) -> int:
        required = max(self.required_bytes, self.high, planned)
        if self.shared_workspace is not None:
            if storage.drying():
                if self.buf is None or self.buf.is_meta:
                    self.buf = storage.buffer(required)
                return required
            from ..host_alloc import enabled

            def allocate(n):
                if self.buf is not None and not self.buf.is_meta and self.buf.nbytes == n:
                    return self.buf
                # A model's persistent storage cannot own the shared workspace.
                with st.core.device_storage(None):
                    return storage.buffer(n)

            self.shared_workspace.bind(self, required, allocate, validate=validate)
            self.shared_workspace.allocation = 'host' if enabled() else self.shared_workspace.target.upper()
            self.required_bytes = required
            return required
        if self.buf is None:
            self.buf = storage.buffer(required)
        if validate is not None:
            validate(self.buf)
        self.required_bytes = required
        return self.buf.numel()

    def release(self) -> None:
        if self.shared_workspace is not None:
            self.shared_workspace.release(self)
        self.buf = None
        self.at = self.high = self.tail_high = 0
        self.required_bytes = 0
        self.planner = Planner()


class CapacityArena(Arena):
    def __init__(self):
        super().__init__()
        self.capacities = {}
        self.checked = {}
        self.families = {}
        self.probes = self.rebuilds = self.reuses = 0
        self.scratch = None
        self.scratch_bytes = self.workspace_required = 0
        self._admit = None

    def workspace(self, n, name='workspace'):
        # These model walks consume scratch on one stream before requesting the next workspace.
        self.workspace_required = max(self.workspace_required, n)
        slot = super().workspace(0, name)
        if planning() or not n:
            return slot
        if n > self.scratch_bytes:
            if self._admit is not None:
                self._admit(n)
            self.scratch = storage.buffer(n)
            self.scratch_bytes = n
        return self.scratch[:n]

    def prepare(self, key, rows, fn):
        if key in self.checked:
            self.reuses += 1
            return self.checked[key]
        self.probes += 1
        self.planner.active = self.planner.buf = None

        def walk():
            self.reset()
            with self.activate():
                return fn()

        trace, held = self.trace(walk, rows=rows)
        schema = tuple(trace.calls), tuple(sig for _, _, _, sig in trace.owned)
        previous = self.capacities.get(schema)
        ranges = trace.ranges()
        fits = previous is not None and all(
            size <= previous.sizes[tag]
            and previous.ranges[tag][0] <= ranges[tag][0]
            and ranges[tag][1] <= previous.ranges[tag][1]
            for tag, _, size, _ in trace.owned
        )
        if fits:
            plan = previous
            self.reuses += 1
        else:
            if previous is not None:
                retained = previous.retained.union(trace.live())
                trace.owned = [
                    (tag, name, max(size, previous.sizes[tag]), sig)
                    for tag, name, size, sig in trace.owned
                ]
                for tag, (first, last) in ranges.items():
                    old_first, old_last = previous.ranges[tag]
                    trace._range[tag] = [min(first, old_first), max(last, old_last)]
                trace.tick = max(trace.tick, max((b for _, b in previous.ranges.values()), default=0))
                for tag in retained:
                    trace._range[tag][1] = None
            plan = pack(trace, max(rows, previous.rows if previous else 0))
            self.capacities[schema] = plan
            self.rebuilds += 1
        del held
        self.checked[key] = plan
        return plan

    def execute(self, key, rows, fn, *, admit=None, lifetimes='references', family=None, probe=None):
        plan = self.checked.get(key)
        # Only model-declared shape families may bypass a new allocation walk.
        if plan is None and family is not None:
            plan = self.families.get(family)
        if plan is not None:
            try:
                result = self.run(key, plan, fn, admit)
            except PlanMismatch:
                pass
            else:
                if rows > plan.rows:
                    plan = copy.copy(plan)
                    plan.rows = rows
                self.checked[key] = plan
                self.reuses += 1
                return result
        plan = self.prepare(key, rows, probe or fn)
        try:
            result = self.run(key, plan, fn, admit)
        except PlanMismatch:
            self.checked.pop(key, None)
            plan = self.prepare(key, rows, fn)
            result = self.run(key, plan, fn, admit)
        if family is not None:
            self.families[family] = plan
        return result

    def run(self, key, plan, fn, admit):
        required = max(plan.high, self.required_bytes)
        grow = self.buf is None or self.buf.numel() < required
        scratch = self.workspace_required > self.scratch_bytes
        if admit is not None and (grow or scratch):
            admit((required if grow else 0) + (self.workspace_required if scratch else 0))
        if grow:
            self.buf = storage.buffer(required)
            self.required_bytes = required
        if scratch:
            self.scratch = storage.buffer(self.workspace_required)
            self.scratch_bytes = self.workspace_required
        self._admit = admit
        self.planner.plans = {key: plan}
        self.planner.buf = self.buf
        self.planner.begin(key)
        self.reset()
        try:
            with self.activate():
                result = fn()
            if self.planner.seq != len(plan.sizes):
                raise PlanMismatch('the capacity walk changed its allocation count')
            return result
        finally:
            self.end_plan()

    def release(self):
        super().release()
        self.scratch = None
        self.scratch_bytes = self.workspace_required = 0
        self.capacities.clear()
        self.checked.clear()
        self.families.clear()

