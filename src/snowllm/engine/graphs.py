# SPDX-License-Identifier: Apache-2.0
import contextlib
import functools
from contextvars import ContextVar
from collections.abc import Callable
from dataclasses import dataclass

from .. import tensor as st

from .. import ops, term
from .._capi import SnowLLMError
from .._platform import gpu_memory_snapshot, device_memory_snapshot, release_device_cache, retain_device_cache
from .forward_context import Batch
from .host_io import HostArena, SchedulerInputs, copy_message, host_view


GraphInputKey = str | tuple[int | str, str | int]

_expert_capture: ContextVar["ExpertGraph | None"] = ContextVar('expert_capture', default=None)


class ExpertGraph:
    def __init__(self, store):
        self.store = store
        self.steps = []

    def _begin_segment(self):
        self.segment = st.cuda.CUDAGraph()
        self.segment.capture_begin(pool=self.pool, capture_error_mode=self.mode)

    def capture_begin(self, pool, capture_error_mode="global"):
        self.pool, self.mode = pool, capture_error_mode
        self._begin_segment()
        self.token = _expert_capture.set(self)

    def _end_segment(self):
        self.segment.capture_end()
        self.steps.append(self.segment.replay)

    def boundary(self, run):
        # Routing IDs become available on replay, after the preceding GPU segment.
        self._end_segment()
        self.steps.append(run)
        self._begin_segment()

    def capture_end(self):
        try:
            self._end_segment()
        finally:
            _expert_capture.reset(self.token)

    def replay(self):
        execute = getattr(self.store, 'execution', contextlib.nullcontext)
        with execute():
            for run in self.steps:
                run()
            if getattr(self.store, 'graph_native', False):
                st.cuda.current_stream().synchronize()
                self.store.check_graph()


def expert_capture(store):
    graph = _expert_capture.get()
    return graph if graph is not None and graph.store is store else None


@functools.cache
def _capture_stream(stream, device):
    return stream(device=device)


@contextlib.contextmanager
def capture_graph(graph, *, pool=None, preserve_cache=False):
    if not preserve_cache and not retain_device_cache():
        with st.cuda.graph(graph, pool=pool):
            yield
        return
    st.cuda.synchronize()
    with st.cuda.stream(_capture_stream(st.cuda.Stream, st.cuda.current_device())):
        graph.capture_begin(pool=pool)
        try:
            yield
        finally:
            graph.capture_end()


class GraphBudget:
    def __init__(self) -> None:
        self.measured = 0
        self.full = False
        self._used = 0
        self.driver_measured = 0
        self._driver_used = 0
        self._reserved = 0
        self.retained_bytes = 0
        self.driver_bytes = 0

    @staticmethod
    def _snapshot():
        release_device_cache()
        return gpu_memory_snapshot()

    def _in_use(self) -> int:
        return self._snapshot().resident

    def room(self, gpu_util: float, have: int, estimate=None) -> bool:
        from ..host_alloc import enabled
        host = enabled()
        memory = self._snapshot()
        physical = device_memory_snapshot() if host else memory
        self._used = memory.resident
        self._reserved = st.cuda.memory_reserved()
        self._driver_used = physical.resident
        if host:
            from ..capacity import budget
            room = physical.allowance(budget.gpu_limit(physical.total))
            if room < self.driver_measured:
                self.full = True
                print(f'{term.stamp()} graphs stop at {have}: driver needs another '
                      f'{self.driver_measured >> 20} MiB of VRAM.', flush=True)
                return False
        required = self.measured if estimate is None else estimate
        if required <= memory.allowance(int(memory.total * gpu_util)):
            return True
        if not self.full:
            self.full = True
            print(f"{term.stamp()} {term.paint('graphs stop', term.YELLOW)} at {have}: "
                  f"another {required >> 20} MiB would cross "
                  f"the memory ceiling ({gpu_util:.2%}).", flush=True)
        return False

    def charge(self, gpu_util=None):
        from ..host_alloc import enabled
        host = enabled()
        memory = self._snapshot()
        physical = device_memory_snapshot() if host else memory
        # DXGI can lower the budget without any change to the memory held by a graph.
        retained = max(0, memory.resident - self._used)
        driver_growth = physical.resident - self._driver_used
        if gpu_util is not None:
            from ..capacity import budget
            if (memory.allowance(int(memory.total * gpu_util)) < 0 or
                    (host and physical.allowance(budget.gpu_limit(physical.total)) < 0)):
                self.full = True
                return False
        self.measured = max(self.measured, retained)
        self.retained_bytes += retained
        reserved = max(0, st.cuda.memory_reserved() - self._reserved)
        self.driver_bytes += max(0, driver_growth - reserved)
        if host:
            self.driver_measured = max(self.driver_measured, driver_growth)
        return True


class GraphBlockTable:
    def __init__(self, updates):
        self.updates = updates
        self.seen = [-1] * len(updates.rows)

    def copy(self, target, source):
        count = source.shape[0]
        if self.updates.views.get(count) is not source:
            # An external table overwrites the same captured storage used by other graph shapes.
            self.seen[:count] = [-1] * count
            return False
        for row in range(count):
            generation, start, end, extent = self.updates.rows[row]
            seen = self.seen[row]
            if seen == generation:
                continue
            if seen < 0:
                start, end = 0, source.shape[1]
            elif seen + 1 != generation:
                # An intervening batch may have written a longer row than the current one.
                start, end = 0, extent
            if end > start:
                dst, src = target[row, start:end], source[row, start:end]
                if dst.is_cuda and src.is_cuda and not dst.untyped_storage().mapped_host:
                    ops.copy_tensor(dst, src)
                else:
                    copy_message(dst, src)
            self.seen[row] = generation
        return True

    @classmethod
    def bind(cls, graphs, updates):
        storages = {}
        for record in graphs:
            inputs = record.inputs
            target = inputs.tensors.get('block_tables')
            if target is not None and target.ndim == 2:
                key = (target.device, target.untyped_storage().data_ptr())
                storages.setdefault(key, []).append((inputs, target))
        for views in storages.values():
            # Share state only for leading batch rows with the same column layout.
            layouts = {(t.data_ptr(), t.stride(), t.shape[1]) for _, t in views}
            state = cls(updates) if len(layouts) == 1 else None
            for inputs, _ in views:
                inputs.block_table = state


class GraphInputs:
    def __init__(self, tensors, messages=None, *, batch_copies=True):
        self.tensors = tensors
        self.messages = messages
        self.batch_copies = batch_copies
        self.block_table = None
        self.scheduler_table: st.Tensor | None = None
        self.scheduler_fields: tuple[str, ...] = ()

    def accepts_table(self, table: st.Tensor | None) -> bool:
        return self.scheduler_table is None or self.scheduler_table is table

    @staticmethod
    def _same_view(source, target):
        return (source.untyped_storage() is target.untyped_storage()
                and source.storage_offset() == target.storage_offset() and source.stride() == target.stride())

    def accepts_batch(self, batch: Batch) -> bool:
        if not self.accepts_table(batch.block_tables):
            return False
        for name in self.scheduler_fields:
            src, dst = getattr(batch, name), self.tensors[name]
            if src is None or src.dtype != dst.dtype or src.shape != dst.shape or not self._same_view(src, dst):
                return False
        return True

    @staticmethod
    def batch_values(batch, fields) -> dict[GraphInputKey, st.Tensor]:
        return {name: value for name in fields
                if isinstance(value := getattr(batch, name, None), st.Tensor)}

    @staticmethod
    def freeze_batch(batch, fields, messages=None):
        messages = messages or HostArena()
        for name in fields:
            value = getattr(batch, name, None)
            if not isinstance(value, st.Tensor):
                continue
            cpu = host_view(value)
            cpu = value.cpu() if cpu is None else cpu
            copied = messages.tensor(name, cpu.reshape(-1).tolist(), value.dtype)
            setattr(batch, name, copied.view(value.shape))
        return messages

    def replay(self, graph, values):
        with self.staged(values):
            graph.replay()

    @contextlib.contextmanager
    def staged(self, values):
        if not self.accepts_table(values.get('block_tables')):
            raise SnowLLMError("decode graph requires its scheduler block table")
        copies = []
        table_copy = None
        for name, target in self.tensors.items():
            source = values.get(name)
            if not isinstance(source, st.Tensor) or source.dtype != target.dtype:
                raise SnowLLMError(f"graph input {name!r} is missing or has a different dtype")
            # Physical page tables may use fewer columns than the captured capacity.
            if name == "block_tables" and source.ndim == target.ndim == 2:
                target = target[:, :source.shape[1]]
            if source.shape != target.shape:
                raise SnowLLMError(f"graph input {name!r} has shape {tuple(source.shape)}, "
                                  f"captured {tuple(target.shape)}")
            if name == "block_tables" and self.block_table is not None:
                table_copy = target, source
            elif self._same_view(source, target):
                continue
            elif name in self.scheduler_fields:
                raise SnowLLMError(f"decode graph requires its scheduler input {name!r}")
            else:
                copies.append((target, source))
        scope = (self.messages.reading(reuse=True) if self.messages is not None
                 else contextlib.nullcontext())
        with scope:
            if table_copy is not None and self.block_table is not None and not self.block_table.copy(*table_copy):
                copies.append(table_copy)
            gpu_dst, gpu_src = [], []
            for target, source in copies:
                if host_view(target) is not None and host_view(source) is not None:
                    copy_message(target, source)
                elif target.is_cuda and source.is_cuda:
                    if not self.batch_copies:
                        target.copy_(source)
                        continue
                    # Row copies preserve FP16 bits through the existing 16-bit storage path.
                    if target.dtype == st.float16:
                        target, source = target.view(st.bfloat16), source.view(st.bfloat16)
                    gpu_dst.append(target)
                    gpu_src.append(source)
                else:
                    copy_message(target, source)
            if gpu_dst:
                ops.copy_batch(gpu_dst, gpu_src)
            yield


@dataclass
class CapturedGraph:
    graph: st.cuda.CUDAGraph | ExpertGraph
    inputs: GraphInputs
    output: object
    hidden: st.Tensor | None = None
    workspace: st.Tensor | None = None

    def replay(self, values):
        self.inputs.replay(self.graph, values)
        return self.output


@dataclass
class GraphCase:
    key: tuple
    label: str
    run: Callable
    inputs: GraphInputs
    draft: bool = False
    linear_table: st.Tensor | None = None
    decode_batch: Batch | None = None

    def bind_decode(self, stage):
        b = self.decode_batch
        assert b is not None
        # Only host-scheduled graphs use the packed scheduler inputs. Device loops write their own.
        n, rows = b.batch_size, b.num_tokens
        ids, pos, slots, seq, states, ones = stage(
            ([0] * rows, [0] * (3 * rows)),
            ([-1] * rows, [b.tokens_per_req] * n, list(range(b.state_indices.numel())), [1] * n))
        b.input_ids, b.positions = ids, pos.view(3, rows)
        b.slot_mapping, b.seq_lens, b.state_indices = slots, seq, states
        if b.num_accepted is not None:
            b.num_accepted = ones
        if isinstance(stage, SchedulerInputs):
            # The scheduler owns these rows. Never stage a different table into them.
            b.block_tables = stage.updates.view(n)
            self.inputs.scheduler_table = b.block_tables
            self.inputs.tensors.pop('block_tables', None)
        self.inputs.tensors = GraphInputs.batch_values(b, self.inputs.tensors)
