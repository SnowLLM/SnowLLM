# SPDX-License-Identifier: Apache-2.0
import contextlib
import functools
from contextvars import ContextVar
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .. import ops, term
from .._capi import SnowLLMError
from .._platform import gpu_mem_info, device_mem_info, release_device_cache, retain_device_cache
from .host_io import HostArena, copy_message, host_view


_expert_capture = ContextVar('expert_capture', default=None)


class ExpertGraph:
    def __init__(self, store):
        self.store = store
        self.steps = []

    def _begin_segment(self):
        self.segment = torch.cuda.CUDAGraph()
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
                torch.cuda.current_stream().synchronize()
                self.store.check_graph()


def expert_capture(store):
    graph = _expert_capture.get()
    return graph if graph is not None and graph.store is store else None


@functools.cache
def _capture_stream(device):
    return torch.cuda.Stream(device=device)


@contextlib.contextmanager
def capture_graph(graph, *, pool, preserve_cache=False):
    if not preserve_cache and not retain_device_cache():
        with torch.cuda.graph(graph, pool=pool):
            yield
        return
    # Lazy captures reuse the public path to avoid per-shape full GC and cache flushing.
    torch.cuda.synchronize()
    from .. import device_alloc
    with device_alloc.suspend(), torch.cuda.stream(_capture_stream(torch.cuda.current_device())):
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
    def _in_use() -> int:
        release_device_cache()
        free, total = gpu_mem_info()
        return total - free

    def room(self, gpu_util: float, have: int, estimate=None) -> bool:
        self._used = self._in_use()
        self._reserved = torch.cuda.memory_reserved()
        free, physical = device_mem_info()
        self._driver_used = physical - free
        total = gpu_mem_info()[1]
        from ..host_alloc import enabled
        if enabled():
            free, physical = device_mem_info()
            self._driver_used = physical - free
            from ..capacity import budget
            room = min(free, budget.gpu_limit(physical) - self._driver_used)
            if room < self.driver_measured:
                self.full = True
                print(f'{term.stamp()} graphs stop at {have}: driver needs another '
                      f'{self.driver_measured >> 20} MiB of VRAM; uncaptured shapes run eager.', flush=True)
                return False
        required = self.measured if estimate is None else estimate
        if self._used + required <= int(total * gpu_util):
            return True
        if not self.full:
            self.full = True
            print(f"{term.stamp()} {term.paint('graphs stop', term.YELLOW)} at {have}: "
                  f"another {required >> 20} MiB would cross "
                  f"the memory ceiling ({gpu_util:.2%}). Steps on shapes that have "
                  f"no graph run eager.", flush=True)
        return False

    def charge(self, gpu_util=None):
        used = self._in_use()
        retained = max(0, used - self._used)
        free, physical = device_mem_info()
        physical_used = physical - free
        from ..host_alloc import enabled
        if gpu_util is not None:
            from ..capacity import budget
            if (used > int(gpu_mem_info()[1] * gpu_util) or
                    (enabled() and physical_used > budget.gpu_limit(physical))):
                self.full = True
                return False
        self.measured = max(self.measured, retained)
        self.retained_bytes += retained
        reserved = max(0, torch.cuda.memory_reserved() - self._reserved)
        self.driver_bytes += max(0, physical_used - self._driver_used - reserved)
        if enabled():
            self.driver_measured = max(self.driver_measured, physical_used - self._driver_used)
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
            dst, src = target[row, start:end], source[row, start:end]
            dst_host, src_host = host_view(dst), host_view(src)
            if dst_host is not None and src_host is not None:
                dst_host.copy_(src_host)
            else:
                dst.copy_(src, non_blocking=True)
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

    @staticmethod
    def batch_values(batch, fields):
        return {name: value for name in fields
                if isinstance(value := getattr(batch, name, None), torch.Tensor)}

    @staticmethod
    def freeze_batch(batch, fields):
        messages = HostArena()
        for name, value in GraphInputs.batch_values(batch, fields).items():
            cpu = host_view(value)
            cpu = value.cpu() if cpu is None else cpu
            copied = messages.tensor(name, cpu.reshape(-1).tolist(), value.dtype)
            setattr(batch, name, copied.view(value.shape))
        return messages

    def replay(self, graph, values):
        copies = []
        table_copy = None
        for name, target in self.tensors.items():
            source = values.get(name)
            if not isinstance(source, torch.Tensor) or source.dtype != target.dtype:
                raise SnowLLMError(f"graph input {name!r} is missing or has a different dtype")
            # Physical page tables may use fewer columns than the captured capacity.
            if name == "block_tables" and source.ndim == target.ndim == 2:
                target = target[:, :source.shape[1]]
            if source.shape != target.shape:
                raise SnowLLMError(f"graph input {name!r} has shape {tuple(source.shape)}, "
                                  f"captured {tuple(target.shape)}")
            if name == "block_tables" and self.block_table is not None:
                table_copy = target, source
            else:
                copies.append((target, source))
        scope = (self.messages.reading(reuse=True) if self.messages is not None
                 else contextlib.nullcontext())
        with scope:
            if table_copy is not None and not self.block_table.copy(*table_copy):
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
                    if target.dtype == torch.float16:
                        target, source = target.view(torch.bfloat16), source.view(torch.bfloat16)
                    gpu_dst.append(target)
                    gpu_src.append(source)
                else:
                    copy_message(target, source)
            if gpu_dst:
                ops.copy_batch(gpu_dst, gpu_src)
            graph.replay()


@dataclass
class CapturedGraph:
    graph: torch.cuda.CUDAGraph
    inputs: GraphInputs
    output: object
    hidden: torch.Tensor | None = None
    workspace: torch.Tensor | None = None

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
