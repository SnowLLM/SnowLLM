# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from snowllm import tensor as st

from .. import ops, snow
from .._capi import _find_lib
from .._hip_memory import _check, _runtime
from ..checkpoint.gguf.dequant import _IQ4_KVALUES
from ..checkpoint.reader import RowReader
from ..engine.host_io import pinned_tensor


class IQ4ReadSlot:
    def __init__(self, tokens: int, width: int) -> None:
        self.host = pinned_tensor((tokens, width), st.uint8)
        self.device = snow.empty((tokens, width), dtype=st.uint8, device='cuda')
        self.rows: np.ndarray | None = None
        self.future: Future[None] | None = None
        self.gate: int | None = None
        self.copied = st.cuda.Event()


class IQ4ReadStream:
    @classmethod
    def create(cls, reader: RowReader, tokens: int, width: int) -> IQ4ReadStream | None:
        name = 'snowllm_read_gate.dll' if os.name == 'nt' else 'libsnowllm_read_gate.so'
        helper = Path(_find_lib()).resolve().with_name(name)
        if not helper.is_file():
            return None
        return cls(reader, tokens, width, helper)

    def __init__(self, reader: RowReader, tokens: int, width: int, helper: Path) -> None:
        self.reader = reader
        self.slots = [IQ4ReadSlot(tokens, width) for _ in range(2)]
        self.values = snow.tensor(_IQ4_KVALUES, dtype=st.float32, device='cuda')
        self.pool: ThreadPoolExecutor | None = None
        self.pending: IQ4ReadSlot | None = None
        self.error: BaseException | None = None
        if ops.drying() is not None:
            return
        self.gates = ctypes.CDLL(str(helper))
        self.gates.gate_create.argtypes, self.gates.gate_create.restype = [], ctypes.c_void_p
        for name in ('gate_wait', 'gate_signal', 'gate_destroy'):
            func = getattr(self.gates, name)
            func.argtypes, func.restype = [ctypes.c_void_p], None
        self.enqueue = _runtime().hipLaunchHostFunc
        self.enqueue.argtypes, self.enqueue.restype = [ctypes.c_void_p] * 3, ctypes.c_int
        self.stream = st.cuda.Stream()
        self.stream.wait_stream(st.cuda.current_stream())
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='embedding-read')

    def _read(self, rows: np.ndarray, target: np.ndarray, gate: int) -> None:
        try:
            self.reader.read(rows.reshape(-1), target)
        except BaseException:
            target.fill(0)
            raise
        finally:
            self.gates.gate_signal(gate)

    def _issue(self, rows: np.ndarray) -> IQ4ReadSlot:
        if self.pool is None:
            raise RuntimeError("embedding read stream is closed")
        slot = next(s for s in self.slots if s.rows is None)
        n = len(rows)
        host = slot.host[:n]
        target = host.numpy().reshape(-1)
        gate = self.gates.gate_create()
        if not gate:
            raise MemoryError('could not allocate embedding read fence')
        slot.rows, slot.gate = rows, gate
        try:
            slot.future = self.pool.submit(self._read, rows, target, gate)
            with st.cuda.stream(self.stream):
                _check(self.enqueue(self.stream.cuda_stream, self.gates.gate_wait, gate),
                       'hipLaunchHostFunc')
                slot.device[:n].copy_(host, non_blocking=True)
                slot.copied.record(self.stream)
        except BaseException:
            self.stream.synchronize()
            self.release(slot)
            raise
        return slot

    def take(self, rows: np.ndarray) -> IQ4ReadSlot:
        slot, self.pending = self.pending, None
        if slot is not None:
            if slot.rows is not None and np.array_equal(slot.rows, rows):
                return slot
            self.release(slot, discard=True)
        return self._issue(rows)

    def prefetch(self, rows: np.ndarray) -> None:
        if self.pending is not None:
            self.release(self.pending, discard=True)
            self.pending = None
        self.pending = self._issue(rows)

    def release(self, slot: IQ4ReadSlot, *, discard: bool = False) -> None:
        slot.copied.synchronize()
        try:
            if slot.future is not None and not discard:
                slot.future.result()
        except BaseException as exc:
            self.error = exc
            raise
        finally:
            self.gates.gate_destroy(slot.gate)
            slot.rows = slot.gate = slot.future = None

    def close(self) -> None:
        if self.pool is None:
            return
        self.pool.shutdown(wait=True)
        self.stream.synchronize()
        for slot in self.slots:
            if slot.rows is not None:
                self.release(slot, discard=True)
        self.pool = self.pending = None
