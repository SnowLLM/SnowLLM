# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes
import mmap
import os
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from snowllm import tensor as st

from ..checkpoint.reader import RowReader, RowTable, host_buffer
from ..errors import SnowLLMError

if TYPE_CHECKING:
    from ..checkpoint.gguf import GGUF
    from ..checkpoint.gguf.dequant import DequantTile

RowBuffer = bytearray | memoryview | np.ndarray
RowIds = np.ndarray | memoryview | list[int]


class MappedRows(RowReader):
    def workspace_bytes(self, count: int) -> int:
        return 0

    def prepare_rows(self, count: int) -> None:
        pass

    def __init__(self, path: str | Path, offset: int, rows: int, width: int) -> None:
        super().__init__()
        self.path = str(path)
        base = offset - offset % mmap.ALLOCATIONGRANULARITY
        self.offset = offset - base
        with open(path, "rb") as source:
            self.mapping = mmap.mmap(source.fileno(), self.offset + rows * width,
                                     access=mmap.ACCESS_READ, offset=base)
        self.table = np.ndarray((rows, width), np.uint8, self.mapping, self.offset)
        self.prefetch = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True).PrefetchVirtualMemory
        self.prefetch.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint32)
        self.prefetch.restype = ctypes.c_int

    def close(self) -> None:
        super().close()
        self.table = None
        self.mapping.close()

    def read(self, ids: np.ndarray, destination: RowBuffer | None = None) -> RowBuffer:
        ids = np.asarray(ids, dtype=np.int64)
        table = self.table
        if table is None:
            raise SnowLLMError("mapped row table is closed")
        width = table.shape[1]
        if ids.size and (ids.min() < 0 or ids.max() >= len(table)):
            raise IndexError("embedding row outside mapped table")
        if destination is None:
            destination = host_buffer(ids.size * width)
        target = np.frombuffer(destination, dtype=np.uint8).reshape(ids.size, width)
        if ids.size:
            self._prefetch_pages(ids, width, table.ctypes.data)
            np.take(table, ids, axis=0, out=target, mode="clip")
        return destination

    def _prefetch_pages(self, ids: np.ndarray, width: int, address: int) -> None:
        page = mmap.PAGESIZE
        offsets = self.offset + np.sort(ids) * width
        first = offsets // page
        last = (offsets + width - 1) // page
        cuts = np.flatnonzero(first[1:] > last[:-1] + 1) + 1
        starts = first[np.r_[0, cuts]]
        ends = last[np.r_[cuts - 1, len(last) - 1]]
        spans = np.empty((len(starts), 2), dtype=np.uintp)
        spans[:, 0] = address - self.offset + starts * page
        spans[:, 1] = np.minimum((ends + 1) * page, len(self.mapping)) - starts * page
        for at in range(0, len(spans), 4096):
            group = spans[at:at + 4096]
            # PrefetchVirtualMemory is a hint. Ordinary mapped reads handle refused hints.
            self.prefetch(-1, len(group), group.ctypes.data, 0)


def _row_reader(path: str | Path, offset: int, rows: int, width: int, *,
                merge_gap: int | None = None) -> MappedRows | RowTable:
    # An explicit merge gap requests the native indexed reader, including prepared reads.
    if os.name == "nt" and merge_gap is None:
        return MappedRows(path, offset, rows, width)
    return RowTable(path, rows, (offset,), (width,), merge_gap=merge_gap or 0)


class _SplitScratch(NamedTuple):
    ids: np.ndarray
    data: memoryview
    edges: memoryview


class SplitRows(RowReader):
    def __init__(self, gguf: GGUF | None, name: str, ranges: list[tuple[Path, int, int]], width: int, *,
                 merge_gap: int | None = None) -> None:
        super().__init__()
        self.gguf, self.name, self.row_bytes = gguf, name, width
        self.parts = []
        edges = set()
        self.lock = threading.Lock()
        self.scratch: _SplitScratch | None = None
        self.closed = False
        base = 0
        for path, offset, size in ranges:
            first = -(-base // width)
            end = (base + size) // width
            if base % width:
                edges.add(base // width)
            if end > first:
                reader = _row_reader(path, offset + first * width - base, end - first, width,
                                     merge_gap=merge_gap)
                self.parts.append((first, end, reader))
            base += size
        self.rows = base // width
        self.edges = tuple(sorted(edges))

    def _layout(self, count: int) -> tuple[int, int]:
        if count < 1:
            raise SnowLLMError("split row capacity must be positive")
        n = min(4096, count)
        return n, n * 8 + (n + len(self.edges)) * self.row_bytes

    def workspace_bytes(self, count: int) -> int:
        n, size = self._layout(count)
        return size + sum(r.workspace_bytes(n) for _, _, r in self.parts)

    def prepare_rows(self, count: int) -> None:
        n, size = self._layout(count)
        for _, _, reader in self.parts:
            reader.prepare_rows(n)
        self.capacity = count
        buf = host_buffer(size)
        end = n * (8 + self.row_bytes)
        edges = buf[end:]
        for i, edge in enumerate(self.edges):
            assert self.gguf is not None
            edges[i*self.row_bytes:(i+1)*self.row_bytes] = self.gguf.read(
                self.name, edge * self.row_bytes, self.row_bytes)
        self.scratch = _SplitScratch(np.frombuffer(buf, np.int64, n), buf[n*8:end], edges)

    def read(self, ids: RowIds, destination: RowBuffer | None = None) -> RowBuffer:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= self.rows):
            raise IndexError("embedding row outside split table")
        if self.scratch is not None and (destination is None or ids.size > self.capacity):
            raise SnowLLMError("split row read exceeds the planned capacity or lacks a destination")
        if destination is None:
            destination = host_buffer(ids.size * self.row_bytes)
        target = np.frombuffer(destination, dtype=np.uint8).reshape(ids.size, self.row_bytes)
        with self.lock:
            if self.closed:
                raise SnowLLMError("split row table is closed")
            step = len(self.scratch.ids) if self.scratch is not None else max(1, ids.size)
            for at in range(0, ids.size, step):
                self._read_tile(ids[at:at+step], target[at:at+step])
        return destination

    def _read_tile(self, ids: np.ndarray, target: np.ndarray) -> None:
        for first, end, reader in self.parts:
            positions = np.flatnonzero((first <= ids) & (ids < end))
            if not positions.size:
                continue
            if self.scratch is None:
                data = reader.read(ids[positions] - first)
            else:
                local = self.scratch.ids[:len(positions)]
                np.take(ids, positions, out=local, mode="clip")
                local -= first
                data = reader.read(memoryview(local), self.scratch.data[:len(local) * self.row_bytes])
            target[positions] = np.frombuffer(data, np.uint8).reshape(-1, self.row_bytes)
        for i, edge in enumerate(self.edges):
            assert self.gguf is not None
            mask = ids == edge
            if mask.any():
                data = (self.gguf.read(self.name, edge * self.row_bytes, self.row_bytes)
                        if self.scratch is None else self.scratch.edges[i*self.row_bytes:(i+1)*self.row_bytes])
                target[mask] = np.frombuffer(data, np.uint8)

    def close(self) -> None:
        super().close()
        with self.lock:
            for _, _, reader in self.parts:
                reader.close()
            self.scratch = None
            self.closed = True


def open_embedding_rows(gguf: GGUF, name: str, rows: int, width: int, *,
                        merge_gap: int | None = None) -> MappedRows | RowTable | SplitRows:
    ranges = list(gguf.ranges(name))
    if (sum(size for _, _, size in ranges) != rows * width or
            any(offset < 0 or size < 0 or offset + size > path.stat().st_size
                for path, offset, size in ranges)):
        raise SnowLLMError(f"{name}: invalid or truncated embedding table")
    if len(ranges) == 1:
        path, offset, _ = ranges[0]
        return _row_reader(path, offset, rows, width, merge_gap=merge_gap)
    return SplitRows(gguf, name, ranges, width, merge_gap=merge_gap)


class PendingRows(NamedTuple):
    ids: RowIds
    future: Future[RowBuffer]

    @classmethod
    def submit(cls, reader: RowReader, ids: RowIds, destination: RowBuffer | None = None) -> PendingRows:
        flat = ids.reshape(-1) if isinstance(ids, np.ndarray) else ids
        return cls(ids, reader.submit(flat, destination=destination))

    def matches(self, ids: RowIds) -> bool:
        if isinstance(self.ids, np.ndarray):
            return np.array_equal(self.ids, ids)
        return self.ids == ids


def decode_rows(raw: st.Tensor, quant: str, out: st.Tensor, *, scale: float = 1.0,
                tile: DequantTile | None = None, iq4_values: st.Tensor | None = None, direct: bool = True) -> None:
    from .. import ops
    from ..checkpoint.gguf.dequant import dequantize
    # Arena tracing uses meta tensors and must record the same conversion as replay.
    if (quant == 'IQ4_NL' and direct and out.dtype == st.bfloat16
            and (raw.is_cuda or raw.is_meta) and ops.ple_iq4nl_available()):
        ops.ple_iq4nl_to_bf16(raw.view(-1), out)
    elif quant == 'F8_E4M3':
        out.copy_(raw.view(st.float8_e4m3fn).view(out.shape)).mul_(scale)
    else:
        dequantize(raw.view(-1), quant, out.numel(), out.dtype, iq4_values=iq4_values,
                   out=out.view(-1), tile=tile)
