# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import array
import collections
import contextlib
import ctypes
import json
import math
import mmap
import os
import pathlib
import threading
import time
import weakref
from collections.abc import KeysView, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from snowllm import tensor as st

from . import single_safetensors
from .. import device_alloc, ops, snow, term
from .._capi import SnowLLMError, check, lib, read_device_range
from .._platform import WINDOWS

PROGRESS_EVERY = 2.0
_seen = 0
_t0 = _next = 0.0


def note_bytes(n: int) -> None:
    global _seen, _t0, _next
    now = time.monotonic()
    if not _t0:
        _t0 = _next = now
    _seen += n
    if now >= _next + PROGRESS_EVERY:
        _next = now
        print(f"{term.stamp(time.strftime('%H:%M:%S'))}   {_seen / (1 << 30):.1f} GiB read, "
              f"{_seen / (now - _t0) / 1e9:.2f} GB/s", flush=True)


def read_bytes() -> int:
    return _seen


def cast_weight(value, dtype=None):
    dtype = dtype or value.dtype
    if value.dtype == dtype and value.is_contiguous():
        return value
    return snow.empty(value.shape, dtype=dtype, device=value.device).copy_(value)


_DTYPE = {
    "BF16": st.bfloat16,
    "F16": st.float16,
    "F32": st.float32,
    "F64": st.float64,
    "I8": st.int8,
    "U8": st.uint8,
    "I16": st.int16,
    "I32": st.int32,
    "I64": st.int64,
    "BOOL": st.bool,
    "F8_E4M3": st.uint8,
}


def _chk_dst(key: str, out: st.Tensor, nbytes: int, held: str = "") -> None:
    if out.numel() * out.element_size() != nbytes or not out.is_contiguous():
        raise SnowLLMError(
            f"{key}: destination is {out.numel() * out.element_size()} bytes "
            f"({tuple(out.shape)} {out.dtype}), file holds {nbytes}{f' ({held})' if held else ''}")


class TensorMapping(Mapping):
    def __init__(self, keys, read):
        self.keys_set = frozenset(keys)
        self.read = read

    def __getitem__(self, key):
        if key not in self.keys_set:
            raise KeyError(key)
        return self.read(key)

    def __contains__(self, key):
        return key in self.keys_set

    def __iter__(self):
        return iter(self.keys_set)

    def __len__(self):
        return len(self.keys_set)


class Shard:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = str(path)
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        self.data_start = 8 + n
        self.meta = {k: v for k, v in header.items() if k != "__metadata__"}

    def spec(self, key: str) -> tuple[st.dtype, tuple[int, ...], int, int]:
        m = self.meta[key]
        start, end = m["data_offsets"]
        return _DTYPE[m["dtype"]], tuple(m["shape"]), self.data_start + start, end - start

    def mapped_tensors(self, keys=None):
        with open(self.path, "rb") as source:
            # Each CPU tensor keeps this private mapping alive and cannot modify the file.
            data = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
        result = {}
        for key in self.meta if keys is None else keys:
            dtype, shape, offset, size = self.spec(key)
            if (any(type(d) is not int or d < 0 for d in shape)
                    or math.prod(shape) * dtype.itemsize != size
                    or offset < self.data_start or offset + size > len(data)):
                raise SnowLLMError(f"{key}: malformed safetensors data range or shape")
            result[key] = st.frombuffer(data, dtype=dtype, count=math.prod(shape), offset=offset).view(shape)
        return result


class _HostBuffer(bytearray):
    pass


def _host_allocation(nbytes, allocate):
    from ..capacity import reserve_host, release_host
    reserve_host(nbytes)
    try:
        data = allocate()
    except BaseException:
        release_host(nbytes)
        raise
    weakref.finalize(data, release_host, nbytes)
    return memoryview(data)


def host_buffer(nbytes):
    return _host_allocation(nbytes, lambda: _HostBuffer(nbytes))


class FileReader:
    _row_capacity = 0

    def __init__(self, queue_depth, chunk_bytes, num_buffers, *, host_only=False):
        from ..capacity import reserve_host
        if queue_depth <= 0 or chunk_bytes <= 0 or chunk_bytes % 4096 or num_buffers <= queue_depth:
            raise SnowLLMError('file reader needs a positive queue, 4096-aligned chunks and more buffers than the queue')
        self._r, self._io_bytes = None, 0
        self._host_only = host_only
        reserve_host(chunk_bytes * num_buffers, mapped=not host_only)
        self._io_bytes = chunk_bytes * num_buffers
        try:
            if WINDOWS and not host_only:
                device_alloc.clear_rejection()
            create = lib.snowllm_file_reader_create_host if host_only else lib.snowllm_file_reader_create
            self._r = create(queue_depth, chunk_bytes, num_buffers)
            if not self._r:
                if WINDOWS and not host_only and (rejection := device_alloc.take_rejection()) is not None:
                    raise rejection
                raise SnowLLMError('cannot create asynchronous file reader (Linux: io_uring_setup or native AIO, Windows: IOCP)')
        except BaseException:
            self.close()
            raise

    def close(self):
        if getattr(self, '_r', None):
            lib.snowllm_file_reader_destroy(self._r)
            self._r = None
        if getattr(self, '_io_bytes', 0):
            from ..capacity import release_host
            nbytes, self._io_bytes = self._io_bytes, 0
            release_host(nbytes, mapped=not self._host_only)

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def read_device(self, path, offset, out):
        if not self._r or self._host_only or not out.is_cuda or not out.is_contiguous():
            raise SnowLLMError('device reads require an open device reader and a contiguous GPU buffer')
        check(read_device_range(self._r, os.fsencode(path), offset, out.nbytes,
                                           out.data_ptr(), st.cuda.current_stream().cuda_stream),
              'read packed device weights')

    def readv_host(self, path, offsets, sizes, destinations):
        from ..capacity import reserve_host, release_host
        count = len(offsets)
        if not self._r or not self._host_only or len(sizes) != count or len(destinations) != count:
            raise SnowLLMError('host file reads require an open host reader and matching ranges')
        scratch = lib.snowllm_file_reader_readv_workspace_bytes(count)
        if scratch < 0:
            raise SnowLLMError('host file read count exceeds the native workspace limit')
        reserve_host(scratch)
        try:
            check(lib.snowllm_file_reader_readv_host(self._r, ctypes.c_char_p(os.fsencode(path)), offsets, sizes,
                                                    destinations, count), 'read host ranges')
        finally:
            release_host(scratch)

    @staticmethod
    def row_workspace_bytes(count, columns):
        scratch = lib.snowllm_file_reader_readv_workspace_bytes(count * columns)
        if scratch < 0:
            raise SnowLLMError('indexed file reads exceed the native workspace limit')
        return scratch + 16 * columns

    def prepare_rows(self, path, count, columns):
        from ..capacity import reserve_host, release_host
        if not hasattr(lib, 'snowllm_file_reader_prepare_rows'):
            raise SnowLLMError('Static row reads require a newer SnowLLM-Kernels build')
        size = self.row_workspace_bytes(count, columns)
        reserve_host(size)
        try:
            check(lib.snowllm_file_reader_prepare_rows(self._r, os.fsencode(path), count * columns),
                  'prepare indexed host reads')
        except BaseException:
            release_host(size)
            raise
        self._io_bytes += size
        self._row_capacity = count

    def read_rows_host(self, path, ids, offsets, widths, rows, destination, merge_gap=0):
        from ..capacity import reserve_host, release_host
        count, columns = len(ids), len(offsets)
        if not self._r or not self._host_only or not columns or len(widths) != columns:
            raise SnowLLMError('indexed file reads require an open host reader and matching columns')
        scratch = 0
        if self._row_capacity:
            if count > self._row_capacity:
                raise SnowLLMError('indexed file read exceeds the planned row capacity')
        else:
            scratch = self.row_workspace_bytes(count, columns)
            reserve_host(scratch)
        try:
            if scratch:
                offsets = (ctypes.c_int64 * columns)(*offsets)
                widths = (ctypes.c_int64 * columns)(*widths)
            check(lib.snowllm_file_reader_read_rows_host(
                self._r, ctypes.c_char_p(os.fsencode(path)), ids, count, rows, offsets, widths,
                columns, destination, merge_gap), 'read indexed host rows')
        finally:
            if scratch:
                release_host(scratch)


class RowReader:
    if TYPE_CHECKING:
        def read(self, ids, destination=None) -> bytearray | memoryview | np.ndarray: ...

    def __init__(self):
        self._reads = ThreadPoolExecutor(max_workers=1, thread_name_prefix="row-read")

    def submit(self, ids, *, destination=None):
        # The caller owns the IDs and must leave them unchanged until completion.
        if destination is None:
            return self._reads.submit(self.read, ids)
        return self._reads.submit(self.read, ids, destination)

    def close(self):
        self._reads.shutdown(wait=True, cancel_futures=True)


class RowTable(RowReader):
    _io = (64, 65536, 68)

    def __init__(self, path, rows, offsets, widths, *, merge_gap=0):
        if (rows < 0 or not widths or len(offsets) != len(widths) or any(w <= 0 for w in widths)
                or any(o < 0 for o in offsets) or merge_gap < 0 or merge_gap % 4096):
            raise SnowLLMError('row tables require nonnegative rows and positive matching columns')
        super().__init__()
        self.path, self.rows = str(path), rows
        self.offsets, self.widths = tuple(offsets), tuple(widths)
        self.row_bytes, self.merge_gap = sum(widths), merge_gap
        self.reader = None
        self.resources = contextlib.ExitStack()
        self.lock = threading.Lock()
        self._close = weakref.finalize(self, self.resources.close)

    def close(self):
        super().close()
        with self.lock:
            self._close()

    def workspace_bytes(self, count):
        _, chunk, buffers = self._io
        return chunk * buffers + FileReader.row_workspace_bytes(count, len(self.widths))

    def prepare_rows(self, count):
        with self.lock:
            if not self._close.alive or self.reader is not None or count <= 0:
                raise SnowLLMError('row table must be prepared before its first read')
            with contextlib.ExitStack() as resources:
                reader = resources.enter_context(FileReader(*self._io, host_only=True))
                reader.prepare_rows(self.path, count, len(self.widths))
                vector = ctypes.c_int64 * len(self.widths)
                self._columns = vector(*self.offsets), vector(*self.widths)
                self.resources.enter_context(resources.pop_all())
                self.reader = reader

    def read(self, ids, destination=None):
        with self.lock:
            if not self._close.alive:
                raise SnowLLMError('row table is closed')
            prepared = self.reader is not None and self.reader._row_capacity
            try:
                source = memoryview(ids)
            except TypeError:
                if prepared:
                    raise SnowLLMError('prepared row reads require writable IDs and a destination') from None
                source = _host_allocation(len(ids) * 8, lambda: array.array('q', ids))
            if prepared and (destination is None or source.readonly):
                raise SnowLLMError('prepared row reads require writable IDs and a destination')
            if not source.c_contiguous or source.itemsize != 8 or source.format not in ('q', 'l'):
                raise SnowLLMError('row IDs must be contiguous native int64 values')
            count = source.nbytes // 8
            if not count:
                return bytearray()
            if source.readonly:
                copy = host_buffer(source.nbytes)
                copy[:] = source.cast('B')
                source = copy
            result = host_buffer(count * self.row_bytes) if destination is None else memoryview(destination)
            if result.readonly or not result.c_contiguous or result.nbytes != count * self.row_bytes:
                raise SnowLLMError('row destination must be writable and match the requested byte count')
            if self.reader is None:
                self.reader = self.resources.enter_context(FileReader(*self._io, host_only=True))
            ids = (ctypes.c_int64 * count).from_buffer(source)
            out = (ctypes.c_uint8 * result.nbytes).from_buffer(result)
            offsets, widths = getattr(self, '_columns', (self.offsets, self.widths))
            self.reader.read_rows_host(self.path, ids, offsets, widths, self.rows, out,
                                      self.merge_gap if count >= 4096 else 0)
            return result


class Reader(FileReader):
    def __init__(self, root: str | pathlib.Path, queue_depth: int = 8,
                 chunk_bytes: int = 4 << 20, num_buffers: int = 12,
                 shard_cache: int = 0) -> None:
        self.root = pathlib.Path(root)
        selected = self.root.name if self.root.is_file() else None
        if selected is not None:
            self.root = self.root.parent
        index = self.root / "model.safetensors.index.json"
        if selected is None and index.exists():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            path = self.root / selected if selected is not None else single_safetensors(self.root)
            if path is None:
                raise SnowLLMError(f"{self.root}: expected standalone safetensors weights or "
                                   "model.safetensors.index.json for a sharded checkpoint")
            self.weight_map = dict.fromkeys(Shard(path).meta, path.name)
        self._shards: dict[str, Shard] = {}

        self.uncached_shards = set()
        self._cache_cap = shard_cache
        self._cache: collections.OrderedDict[str, tuple] = collections.OrderedDict()
        super().__init__(queue_depth, chunk_bytes, num_buffers)

    @contextlib.contextmanager
    def loading(self):
        previous, self._cache = self._cache, collections.OrderedDict()
        try:
            yield
        finally:
            self._cache.clear()
            self._cache = previous

    @contextlib.contextmanager
    def individual_tensors(self):
        previous, self._cache_cap = self._cache_cap, 0
        try:
            yield
        finally:
            self._cache_cap = previous

    def _shard(self, key: str) -> Shard:
        if key not in self.weight_map:
            raise SnowLLMError(f"checkpoint has no tensor {key!r}")
        name = self.weight_map[key]
        if name not in self._shards:
            self._shards[name] = Shard(self.root / name)
        return self._shards[name]

    def keys(self) -> KeysView[str]:
        return self.weight_map.keys()

    def spec(self, key: str) -> tuple[st.dtype, tuple[int, ...], int, int]:
        return self._shard(key).spec(key)

    def file_range(self, key):
        dtype, shape, offset, size = self.spec(key)
        return self.root / self.weight_map[key], dtype, shape, offset, size

    def to_device(self, key: str, out: st.Tensor | None = None) -> st.Tensor:
        if self._cache_cap > 0 and self.weight_map.get(key) not in self.uncached_shards:
            return self._from_cache(key, out)
        s = self._shard(key)
        dtype, shape, offset, nbytes = s.spec(key)
        if out is not None:
            _chk_dst(key, out, nbytes, f"{shape} {dtype}")
        dry = ops.drying()
        if dry is not None:
            if out is not None:
                return out
            return dry.meta(shape, dtype)
        if out is None:
            out = snow.empty(shape, dtype=dtype, device="cuda")
        check(
            read_device_range(
                self._r, s.path.encode(), offset, nbytes, out.data_ptr(),
                st.cuda.current_stream().cuda_stream,
            ),
            f"file_reader_read({key})",
        )
        note_bytes(nbytes)
        return out

    def _from_cache(self, key: str, out: st.Tensor | None) -> st.Tensor:
        name = self.weight_map.get(key)
        if name is None:
            raise SnowLLMError(f"checkpoint has no tensor {key!r}")
        entry = self._cache.get(name)
        if entry is None:
            while len(self._cache) >= self._cache_cap:
                self._cache.popitem(last=False)
            entry = self.read_shard(name)
            self._cache[name] = entry
        else:
            self._cache.move_to_end(name)
        v = entry[1][key]
        vbytes = v.reshape(-1).view(st.uint8)
        if out is None:
            out = snow.empty(v.shape, dtype=v.dtype, device=v.device)
        _chk_dst(key, out, vbytes.numel())
        out.reshape(-1).view(st.uint8).copy_(vbytes)
        return out

    def shards(self) -> list[str]:
        return sorted(set(self.weight_map.values()))

    def read_shard(self, name: str) -> tuple[st.Tensor, dict[str, st.Tensor]]:
        keys = [k for k, v in self.weight_map.items() if v == name]
        s = self._shard(keys[0])
        specs = {k: s.spec(k) for k in keys}
        lo = min(v[2] for v in specs.values())
        hi = max(v[2] + v[3] for v in specs.values())

        buf = snow.empty(hi - lo, dtype=st.uint8, device="cuda")
        if ops.drying() is None:
            check(
                read_device_range(
                    self._r, s.path.encode(), lo, hi - lo, buf.data_ptr(),
                    st.cuda.current_stream().cuda_stream,
                ),
                f"file_reader_read({name})",
            )
            note_bytes(hi - lo)

        views = {}
        for k, (dtype, shape, off, n) in specs.items():
            a = off - lo
            itemsize = dtype.itemsize
            if a % itemsize:
                raise SnowLLMError(
                    f"{k}: byte offset {a} in the shard is not a multiple of {itemsize}, so it "
                    f"cannot be a zero-copy view of the raw buffer"
                )
            views[k] = buf[a:a + n].view(dtype).view(shape)
        return buf, views

    def close(self) -> None:
        if getattr(self, "_cache", None) is not None:
            self._cache.clear()
        super().close()
