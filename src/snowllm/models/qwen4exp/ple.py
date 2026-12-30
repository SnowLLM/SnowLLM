# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from snowllm import tensor as st

from ... import snow
from ...checkpoint.gguf import GGUF
from ...checkpoint.gguf.dequant import DequantTile
from ...checkpoint.reader import host_buffer
from ...engine.host_io import MappedBuffer, pinned_tensor
from ...errors import SnowLLMError
from .. import ngram
from ..embedding_table import PendingRows, decode_rows, open_embedding_rows
from ..geometry import Qwen4ExpGeometry
from .ple_io import ple_storage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...checkpoint.reader import Reader, RowTable
    from ..embedding_stream import IQ4ReadSlot, IQ4ReadStream
    from ..embedding_table import MappedRows, SplitRows

PLE_TABLE = "per_layer_token_embd.weight"


def ngram_rows(tokens: np.ndarray | list[int], history: np.ndarray | list[int] | None,
               geo: Qwen4ExpGeometry, *, out: np.ndarray | None = None) -> np.ndarray:
    if isinstance(tokens, np.ndarray):
        tokens = tokens.reshape(-1)
    if isinstance(history, np.ndarray):
        history = history.reshape(-1)
    rows = ngram.row_buffer(len(tokens), geo.ple_heads, out)
    for span, ctx, _ in ngram.windows(tokens, history, geo.ngram_size, -1):
        _hash_ngram_context(ctx, geo, out=rows[span])
    return rows


def decode_ngram_rows(tokens: np.ndarray | list[int], histories: Sequence[Sequence[int]] | np.ndarray | None,
                      geo: Qwen4ExpGeometry, *, out: np.ndarray | None = None) -> np.ndarray:
    ctx = np.full((len(tokens), geo.ngram_size), -1, dtype=np.int64)
    ctx[:, 0] = tokens
    if histories is not None:
        for row, history in zip(ctx, histories, strict=True):
            past = history[-(geo.ngram_size - 1):]
            if len(past):
                row[1:1 + len(past)] = past[::-1]
    return _hash_ngram_context(ctx, geo, out=out)


def _hash_ngram_context(ctx: np.ndarray, geo: Qwen4ExpGeometry, *,
                        out: np.ndarray | None = None) -> np.ndarray:
    rows = ngram.row_buffer(len(ctx), geo.ple_heads, out)
    eos = geo.ple_eos_token_id
    stale = (ctx[:, 1:] < 0) | (ctx[:, 1:] == eos)
    np.logical_or.accumulate(stale, axis=1, out=stale)
    ctx[:, 1:][stale] = eos
    ngram.hash_rows(ctx, geo.ngram_multipliers, geo.ngram_vocab_sizes, geo.ngram_offsets, rows, wrap=True)
    return rows


class PleTable:
    byte_ranges: tuple = ()
    _row_ids: st.Tensor | None = None
    _pending: PendingRows | None = None
    scale: float = 1.0
    file_stream: "IQ4ReadStream | None" = None
    _prefetch_buffer: memoryview | None = None
    _reader_capacity = 0
    pageable_bytes = 0

    def __init__(self, gguf: GGUF, geo: Qwen4ExpGeometry) -> None:
        t = gguf[PLE_TABLE]
        if t.shape[1] != geo.ple_head_dim:
            raise ValueError(f"{PLE_TABLE} rows are {t.shape[1]} wide, not {geo.ple_head_dim}")
        self.byte_ranges = tuple(gguf.ranges(PLE_TABLE))
        self._init_rows(geo, t.rows, t.nbytes // t.rows, t.quant.name,
                        open_embedding_rows(gguf, PLE_TABLE, t.rows, t.nbytes // t.rows))

    @classmethod
    def from_safetensors(cls, rd: Reader, cfg: dict, geo: Qwen4ExpGeometry) -> PleTable:
        rows, scale, reader = ple_storage(rd, cfg)
        table = cls.__new__(cls)
        table._init_rows(geo, rows, geo.ple_head_dim, "F8_E4M3", reader)
        table.scale = scale
        return table

    def _init_rows(self, geo: Qwen4ExpGeometry, rows: int, row_bytes: int, quant: str,
                   reader: RowTable | SplitRows | MappedRows) -> None:
        self.reader = reader
        reach = max(o + v for o, v in zip(geo.ngram_offsets, geo.ngram_vocab_sizes))
        if reach > rows:
            raise ValueError(f"the head offsets reach row {reach} of a {rows}-row table")
        self.geo, self.rows, self.row_bytes, self.quant = geo, rows, row_bytes, quant
        self._pending = None
        self._staging = MappedBuffer(st.uint8)
        self._copied = st.cuda.Event()

    def reserve_gather(self, tokens: int, *, packed: bool, capacity: int | None = None) -> None:
        from ... import ops
        if capacity is not None:
            count = capacity * self.geo.ple_heads
            prefetch = count * self.row_bytes if self.file_stream is None else 0
            self.pageable_bytes = self.reader.workspace_bytes(count) + prefetch
            if ops.drying() is None:
                if not self._reader_capacity:
                    self.reader.prepare_rows(count)
                    self._reader_capacity = count
                elif count > self._reader_capacity:
                    raise SnowLLMError('PLE reader exceeds its planned row capacity')
                self._prefetch_buffer = host_buffer(prefetch) if prefetch else None
        self._row_ids = pinned_tensor((2, capacity or tokens, self.geo.ple_heads), st.int64)
        rows = tokens * self.geo.ple_heads
        self._staging = MappedBuffer(st.uint8)
        self._staging.reserve(rows * self.row_bytes, exact=True)
        self._tile = None
        direct = self.quant == 'IQ4_NL' and ops.ple_iq4nl_available()
        if self.quant != 'F8_E4M3' and (packed or not direct):
            values = self.file_stream.values if self.file_stream is not None else None
            self._tile = DequantTile.quant(self.quant, rows * self.geo.ple_head_dim,
                                           'cuda', st.float32 if direct else st.bfloat16,
                                           iq4_values=values)

    def release_gather(self) -> None:
        if self.file_stream is not None:
            self.file_stream.close()
            self.file_stream = None
        staging = getattr(self, '_staging', None)
        if staging is not None and staging.device is not None and staging.device.is_cuda:
            self._copied.synchronize()
        self._staging = None
        self._tile = None
        self._row_ids = None
        self._pending = None
        self._prefetch_buffer = None

    def close(self) -> None:
        self.release_gather()
        if getattr(self, 'reader', None) is not None:
            self.reader.close()

    def __del__(self) -> None:
        self.close()

    def row_ids(self, count: int, *, reading: "IQ4ReadSlot | None" = None) -> np.ndarray | None:
        if self._row_ids is None:
            return None
        buffers = self._row_ids.numpy()
        if count > buffers.shape[1]:
            raise SnowLLMError("PLE request exceeds the planned row capacity")
        # A prefetch hit can leave either half in use until the worker finishes.
        if reading is None and self.file_stream is not None:
            reading = self.file_stream.pending
        second = reading is not None and reading.rows is not None and np.shares_memory(reading.rows, buffers[0])
        return buffers[int(second), :count]

    def prefetch(self, tokens: np.ndarray | list[int], history: np.ndarray | list[int] | None) -> None:
        if self._pending is not None and not self._pending.future.done():
            return
        self._pending = None
        target = self._row_ids.numpy()[1, :len(tokens)] if self._row_ids is not None else None
        rows = ngram_rows(tokens, history, self.geo, out=target)
        destination = self._prefetch_buffer
        if destination is not None:
            destination = destination[:rows.size * self.row_bytes]
        self._pending = PendingRows.submit(self.reader, rows, destination)

    def take_prefetched(self, rows: np.ndarray) -> np.ndarray | None:
        if self._pending is None or not self._pending.matches(rows):
            return None
        pending, self._pending = self._pending, None
        try:
            data = pending.future.result()
        except (OSError, MemoryError, SnowLLMError):
            # The regular gather can retry with its smaller, caller-owned staging buffer.
            return None
        return np.frombuffer(data, dtype=np.uint8).reshape(len(rows), -1)

    def _stage_rows(self, flat, raw=None, *, fixed=False):
        n = flat.size * self.row_bytes
        if self._staging is None or (fixed and n > self._staging.capacity):
            raise SnowLLMError('PLE verification exceeds the planned staging buffer')
        self._copied.synchronize()
        self._staging.reserve(n, exact=True)
        host, mapped = self._staging.host, self._staging.device
        if host is None or mapped is None:
            raise SnowLLMError('PLE staging buffer is not mapped')
        target = host[:n].numpy()
        if raw is None:
            self.reader.read(flat, target)
        else:
            np.copyto(target, raw.reshape(-1))
        return host, mapped

    def stage_decode(self, rows: np.ndarray) -> st.Tensor:
        flat = rows.reshape(-1)
        if flat.min() < 0 or flat.max() >= self.rows:
            raise ValueError('PLE row outside table')
        # Synchronous replay finishes reading the mapped bytes before the next staging call.
        return self._stage_rows(flat, fixed=True)[1]

    def gather(self, rows: np.ndarray, device: str = "cuda", dtype: st.dtype = st.bfloat16,
               *, out: st.Tensor | None = None, packed_out: st.Tensor | None = None,
               raw: np.ndarray | st.Tensor | None = None) -> st.Tensor:
        if self._staging is None:
            raise SnowLLMError('PLE table is closed')
        idx = np.asarray(rows, dtype=np.int64)
        t, heads = idx.shape
        flat = idx.reshape(-1)
        if flat.min() < 0 or flat.max() >= self.rows:
            raise ValueError(f"row {flat.min()}..{flat.max()} is outside {self.rows}")
        from ... import ops
        if out is not None and (out.shape != (t, heads * self.geo.ple_head_dim) or
                                out.dtype != dtype or packed_out is not None):
            raise ValueError('incompatible dense PLE output')
        if packed_out is not None and dtype != st.bfloat16:
            raise ValueError('packed PLE output requires bf16 storage')
        staged = not isinstance(raw, st.Tensor)
        if not staged:
            q = raw.reshape(-1)
        else:
            n = flat.size * self.row_bytes
            host, mapped = self._stage_rows(flat, raw)
            target_device = out.device if out is not None else st.device(device)
            if target_device.type == 'cuda' and target_device.index in (None, mapped.device.index):
                q = mapped[:n]
            elif target_device.type == 'cpu':
                q = host[:n]
            else:
                q = snow.empty(n, dtype=st.uint8, device=target_device).copy_(host[:n])
        try:
            shape = (t, heads * self.geo.ple_head_dim)
            dense_bf16 = dtype == st.bfloat16 and packed_out is None and self.quant != 'F8_E4M3'
            work_dtype = st.bfloat16 if dense_bf16 else st.float32
            result = out
            if (result is None or result.device != q.device or result.dtype != work_dtype
                    or not result.is_contiguous()):
                result = snow.empty(shape, dtype=work_dtype, device=q.device)
            tile = getattr(self, '_tile', None) if q.is_cuda else None
            values = self.file_stream.values if q.is_cuda and self.file_stream is not None else None
            decode_rows(q, self.quant, result, scale=self.scale, tile=tile, iq4_values=values,
                        direct=tile is not None or out is not None)
            if packed_out is not None:
                ops.ple_pack_fp32(result, packed_out, 0, t)
                return packed_out
            if out is None and result.dtype != dtype:
                out = snow.empty(shape, dtype=dtype, device=result.device)
            return result if out is None or result is out else out.copy_(result)
        finally:
            if staged and q.is_cuda:
                # The GPU reads the pinned bytes in place.
                self._copied.record()
