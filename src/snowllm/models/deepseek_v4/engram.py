# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import struct
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops
from ...checkpoint.reader import RowTable, Shard, host_buffer
from ...errors import SnowLLMError
from ...ops import deepseek41 as native
from .. import ngram
from ..embedding_table import PendingRows, decode_rows, open_embedding_rows

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ...checkpoint.gguf import GGUF
    from ...engine.forward_context import Dsv4Context
    from ..embedding_table import RowBuffer, RowIds, SplitRows
    from .v41 import V41Projection

    TableReader = RowTable | SplitRows
    TokenHashes = list[list[int]]
    Hashes = list[memoryview] | list[TokenHashes | None]


class Table(RowTable):
    def __init__(self, path: str | Path, layer: int, rows: int) -> None:
        shard = Shard(Path(path))
        name = f"layers.{layer}.engram.embed."
        weight, scale = shard.meta[name + "weight"], shard.meta[name + "scale"]
        if (weight["shape"] != [rows, 256] or scale["shape"] != [rows, 8]
                or weight["dtype"] != "F8_E4M3" or scale["dtype"] != "F8_E8M0"):
            raise SnowLLMError(f"{path}: Engram table dimensions or dtypes disagree with the model")
        size = Path(path).stat().st_size - shard.data_start
        for meta, length in ((weight, rows * 256), (scale, rows * 8)):
            start, end = meta["data_offsets"]
            if not 0 <= start <= end <= size or end - start != length:
                raise SnowLLMError(f"{path}: invalid Engram table byte range")
        offsets = tuple(shard.data_start + meta["data_offsets"][0] for meta in (weight, scale))
        super().__init__(path, rows, offsets, (256, 8), merge_gap=16384)

    def read(self, ids: RowIds, destination: RowBuffer | None = None) -> memoryview | bytearray:
        try:
            return super().read(ids, destination)
        except SnowLLMError as error:
            raise SnowLLMError(f'{self.path}: Engram read failed (closed, invalid row or truncated table): {error}') from error


class EngramWorkspace:
    def __init__(self, tables: Sequence[TableReader], chunk: int, decode: int) -> None:
        self.tables = tables
        self.prefill_rows = chunk * 24
        self.rows = max(chunk, decode) * 24
        self.ids_bytes = (self.rows * len(tables) + chunk * 24) * 8
        self.decode_stride = decode * 24
        self.result_bytes = max(chunk * 24 * max(t.row_bytes for t in tables),
                                self.decode_stride * sum(t.row_bytes for t in tables))
        self.nbytes = self.ids_bytes + self.result_bytes + sum(
            t.workspace_bytes(self.rows) for t in set(tables))
        self.pending: Future[RowBuffer] | None = None

    def allocate(self) -> None:
        for table in set(self.tables):
            table.prepare_rows(self.rows)
        ids = host_buffer(self.ids_bytes).cast('q')
        self.ids = [ids[i*self.rows:(i+1)*self.rows] for i in range(len(self.tables))]
        self.next_ids = ids[len(self.tables)*self.rows:]
        self.result = host_buffer(self.result_bytes)

    def wait(self) -> None:
        if self.pending is not None:
            pending, self.pending = self.pending, None
            pending.result()

    def destination(self, layer: int, count: int, prefill: bool) -> memoryview:
        # Prefill uploads each layer before the next read. Graph replay needs all decode layers.
        start = 0 if prefill else self.decode_stride * sum(t.row_bytes for t in self.tables[:layer])
        if count > (self.prefill_rows if prefill else self.decode_stride):
            raise SnowLLMError("Engram request exceeds the planned row capacity")
        return self.result[start:start + count * self.tables[layer].row_bytes]


class Tables:
    tables: list[TableReader]
    constants: dict[str, Sequence[int]]
    _lookahead: PendingRows | None = None
    workspace: EngramWorkspace | None = None

    def __init__(self, g: GGUF) -> None:
        if g.arch == "deepseek41":
            self._embedded(g)
            return
        self.layers = tuple(int(x) for x in cast(list[int], g.need("{arch}.engram.layer_ids")))
        self.pad = int(cast(int, g.need("{arch}.engram.pad_id_compressed")))
        self.ngram = int(cast(int, g.need("{arch}.engram.max_ngram_size")))
        self.heads = int(cast(int, g.need("{arch}.engram.head_count")))
        if self.ngram != 4 or self.heads != 8 or int(cast(int, g.need("{arch}.engram.head_dim"))) != 256:
            raise SnowLLMError("V4.1 Engram requires 2/3/4-grams with eight 256-dimensional heads")
        self.constants = {}
        for key, code in (("token_map", "i"), ("multipliers", "q"), ("primes", "q"), ("offsets", "q")):
            raw = g.read("engram." + key)
            self.constants[key] = struct.unpack("<" + code * (len(raw) // struct.calcsize(code)), raw)
        self.tables = []
        for i, (layer, rows) in enumerate(zip(self.layers, cast(list[int], g.need("{arch}.engram.num_embeddings")))):
            basename = Path(cast(str, g.need(f"{{arch}}.engram.{i}.table_path"))).name
            path = g.path.parent / "deepseek-engram" / basename
            if not path.is_file():
                raise SnowLLMError(f"missing Engram table {path}")
            self.tables.append(Table(path, layer, int(rows)))

    def _embedded(self, g: GGUF) -> None:
        self.layers = tuple(cast(list[int], g.need("{arch}.ple.layers")))
        self.ngram = g.need("{arch}.ple.ngram_size")
        self.heads = g.need("{arch}.ple.heads_per_ngram")
        name = "per_layer_token_embd.weight"
        table = g[name]
        self.constants = {
            "token_map": cast(list[int], g.need("{arch}.engram.token_map")),
            "multipliers": cast(list[int], g.need("{arch}.ple.layer_multipliers")),
            "primes": cast(list[int], g.need("{arch}.ple.head_vocab_sizes")),
            "offsets": cast(list[int], g.need("{arch}.ple.head_offsets")),
        }
        c = self.constants
        pad = cast(int, g.need("{arch}.engram.pad_token_id"))
        if (self.ngram != 4 or self.heads != 8 or len(self.layers) != 2
                or table.quant.name != "IQ4_NL" or table.shape != (sum(c["primes"]), 256)
                or len(c["primes"]) != 48 or len(c["offsets"]) != 48 or len(c["multipliers"]) != 8
                or len(c["token_map"]) != len(cast(list[str], g.need("tokenizer.ggml.tokens")))
                or not 0 <= pad < len(c["token_map"])
                or any(n <= 0 or c["offsets"][i] != sum(c["primes"][:i])
                       for i, n in enumerate(c["primes"]))):
            raise SnowLLMError("invalid deepseek41 Engram layout")
        self.pad = c["token_map"][pad]
        rows = open_embedding_rows(g, name, table.rows, table.nbytes // table.rows, merge_gap=16384)
        self.tables = [cast("TableReader", rows)] * len(self.layers)

    def hash_tokens(self, ids: Iterable[int], previous: Sequence[int] = (), *,
                    out: Sequence[memoryview | list[int]] | None = None, start: int = 0,
                    only: int | None = None) -> tuple[list[TokenHashes], list[int]]:
        c = self.constants
        token_map = c["token_map"]

        def compress(token: int) -> int:
            if not 0 <= token < len(token_map):
                raise SnowLLMError(f"Engram token {token} exceeds vocabulary")
            return token_map[token]

        def parameters(layer: int) -> tuple[Sequence[int], Sequence[int], Sequence[int]]:
            block = slice(layer * 24, (layer + 1) * 24)
            return c["multipliers"][layer*4:layer*4+4], c["primes"][block], c["offsets"][block]

        active = range(len(self.layers)) if only is None else (only,)
        recent = list(previous)
        if not hasattr(ids, '__len__'):
            ids = list(ids)
        ids = cast("Sequence[int]", ids)
        if len(ids) == 1 and out is not None:
            recent.append(compress(ids[0]))
            ctx = (recent[::-1] + [self.pad] * 3)[:4]
            for i, layer in enumerate(active):
                ngram.hash_one(ctx, *parameters(layer), out[i], start=start * 24, wrap=False)
            return [], recent[-3:]

        result = []
        for span, ctx, recent in ngram.windows(ids, recent, 4, self.pad, map_token=compress):
            if out is None:
                rows = np.empty((len(ctx), len(active), 24), dtype=np.int64)
                for i, layer in enumerate(active):
                    ngram.hash_rows(ctx, *parameters(layer), rows[:, i], wrap=False)
                result.extend(rows.tolist())
                continue
            dest = slice((start + span.start) * 24, (start + span.stop) * 24)
            for i, layer in enumerate(active):
                dst = out[i]
                target = (np.empty((len(ctx), 24), dtype=np.int64) if isinstance(dst, list) else
                          np.asarray(dst)[dest].reshape(len(ctx), 24))
                ngram.hash_rows(ctx, *parameters(layer), target, wrap=False)
                if isinstance(dst, list):
                    dst[dest] = target.ravel().tolist()
        return result, recent

    def hashes(self, ctx: Dsv4Context) -> Hashes | None:
        if ops.simulating():
            return None
        assert ctx.cache is not None and ctx.cache.plan is not None
        b, state = ctx.batch, ctx.cache.plan.engram
        if b.batch_size != 1:
            raise SnowLLMError("V4.1 currently requires one request at a time")
        assert b.host_seq_lens is not None
        first = b.host_seq_lens[0] - ctx.M
        previous = () if first == 0 else state["recent"][0]
        if first == 0:
            state["pending"][0] = None
        if first and state["next"][0] != first:
            raise SnowLLMError("Engram history is discontinuous")
        ids = b.host_ids if b.host_ids is not None else b.input_ids.tolist()
        ws = self.workspace
        if ws:
            if ctx.M * 24 > (ws.prefill_rows if b.is_prefill else ws.decode_stride):
                raise SnowLLMError("Engram request exceeds the planned row capacity")
            if self._lookahead is None:
                ws.wait()
        hashes: list[TokenHashes | None] = []
        recent, text_rows = previous, 0
        for lo, hi, image in getattr(ctx, 'modality_runs', ()) or ((0, len(ids), False),):
            if image:
                if not ws:
                    hashes.extend([None] * (hi-lo))
                recent = ()
            else:
                group, recent = self.hash_tokens(ids[lo:hi], recent, out=ws.ids if ws else None, start=text_rows)
                text_rows += hi - lo
                hashes.extend(group)
        if not b.is_prefill and ctx.M > 1:
            state["pending"][0] = (first, tuple(previous),
                                    tuple(self.constants["token_map"][token] for token in ids))
        state["next"][0], state["recent"][0] = first + ctx.M, tuple(recent)
        return [buf[:text_rows*24] for buf in ws.ids] if ws else hashes

    def prepare(self, ctx: Dsv4Context) -> EngramRows | None:
        hashes = self.hashes(ctx)
        if hashes is None:
            return None
        runs = ctx.modality_runs or ((0, ctx.M, False),)
        order = sorted(range(len(self.layers)), key=self.layers.__getitem__) if ctx.batch.is_prefill else ()
        ahead, self._lookahead = self._lookahead, None
        if self.workspace and ahead is not None and (not order or not ahead.matches(cast(memoryview, hashes[order[0]]))):
            self.workspace.wait()
            ahead = None
        return EngramRows(self.tables, hashes, runs, order, ahead, self.workspace)

    def decode_shapes(self, tokens: int):
        return tuple((tokens * 24, table.row_bytes) for table in self.tables)

    def decode_inputs(self, ctx: Dsv4Context) -> tuple[st.Tensor, ...]:
        rows = self.prepare(ctx)
        if rows is None:
            raise SnowLLMError("Engram decode inputs need a live batch")
        return tuple(st.frombuffer(rows._read(i), dtype=st.uint8).view(shape)
                     for i, shape in enumerate(self.decode_shapes(ctx.M)))

    def prefetch_next(self, ctx: Dsv4Context) -> None:
        assert ctx.batch.ple_lookahead is not None and ctx.cache is not None and ctx.cache.plan is not None
        tokens, _ = ctx.batch.ple_lookahead
        layer = self.layers.index(min(self.layers))
        recent = ctx.cache.plan.engram["recent"][0]
        ws = self.workspace
        if ws:
            ws.wait()
            if len(tokens)*24 > len(ws.next_ids):
                raise SnowLLMError("Engram lookahead exceeds the planned row capacity")
            ids = ws.next_ids[:len(tokens)*24]
            self.hash_tokens(tokens, recent, out=(ids,), only=layer)
            self._lookahead = PendingRows.submit(self.tables[layer], ids, ws.destination(layer, len(ids), True))
            ws.pending = self._lookahead.future
        else:
            hashes, _ = self.hash_tokens(tokens, recent)
            ids = [row for token in hashes for row in token[layer]]
            self._lookahead = PendingRows.submit(self.tables[layer], ids)


class EngramRows:
    def __init__(self, tables: Sequence[TableReader], hashes: Hashes,
                 runs: Sequence[tuple[int, int, bool]], order: Iterable[int], ahead: PendingRows | None,
                 workspace: EngramWorkspace | None) -> None:
        self.workspace = workspace
        self.tables, self.hashes, self.runs = tables, hashes, runs
        self.order = iter(order)
        self.pending = None
        self._prefetch(ahead)

    def _ids(self, layer: int) -> memoryview | list[int]:
        if self.workspace:
            return cast(memoryview, self.hashes[layer])
        tokens = cast("list[TokenHashes | None]", self.hashes)
        return [row for token in tokens if token is not None for row in token[layer]]

    def _prefetch(self, ahead: PendingRows | None = None) -> None:
        layer = next(self.order, None)
        if layer is not None:
            ids = self._ids(layer)
            if ahead is not None and ahead.matches(ids):
                self.pending = layer, ahead.future
            elif ids:
                if self.workspace:
                    dst = self.workspace.destination(layer, len(ids), True)
                    self.workspace.pending = self.tables[layer].submit(ids, destination=dst)
                    self.pending = layer, self.workspace.pending
                else:
                    self.pending = layer, self.tables[layer].submit(ids)

    def _read(self, layer: int) -> RowBuffer | bytearray:
        if self.pending is None:
            ids = self._ids(layer)
            if self.workspace:
                return self.tables[layer].read(ids, self.workspace.destination(layer, len(ids), False))
            return self.tables[layer].read(ids)
        planned, future = self.pending
        self.pending = None
        if planned != layer:
            raise SnowLLMError("Engram prefetch order disagrees with layer execution")
        if self.workspace:
            self.workspace.pending = None
        return future.result()

    def upload(self, layer: int, raw: st.Tensor) -> None:
        data, offset = None, 0
        for lo, hi, image in self.runs:
            target = raw[lo*24:hi*24]
            if image:
                target.zero_()
            else:
                if data is None:
                    data = self._read(layer)
                end = offset + target.nbytes
                ops.copy_from_host(target, data[offset:end])
                offset = end
        del data
        self._prefetch()


class Engram(nn.Module):
    def __init__(self, tables: Tables, layer: int, projection: V41Projection, gate_weight: st.Tensor) -> None:
        super().__init__()
        self.tables, self.layer = tables, tables.layers.index(layer)
        self.projection, self.gate_weight = projection, gate_weight

    def forward(self, ctx: Dsv4Context, streams: st.Tensor, rows: EngramRows | None) -> None:
        a = ctx.arena
        with a.frame():
            table = self.tables.tables[self.layer]
            raw = a.new(ctx.M * 24, table.row_bytes, dtype=st.uint8)
            if ctx.batch.engram_inputs:
                ops.copy_tensor(raw, ctx.batch.engram_inputs[self.layer])
            elif rows is not None:
                rows.upload(self.layer, raw)
            if isinstance(table, Table):
                embeddings = native.engram_unpack(raw, arena=a)
            else:
                embeddings = a.new(ctx.M, 6144)
                decode_rows(raw, 'IQ4_NL', embeddings)
            projected = self.projection(ctx, embeddings)
            for lo, hi, image in getattr(ctx, 'modality_runs', ()) or ((0, ctx.M, False),):
                if not image:
                    native.engram_gate(streams[lo:hi], projected[lo:hi], self.gate_weight, out=streams[lo:hi], eps=ctx.eps)
