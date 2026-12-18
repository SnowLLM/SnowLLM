# SPDX-License-Identifier: Apache-2.0

import struct
from pathlib import Path

import torch
from torch import nn

from ... import ops
from ...errors import SnowLLMError
from ...checkpoint.reader import RowTable, Shard, host_buffer
from ...ops import deepseek41 as native


class Table(RowTable):
    def __init__(self, path, layer, rows):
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

    def read(self, ids, destination=None):
        try:
            return super().read(ids, destination)
        except SnowLLMError as error:
            raise SnowLLMError(f'{self.path}: Engram read failed (closed, invalid row or truncated table): {error}') from error


class EngramWorkspace:
    def __init__(self, tables, chunk, decode):
        self.tables = tables
        self.prefill_rows = chunk * 24
        self.rows = max(chunk, decode) * 24
        self.ids_bytes = (self.rows * len(tables) + chunk * 24) * 8
        self.decode_stride = decode * 24
        self.result_bytes = max(chunk * 24 * max(t.row_bytes for t in tables),
                                self.decode_stride * sum(t.row_bytes for t in tables))
        self.nbytes = self.ids_bytes + self.result_bytes + sum(
            t.workspace_bytes(self.rows) for t in set(tables))
        self.pending = None

    def allocate(self):
        for table in set(self.tables):
            table.prepare_rows(self.rows)
        ids = host_buffer(self.ids_bytes).cast('q')
        self.ids = [ids[i*self.rows:(i+1)*self.rows] for i in range(len(self.tables))]
        self.next_ids = ids[len(self.tables)*self.rows:]
        self.result = host_buffer(self.result_bytes)

    def wait(self):
        if self.pending is not None:
            pending, self.pending = self.pending, None
            pending.result()

    def destination(self, layer, count, prefill):
        # Prefill uploads each layer before the next read. Graph replay needs all decode layers.
        start = 0 if prefill else self.decode_stride * sum(t.row_bytes for t in self.tables[:layer])
        if count > (self.prefill_rows if prefill else self.decode_stride):
            raise SnowLLMError("Engram request exceeds the planned row capacity")
        return self.result[start:start + count * self.tables[layer].row_bytes]


class Tables:
    _lookahead = None
    workspace = None

    def __init__(self, g):
        if g.arch == "deepseek41":
            self._embedded(g)
            return
        self.layers = tuple(int(x) for x in g.need("{arch}.engram.layer_ids"))
        self.pad = int(g.need("{arch}.engram.pad_id_compressed"))
        self.ngram = int(g.need("{arch}.engram.max_ngram_size"))
        self.heads = int(g.need("{arch}.engram.head_count"))
        if self.ngram != 4 or self.heads != 8 or int(g.need("{arch}.engram.head_dim")) != 256:
            raise SnowLLMError("V4.1 Engram requires 2/3/4-grams with eight 256-dimensional heads")
        self.constants = {}
        for key, code in (("token_map", "i"), ("multipliers", "q"), ("primes", "q"), ("offsets", "q")):
            raw = g.read("engram." + key)
            self.constants[key] = struct.unpack("<" + code * (len(raw) // struct.calcsize(code)), raw)
        self.tables = []
        for i, (layer, rows) in enumerate(zip(self.layers, g.need("{arch}.engram.num_embeddings"))):
            basename = Path(g.need(f"{{arch}}.engram.{i}.table_path")).name
            path = g.path.parent / "deepseek-engram" / basename
            if not path.is_file():
                raise SnowLLMError(f"missing Engram table {path}")
            self.tables.append(Table(path, layer, int(rows)))

    def _embedded(self, g):
        self.layers = tuple(g.need("{arch}.ple.layers"))
        self.ngram = g.need("{arch}.ple.ngram_size")
        self.heads = g.need("{arch}.ple.heads_per_ngram")
        name = "per_layer_token_embd.weight"
        table = g[name]
        self.constants = {
            "token_map": g.need("{arch}.engram.token_map"),
            "multipliers": g.need("{arch}.ple.layer_multipliers"),
            "primes": g.need("{arch}.ple.head_vocab_sizes"),
            "offsets": g.need("{arch}.ple.head_offsets"),
        }
        c = self.constants
        pad = g.need("{arch}.engram.pad_token_id")
        if (self.ngram != 4 or self.heads != 8 or len(self.layers) != 2
                or table.quant.name != "IQ4_NL" or table.shape != (sum(c["primes"]), 256)
                or len(c["primes"]) != 48 or len(c["offsets"]) != 48 or len(c["multipliers"]) != 8
                or len(c["token_map"]) != len(g.need("tokenizer.ggml.tokens"))
                or not 0 <= pad < len(c["token_map"])
                or any(n <= 0 or c["offsets"][i] != sum(c["primes"][:i])
                       for i, n in enumerate(c["primes"]))):
            raise SnowLLMError("invalid deepseek41 Engram layout")
        self.pad = c["token_map"][pad]
        path, offset = g.file_of(name), g.file_offset(name)
        if offset + table.nbytes > path.stat().st_size:
            raise SnowLLMError(f"{path}: truncated Engram table")
        rows = RowTable(path, table.rows, (offset,), (table.nbytes // table.rows,), merge_gap=16384)
        self.tables = [rows] * len(self.layers)

    def hash_tokens(self, ids, previous=(), *, out=None, start=0, only=None):
        c = self.constants
        recent, result = list(previous), []
        active = range(len(self.layers)) if only is None else (only,)
        for index, token in enumerate(ids, start):
            if not 0 <= token < len(c["token_map"]):
                raise SnowLLMError(f"Engram token {token} exceeds vocabulary")
            recent.append(c["token_map"][token])
            tokens = [recent[-1 - shift] if shift < len(recent) else self.pad for shift in range(4)]
            layers = [] if out is None else None
            for layer in active:
                rolling = tokens[0] * c["multipliers"][layer * 4]
                hashes = [] if out is None else out[layer if only is None else 0]
                for shift in range(1, 4):
                    rolling ^= tokens[shift] * c["multipliers"][layer * 4 + shift]
                    for head in range(8):
                        at = layer * 24 + (shift - 1) * 8 + head
                        value = rolling % c["primes"][at] + c["offsets"][at]
                        if out is None:
                            hashes.append(value)
                        else:
                            hashes[index*24 + (shift-1)*8 + head] = value
                if out is None:
                    layers.append(hashes)
            if out is None:
                result.append(layers)
            recent = recent[-3:]
        return result, recent

    def hashes(self, ctx):
        trace = ops.tracing()
        if trace is not None and not trace.launch:
            return None
        b, state = ctx.batch, ctx.cache.plan.engram
        if b.batch_size != 1:
            raise SnowLLMError("V4.1 currently requires one request at a time")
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
        hashes, recent, text_rows = [], previous, 0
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

    def prepare(self, ctx):
        hashes = self.hashes(ctx)
        if hashes is None:
            return None
        runs = ctx.modality_runs or ((0, ctx.M, False),)
        order = sorted(range(len(self.layers)), key=self.layers.__getitem__) if ctx.batch.is_prefill else ()
        ahead, self._lookahead = self._lookahead, None
        if self.workspace and ahead is not None and (not order or hashes[order[0]] != ahead[0]):
            self.workspace.wait()
            ahead = None
        return EngramRows(self.tables, hashes, runs, order, ahead, self.workspace)

    def decode_inputs(self, ctx):
        rows = self.prepare(ctx)
        return tuple(torch.frombuffer(rows._read(i), dtype=torch.uint8).view(ctx.M * 24, table.row_bytes)
                     for i, table in enumerate(self.tables))

    def prefetch_next(self, ctx):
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
            ws.pending = self.tables[layer].submit(ids, destination=ws.destination(layer, len(ids), True))
            self._lookahead = ids, ws.pending
        else:
            hashes, _ = self.hash_tokens(tokens, recent)
            ids = [row for token in hashes for row in token[layer]]
            self._lookahead = ids, self.tables[layer].submit(ids)


class EngramRows:
    def __init__(self, tables, hashes, runs, order, ahead, workspace):
        self.workspace = workspace
        self.tables, self.hashes, self.runs = tables, hashes, runs
        self.order = iter(order)
        self.pending = None
        self._prefetch(ahead)

    def _ids(self, layer):
        if self.workspace:
            return self.hashes[layer]
        return [row for token in self.hashes if token is not None for row in token[layer]]

    def _prefetch(self, ahead=None):
        layer = next(self.order, None)
        if layer is not None:
            ids = self._ids(layer)
            if ahead is not None and ids == ahead[0]:
                self.pending = layer, ahead[1]
            elif ids:
                if self.workspace:
                    dst = self.workspace.destination(layer, len(ids), True)
                    self.workspace.pending = self.tables[layer].submit(ids, destination=dst)
                    self.pending = layer, self.workspace.pending
                else:
                    self.pending = layer, self.tables[layer].submit(ids)

    def _read(self, layer):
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

    def upload(self, layer, raw):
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
    def __init__(self, tables, layer, projection, gate_weight):
        super().__init__()
        self.tables, self.layer = tables, tables.layers.index(layer)
        self.projection, self.gate_weight = projection, gate_weight

    def forward(self, ctx, streams):
        a = ctx.arena
        with a.frame():
            table = self.tables.tables[self.layer]
            raw = a.new(ctx.M * 24, table.row_bytes, dtype=torch.uint8)
            if ctx.batch.engram_inputs:
                ops.copy_tensor(raw, ctx.batch.engram_inputs[self.layer])
            elif ctx.engram_rows is not None:
                ctx.engram_rows.upload(self.layer, raw)
            embeddings = a.new(ctx.M, 6144)
            if isinstance(table, Table):
                native.engram_unpack(raw, embeddings)
            else:
                ops.ple_iq4nl_to_bf16(raw.view(-1), embeddings)
            projected = self.projection(ctx, embeddings)
            for lo, hi, image in getattr(ctx, 'modality_runs', ()) or ((0, ctx.M, False),):
                if not image:
                    native.engram_gate(streams[lo:hi], projected[lo:hi], self.gate_weight, streams[lo:hi], ctx.eps)
