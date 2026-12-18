# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import array
import itertools

import torch

from .. import ops
from .request import Request

assert array.array("i").itemsize == 4
assert array.array("q").itemsize == 8


def i32_row(x: list[int]) -> torch.Tensor:
    if not x:
        return torch.empty(0, dtype=torch.int32)
    return torch.frombuffer(array.array("i", x), dtype=torch.int32)


def pad_table(rows: list[list[int]], width: int = 0) -> torch.Tensor:
    w = max(width, max((len(x) for x in rows), default=1) or 1)
    t = torch.zeros(len(rows), w, dtype=torch.int32)
    for i, x in enumerate(rows):
        t[i, : len(x)] = i32_row(x)
    return t.to("cuda")


def slot_mapping(bt: torch.Tensor, rows: list[tuple[int, int]], block_size: int) -> torch.Tensor:
    seq = torch.tensor([b for b, _ in rows], dtype=torch.int32, device="cuda")
    pos = torch.tensor([p for _, p in rows], dtype=torch.int32, device="cuda")
    return ops.resolve_slots(bt, seq, pos, block_size)


def block_tables(batch: list[Request]) -> torch.Tensor:
    return pad_table([r.blocks for r in batch])


class BlockTableUpdates:
    def __init__(self, table):
        self.table = table
        self.views = {}
        self.rows = [(0, 0, 0, 0)] * table.shape[0]

    def view(self, count):
        # Stable views distinguish scheduler rows from windowed and synthetic tables.
        if count not in self.views:
            self.views[count] = self.table[:count]
        return self.views[count]

    def changed(self, row, start, end):
        generation, _, _, extent = self.rows[row]
        self.rows[row] = (generation + 1, start, end, max(extent, end))


class TableMirror:
    def __init__(self, rows: int, width: int, *, allow_holes: bool = False) -> None:
        from .host_io import pinned_tensor
        self.host = pinned_tensor((rows,width),torch.int32).zero_()
        self.dev = torch.zeros(rows, width, dtype=torch.int32, device="cuda")
        self.done = torch.cuda.Event()
        self.updates = BlockTableUpdates(self.dev)
        self.allow_holes = allow_holes
        self.owner: list[list[int] | None] = [None] * self.dev.shape[0]
        self.n = [0] * self.dev.shape[0]

    def forget(self) -> None:
        for row in range(len(self.n)):
            self.owner[row], self.n[row] = None, 0
            self.updates.changed(row, 0, self.dev.shape[1])

    def __call__(self, lists: list[list[int]]) -> torch.Tensor:
        synced = False
        for i, x in enumerate(lists):
            lo = self.n[i] if self.owner[i] is x else 0
            if len(x) > lo:
                if not synced:
                    self.done.synchronize()
                    synced = True
                self.host[i, lo:len(x)] = i32_row(x[lo:])
                if self.allow_holes:
                    # Masked native attention loads still need an addressable page.
                    self.host[i, lo:len(x)].clamp_min_(0)
                self.dev[i, lo:len(x)].copy_(self.host[i, lo:len(x)], non_blocking=True)
                self.updates.changed(i, lo, len(x))
            self.owner[i], self.n[i] = x, len(x)
        if synced:
            self.done.record()
        return self.updates.view(len(lists))


class Staging:
    def __init__(self, capacity=0) -> None:
        self.cap = 0
        self.done = torch.cuda.Event()
        self.fixed = bool(capacity)
        self.reserve(capacity)

    def reserve(self, n):
        if n <= self.cap:
            return
        if self.cap and self.fixed:
            raise ops.SnowLLMError("scheduler batch exceeds its planned capacity")
        from .host_io import pinned_tensor
        size = max(n, 2*self.cap)
        h64 = pinned_tensor((size,), torch.int64)
        h32 = pinned_tensor((size,), torch.int32)
        d64 = torch.empty(size, dtype=torch.int64, device='cuda')
        d32 = torch.empty(size, dtype=torch.int32, device='cuda')
        self.cap, self.h64, self.h32, self.d64, self.d32 = size, h64, h32, d64, d32

    def __call__(self, i64s: tuple[list[int], ...],
                 i32s: tuple[list[int], ...]) -> list[torch.Tensor]:
        n = max(sum(map(len, i64s)), sum(map(len, i32s)))
        self.done.synchronize()
        self.reserve(n)
        out = []
        for h, d, parts, code in ((self.h64, self.d64, i64s, "q"),
                                  (self.h32, self.d32, i32s, "i")):
            flat = array.array(code, itertools.chain.from_iterable(parts))
            if flat:
                h[:len(flat)] = torch.frombuffer(flat, dtype=h.dtype)
                d[:len(flat)].copy_(h[:len(flat)], non_blocking=True)
            at = 0
            for x in parts:
                out.append(d[at:at + len(x)])
                at += len(x)
        self.done.record()
        return out


class BlockAllocator:
    def __init__(self, num_blocks: int, block_size: int, ring: int = 0) -> None:
        self.free = list(range(num_blocks))
        self.total = num_blocks
        self.ref = [0] * num_blocks
        self.ring = ring
        self.block_size = block_size

    def alloc(self, n: int) -> list[int] | None:
        want = min(n, self.ring) if self.ring else n
        if want > len(self.free):
            return None
        out = [self.free.pop() for _ in range(want)]
        for b in out:
            self.ref[b] = 1
        return [out[i % want] for i in range(n)] if self.ring and n > want else out

    def retain(self, blocks: list[int]) -> list[int]:
        for b in blocks:
            self.ref[b] += 1
        return list(blocks)

    def release(self, blocks: list[int]) -> None:
        if self.ring:
            blocks = blocks[:self.ring]
        for b in blocks:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)

    def ensure(self, blocks: list[int], count: int) -> bool:
        physical = min(count, self.ring) if self.ring else count
        extra = max(0, physical-len(blocks))
        if extra > len(self.free):
            return False
        if extra:
            blocks.extend(self.alloc(extra))
        if self.ring:
            while len(blocks) < count:
                blocks.append(blocks[len(blocks) % self.ring])
        return True

    def grow(self, r: Request, n: int = 1) -> bool:
        return self.ensure(r.blocks, ops.kv_blocks_for(r.num_cached+n, self.block_size))


class StateSlots:
    def __init__(self, max_num_seqs: int, T: int, dummy: int) -> None:
        self.T = T
        self.free = list(range(max_num_seqs))
        self._dummy = dummy

    def take(self, r: Request) -> None:
        r.slot = self.free.pop()
        r.state_head = ops.linear_state_slots(r.slot, -1, 1, self.T)[0]

    def give_back(self, r: Request) -> None:
        self.free.append(r.slot)

    def name(self, r: Request, rows: int) -> list[int]:
        return ops.linear_state_slots(r.slot, r.state_head, rows, self.T)

    def dummy_indices(self, n: int) -> torch.Tensor:
        return ops.metadata_ranges([(torch.int32,[(self._dummy,0,n)])])[0]
