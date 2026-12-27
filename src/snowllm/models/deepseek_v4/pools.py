# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

from snowllm import tensor as st

from ... import ops
from ...engine.cache import (
    CacheStorage,
    CheckpointLayout,
    PagedHistory,
    PageWindow,
    RequestState,
    StateRows,
    paged_buffers,
    tensor,
)
from ..geometry import COFF, DeepSeekV4Geometry


class Pool:
    paged = True

    def __init__(self, slabs: ops.Slabs, blocks: int, dim: int, block_size: int) -> None:
        self.dim, self.blocks, self.block_size = dim, blocks, block_size
        self.k = paged_buffers(slabs, blocks, block_size, planes=1)[0].view(st.bfloat16)

    def write(self, kv: st.Tensor, slots: st.Tensor) -> None:
        ops.reshape_and_cache(kv, kv, self.k, None, slots, self.dim, self.dim, self.block_size)


class IndexPool:
    paged = False

    def __init__(self, slabs: ops.Slabs, blocks: int, dim: int, block_size: int) -> None:
        self.dim, self.blocks, self.block_size = dim, blocks, block_size
        rows = blocks * block_size
        self.k = tensor(slabs, (rows, dim), st.bfloat16)

    def write(self, rows: st.Tensor, slots: st.Tensor) -> None:
        ops.copy_rows(self.k,rows,dst_index=slots)


class Fp4Pool:
    paged = True

    def __init__(self, slabs: ops.Slabs, blocks: int, block_size: int, *, index: bool = False) -> None:
        self.blocks, self.block_size, self.index = blocks, block_size, index
        self.dim = 128 if index else 512
        self.k = tensor(slabs, (blocks * block_size, ops.dsv41_fp4_row_bytes(index)), st.uint8)

    def write(self, rows: st.Tensor, slots: st.Tensor, *, count: st.Tensor | None = None,
              cos: st.Tensor | None = None, sin: st.Tensor | None = None) -> None:
        ops.dsv41_fp4_pack(rows, self.k, slots, index=self.index, count=count, cos=cos, sin=sin)


class CarryGroup:
    def __init__(self, layers: int, slots: int, window: int, width: int, spare: int = 0,
                 slabs: ops.Slabs | None = None) -> None:
        self.window = window
        self.stride = window + spare
        self.bank = self.stride + spare + 1
        self.dummy = slots * 2 * self.bank
        # The slide kernel skips the sentinel before accessing either buffer.
        shape = (layers, self.dummy, width)
        self.kv = tensor(slabs, shape, st.float32, zero=True)
        self.score = tensor(slabs, shape, st.float32, zero=True)
        self.taken = 0

    def claim(self) -> "Carry":
        i, self.taken = self.taken, self.taken + 1
        return Carry(self, i)

    def slide(self, dst: st.Tensor, src: st.Tensor) -> None:
        ops.dsv4_carry_slide(self.kv, self.score, dst, src, self.dummy)


class Carry:
    def __init__(self, group: CarryGroup, layer: int) -> None:
        self.group = group
        self.kv = group.kv[layer]
        self.score = group.score[layer]


class LayerPools:
    comp: Pool | Fp4Pool | None
    index_k: IndexPool | Fp4Pool | None
    carry: Carry | None
    index_carry: Carry | None

    def __init__(self, geo: DeepSeekV4Geometry, layer: int, raw_blocks: int, comp_blocks: int,
                 carries: dict[tuple[int, bool], CarryGroup], slabs: ops.Slabs, block_size: int) -> None:
        ratio = geo.compress_ratios[layer]
        self.ratio = ratio
        self.raw = Pool(slabs, raw_blocks, geo.kv_dim, block_size)
        self.comp = self.index_k = self.carry = self.index_carry = None
        if not ratio:
            return
        if getattr(geo, "v41", False):
            if layer in geo.kv_source_layers:
                self.comp = Fp4Pool(slabs, comp_blocks + 1, block_size)
                self.index_k = Fp4Pool(slabs, comp_blocks + 1, block_size, index=True)
                self.carry = carries[ratio, False].claim()
            return
        self.comp = Pool(slabs, comp_blocks + 1, geo.kv_dim, block_size)
        self.carry = carries[ratio, False].claim()
        if geo.is_indexed(layer):
            self.index_k = IndexPool(slabs, comp_blocks + 1, geo.index_head_dim, block_size)
            self.index_carry = carries[ratio, True].claim()


def create_cache(geo: DeepSeekV4Geometry, raw_blocks: int, capacities: dict[int, int], block_size: int,
                 slots: int = 1, spec_rows: int = 1, ctx_cap: int = 0, slabs: ops.Slabs | None = None
                 ) -> CacheStorage:
    from .compression import Compression
    slabs = slabs if slabs is not None else ops.Slabs()
    ratios = sorted(r for r in set(geo.compress_ratios) if r)
    history = PagedHistory({r: capacities[r] for r in ratios}, block_size, slots)
    carries = {}
    for r in ratios:
        layers = [i for i, x in enumerate(geo.compress_ratios) if x == r
                  and (not getattr(geo, "v41", False) or i in geo.kv_source_layers)]
        indexed = [] if getattr(geo, "v41", False) else [i for i in layers if geo.is_indexed(i)]
        carries[r, False] = CarryGroup(len(layers), slots, COFF[r]*r,
            COFF[r]*geo.kv_dim, max(0, spec_rows-1), slabs)
        if indexed:
            carries[r, True] = CarryGroup(len(indexed), slots, COFF[r]*r,
                2*geo.index_head_dim, max(0, spec_rows-1), slabs)
    layers = [LayerPools(geo, i, raw_blocks, capacities.get(geo.compress_ratios[i], 1),
                         carries, slabs, block_size) for i in range(geo.num_layers)]
    if getattr(geo, "v41", False):
        for i, lp in enumerate(layers):
            if lp.ratio:
                source = layers[geo.kv_source(i)]
                lp.comp, lp.index_k = source.comp, source.index_k
    parts = [StateRows(t, axis=1, width=2*g.bank)
             for g in sorted(carries.values(), key=id) for t in (g.kv, g.score)]
    ced = None
    if getattr(geo, "v41", False) and geo.kv_source_layers:
        from .ced import EncoderTail
        ced = EncoderTail(geo, slots, slabs, block_size)
        parts.extend(ced.snapshot_parts())
    state = RequestState(parts=parts)
    plan = Compression(geo, raw_blocks, block_size, slots, spec_rows, ctx_cap,
                       history, state, carries)
    plan.ced = ced
    window = -(-geo.sliding_window//block_size) if ratios else 0
    snapshots = CheckpointLayout(
        [PageWindow(lp.raw.k.view(raw_blocks, -1), window, block_size) for lp in layers if window] + parts,
        slabs=slabs)
    return CacheStorage(layers, block_size, slabs=slabs, history=history,
                        state=state, snapshots=snapshots, plan=plan)


def make_cache(geo: DeepSeekV4Geometry, max_len: int, block_size: int, slots: int = 1,
               raw_blocks: int | None = None, spec_rows: int = 1, ctx_cap: int = 0,
               slabs: ops.Slabs | None = None) -> CacheStorage:
    raw = ops.kv_blocks_for(max_len, block_size) if raw_blocks is None else raw_blocks
    capacities = {r: ops.kv_blocks_for(-(-max_len//r), block_size)+slots
                  for r in set(geo.compress_ratios) if r}
    return create_cache(geo, raw, capacities, block_size, slots, spec_rows, ctx_cap or max_len,
                        slabs)
