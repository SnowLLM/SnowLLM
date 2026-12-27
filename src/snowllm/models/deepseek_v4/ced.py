# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops
from ...engine.cache import StateRows, tensor
from ..geometry import V41_MOE_CHUNK

if TYPE_CHECKING:
    from ...engine.forward_context import Batch, Dsv4Context
    from ..geometry import DeepSeekV4Geometry


class EncoderTail:
    def __init__(self, geo: DeepSeekV4Geometry, slots: int, slabs: ops.Slabs, block_size: int) -> None:
        self.window = geo.sliding_window
        self.block_size = block_size
        self.streams = tensor(slabs, (slots, self.window, geo.hc_mult, geo.hidden), st.bfloat16)
        self.pre = tensor(slabs, (slots, self.window, geo.hc_mult), st.float32)
        self.ids = tensor(slabs, (slots, self.window), st.int64)
        self.positions = tensor(slabs, (slots, self.window), st.int64)
        self.mapping = tensor(slabs, (slots, self.window), st.int32)
        self.logical = tensor(slabs, (self.window,), st.int32)
        self.sequences = tensor(slabs, (self.window,), st.int32)
        self.cumulative = tensor(slabs, (2,), st.int32)
        self.last = tensor(slabs, (1,), st.int32)

    def snapshot_parts(self) -> tuple[StateRows, ...]:
        return tuple(StateRows(t) for t in (self.streams, self.pre, self.ids, self.positions))

    def append(self, ctx: Dsv4Context, streams: st.Tensor, pre_mix: st.Tensor) -> None:
        b, a = ctx.batch, ctx.arena
        assert b.host_seq_lens is not None
        first = b.host_seq_lens[0] - ctx.M
        take = min(ctx.M, self.window)
        keep = b.ced_keep
        slot = 0
        for dest, source in ((self.streams[slot], streams), (self.pre[slot], pre_mix),
                             (self.ids[slot], b.input_ids), (self.positions[slot], b.positions)):
            if keep:
                # The retained prefix overlaps its destination; stage it inside the planned arena.
                with a.frame():
                    saved = a.copy(dest[min(first, self.window) - keep:min(first, self.window)])
                    ops.copy_tensor(dest[:keep], saved)
            ops.copy_tensor(dest[keep:keep + take], source[-take:])

    def retained(self, batch: Batch) -> int:
        rows = batch.input_ids.numel()
        assert batch.host_seq_lens is not None
        return min(batch.host_seq_lens[0] - rows, max(0, self.window - rows))

    def batch(self, source: Batch) -> Batch:
        assert source.host_seq_lens is not None
        end = source.host_seq_lens[0]
        rows = min(end, self.window)
        ops.fill_ranges_(((self.sequences, 0, 0), (self.cumulative, 0, rows),
                          (self.last, rows - 1, 0), (self.logical[:rows], end - rows, 1)))
        ops.resolve_slots(source.block_tables, self.sequences[:rows], self.logical[:rows],
                          self.block_size, out=self.mapping[0, :rows])
        return replace(source, embeds=None, embed_rows=None, input_ids=self.ids[0, :rows], positions=self.positions[0, :rows],
                       slot_mapping=self.mapping[0, :rows], seq_of_row=self.sequences[:rows],
                       cu_seqlens=self.cumulative, host_cu_seqlens=[0, rows], host_ids=None,
                       num_tokens=rows, last_row=self.last, total_q_blocks=0, q_block_map=None,
                       inplace=False, split=False, ced_stage="replay", swa_start=end - rows,
                       v41_microbatches=-(-rows // V41_MOE_CHUNK))
