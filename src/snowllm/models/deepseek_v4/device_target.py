# SPDX-License-Identifier: Apache-2.0
import ctypes as ct

from ... import ops, snow, tensor as st
from ...errors import SnowLLMError
from ...ops._common import _chk, _stream
from ...ops.attention_full import prefill_q_host_map
from ...tensor import scheduling
from ..geometry import COFF


class _State(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in
                ('slot', 'ratio', 'n_comp', 'carry_at', 'carry_bank', 'pages', 'error')]


class _Step(ct.Structure):
    _fields_ = [
        *((name, ct.c_void_p) for name in (
            'state', 'cached', 'length', 'accepted', 'table', 'new_dst', 'cur_row', 'prev_row',
            'out_slots', 'positions', 'keep_dst', 'keep_src', 'comp_lens', 'work')),
        *((name, ct.c_int) for name in (
            'width', 'slots', 'ratio', 'overlap', 'page', 'bank', 'carry', 'rows', 'dummy', 'ratios')),
    ]


class DeepSeekTarget:
    snapshots = False

    def __init__(self, runner, messages):
        self.runner = runner
        if runner.geo.v41 or getattr(runner.geo, 'engram_layer_ids', ()):
            raise SnowLLMError('device verification requires DeepSeek V4 without Engram')
        self.ratios = tuple(sorted(set(runner.geo.compress_ratios) - {0}))
        if self.ratios:
            self.states = messages.reserve('dsv4_state', len(self.ratios) * ct.sizeof(_State) // 4, st.int32)
            self.states.host.zero_()
        width = min(runner.T, 32)
        self.ids = snow.zeros(width, dtype=st.int64, device='cuda')
        self.positions = snow.zeros(3 * width, dtype=st.int64, device='cuda')
        self.slots = snow.zeros(width, dtype=st.int32, device='cuda')
        self.seq = snow.zeros(width, dtype=st.int32, device='cuda')
        self.length, self.slot, self.nacc = snow.zeros(3, 1, dtype=st.int32, device='cuda')
        pages = runner.max_blocks_per_seq
        self.table = snow.zeros(1, pages, dtype=st.int32, device='cuda')
        self.compressed = {r: snow.zeros(1, -(-pages // r), dtype=st.int32, device='cuda')
                           for r in self.ratios}
        self.queries = {}
        values = []
        for w in range(1, width + 1):
            total, qmap = prefill_q_host_map([w])
            self.queries[w] = len(values), total
            values.extend((0, w, *qmap))
        self.constants = snow.tensor(values, dtype=st.int32, device='cuda')

    def bind(self, spec):
        self.spec = spec
        return not spec.windowed

    def propose(self, requests, block):
        from .device_draft import propose
        propose(self.spec, requests, block)

    def reserve_chain(self, request, remaining, lookahead):
        history = self.runner.cache.history
        before = {r: len(history.held[r][request.slot]) for r in self.ratios}
        if not self.reserve(request, remaining + lookahead):
            return False
        if self.spec.grow(request, remaining):
            return True
        for ratio, keep in before.items():
            held = history.held[ratio][request.slot]
            history.blocks[ratio].release(held[keep:])
            del held[keep:]
        return False

    def reserve(self, request, rows):
        end = request.num_cached + rows
        return end <= self.runner.ctx_cap and self.runner.cache.history.reserve(request.slot, end)

    def _state(self, i):
        return _State.from_address(self.states.host.data_ptr() + i * ct.sizeof(_State))

    def prepare(self, request):
        plan, slot = self.runner.cache.plan, request.slot
        inputs = self.runner.history_inputs
        if not 0 <= slot < plan.slots:
            raise SnowLLMError('invalid DeepSeek compression slot')
        with inputs.reading(reuse=True):
            for i, ratio in enumerate(self.ratios):
                pages = plan.history.held[ratio][slot]
                table = self.compressed[ratio]
                done = plan.n_comp[ratio][slot]
                if (done != request.num_cached // ratio or not 0 <= plan.carry_at[ratio][slot] <= done * ratio
                        or plan.carry_bank[ratio][slot] not in (0, 1)):
                    raise SnowLLMError('invalid DeepSeek compression state')
                if len(pages) > table.numel():
                    raise SnowLLMError('DeepSeek compressed table exceeds its context capacity')
                padded = pages + [0] * (table.numel() - len(pages))
                host = inputs.tensor(('compression_table', ratio), padded, st.int32)
                ops.copy_rows(table[0], host)
                state = self._state(i)
                # Zero denotes a capture without a live request.
                state.slot, state.ratio, state.pages = slot + 1, ratio, len(pages)
                state.n_comp, state.error = done, 0
                state.carry_at = plan.carry_at[ratio][slot]
                state.carry_bank = plan.carry_bank[ratio][slot]

    def restore(self, request):
        plan, slot = self.runner.cache.plan, request.slot
        for i, ratio in enumerate(self.ratios):
            state = self._state(i)
            if state.error or state.slot != slot + 1 or state.n_comp != request.num_cached // ratio:
                raise SnowLLMError('DeepSeek compression state does not match the accepted prefix')
            plan.n_comp[ratio][slot] = state.n_comp
            plan.carry_at[ratio][slot] = state.carry_at
            plan.carry_bank[ratio][slot] = state.carry_bank
            state.slot = 0
            if not request.done:
                keep = ops.kv_blocks_for(state.n_comp, plan.block_size)
                held = plan.history.held[ratio][slot]
                plan.blocks[ratio].release(held[keep:])
                del held[keep:]

    def _batch(self, width):
        runner = self.runner
        plan = runner.cache.plan
        inputs = runner.history_inputs
        # Build the same fixed in-place plan as CPU verification and reuse its reserved range buffers.
        saved = plan.state.save(0)
        counts = {r: len(plan.history.held[r][0]) for r in self.ratios}
        with inputs.reading(reuse=True):
            previous = plan.messages
            plan.messages = inputs
            try:
                batch = plan.batch(self.ids[:width], self.positions[:width], [0], [width], [0],
                                   self.table, self.slots[:width], spec=width > 1, is_prefill=False)
            finally:
                plan.messages = previous
                plan.state.load(0, saved)
                for ratio, keep in counts.items():
                    held = plan.history.held[ratio][0]
                    plan.blocks[ratio].release(held[keep:])
                    del held[keep:]
        # The host uses its mapped batch metadata again between chains.
        start, blocks = self.queries[width]
        batch.cu_seqlens = self.constants[start:start+2]
        batch.q_block_map = self.constants[start+2:start+2+2*blocks]
        batch.seq_of_row = self.seq[:width]
        batch.seq_lens, batch.state_indices = self.length, self.slot
        for ratio, pl in batch.plans.items():
            if not pl.inplace or pl.keep_dst is None or pl.table.shape != self.compressed[ratio].shape:
                raise SnowLLMError('DeepSeek verification requires a fixed compression plan')
            pl.table = self.compressed[ratio]
        return batch

    def verification(self, width, tokens, cached):
        if width not in self.queries:
            raise SnowLLMError('invalid DeepSeek verification width')
        _chk(cached, 'cached', st.int64, 1)
        fn = scheduling.dsv4_target(_Step)
        batch = self._batch(width)
        plan = self.runner.cache.plan
        steps = []
        for i, ratio in enumerate(self.ratios):
            pl = batch.plans[ratio]
            ptr = self.states.device.data_ptr() + i * ct.sizeof(_State)
            args = (cached, self.length, self.nacc, pl.table, pl.new_dst, pl.cur_row, pl.prev_row,
                    pl.out_slots, pl.positions, pl.keep_dst, pl.keep_src, pl.comp_lens, pl.n_work_dev)
            steps.append((_Step(ptr, *(v.data_ptr() for v in args), width, plan.slots, ratio,
                                COFF[ratio], plan.block_size, plan.bank(ratio), plan.stride(ratio),
                                pl.n_new, plan.blocks[ratio].total * plan.block_size, len(self.ratios)), pl))

        def forward():
            for step, pl in steps:
                scheduling.check(fn(step, ct.sizeof(_Step), ct.sizeof(_State), 0, _stream()))
                if pl.mask is not None:
                    ops.causal_compress_mask(batch.positions, pl.comp_lens, batch.seq_of_row,
                                             step.ratio, pl.stride, out=pl.mask.flatten())
            return self.runner._forward_eager(batch)

        def commit():
            if steps:
                scheduling.check(fn(steps[0][0], ct.sizeof(_Step), ct.sizeof(_State), 1, _stream()))

        dst = dict(input_ids=batch.input_ids, positions=self.positions[:3 * width].view(3, width),
                   slot_mapping=batch.slot_mapping, seq_lens=batch.seq_lens, state_indices=batch.state_indices,
                   block_tables=self.table)
        return dst, self.nacc, forward, commit
