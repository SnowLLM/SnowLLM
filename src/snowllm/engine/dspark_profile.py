# SPDX-License-Identifier: Apache-2.0

import contextlib
import statistics
import time

from snowllm import tensor as st

from .. import ops, term
from ..defaults import SPEC_MAX_STEP_ROWS
from .dspark_schedule import StepCost
from .forward_context import i32, positions
from .inputs import synthetic_batch
from .block_manager import slot_mapping
from .request import Request, SamplingParams
from .speculative.dflash import DFlashDecoder


def elapsed(run, *, warmup=False):
    run()
    if warmup:
        return 0.
    samples = []
    for _ in range(3):
        st.cuda.synchronize()
        start = time.perf_counter()
        run()
        st.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def profile(decoder, *, warmup=False):
    runner = decoder.runner
    max_batch = min(runner.max_num_seqs, SPEC_MAX_STEP_ROWS)
    shapes = decoder.decode_shapes(max_batch)
    checkpoint_draft = isinstance(decoder, DFlashDecoder)
    action = 'warming up DSpark verification' if warmup else 'profiling DSpark verification costs'
    print(f'{term.stamp()} {action} ({len(shapes)} shapes) ...', flush=True)
    try:
        for B in range(1, max_batch + 1):
            page = runner.block_size
            raw_blocks = runner.num_kv_blocks if checkpoint_draft else runner.cache.plan.raw_blocks
            pages = min(raw_blocks, decoder.blocks.total) // B
            if not checkpoint_draft:
                pages = min(pages, runner.ring_blocks)
            c = min(page, runner.max_prefill_tokens, pages * page - decoder.block - 1)
            if c < 1:
                break
            nb = ops.kv_blocks_for(c+decoder.block+1, page)
            bt = i32([[i*nb+j for j in range(nb)] for i in range(B)])
            # The timed proposal follows prefill and one committed target decode.
            requests = [Request([0]*c, SamplingParams(), out=[0, 0], num_prefilled=c, slot=i)
                        for i in range(B)]
            try:
                draft_bt = decoder._draft_table(requests)
                if not checkpoint_draft:
                    for r in requests:
                        runner.cache.reset(r.slot)
                        if not runner.cache.history.reserve(r.slot, c+decoder.block+1):
                            raise RuntimeError('DSpark profiling could not reserve synthetic history')
                group = max(1, runner.max_prefill_tokens // c)
                for lo in range(0, B, group):
                    hi = min(B, lo+group)
                    if checkpoint_draft:
                        table = bt[lo:hi].contiguous()
                        rows = [(i, t) for i in range(hi-lo) for t in range(c)]
                        total, qmap = ops.prefill_q_plan([c]*(hi-lo))
                        # The no-logits prefill plan reserves one unused head row.
                        warm = synthetic_batch([c]*(hi-lo), nb, block_tables=table,
                            positions=positions([p for _, p in rows]),
                            slot_mapping=slot_mapping(table, rows, page),
                            state_indices=list(range(lo, hi)), last_row=[(hi-lo)*c-1],
                            is_prefill=True, need_logits=False, total_q_blocks=total, q_block_map=qmap)
                    else:
                        warm = runner.runtime._warm_prefill(runner, lo, c, bt[lo:hi].contiguous())
                    runner.forward(warm)
                    decoder._write_ctx((hi-lo)*c,
                        [i for i in range(lo, hi) for _ in range(c)],
                        list(range(c))*(hi-lo), list(range(c))*(hi-lo), draft_bt)
                # Only the last target row per request is committed when no draft is accepted.
                if checkpoint_draft:
                    total, qmap = ops.prefill_q_plan([1]*B)
                    warm = synthetic_batch([1]*B, nb, block_tables=bt,
                        positions=positions([c]*B), slot_mapping=slot_mapping(bt, [(i,c) for i in range(B)], page),
                        seq_lens=[c+1]*B, host_seq_lens=[c+1]*B,
                        state_indices=list(range(B)), num_accepted=[1]*B,
                        roll_forward=runner.roll_forward, chunk_decode=True, total_q_blocks=total, q_block_map=qmap,
                        varlen_decode=runner.roll_forward and B > 1)
                else:
                    warm = runner.runtime._warm_decode(runner, B, 1, c, bt)
                runner.forward(warm)
                def draft_step():
                    decoder._write_ctx(B, list(range(B)), [c]*B, [c]*B, draft_bt)
                    if checkpoint_draft:
                        decoder._draft_blocks(requests)
                    else:
                        decoder._block(requests, draft_bt)
                draft = elapsed(draft_step, warmup=warmup)
                eager, graphs = {}, {}
                for shape in (s for s in shapes if s.B == B):
                    with contextlib.closing(runner._graph_cases(shape)) as cases:
                        for case in cases:
                            rows = sum(shape.lengths) if shape.lengths else B * shape.T
                            state = None if checkpoint_draft else runner.cache.state
                            saved = [state.save(slot) for slot in range(B)] if state is not None else []
                            def run():
                                if state is not None:
                                    for slot, metadata in enumerate(saved):
                                        state.load(slot, metadata)
                                return case.run()
                            eager[rows] = elapsed(run, warmup=warmup)
                            record = runner.graphs.get(case.key)
                            if record is not None:
                                graphs[rows] = elapsed(lambda: record.replay(case.inputs.tensors), warmup=warmup)
                if not warmup:
                    decoder.costs[B] = StepCost(eager, graphs, draft)
                    print(f'{term.stamp()}   DSpark R={B}: draft {draft*1000:.2f} ms, '
                          f'verify {min(eager):d}..{max(eager):d} rows, '
                          f'{len(graphs)} graph points', flush=True)
            finally:
                for r in requests:
                    decoder.release(r)
                    runner.release(r.slot)
        if warmup:
            st.cuda.synchronize()
    finally:
        decoder.scheduler.reset()
        decoder.tables.forget()
        decoder.draft_tables.forget()
        runner._init_stats()
