# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

import array
from collections.abc import Generator, Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import numpy as np

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import lib
from ...checkpoint.sampling import recommended_sampling
from ...engine.forward_context import (
    PLAN_MTP_DECODE,
    PLAN_MTP_SELECTED,
    Batch,
    DecodeShape,
    Qwen4ExpContext,
    i64,
)
from ...engine.host_io import HostArena
from ...engine.inputs import i32, synthetic_batch
from ...engine.paged import PagedRuntime
from ...engine.prefix_cache import Qwen4ExpResidue
from ...engine.request import Request
from ...engine.resources import ActivationProbe
from ...engine.speculative.state import MtpState
from ...ops.attention_full import prefill_q_host_map
from ...trace import span
from ..embedding_stream import IQ4ReadSlot, IQ4ReadStream
from . import mtp_tail
from .device_ple import DevicePle
from .ple import decode_ngram_rows, ngram_rows

if TYPE_CHECKING:
    from ...engine.graphs import GraphCase
    from ...engine.runner import Runner

    QsaJob = tuple[int, int, int, int, st.Tensor, st.Tensor, int, st.Tensor]

GATHER_CHUNK = 4096


class QsaMetadata:
    def __init__(self, prefill: int, decode: int) -> None:
        self.decode = snow.empty(decode, dtype=st.int32, device="cuda")
        self.inputs = HostArena(fixed=True)
        self.prefill = self.inputs.reserve('qsa', prefill, st.int32)
        self.key: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self.jobs: list[QsaJob] = []


class StreamState(MtpState):
    adaptive_sources = True
    probe_margin = True
    graph_presence = recommended_sampling("qwen4-35b-a3b")[1]["presence_penalty"]
    proposal_graphs = True

    def reserve(self, window: int) -> None:
        runner = self.runner
        if runner.geo.hidden == 2048:
            self.max_native_depth = 7
        self.indexer = getattr(runner.model.mtp.layer.attn, "indexer", None)
        if self.indexer is None:
            self.scratch_states = snow.full((runner.max_num_seqs,), runner.dummy_slot,
                                            dtype=st.int32, device="cuda")
        else:
            self.messages.reserve("draft_states", runner.max_num_seqs, st.int32)
            first = runner.dummy_slot + 1
            self.scratch_states = i32(list(range(first, first + runner.max_num_seqs)))
            self.selected_states = snow.empty_like(self.scratch_states)

    def prepare(self, requests: list[Request], batch: Batch, accepted: st.Tensor) -> st.Tensor:
        streams = self.runner.trunk_streams
        assert streams is not None
        return streams[:batch.num_tokens]

    def scratch(self, requests: list[Request], batch: Batch | None = None) -> st.Tensor:
        n = batch.batch_size if batch is not None else len(requests)
        if self.indexer is not None:
            if batch is None:
                states = self.messages.tensor("draft_states", [r.state_head for r in requests], st.int32)
            else:
                assert batch.last_row is not None
                states = ops.gather_rows(batch.state_indices, batch.last_row, out=self.selected_states[:n])
            # Only the accepted row of each sequence seeds the speculative indexer.
            end = self.runner.dummy_slot + 1
            for field in (self.indexer.carry, self.indexer.carry_pos):
                ops.copy_rows(field[end:end + n].flatten(1), field[:end].flatten(1), src_index=states)
        return self.scratch_states[:n]

    def resume(self) -> tuple[st.Tensor, st.Tensor]:
        streams = self.runner.mtp_streams
        assert streams is not None
        return self.scratch_states[:1], streams[:1]


class Qwen4ExpRuntime(PagedRuntime):
    auto_yarn = True
    qsa = True
    supports_scaled_rope = hasattr(lib, 'snowllm_qwen4exp_qsa_produce_snapshot_scaled')
    uniform_verification = True
    mtp_state = StreamState

    def supports_device_decode(self, runner: Runner) -> bool:
        if runner.draft_geo is not None:
            return runner.draft_options is not None
        return not runner.num_spec or (runner.num_spec == 31 and runner.geo.hidden == 2048
                                       and runner.slots_per_request == runner.T)

    def _graph_cases(self, runner: Runner, shape: DecodeShape) -> Generator[GraphCase, None, None]:
        if shape.lengths:
            raise ops.SnowLLMError("Flash-Next decode graphs require a common verification width")
        yield from super()._graph_cases(runner, shape)

    def configure(self, runner: Runner) -> None:
        runner.ple_table = runner.model.ple_table
        runner.device_ple = None
        super().configure(runner)
        if runner.num_spec and runner.model.mtp is not None:
            runner._variable_decode = True
        if runner.tap_layers:
            # PLE history and QSA carry select the snapshot after the accepted token.
            runner.roll_forward = False
            runner.slots_per_request = runner.num_spec + 1

    def setup_resources(self, runner: Runner) -> None:
        super().setup_resources(runner)
        if not self._qsa(runner):
            return

        def allocate(slabs):
            runner._qsa_metadata = self._allocate_qsa_metadata(runner, runner.max_prefill_tokens)

        resources = runner.resources
        resources.support += (resources.add(allocate, [(runner, ('_qsa_metadata',))]),)

    def _alloc_hidden(self, runner: Runner, rows: int) -> None:
        _, prefill_bytes, _ = self._ple_layout(runner, rows, True, reserve=True)
        _, decode_bytes, _ = self._ple_layout(runner, min(rows, runner.decode_rows), False, reserve=True)
        ple_rows = max(rows, max(prefill_bytes, decode_bytes) // (2 * runner.geo.ple_embed_dim))
        runner.ple_emb = snow.zeros(ple_rows, runner.geo.ple_embed_dim, dtype=st.bfloat16,
                                   device="cuda")
        if runner.model.mtp is not None:
            self._alloc_streams(runner, rows)
        runner.ple_gather_buffer = None
        if runner.ple_table is not None:
            chunk = min(rows, GATHER_CHUNK)
            packed = bool(prefill_bytes or decode_bytes)
            if packed or runner.ple_table.quant == 'F8_E4M3':
                runner.ple_gather_buffer = snow.empty(chunk, runner.geo.ple_embed_dim,
                                                     dtype=st.float32, device='cuda')
            table = runner.ple_table
            if table.quant == 'IQ4_NL':
                table.file_stream = IQ4ReadStream.create(table.reader, rows, runner.geo.ple_heads * table.row_bytes)
            try:
                table.reserve_gather(chunk, packed=packed, capacity=rows)
                runner.device_ple = DevicePle.reserve(runner, table)
            except BaseException:
                runner.ple_table.release_gather()
                raise

    def _alloc_mtp_hidden(self, runner: Runner) -> None:
        runner.mtp_h = snow.zeros(runner.max_num_seqs, runner.geo.hc_count, runner.geo.hidden,
                                 dtype=st.bfloat16, device="cuda")

    def _mtp_input(self, runner: Runner, rows: int) -> st.Tensor:
        assert runner.trunk_streams is not None
        return runner.trunk_streams[:rows]

    def _alloc_streams(self, runner: Runner, rows: int) -> None:
        geo = runner.geo
        runner.trunk_streams = runner.mtp_streams = None
        runner.trunk_streams = snow.zeros(rows, geo.hc_count, geo.hidden, dtype=st.bfloat16,
                                         device="cuda")
        runner.mtp_streams = snow.zeros(rows, geo.hc_count, geo.hidden, dtype=st.bfloat16,
                                       device="cuda")

    def _qsa(self, runner: Runner) -> bool:
        return bool(runner.geo.index_topk) and bool(runner.full_mods)

    def _allocate_qsa_metadata(self, runner: Runner, rows: int) -> QsaMetadata:
        # Native groups span at least a QSA tile. Each request/job boundary can split one tile.
        tile = ops.qwen4exp_qsa_q_tile()
        jobs = min(rows, (rows + tile - 1) // tile + runner.max_num_seqs - 1)
        blocks = min(rows, prefill_q_host_map([rows])[0] + jobs - 1)
        prefill = 3 * jobs + 2 * blocks
        decode = runner.decode_rows + runner.max_num_seqs + 1
        return QsaMetadata(prefill, decode)

    def _qsa_jobs(self, runner: Runner, b: Batch) -> list[QsaJob] | None:
        if not b.is_prefill or not self._qsa(runner):
            return None
        cu = b.host_cu_seqlens
        if cu is None:
            cu = b.cu_seqlens.tolist() if b.cu_seqlens is not None else [0,b.input_ids.numel()]
        seq = b.host_seq_lens if b.host_seq_lens is not None else b.seq_lens.tolist()
        metadata = runner._qsa_metadata
        assert metadata is not None
        key = tuple(cu), tuple(seq)
        if metadata.key == key:
            return metadata.jobs
        storage = metadata.prefill.device
        assert storage is not None
        jobs, payload = [], array.array("i")
        for at, n, r, first, total in ops.qsa_job_plan(cu, seq):
            count, qmap = prefill_q_host_map([n])
            start = len(payload)
            payload.extend((0, n, first + n))
            payload.frombytes(memoryview(qmap).cast("B"))
            if count != total or len(payload) > storage.numel():
                raise ops.SnowLLMError("QSA job metadata exceeds the planned layout")
            job = storage[start:len(payload)]
            jobs.append((at, n, r, first, job[:2], job[2:3], total, job[3:]))
        if ops.drying() is None:
            # The trunk and MTP can share immutable job views until the next layout change.
            metadata.inputs.begin()
            metadata.prefill.write(payload, fixed=True)
            metadata.key, metadata.jobs = key, jobs
        return jobs

    def _qsa_shape(self, runner: Runner, b: Batch) -> tuple[st.Tensor, st.Tensor] | tuple[None, None]:
        if not self._qsa(runner):
            return None, None
        B, T = b.batch_size, b.input_ids.numel() // b.batch_size
        assert runner._qsa_metadata is not None
        storage = runner._qsa_metadata.decode
        # Rebuild both views inside each graph so replays can safely share the metadata.
        rows, cu = ops.metadata_ranges([
            (st.int32, [(i, 0, T) for i in range(B)]),
            (st.int32, [(0, T, B + 1)])],
            out=(storage[:B*T], storage[B*T:]))
        return rows, cu

    def prefix_residue(self, runner: Runner) -> Qwen4ExpResidue:
        return Qwen4ExpResidue(runner.linear_mods, list(runner.ple_mods))

    def _unprepared_probe(self, runner: Runner, decode: int) -> tuple[int, bool]:
        return runner.max_num_seqs * runner.attn_q_tokens, False

    def _activation_cases(self, runner: Runner, chunk: int, decode: int) -> Generator[ActivationProbe, None, None]:
        yield from super()._activation_cases(runner, chunk, decode)
        if runner.num_spec and runner.model.mtp is not None and runner._plan_short_drafts:
            short, _ = self._unprepared_probe(runner, decode)
            probes = [(short, False, (*PLAN_MTP_DECODE, 'unprepared')),
                      (short, True, (*PLAN_MTP_SELECTED, 'unprepared'))]
            for rows, head, key in probes:
                batch = self._probe_batch(runner, rows, False)
                batch.greedy_draft = True
                if head:
                    batch.last_row = i64(list(range(0, rows, batch.tokens_per_req)))
                yield ActivationProbe(key, rows, lambda b=batch, n=rows:
                    runner.mtp_draft(self._mtp_input(runner, n), b.input_ids, b),
                    lifetimes='uses' if runner.plan_activations else 'references')
        rows = mtp_tail.supported_rows(runner.model.mtp, 1, runner.kv_int8)
        if not rows or chunk < rows:
            return
        total, qmap = ops.prefill_q_plan([rows])

        def probe(key: tuple, prefix: int) -> ActivationProbe:
            batch = synthetic_batch([rows], runner.max_blocks_per_seq,
                state_indices=[0], has_state=[int(bool(prefix))], last_row=[rows - 1],
                seq_lens=[prefix + rows], host_seq_lens=[prefix + rows], is_prefill=True,
                need_logits=True, total_q_blocks=total, q_block_map=qmap, greedy_draft=True)

            def walk() -> tuple[st.Tensor | None, st.Tensor]:
                with mtp_tail.planning():
                    return runner.mtp_draft(self._mtp_input(runner, rows), batch.input_ids, batch)

            return ActivationProbe(key, rows, walk,
                lifetimes='uses' if runner.plan_activations else 'references')

        yield probe(mtp_tail.PLAN, 0)
        if self._qsa(runner) and mtp_tail.suffix_rows(1, runner.kv_int8, runner.qsa_format):
            yield probe(mtp_tail.PREFILL_SUFFIX, rows)

    def context(self, runner: Runner, batch: Batch, *, draft: bool = False) -> Qwen4ExpContext:
        M = batch.input_ids.numel()
        plan_key = self._plan_key(runner, batch, draft)
        if draft and batch.is_prefill:
            if mtp_tail.enabled(runner.model.mtp, batch, M, runner.kv_int8):
                plan_key = mtp_tail.PLAN
            elif self._qsa(runner) and mtp_tail.use_suffix(runner.model.mtp, batch, M, runner.kv_int8, runner.qsa_format):
                plan_key = mtp_tail.PREFILL_SUFFIX
        elif draft and runner._plan_short_drafts and not ops.paged_attention_uses_prepared(
                batch.batch_size, batch.tokens_per_req, batch.varlen_attn):
            plan_key = (*plan_key, 'unprepared')
        # Prefill already carries its ragged offsets in Batch. Equal-width row
        # maps are decode metadata; M // B is not a prefill sequence length.
        rows_of, cu = (None, None) if batch.is_prefill else self._qsa_shape(runner, batch)
        jobs = self._qsa_jobs(runner, batch)
        ple_fused, ple_bytes, _ = self._ple_layout(runner, M, batch.is_prefill)
        assert runner.arena is not None
        return Qwen4ExpContext(
            batch=batch, M=M, eps=runner.model.eps,
            path=ops.Path.PREFILL if batch.is_prefill else ops.Path.DECODE,
            arena=runner.arena, plan_key=plan_key, geo=runner.geo,
            max_prefill_seqs=runner.max_num_seqs,
            decode_plan=runner.decode_plan,
            num_slots=ops.paged_decode_num_slots(batch.batch_size),
            block_size=runner.block_size, kv_int8=runner.kv_int8, qsa_format=runner.qsa_format, mscale=runner.d_mscale,
            tap_at=runner.tap_at, taps=runner.taps[:M] if runner.taps is not None else None,
            ple_emb=None if ple_bytes else runner.ple_emb[:M], ple_fused=ple_fused,
            ple_prepared=runner.ple_emb.view(st.uint8).view(-1)[:ple_bytes] if ple_bytes else None,
            ple_has_state=self._has_state(runner, batch),
            inv_freq=runner.model.model.inv_freq,
            qsa_max_blocks=runner.ctx_cap // runner.geo.index_ratio if self._qsa(runner) else 0,
            qsa_seq_of_row=rows_of, qsa_cu_seqlens=cu, qsa_lens=jobs,
            qsa_inputs=runner._qsa_metadata.inputs if jobs and runner._qsa_metadata is not None else None,
        )

    def _has_state(self, runner: Runner, b: Batch) -> st.Tensor:
        n = b.state_indices.numel()
        if not b.is_prefill:
            return runner.ple_going[:n]
        return b.has_state if b.has_state is not None else runner.ple_fresh[:n]

    @contextmanager
    def batch_scope(self, runner: Runner, batch: Batch) -> Iterator[None]:
        stream = runner.ple_table.file_stream if runner.ple_table is not None else None
        if stream is not None and stream.error is not None:
            raise ops.SnowLLMError('previous PLE read failed') from stream.error
        if batch.is_prefill:
            with ExitStack() as reads, runner._input_scope():
                self._feed_ple(runner, batch, reads)
                yield
        else:
            with runner._input_scope():
                yield

    @staticmethod
    def _release_read(batch: Batch, stream: IQ4ReadStream, slot: IQ4ReadSlot) -> None:
        ready, batch.ple_ready = batch.ple_ready, None
        try:
            if ready is not None:
                st.cuda.current_stream().wait_event(ready)
        finally:
            stream.release(slot)

    def _prepare_batch(self, runner: Runner, batch: Batch, *, joint=False) -> tuple[Batch, tuple | None]:
        if not batch.is_prefill:
            width = batch.tokens_per_req
            cu = batch.host_cu_seqlens
            if cu is None and batch.batch_size > 1 and batch.cu_seqlens is not None:
                cu = batch.cu_seqlens.tolist()
            if (width < 1 or batch.varlen_attn or batch.num_tokens != batch.batch_size * width or
                    (cu is not None and cu != list(range(0, batch.num_tokens + 1, width)))):
                raise ops.SnowLLMError("Flash-Next decode requires equal verification widths across requests")
            if batch.roll_forward or batch.state_indices.numel() != batch.num_tokens:
                raise ops.SnowLLMError("Flash-Next decode requires one state snapshot per token")
            self._feed_ple(runner, batch, captured_ple=joint)
        return super()._prepare_batch(runner, batch)

    def capture_greedy_inputs(self, runner: Runner, width: int):
        if not runner.ple_mods:
            return lambda: None
        table = runner.ple_table
        assert table is not None
        rows = np.zeros((width, runner.geo.ple_heads), dtype=np.int64)
        row_bytes = runner.geo.ple_heads * table.row_bytes
        raw = table.stage_decode(rows)[:width * row_bytes].view(width, row_bytes)
        _, prepared_bytes, _ = self._ple_layout(runner, width, False)
        return lambda: self._gather(runner, rows, 0, width, width if prepared_bytes else 0, raw)

    def _ple_layout(self, runner: Runner, rows: int, prefill: bool, *,
                    reserve: bool = False) -> tuple[bool, int, int]:
        return ops.ple_plan(rows, prefill=prefill, reserve=reserve,
                            speculative=bool(runner.num_spec), draft_checkpoint=runner.draft_geo is not None)

    def _feed_ple(self, runner: Runner, b: Batch, reads: ExitStack | None = None, *,
                  captured_ple=False) -> None:
        if not runner.ple_mods:
            return
        with span("ple gather"):
            ids = b.host_ids if b.host_ids is not None else b.input_ids.tolist()
            table = runner.ple_table
            assert table is not None
            if not b.is_prefill:
                rows = decode_ngram_rows(ids, b.prev_ids, runner.geo, out=table.row_ids(len(ids)))
                if captured_ple:
                    table.stage_decode(rows)
                    return
            _, prepared_bytes, _ = self._ple_layout(runner, len(ids), b.is_prefill)
            prepared_rows = len(ids) if prepared_bytes else 0
            if not b.is_prefill:
                self._gather(runner, rows, 0, len(ids), prepared_rows)
                return
            cu = (b.host_cu_seqlens if b.host_cu_seqlens is not None else
                  b.cu_seqlens.tolist() if b.cu_seqlens is not None else
                  list(range(len(ids)+1)))
            for i in range(len(cu) - 1):
                lo, hi = cu[i], cu[i + 1]
                if hi <= lo:
                    continue
                past = None if b.prev_ids is None else b.prev_ids[i]
                rows = ngram_rows(ids[lo:hi], past, runner.geo, out=table.row_ids(hi-lo))
                stream = table.file_stream
                if stream is not None and len(cu) == 2 and reads is not None:
                    slot = stream.take(rows)
                    reads.callback(self._release_read, b, stream, slot)
                    main = st.cuda.current_stream()
                    with st.cuda.stream(stream.stream):
                        # A previous forward can still be reading the shared packed embedding.
                        stream.stream.wait_stream(main)
                        try:
                            self._gather(runner, rows, lo, hi, prepared_rows, slot.device[:hi-lo])
                        finally:
                            b.ple_ready = stream.stream.record_event()
                    if b.ple_lookahead is not None:
                        target = table.row_ids(len(b.ple_lookahead[0]), reading=slot)
                        stream.prefetch(ngram_rows(*b.ple_lookahead, runner.geo, out=target))
                    return
                raw = table.take_prefetched(rows)
                self._gather(runner, rows, lo, hi, prepared_rows, raw)
            if b.ple_lookahead is not None and table.file_stream is None:
                table.prefetch(*b.ple_lookahead)

    def _gather(self, runner: Runner, rows: np.ndarray, lo: int, hi: int, prepared_rows: int = 0,
                raw: np.ndarray | st.Tensor | None = None) -> None:
        table = runner.ple_table
        assert table is not None
        destination = (runner.ple_emb.view(st.uint8).view(-1)[:ops.ple_prepared_bytes(prepared_rows)]
                       if prepared_rows else None)
        for at in range(0, hi - lo, GATHER_CHUNK):
            n = min(GATHER_CHUNK, hi - lo - at)
            data = raw[at:at+n] if raw is not None else None
            offset = lo + at
            if destination is not None or table.quant == 'F8_E4M3':
                assert runner.ple_gather_buffer is not None
                source = runner.ple_gather_buffer[:n]
                table.gather(rows[at:at+n], dtype=st.float32, out=source, raw=data)
                if destination is not None:
                    ops.ple_pack_fp32(source, destination, offset, prepared_rows)
                else:
                    runner.ple_emb[offset:offset+n].copy_(source)
            else:
                table.gather(rows[at:at+n], out=runner.ple_emb[offset:offset+n], raw=data)

    def _probe_batch(self, runner: Runner, rows: int, prefill: bool) -> Batch:
        if not prefill:
            return super()._probe_batch(runner, rows, prefill)
        count = min(runner.max_num_seqs, rows)
        # Maximum sequence count and ragged Q blocks must fit the same prefill plan.
        lengths = [1] * (count - 1) + [rows - count + 1]
        total, mapping = ops.prefill_q_plan(lengths)
        return synthetic_batch(lengths, runner.max_blocks_per_seq,
            state_indices=[0] * count, has_state=[0] * count, last_row=[0] * count,
            total_q_blocks=total, q_block_map=mapping, is_prefill=True, need_logits=False)

    def _model_hidden(self, runner: Runner, ctx: Qwen4ExpContext) -> tuple[st.Tensor, st.Tensor]:
        out = runner.trunk_streams[:ctx.M] if runner.trunk_streams is not None else None
        return runner.model(ctx, out=out)

    def _draft_hidden(self, runner: Runner, ctx: Qwen4ExpContext, hidden: st.Tensor,
                      next_ids: st.Tensor) -> tuple[st.Tensor, st.Tensor]:
        out = runner.mtp_streams[:ctx.M] if runner.mtp_streams is not None else None
        rows = ctx.batch.last_row
        selected = runner.mtp_h[:rows.numel()] if ctx.decode and rows is not None else None
        streams, folded = runner.model.mtp(ctx, runner.model, hidden, next_ids, out=out, selected_out=selected)
        return folded, streams
