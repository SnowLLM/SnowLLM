# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import numpy as np
import torch

from .. import ops
from .._capi import lib
from ..models.qwen4exp.layers import Ple
from ..models.qwen4exp.ple import decode_ngram_rows, ngram_rows
from ..models.qwen4exp.ple_stream import PleReadStream
from ..trace import span
from .forward_context import (
    PLAN_MAIN,
    PLAN_MTP,
    PLAN_MTP_DECODE,
    PLAN_MTP_SELECTED,
    Batch,
    Qwen4ExpContext,
    i32,
    i64,
)
from .inputs import synthetic_batch
from .qwen_runner import QwenRunner
from .qwen4exp_spec import Qwen4ExpSpecDecoder
from .resources import ActivationProbe
from ..models.qwen4exp import mtp_tail

GATHER_CHUNK = 4096


class Qwen4ExpRunner(QwenRunner):
    auto_yarn = True
    supports_scaled_rope = hasattr(lib, 'snowllm_qwen4exp_qsa_produce_snapshot_scaled')
    spec_decoder_type = Qwen4ExpSpecDecoder

    def _graph_cases(self, shape):
        if shape.lengths:
            raise ops.SnowLLMError("Flash-Next decode graphs require a common verification width")
        yield from super()._graph_cases(shape)
        proposer = getattr(self, 'mtp_proposer', None)
        if proposer is not None:
            yield from proposer.graph_cases(shape)

    def set_rope(self, inv_freq: torch.Tensor, mscale: float) -> None:
        if mscale != 1.0 and not self.supports_scaled_rope:
            raise ops.SnowLLMError('Flash-Next YaRN needs kernels with scaled QSA key support; '
                                  'rebuild SnowLLM-Kernels and set SNOWLLM_LIB to that library.')
        super().set_rope(inv_freq, mscale)

    def _configure(self):
        self.ple_mods: list[Ple] = []
        self.ple_table = self.model.ple_table
        super()._configure()
        if self.num_spec and self.model.mtp is not None:
            self._plan_short_drafts = ops.paged_attention_uses_prepared(
                self.max_num_seqs, self.num_spec + 1, False)
        self.tap_at = {layer: j for j, layer in enumerate(self.tap_layers)}
        if self.tap_layers:
            # PLE history and QSA carry select the snapshot after the accepted token.
            self.roll_forward = False
            self.slots_per_request = self.num_spec + 1

    trunk_streams: torch.Tensor | None = None
    mtp_streams: torch.Tensor | None = None

    @property
    def prefetch_ple(self) -> bool:
        return bool(self.ple_mods)

    def _alloc_hidden(self, rows: int) -> None:
        self.x = torch.empty(0, self.geo.hidden, dtype=torch.bfloat16, device="cuda")
        _,prefill_bytes,gather_bytes = self._ple_layout(rows, True, reserve=True)
        _,decode_bytes,_ = self._ple_layout(min(rows, self.decode_rows), False, reserve=True)
        ple_rows = max(rows,max(prefill_bytes,decode_bytes)//(2*self.geo.ple_embed_dim))
        self.ple_emb = torch.zeros(ple_rows, self.geo.ple_embed_dim, dtype=torch.bfloat16,
                                   device="cuda")
        if self.model.mtp is not None:
            self._alloc_streams(rows)
        self.ple_gather_buffer = torch.empty(gather_bytes,dtype=torch.uint8,device='cuda')

        if self.ple_table is not None:
            self.ple_table.file_stream = PleReadStream.create(self.ple_table, rows)
        self._ple_read = None

    def _alloc_mtp_hidden(self) -> None:
        self.mtp_h = torch.zeros(self.max_num_seqs, self.geo.hc_count, self.geo.hidden,
                                 dtype=torch.bfloat16, device="cuda")

    def _mtp_input(self, rows: int) -> torch.Tensor:
        return self.trunk_streams[:rows]

    def _alloc_streams(self, rows: int) -> None:
        geo = self.geo
        self.trunk_streams = self.mtp_streams = None
        self.trunk_streams = torch.zeros(rows, geo.hc_count, geo.hidden, dtype=torch.bfloat16,
                                         device="cuda")
        self.mtp_streams = torch.zeros(rows, geo.hc_count, geo.hidden, dtype=torch.bfloat16,
                                       device="cuda")

    def _qsa(self):
        return bool(self.geo.index_topk) and bool(self.full_mods)

    def _qsa_jobs(self, b: Batch) -> list | None:
        if not self._qsa() or not b.is_prefill or self.geo.index_topk == 0:
            return None
        cu = b.host_cu_seqlens
        if cu is None:
            cu = b.cu_seqlens.tolist() if b.cu_seqlens is not None else [0,b.input_ids.numel()]
        seq = b.host_seq_lens if b.host_seq_lens is not None else b.seq_lens.tolist()
        jobs = []
        for at, n, r, first, total in ops.qsa_job_plan(cu, seq):
            hit = self._qsa_launch.get(n)
            if hit is None:
                _, qmap = ops.prefill_q_plan([n])
                hit = self._qsa_launch[n] = (
                    torch.tensor([0, n], dtype=torch.int32, device="cuda"), total, qmap)
            end = torch.tensor([first + n], dtype=torch.int32, device="cuda")
            jobs.append((at, n, r, first, hit[0], end, *hit[1:]))
        return jobs

    def _qsa_shape(self, b: Batch) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        if not self._qsa():
            return None, None
        B, T = b.batch_size, b.input_ids.numel() // b.batch_size
        hit = self._qsa_of_row.get((B, T))
        if hit is None:
            # These are immutable CPU scheduler constants, also cached by dry planning.
            # Upload actual values here: dry planning suppresses native launches.
            rows = i32([i for i in range(B) for _ in range(T)])
            cu = i32([i*T for i in range(B+1)])
            hit = self._qsa_of_row[(B, T)] = (rows, cu)
        return hit

    def prefix_residue(self) -> object:
        from .prefix_cache import Qwen4ExpResidue
        return Qwen4ExpResidue(self.linear_mods, self.ple_mods)

    def _unprepared_probe(self, decode):
        return self.max_num_seqs * self.attn_q_tokens, False

    def _activation_cases(self, chunk, decode):
        yield from super()._activation_cases(chunk,decode)
        if self.num_spec and self.model.mtp is not None and self._plan_short_drafts:
            short, _ = self._unprepared_probe(decode)
            probes = [(short, False, (*PLAN_MTP_DECODE, 'unprepared')),
                      (short, True, (*PLAN_MTP_SELECTED, 'unprepared'))]
            for rows, head, key in probes:
                batch = self._probe_batch(rows, False)
                batch.greedy_draft = True
                if head:
                    batch.last_row = i64(list(range(0, rows, batch.tokens_per_req)))
                yield ActivationProbe(key, rows, lambda b=batch, n=rows:
                    self.mtp_draft(self._mtp_input(n), b.input_ids, b),
                    lifetimes='uses' if self.plan_activations else 'references')
        rows = mtp_tail.supported_rows(self.model.mtp, 1, self.kv_int8)
        if not rows or chunk < rows:
            return
        total, qmap = ops.prefill_q_plan([rows])

        def probe(key, prefix):
            batch = synthetic_batch([rows], self.max_blocks_per_seq,
                state_indices=[0], has_state=[int(bool(prefix))], last_row=[rows - 1],
                seq_lens=[prefix + rows], host_seq_lens=[prefix + rows], is_prefill=True,
                need_logits=True, total_q_blocks=total, q_block_map=qmap, greedy_draft=True)

            def walk():
                with mtp_tail.planning():
                    return self.mtp_draft(self._mtp_input(rows), batch.input_ids, batch)

            return ActivationProbe(key, rows, walk,
                lifetimes='uses' if self.plan_activations else 'references')

        yield probe(mtp_tail.PLAN, 0)
        if self._qsa() and mtp_tail.suffix_rows(1, self.kv_int8, self.qsa_format):
            yield probe(mtp_tail.PREFILL_SUFFIX, rows)

    def _ctx(self, b: Batch, plan_key: tuple = PLAN_MAIN) -> Qwen4ExpContext:
        M = b.input_ids.numel()
        draft = plan_key is PLAN_MTP
        if draft and mtp_tail.enabled(self.model.mtp,b,M,self.kv_int8):
            plan_key = mtp_tail.PLAN
        elif (draft and self._qsa() and
              mtp_tail.use_suffix(self.model.mtp, b, M, self.kv_int8, self.qsa_format)):
            plan_key = mtp_tail.PREFILL_SUFFIX
        if not b.is_prefill:
            if draft:
                plan_key = PLAN_MTP_DECODE if b.last_row is None else PLAN_MTP_SELECTED
                if self._plan_short_drafts and not ops.paged_attention_uses_prepared(
                        b.batch_size, b.tokens_per_req, b.varlen_attn):
                    plan_key = (*plan_key, 'unprepared')
            else:
                plan_key = self._decode_plan_key(b)
        # Prefill already carries its ragged offsets in Batch. Equal-width row
        # maps are decode metadata; M // B is not a prefill sequence length.
        rows_of, cu = (None, None) if b.is_prefill else self._qsa_shape(b)
        ple_fused,ple_bytes,_ = self._ple_layout(M,b.is_prefill)
        return Qwen4ExpContext(
            batch=b, M=M, eps=self.model.eps,
            path=ops.Path.PREFILL if b.is_prefill else ops.Path.DECODE,
            arena=self.arena, plan_key=plan_key, geo=self.geo,
            max_prefill_seqs=self.max_num_seqs,
            decode_plan=self.decode_plan, decode_ws=self.decode_ws,
            num_slots=ops.paged_decode_num_slots(b.batch_size),
            block_size=self.block_size, kv_int8=self.kv_int8, qsa_format=self.qsa_format, mscale=self.d_mscale,
            tap_at=self.tap_at, taps=self.taps[:M] if self.taps is not None else None,
            ple_emb=None if ple_bytes else self.ple_emb[:M],ple_fused=ple_fused,
            ple_prepared=self.ple_emb.view(torch.uint8).view(-1)[:ple_bytes] if ple_bytes else None,
            ple_has_state=self._has_state(b),
            stream_buf=self.mtp_streams if draft else self.trunk_streams,
            inv_freq=self.model.model.inv_freq,
            qsa_max_blocks=self.ctx_cap // self.geo.index_ratio if self._qsa() else 0,
            qsa_seq_of_row=rows_of, qsa_cu_seqlens=cu, qsa_lens=self._qsa_jobs(b),
        )

    def _has_state(self, b: Batch) -> torch.Tensor:
        n = b.state_indices.numel()
        if not b.is_prefill:
            return self.ple_going[:n]
        return b.has_state if b.has_state is not None else self.ple_fresh[:n]

    def forward(self, batch):
        stream = self.ple_table.file_stream if self.ple_table is not None else None
        if stream is not None and stream.error is not None:
            raise ops.SnowLLMError('previous PLE read failed') from stream.error
        try:
            return super().forward(batch)
        finally:
            slot, self._ple_read = self._ple_read, None
            if slot is not None:
                if batch.ple_ready is not None:
                    torch.cuda.current_stream().wait_event(batch.ple_ready)
                    batch.ple_ready = None
                stream.release(slot)

    def _prepare_batch(self, b: Batch):
        if not b.is_prefill:
            width = b.tokens_per_req
            cu = b.host_cu_seqlens
            if cu is None and b.batch_size > 1 and b.cu_seqlens is not None:
                cu = b.cu_seqlens.tolist()
            if (width < 1 or b.varlen_attn or b.num_tokens != b.batch_size * width or
                    (cu is not None and cu != list(range(0, b.num_tokens + 1, width)))):
                raise ops.SnowLLMError("Flash-Next decode requires equal verification widths across requests")
            if b.roll_forward or b.state_indices.numel() != b.num_tokens:
                raise ops.SnowLLMError("Flash-Next decode requires one state snapshot per token")
        self._feed_ple(b)
        return super()._prepare_batch(b)

    def _ple_layout(self, rows: int, prefill: bool, *, reserve=False):
        return ops.ple_plan(rows,GATHER_CHUNK,prefill=prefill,reserve=reserve,
                            speculative=bool(self.num_spec),draft_checkpoint=self.draft_geo is not None)

    def _feed_ple(self, b: Batch) -> None:
        if not self.ple_mods:
            return
        with span("ple gather"):
            ids = b.host_ids if b.host_ids is not None else b.input_ids.tolist()
            _,prepared_bytes,_ = self._ple_layout(len(ids),b.is_prefill)
            if not b.is_prefill:
                rows = decode_ngram_rows(ids, b.prev_ids, self.geo)
                self._gather(rows, 0, len(ids), len(ids) if prepared_bytes else 0)
                return
            cu = (b.host_cu_seqlens if b.host_cu_seqlens is not None else
                  b.cu_seqlens.tolist() if b.cu_seqlens is not None else
                  list(range(len(ids)+1)))
            for i in range(len(cu) - 1):
                lo, hi = cu[i], cu[i + 1]
                if hi <= lo:
                    continue
                past = None if b.prev_ids is None else np.asarray(b.prev_ids[i], dtype=np.int64)
                rows=ngram_rows(np.asarray(ids[lo:hi],dtype=np.int64),past,self.geo)
                stream = self.ple_table.file_stream
                if stream is not None and len(cu) == 2:
                    slot = self._ple_read = stream.take(rows)
                    main = torch.cuda.current_stream()
                    with torch.cuda.stream(stream.stream):
                        # A previous forward can still be reading the shared packed embedding.
                        stream.stream.wait_stream(main)
                        try:
                            self._gather(rows, lo, hi, len(ids) if prepared_bytes else 0,
                                         slot.device[:hi-lo])
                        finally:
                            b.ple_ready = stream.stream.record_event()
                    if b.ple_lookahead is not None:
                        stream.prefetch(ngram_rows(*b.ple_lookahead, self.geo))
                    return
                raw = self.ple_table.take_prefetched(rows)
                self._gather(rows, lo, hi, len(ids) if prepared_bytes else 0, raw)
            if b.ple_lookahead is not None:
                self.ple_table.prefetch(*b.ple_lookahead)

    def _gather(self, rows: np.ndarray, lo: int, hi: int, prepared_rows: int = 0,
                raw: np.ndarray | torch.Tensor | None = None) -> None:
        for at in range(0, hi - lo, GATHER_CHUNK):
            n = min(GATHER_CHUNK, hi - lo - at)
            data = raw[at:at+n] if raw is not None else None
            if prepared_rows:
                destination=self.ple_emb.view(torch.uint8).view(-1)[:ops.ple_prepared_bytes(prepared_rows)]
                offset=lo+at
                packed_bytes=ops.ple_prepared_bytes(n)
                begin=offset*self.geo.ple_embed_dim*2
                if packed_bytes and offset%32==0 and begin+packed_bytes<=destination.nbytes:
                    packed=self.ple_gather_buffer[:packed_bytes]
                    self.ple_table.gather(rows[at:at+n],packed_out=packed, raw=data)
                    destination[begin:begin+packed_bytes].copy_(packed)
                else:
                    source=self.ple_table.gather(rows[at:at+n],dtype=torch.float32, raw=data)
                    ops.ple_pack_fp32(source,destination,offset,prepared_rows)
            else:
                self.ple_table.gather(rows[at:at+n], out=self.ple_emb[lo+at:lo+at+n], raw=data)

    def _probe_batch(self, rows: int, prefill: bool) -> Batch:
        if not prefill:
            return super()._probe_batch(rows, prefill)
        count = min(self.max_num_seqs, rows)
        # Maximum sequence count and ragged Q blocks must fit the same prefill plan.
        lengths = [1] * (count - 1) + [rows - count + 1]
        total, mapping = ops.prefill_q_plan(lengths)
        return synthetic_batch(lengths, self.max_blocks_per_seq,
            state_indices=[0] * count, has_state=[0] * count, last_row=[0] * count,
            total_q_blocks=total, q_block_map=mapping, is_prefill=True, need_logits=False)

    def _model_hidden(self, ctx):
        head = self.model(ctx)
        return head, ctx.residual

    def _draft_hidden(self, ctx, hidden, next_ids):
        streams, folded = self.model.mtp(ctx, self.model, hidden, next_ids)
        return folded, streams
