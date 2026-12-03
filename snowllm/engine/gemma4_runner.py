# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import torch

from .. import ops
from ..errors import SnowLLMError
from ..ops.gemma4_attention import layout, make_plan, supports_verify
from ..ops.attention_full import paged_ring_window
from ..ops.sampling import sample_workspace_bytes
from .cache import tensor
from .cache_resources import QwenResources
from .forward_context import PLAN_DECODE, PLAN_MAIN, PLAN_MTP_DECODE, ForwardContext
from .gemma4_spec import Gemma4SpecDecoder
from .graphs import GraphCase, GraphInputs
from .inputs import synthetic_batch
from .prefix_cache import NoResidue, Residue, copy_window
from .qwen_runner import QwenRunner
from .resources import ActivationProbe, ActivationReservation, ProbeGroup, ResourceSet, plan_activations
from .runner import ForwardResult


_PLAN_VERIFY = ("gemma4_verify",)
_PLAN_VERIFY_PREFILL = ("gemma4_verify_prefill",)


class Gemma4Window(Residue):
    mid_walk = False

    def __init__(self, live, saved, lookback):
        self.live = live
        self.lookback = lookback
        self.saved = saved
        self.positions = {}

    def bytes_each(self):
        return self.saved[0].nbytes

    def _copy(self, i, slot, end, restore):
        live = self.live[:, :, slot]
        saved = self.saved[i]
        page = live.size(3)
        start = max(0, end - self.lookback) // page
        stop = (end + page - 1) // page
        copy_window(live, saved, start, stop - start, restore, ops.copy_tensor)

    def save(self, i, slot, m, r):
        self._copy(i, slot, m, False)
        self.positions[i] = m
        return True

    def load(self, i, slot, raw_blocks=None, held=None):
        self._copy(i, slot, self.positions[i], True)

    def drop(self, i):
        self.positions.pop(i, None)


class Gemma4Resources(ResourceSet):
    def allocate_messages(self, slabs):
        QwenResources.allocate_messages(self, slabs)
        r = self.r
        r.verify_maps = {}
        if r.drafting:
            r.mtp_h = tensor(slabs, (r.max_num_seqs, r.geo.hidden), torch.bfloat16)
            r.verify_maps = {(n, width): r._query_maps([width] * n)
                             for width, plan in r.verify_plans.items() if plan == _PLAN_VERIFY_PREFILL
                             for n in range(1, r.max_num_seqs + 1)}

    def __init__(self, runner):
        super().__init__()
        self.r = r = runner
        self.messages = self.add(self.allocate_messages, [(r, ("d_ids", "d_slot", "d_seq", "d_bt",
            "d_sidx", "d_nacc", "d_pos", "d_cu", "_graph_inputs", "verify_maps", "mtp_h"))])
        self.cache = self.add(self.allocate_cache, [(r, ("full", "sliding"))])
        self.checkpoints = self.add(self.allocate_windows, [(r, ("windows",))])
        self.support = (self.messages,)

    def allocate_cache(self, slabs, blocks):
        r = self.r
        cfg = r.model.config
        r.full = tensor(slabs, (len(r.model.layers) - r.local_count, 2, blocks, r.block_size,
                        cfg["num_global_key_value_heads"], cfg["global_head_dim"]), torch.bfloat16)
        pages = (r.max_num_seqs, min(blocks, r.ring_pages)) if r.ring_pages else (blocks,)
        r.sliding = tensor(slabs, (r.local_count, 2, *pages, r.block_size, *r.local_shape),
                           torch.bfloat16)

    def allocate_windows(self, slabs, slots):
        r = self.r
        pages = ops.kv_blocks_for(r.window - 1 + r.block_size - 1, r.block_size)
        r.windows = (tensor(slabs, (slots, r.local_count, 2, pages, r.block_size, *r.local_shape),
                            torch.bfloat16) if r.ring_pages and slots else None)

    def prepare(self, rows):
        pass

    def probe_units(self):
        return 1


class Gemma4Runner(QwenRunner):
    spec_decoder_type = Gemma4SpecDecoder
    tunable_rope = False
    plan_query_tiles = False

    def _configure(self):
        if self.draft_geo is not None or self.kv_int8:
            raise SnowLLMError("Gemma 4 requires BF16 KV and its matching MTP assistant")
        self.drafting = bool(self.num_spec)
        if self.drafting and self.model.mtp is None:
            raise SnowLLMError("--num-spec requires the Gemma 4 26B-A4B assistant weights")
        self.verify_plans = {width: _PLAN_VERIFY if supports_verify(width) else _PLAN_VERIFY_PREFILL
                             for width in range(2, self.num_spec + 2)}
        self.roll_forward = False
        self.slots_per_request = 1

    def _check_chunk(self, chunk):
        return chunk

    def _setup_resources(self):
        self.arena = ops.Arena()
        self.decode_rows = self.max_num_seqs * self.T
        cfg = self.model.config
        self.window = cfg["sliding_window"]
        self.local_shape = cfg["num_key_value_heads"], cfg["head_dim"]
        self.local_count = sum(self.model.local)
        # All keys for a prefill chunk are stored before its first query reads the previous window.
        ring = ops.kv_blocks_for(self.window - 1 + max(self.candidates()[0], self.T), self.block_size)
        self.ring_pages = ring if ring * self.max_num_seqs < self._cache_blocks() else 0
        counts = {True: 0, False: 0}
        self.page_indices = []
        for local in self.model.local:
            self.page_indices.append(counts[local])
            counts[local] += 1
        self.resources = Gemma4Resources(self)

    def prefix_residue(self):
        return Gemma4Window(self.sliding, self.windows, self.window - 1) if self.ring_pages else NoResidue()

    def finish_pools(self, graph_bytes=0):
        blocks = super().finish_pools(graph_bytes)
        if self.prefix_memory_ratio and not self.ring_pages:
            # Both KV pools use the same retained pages and need no checkpoint tensors.
            self.prefix_slots = max(1, int(blocks * self.prefix_memory_ratio))
        return blocks

    def fixed_bytes(self, chunk=0):
        return (self.resources.messages.bytes_for() + self._cache_bytes(self._cache_blocks())
                + (2 * self.max_num_seqs * self._checkpoint_bytes() if self.prefix_memory_ratio else 0))

    def _act_statics(self, rows):
        return 0

    def _query_maps(self, lengths, inputs=None):
        maps = {}
        for local, (_, dim) in self.model.kv_geometry.items():
            tile = layout(dim, len(lengths))[0]
            maps[local] = (inputs.q_plan(("gemma4_queries", dim), lengths, tile) if inputs
                           else ops.prefill_q_plan(lengths, tile))
        return maps

    def create_inputs(self):
        result = super().create_inputs()
        if self.inputs is not None:
            if getattr(self.model, "visual", None) is not None:
                self.inputs.reserve("gemma4_image_lookahead", self.max_prefill_tokens, torch.int32)
            for _, dim in self.model.kv_geometry.values():
                tile = layout(dim, self.max_num_seqs)[0]
                n = self.max_num_seqs + (self.max_prefill_tokens - 1) // tile
                self.inputs.reserve(("gemma4_queries", dim), 2*n, torch.int32)
        return result

    def prefill_batch(self, spans, slots):
        b = super().prefill_batch(spans, slots)
        if self.inputs is not None:
            self.inputs.begin()
        if b.embeds is not None:
            from ..models.gemma4.vision import image_lookahead
            values = image_lookahead(spans)
            if self.inputs is not None:
                b.image_lookahead = self.inputs.tensor("gemma4_image_lookahead", values, torch.int32)
            else:
                b.image_lookahead = torch.tensor(values, device=b.input_ids.device, dtype=torch.int32)
        b.plans = self._query_maps([hi-lo for _, lo, hi in spans], self.inputs)
        return b

    def _activation_cases(self, rows):
        cases = [(PLAN_MAIN, rows), (PLAN_DECODE, self.max_num_seqs)]
        if self.drafting:
            # Reserve the widest execution of each attention path used by this recipe.
            widest = {plan: width for width, plan in self.verify_plans.items()}
            cases.extend((plan, width * self.max_num_seqs) for plan, width in widest.items())
            cases.append((PLAN_MTP_DECODE, self.max_num_seqs))
        for key, count in cases:
            prefill = key == PLAN_MAIN
            B = min(self.max_num_seqs, count)
            lengths = [count // B + (i < count % B) for i in range(B)]
            batch = synthetic_batch(lengths, self.max_blocks_per_seq, last_row=[0]*B,
                                    is_prefill=prefill, chunk_decode=key in (_PLAN_VERIFY, _PLAN_VERIFY_PREFILL))
            if prefill or key == _PLAN_VERIFY_PREFILL:
                batch.plans = self._query_maps(lengths)
            def walk(b=batch, draft=key == PLAN_MTP_DECODE):
                if draft:
                    return self._draft_eager(self.mtp_h[:b.batch_size], b.input_ids, b)
                return self._forward_eager(b)
            yield ActivationProbe(key, count, walk,
                                  lifetimes="uses" if self.plan_activations else "references")

    @contextmanager
    def _activation_scope(self, rows):
        with ops.dry_load(), self.resources.cache.temporary(self.ring_pages or 1):
            yield ActivationReservation([ProbeGroup(self._activation_cases(rows))])

    def _plan_activations(self, rows, allocation):
        vocab = self.geo.vocab_size
        allocation.extra_bytes = sample_workspace_bytes(self.decode_rows, vocab, min(vocab, ops.SAMPLING_MAX_K))
        plan_activations(self.arena, allocation.groups, after=allocation.extra_bytes)

    def _ctx(self, batch, key=None):
        if key is None:
            key = (PLAN_MAIN if batch.is_prefill else
                   self.verify_plans[batch.tokens_per_req] if batch.chunk_decode else PLAN_DECODE)
        return ForwardContext(batch, batch.num_tokens, self.model.eps,
                              ops.Path.PREFILL if batch.is_prefill else ops.Path.DECODE,
                              self.arena, key)

    def _attention_caches(self, batch):
        ring = self.sliding.size(3) if self.ring_pages else 0
        table, mapping = batch.block_tables, batch.slot_mapping
        cu = batch.cu_seqlens if batch.is_prefill or batch.chunk_decode else None
        # Include every key the first query in a chunk may need and its partially used first page.
        queries = batch.num_tokens if batch.is_prefill else batch.tokens_per_req
        span = self.window - 1 + queries + self.block_size - 1
        if ring:
            local_mapping, local_table, local_lengths = paged_ring_window(
                batch.state_indices, batch.seq_lens, cu, batch.num_tokens, ring, span, self.block_size)
        else:
            local_mapping = mapping
            local_table, local_lengths = ops.paged_window_view(table, batch.seq_lens, 0, span,
                                                               self.block_size, end_offset=-1)
        verify_width = queries if batch.chunk_decode and self.verify_plans[queries] == _PLAN_VERIFY else 0
        qmaps = (self.verify_maps[batch.batch_size, batch.tokens_per_req]
                 if batch.chunk_decode and not verify_width and not batch.plans else batch.plans or {})
        vision = ({"image_lookahead": batch.image_lookahead}
                  if batch.is_prefill and getattr(batch, "image_lookahead", None) is not None else {})
        plans = {
            True: make_plan(cu, local_lengths, local_table, self.local_shape[1],
                            qmaps.get(True), self.window, verify_width=verify_width, **vision),
            False: make_plan(cu, batch.seq_lens, table, self.model.config["global_head_dim"],
                             qmaps.get(False), 0, verify_width=verify_width),
        }

        def cache_for(index, local):
            cache = (self.sliding if local else self.full)[index]
            if local and ring:
                cache = cache.flatten(1, 2)
            return cache, local_mapping if local else mapping, plans[local]

        return cache_for

    def _active_model(self):
        return getattr(self.model, "planning_model", self.model) if ops.drying() is not None else self.model

    def _execute(self, ctx):
        ctx.begin_plan()
        batch = ctx.batch
        pages = self._attention_caches(batch)
        def cache_for(i, local):
            return pages(self.page_indices[i], local)
        model = self._active_model()
        hidden = model.hidden(batch.input_ids, batch.positions[0], cache_for, batch.embeds, batch.embed_rows)
        out = None
        if batch.need_logits or ops.tracing() is not None:
            if batch.is_prefill:
                hidden = ops.gather_rows(hidden, batch.last_row)
            hidden = model.normalize(hidden)
            out = model.logits_from_normalized(hidden)
        return ForwardResult(out, hidden if out is not None and self.drafting else None)

    def _draft_context(self, batch, next_ids):
        return self._ctx(batch, PLAN_MTP_DECODE)

    def _execute_draft(self, ctx, hidden, next_ids):
        ctx.begin_plan()
        pages = self._attention_caches(ctx.batch)
        def cache_for(local):
            cache, _, plan = pages(-1, local)
            return cache, plan
        model = self._active_model()
        state, logits = model.mtp(hidden, next_ids, ctx.batch.positions[0], cache_for,
                                  lambda ids: model.weights.embed.lookup(ids, scale=model.scale))
        return logits, ops.copy_rows(self.mtp_h[:ctx.M], state)

    def _pad_batch(self, B, T, chunk=False):
        batch = super()._pad_batch(B, T, chunk)
        batch.state_indices = self.d_sidx[:B]
        return batch

    def _graph_key(self, batch, draft=False):
        if draft:
            return ("gemma4_mtp", batch.batch_size)
        return super()._graph_key(batch)

    def _graph_cases(self, shape):
        yield from super()._graph_cases(shape)
        if self.drafting:
            if shape.B not in self.d_pos:
                self.d_pos[shape.B] = torch.zeros(3, shape.B, dtype=torch.int64, device="cuda")
            batch = self._pad_batch(shape.B, 1)
            h = self.mtp_h[:shape.B]
            values = self._graph_values(batch)
            values["draft_hidden"] = h
            yield GraphCase(self._graph_key(batch, draft=True), f"Gemma 4 MTP B={shape.B}",
                            lambda: self._draft_eager(h, batch.input_ids, batch),
                            GraphInputs(values), draft=True)
