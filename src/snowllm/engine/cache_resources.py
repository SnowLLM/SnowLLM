# SPDX-License-Identifier: Apache-2.0
import array

from snowllm import tensor as st

from .. import ops, snow
from ..defaults import SPEC_MAX_STEP_ROWS
from .resources import ResourceSet
from .cache import CacheStorage, RequestState, paged_buffers, tensor
from .host_io import HostArena
from .inputs import synthetic_batch


def pooled_modules(model, include):
    pooled, seen = [], set()
    for i, layer in enumerate(model.layers):
        for m in layer.modules():
            if include(m) and id(m) not in seen:
                seen.add(id(m))
                pooled.append((i, m))
    nxt = len(model.layers)
    for m in model.modules():
        if include(m) and id(m) not in seen:
            seen.add(id(m))
            pooled.append((nxt, m))
            nxt += 1
    return pooled


def allocate_messages(r, slabs):
    r._graph_inputs = HostArena() if r.host_messages else None
    def message(name, values, dtype):
        if r._graph_inputs is None:
            return snow.tensor(values, dtype=dtype, device='cuda')
        return r._graph_inputs.tensor(name, values, dtype)
    b = synthetic_batch([r.T]*r.max_num_seqs, r.max_blocks_per_seq, tensor=message,
        slot_mapping=[-1]*r.decode_rows, seq_lens=[1]*r.max_num_seqs,
        state_indices=list(range(r.decode_rows)), num_accepted=[1]*r.max_num_seqs)
    r.d_ids, r.d_slot, r.d_seq = b.input_ids, b.slot_mapping, b.seq_lens
    r.d_bt, r.d_sidx, r.d_nacc = b.block_tables, b.state_indices, b.num_accepted
    r.d_pos = b.positions.view(-1)
    r.d_cu = {r.T: b.cu_seqlens} if r.T > 1 else {}

class PagedResources(ResourceSet):
    def __init__(self, runner):
        super().__init__()
        self.r = r = runner
        self.linear_retain_rows = r.decode_rows if r.roll_forward else min(SPEC_MAX_STEP_ROWS, r.decode_rows)
        mtp = getattr(r.model, 'mtp', None)
        self.draft_modules = frozenset(mtp.modules()) if mtp is not None else frozenset()
        pooled = pooled_modules(r.model, lambda m: getattr(m, 'cache_role', None) in ('kv', 'linear', 'conv'))
        r.full_mods = [(i, a) for i, a in pooled if a.cache_role == 'kv']
        r.linear_mods = [(i, a) for i, a in pooled if a.cache_role == 'linear']
        self.main_linear = [a for _, a in r.linear_mods if a not in self.draft_modules]
        r.conv_mods = [(i, a) for i, a in pooled if a.cache_role == 'conv']
        r.ple_mods = [m for m in r.model.modules() if getattr(m, 'cache_role', None) == 'ple']
        self.indexers = ([a.indexer for _, a in r.full_mods if getattr(a, 'indexer', None) is not None]
                         if getattr(r.geo, 'index_topk', 0) else [])
        self.qsa_only = bool(self.indexers) and all(
            getattr(a, 'indexer', None) is not None for _, a in r.full_mods)
        self.states = self.add(self.allocate_states,
            [(a, ('state', 'retain')) for _, a in r.linear_mods]
            + [(a, ('state', 'retain')) for _, a in r.conv_mods]
            + [(a, ('state',)) for a in r.ple_mods]
            + [(a, ('carry', 'carry_pos')) for a in self.indexers]
            + [(a, ('compact', 'compact_table', 'plan', 'plan_ws')) for _, a in r.full_mods
               if getattr(a, 'indexer', None) is not None]
            + [(r, ('state', 'ple_fresh', 'ple_going', 'linear_table', 'linear_heads'))])
        self.cache = self.add(self.allocate_cache,
            [(a, ('kv', 'kv_scale')) for _, a in r.full_mods]
            + [(a, ('pool',)) for a in self.indexers]
            + [(r, ('kv', 'kv_scale', 'cache'))])
        self.checkpoints = self.add(self.allocate_checkpoints,
            [(a, ('ckpt',)) for _, a in r.linear_mods + r.conv_mods] + [(a, ('ckpt',)) for a in r.ple_mods])
        table = getattr(r.model, 'ple_table', None)
        outputs: list[tuple[object, tuple[str, ...]]] = [(r, ('x', '_qsa_metadata', 'taps', 'draft_taps', 'ple_emb', 'ple_gather_buffer',
                        'trunk_streams', 'mtp_streams'))]
        if table is not None:
            outputs.append((r, ('device_ple',)))
            outputs.append((table, ('file_stream', '_staging', '_tile', '_row_ids', '_pending',
                                    '_prefetch_buffer', 'pageable_bytes')))
        self.outputs = self.add(self.allocate_outputs, outputs, dispose=lambda table: table.release_gather())
        self.statics = self.add(self.allocate_statics, [(r, ('logits', 'draft_logits', 'mtp_h',
            'd_mscale', 'decode_plan')), (r.model.lm_head, ('scratch','arena'))])
        self.messages = self.add(lambda slabs: allocate_messages(r, slabs), [(r, ('d_ids', 'd_slot', 'd_seq', 'd_bt',
            'd_sidx', 'd_nacc', 'd_pos', 'd_cu', '_graph_inputs'))])
        self.support = (self.states, self.statics, self.messages)

    def probe_units(self) -> int:
        return self.r.PROBE_BLOCKS

    def refresh_weight_pointers(self):
        table = getattr(self.r, 'linear_table', None)
        if table is not None and ops.drying() is None:
            pointers = array.array('Q', (v.data_ptr() for a in self.main_linear
                                         for v in (*a.retain, *a.w.t[2:4], *a.state)))
            ops.copy_from_host(table, pointers)

    def allocate_states(self, slabs):
        r, g = self.r, self.r.geo
        rows = r.max_num_seqs*r.slots_per_request
        r.state = {}
        r.linear_table = r.linear_heads = None
        main = self.main_linear
        packed = bool(main) and ops.linear_defer_snapshots(r.T)
        deferred = packed and not r.roll_forward
        for i, a in r.linear_mods:
            count = rows + (a in self.draft_modules)
            a.state = r.state[i] = (
                tensor(slabs, (count, g.lin_conv_state, g.lin_conv_dim), st.bfloat16),
                tensor(slabs, (count, g.lin_num_v_heads, g.lin_head_k, g.lin_head_v), st.float32))
            if r.roll_forward or (deferred and a in main):
                sizes = ops.linear_attn_retain_bytes(self.linear_retain_rows, reserve=True)
                a.retain = tuple(slabs.take(n).span() for n in sizes)
        if packed:
            r.linear_table = tensor(slabs, (len(main), 7), st.int64)
            if deferred:
                r.linear_heads = tensor(slabs, (r.max_num_seqs,), st.int32)
            self.refresh_weight_pointers()
        for i, a in r.conv_mods:
            r.state[i] = a.allocate_state(slabs, rows, r.T, g.hidden, r.roll_forward)
        for a in r.ple_mods:
            a.allocate_state(slabs, rows + (a in self.draft_modules), g.hc_dim)
        if r.ple_mods:
            r.prev_context = g.ngram_size - 1
            r.ple_fresh = tensor(slabs, (r.max_num_seqs,), st.int32)
            r.ple_going = tensor(slabs, (r.decode_rows,), st.int32).fill_(1)
        if not self.indexers:
            return RequestState([t for _, a in r.linear_mods + r.conv_mods for t in a.state]
                                + [a.state for a in r.ple_mods])
        for a in self.indexers:
            count = rows + (1 + r.max_num_seqs if a in self.draft_modules else 0)
            a.carry = tensor(slabs, (count, g.index_ratio - 1, g.index_head_dim), st.bfloat16)
            a.carry_pos = tensor(slabs, (count, g.index_ratio - 1, 3), st.int64)
        width = ops.qsa_decode_rows(r.decode_rows)
        pages = -(-(g.index_topk + g.index_ratio - 1) // r.block_size)
        compact = tuple(slabs.take(n).span().view(st.bfloat16)
                        for n in ops.kv_pool_bytes(width*pages, False, r.block_size))
        table = snow.arange(width*pages, dtype=st.int32, device='cuda').view(width, pages)
        slots = ops.paged_decode_num_slots(width)
        plan = tensor(slabs, (ops.paged_decode_plan_elems(width, slots, reserve=True),), st.int32)
        ws = slabs.take(ops.paged_decode_workspace_size(slots, 1, reserve=True)).span()
        for _, a in r.full_mods:
            a.compact, a.compact_table, a.plan, a.plan_ws = compact, table, plan, ws
            a.plan_slots = slots
        return RequestState([t for _, a in r.linear_mods + r.conv_mods for t in a.state]
                            + [a.state for a in r.ple_mods]
                            + [t for a in self.indexers for t in (a.carry, a.carry_pos)])

    def allocate_cache(self, slabs, blocks):
        r = self.r
        r.kv, r.kv_scale = {}, {}
        for i, a in r.full_mods:
            a.kv = r.kv[i] = paged_buffers(slabs, blocks, r.block_size, int8=r.kv_int8, qsa_format=r.qsa_format)
            if r.kv_int8:
                a.kv_scale = r.kv_scale[i] = tuple(slabs.take(n).span().view(st.bfloat16)
                                    for n in ops.kv_scale_bytes(blocks, r.block_size))
        if self.indexers:
            rows = blocks * (r.block_size // r.geo.index_ratio) + 1
            for a in self.indexers:
                a.pool = tensor(slabs, (rows, r.geo.index_head_dim), st.bfloat16)
        r.cache = CacheStorage([a for _, a in r.full_mods], r.block_size, slabs=slabs,
                               state=self.states.value)
        return r.cache

    def allocate_checkpoints(self, slabs, rows):
        r = self.r
        for _, a in r.linear_mods + r.conv_mods:
            a.ckpt = RequestState(a.state).layout.allocate(rows, slabs) if rows else None
        for a in r.ple_mods:
            a.ckpt = RequestState((a.state,)).layout.allocate(rows, slabs)[0] if rows else None

    def allocate_outputs(self, slabs, rows):
        self.r.runtime._alloc_activations(self.r, max(rows, self.r.decode_rows))
        return getattr(self.r.model, 'ple_table', None)

    def allocate_statics(self, slabs):
        r, g = self.r, self.r.geo
        r.logits = tensor(slabs, (r.decode_rows, g.vocab_size), st.float32)
        if r.drafting:
            # Flash-Next verification consumes target logits before either proposer starts.
            r.draft_logits = (r.logits if getattr(r.model, 'share_draft_logits', False) else
                              tensor(slabs, (r.decode_rows, g.vocab_size), st.float32))
        if getattr(r.model, 'mtp', None) is not None:
            r.runtime._alloc_mtp_hidden(r)
        r.d_mscale = tensor(slabs, (1,), st.float32).fill_(1)
        r.model.lm_head.scratch = None
        r.model.lm_head.arena = r.arena
        if self.qsa_only:
            # QSA plans compact KV waves in allocate_states, including the MTP layer.
            r.num_slots = r.decode_ws_bytes = 0
            r.decode_plan = None
            return
        r.num_slots = ops.paged_decode_num_slots(r.max_num_seqs)
        r.decode_ws_bytes = ops.paged_decode_workspace_size(r.num_slots, r.attn_q_tokens, reserve=True)
        elems = ops.paged_decode_plan_elems(r.max_num_seqs, r.num_slots, reserve=True)
        r.decode_plan = tensor(slabs, (elems,), st.int32)
