# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from .. import ops
from .resources import draft_table_blocks


def suggest_context(r, plan, fits, maximum):
    from ..capacity import largest_fitting
    from ..errors import SnowLLMError
    from ..memory_report import current
    report = current()
    if report is None or getattr(r, '_want_blocks', None) is not None:
        return
    try:
        scale = r.ctx_cap // plan.minimum
        fitting = largest_fitting(fits, maximum, unit=r.block_size if scale == 1 else 1)
        report.suggestion = min(fitting * scale, report.values['context'] - 1)
    except SnowLLMError:
        pass


def record_memory(r, kv, *, weights, host_weights, load_peak, room, load_room=None, aux=None):
    from ..memory_report import current
    report = current()
    if report is None:
        return
    report.suggestion = None
    from ..models.geometry import DeepSeekV4Geometry, Glm5NextGeometry
    plan = r._pool_plan(0)
    units = plan.units
    cache = cache_total = plan.bytes_for(units)
    if isinstance(r.geo, Glm5NextGeometry):
        cache -= plan.bytes_for(0)
    step = 100000 if isinstance(r.geo, DeepSeekV4Geometry) else ops.kv_blocks_for(100000, r.block_size)
    cache_100k = plan.bytes_for(units + step) - cache_total
    linear, fixed_workspace = 0, 0
    modules = getattr(r.resources, 'linear', None)
    if modules is None:
        modules = [a for _, a in (*getattr(r, 'linear_mods', ()), *getattr(r, 'conv_mods', ()))]
    for a in modules:
        tensors = (a.history, a.state) if hasattr(a, 'history') else a.state
        for t in tensors:
            unused = max(0, t.shape[0] - r.max_num_seqs*r.slots_per_request)
            overhead = t.nbytes // t.shape[0] * unused
            fixed_workspace += overhead
            linear += t.nbytes - overhead
    for a in getattr(r, 'ple_mods', ()):
        t = a.state
        unused = max(0, t.shape[0] - r.max_num_seqs*r.slots_per_request)
        overhead = t.nbytes // t.shape[0] * unused
        fixed_workspace += overhead
        linear += t.nbytes - overhead
    for a in getattr(r.resources, 'indexers', ()):
        for t in (a.carry, a.carry_pos):
            unused = max(0, t.shape[0] - r.max_num_seqs*r.slots_per_request)
            fixed_workspace += t.nbytes // t.shape[0] * unused
    workspace = r.act_bytes_for(r.max_prefill_tokens) + fixed_workspace
    if aux is None:
        aux = auxiliary_bytes(r, kv)
    fixed = r.fixed_bytes(r.max_prefill_tokens)
    vision = getattr(r, 'vision_bytes', 0)
    ple = getattr(r, 'device_ple', None)
    ple_bytes = ple.table_bytes if ple is not None else 0
    other = fixed - cache - plan.snapshot_floor - linear - fixed_workspace + aux - vision - ple_bytes
    snapshots = plan.minimum_snapshots if plan.checkpoint_bytes else 0
    resident = int(kv.get('draft_weight_bytes', kv.get('draft_resident', kv.get('reserve'))) or 0)
    snapshot_each = plan.checkpoint_bytes
    if not isinstance(r.geo, DeepSeekV4Geometry) and hasattr(r.resources, 'checkpoints'):
        snapshot_each = r.resources.checkpoints.bytes_for(1)
    cache_snapshot_each = max(0, plan.checkpoint_bytes - snapshot_each)
    snapshot_bytes = snapshots * snapshot_each
    cache += snapshots * cache_snapshot_each
    report.values.update(context=int(kv.get('ctx') or r.ctx_cap), requests=r.max_num_seqs,
        chunk=r.max_prefill_tokens, slots=r.slots_per_request, weights=weights,
        host_weights=host_weights + int(kv.get('draft_host_weight_bytes') or 0),
        cache=cache, cache_100k=cache_100k, linear=linear,
        snapshot_each=snapshot_each, cache_snapshot_each=cache_snapshot_each, fixed_workspace=fixed_workspace,
        other=other, snapshots=snapshot_bytes, snapshot_count=snapshots, workspace=workspace,
        static_outputs=workspace - fixed_workspace - getattr(r, 'arena_bytes', workspace - fixed_workspace),
        total=weights + resident + cache + linear + other + snapshot_bytes + workspace + vision + ple_bytes,
        load_peak=load_peak, load_room=room if load_room is None else load_room, room=room)
    if ple_bytes:
        report.values['device_ple_bytes'] = ple_bytes
    else:
        report.values.pop('device_ple_bytes', None)
    capacity = getattr(r, 'context_capacity', None)
    if capacity is not None:
        report.values['per_request'] = capacity.per_request
    report.values['weights'] += resident
    if vision:
        report.values['vision_bytes'] = vision
    from ..host_alloc import enabled
    report.values['allocation'] = 'host' if enabled() else 'GPU'


def graph_reserve(count, warmup_bytes, *, qwen4exp=False):
    from .. import _platform, host_alloc
    if not count:
        return 0
    if host_alloc.enabled():
        return count * warmup_bytes
    if _platform.WINDOWS:
        # The largest observed WDDM graph delta was 27 MiB rounded down in the capture log.
        warmup_bytes = max(warmup_bytes, 28 << 20)
    elif qwen4exp:
        # On Linux the first capture grew by 56 MiB, then 2–4 MiB per target.
        first = max(warmup_bytes, 56 << 20)
        # GraphBudget checks the largest observed delta before admitting the last target.
        return min(count, 2) * first + max(0, count - 2) * max(warmup_bytes, 4 << 20)
    return count * warmup_bytes


def auxiliary_bytes(r, kv, *, sizes=None):
    from . import _dspark, _spec_options, draft_block
    from .sampler import Sampler
    from .speculative.mtp import MtpDecoder
    from .speculative.dspark import DSparkDecoder
    parent = ops.drying()
    with ops.dry_load() as dry:
        sampler = Sampler(())
        context = r.context_capacity.per_request if r.context_capacity else r.ctx_cap
        sampler.reserve(r.max_num_seqs*r.T, r.geo.vocab_size, arena=r.arena,
                        max_tokens=context+r.T, max_requests=r.max_num_seqs)
        tables, stage = r.create_inputs()
        from .device_decode import reserve_decode
        device_decode = reserve_decode(r, context)
        before_draft = dry.pinned_host
        spec = None
        geo = kv.get('draft_geo')
        if geo is not None:
            if _dspark(geo):
                block = draft_block(geo, kv.get('dflash_block', 0))
                width = draft_table_blocks(geo, context, block, r.block_size)
                draft = r.draft_workspace.draft if r.draft_workspace is not None else geo
                spec = DSparkDecoder(r, sampler, None, draft, None, tables, stage,
                    max_blocks_per_seq=width, block=block,
                    p_min=kv.get('dflash_p_min', 0.), adaptive=kv.get('dspark_adaptive', False))
            else:
                draft = (r.draft_workspace.draft if r.draft_workspace is not None
                         else SimpleNamespace(geo=geo, w={'conf_weight': None}))
                spec = r.draft_options.decoder(r, draft, sampler=sampler, tables=tables, stage=stage)
        elif r.num_spec:
            adaptive, lookup, _ = _spec_options(
                r.model, r.num_spec, None, adaptive=kv.get('mtp_adaptive'),
                lookup=kv.get('mtp_prompt_lookup', False), tools=kv.get('mtp_tool_draft', False))
            spec = MtpDecoder(r, sampler, None, tables, stage, num_spec=r.num_spec,
                              window=kv.get('mtp_window', 0), sinks=kv.get('mtp_sinks', 64),
                              adaptive=adaptive, prompt_lookup=lookup)
        if sizes is not None:
            kv['graph_estimate'] = 0
        if sizes is not None and kv.get('graphs') and getattr(r, 'graphs_enabled', False):
            shapes = r.capture_shapes(spec, reserve=True)
            from ..models.geometry import Qwen4ExpGeometry
            extra = device_decode.graph_count_for(spec) if device_decode is not None else 0
            extra += int(isinstance(spec, DSparkDecoder))
            if isinstance(spec, MtpDecoder):
                extra += sum(1 for _ in spec.greedy_shapes(shapes))
            kv['graph_estimate'] = graph_reserve(len(shapes) + extra, kv.get('graph_bytes', 0),
                                                 qwen4exp=isinstance(r.geo, Qwen4ExpGeometry))
        # The draft reader closes before decoder buffers become resident.
        visual = getattr(r.model, 'visual', None)
        vision_host = vision_mapped = 0
        plan_vision = getattr(visual, 'plan_workspace', None)
        workspace = plan_vision(context, r.max_num_seqs) if r.vision_bytes and plan_vision else None
        if workspace is not None:
            vision_host, vision_mapped = workspace.host_bytes, workspace.mapped_bytes
        draft_load = before_draft + int(kv.get('host_taken') or 0)
        inference = dry.pinned_host + int(kv.get('draft_pinned_bytes', kv.get('draft_host_weight_bytes')) or 0)
        support = getattr(r, 'support_host_bytes', 0)
        kv['aux_host_peak'] = support + max(draft_load, inference + vision_host)
        mapped = support - getattr(r, 'support_pageable', 0)
        kv['aux_mapped_peak'] = mapped + max(draft_load, inference + vision_mapped)
        device = dry.device
        if sizes is not None:
            # Graph inputs can hold views into the runner's existing block tables.
            owned = dry.device_sizes(parent=parent)
            device = sum(owned)
            sizes.extend(owned)
            if workspace is not None:
                sizes.extend(workspace.device_sizes)
        # The optional table is allocated only after its decode graph fits.
        ple = getattr(r, 'device_ple', None)
        return device + getattr(r, 'vision_bytes', 0) + (ple.table_bytes if ple is not None else 0)
