# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import argparse
from functools import partial, wraps
from inspect import signature
import os
import pathlib
import re
import sys
import time
import weakref
from typing import TYPE_CHECKING

from . import term
from ._version import __version__
from ._platform import release_device_cache
from .defaults import (DEFAULT_CONTEXT_TARGET, DEFAULT_DSPARK_P_MIN, DEFAULT_GPU_UTIL,
                       DEFAULT_MAX_NUM_SEQS, DEFAULT_PREFILL_CHUNK, DEFAULT_PREFIX_MEMORY_RATIO,
                       DEFAULT_PROFILER_DIR)
from .telemetry import enabled as telemetry_enabled
from .memory_report import current as memory_report, startup_report

if TYPE_CHECKING:
    from .serve.state import ServerState


def _size(x: str) -> int:
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([kKmM]?)\s*", x)
    if not m:
        raise argparse.ArgumentTypeError(f"{x!r} is not a size (try 4096, 32k, 1M)")
    return int(float(m.group(1)) * {"": 1, "k": 1024, "K": 1024, "m": 2**20, "M": 2**20}[m.group(2)])


def _fraction(x: str) -> float:
    from .capacity import fraction
    from .errors import SnowLLMError
    try:
        return fraction(float(x), 'memory utilization')
    except (ValueError, SnowLLMError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _offload_size(x: str, option='--host-offload') -> int:
    from .capacity import memory_bytes
    from .errors import SnowLLMError
    try:
        return memory_bytes(x, option=option, allow_zero=True)
    except SnowLLMError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _memory_limit(x: str, *, capacity_only=False):
    from .capacity import memory_bytes
    from .errors import SnowLLMError
    try:
        float(x)
    except ValueError:
        try:
            x = re.sub(r'(?<=\d)\s*([KMGT])\s*$', r'\1iB', x, flags=re.I)
            return None, memory_bytes(x, allow_zero=capacity_only) / (1 << 30)
        except SnowLLMError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    if capacity_only:
        if float(x) == 0:
            return None, 0.
        raise argparse.ArgumentTypeError('specify a capacity with units, for example 20GB or 20GiB')
    return _fraction(x), None


class _MemoryLimit(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        util, gib = values
        setattr(namespace, self.dest + '_util', util)
        setattr(namespace, self.dest + '_gib', gib)


class _ProfilerDirectory(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        if option_string == '--profile-dir':
            namespace.enable_profiler = True


def _log(msg: str) -> None:
    print(f"{term.stamp(time.strftime('%H:%M:%S'))} {msg}", flush=True)


def _log_mtp_tip(engine) -> None:
    if not engine.mtp_adaptive:
        return
    tips = []
    if not engine.mtp_prompt_lookup:
        tips.append('--mtp-prompt-lookup for repeated prompt text or tool results')
    if not engine.mtp_tool_draft:
        tips.append('--mtp-tool-draft for tool calls')
    if tips:
        _log('Adaptive MTP tip: consider enabling ' + ' and '.join(tips) + '.')


def _start_with_placement_retry(load, start, kv):
    import gc
    from snowllm import tensor as st

    from . import device_alloc
    from .errors import CapacityError, fatal_gpu_message
    from .models.placement import LoadPlacement
    from .ops._common import capture_host_mappings, release_unused_host_mappings

    automatic = (kv.get('memory_auto') and not kv.get('fixed_weight_map')
                 and (kv.get('host_offload_allowed') or kv.get('max_disk_bytes')))
    layouts, weight_plans = {}, {}
    while True:
        device_alloc.clear_rejection()
        model = None
        attempt = LoadPlacement(layouts=layouts, weight_plans=weight_plans)
        with capture_host_mappings(reuse=True) as mappings:
            if automatic:
                kv['_load_placement'] = attempt
            try:
                model = load()
                startup = getattr(model, '_startup_storage', None)
                if startup is None:
                    return model, start(model)
                with st.core.device_storage(startup.provide):
                    result = start(model)
                del model._startup_storage
                return model, result
            except (CapacityError, st.OutOfMemoryError) as exc:
                if fatal_gpu_message(exc):
                    raise
                rejection = device_alloc.take_rejection() if isinstance(exc, st.OutOfMemoryError) else None
                error = rejection or exc
                required = 0
                if isinstance(error, CapacityError):
                    required = error.gpu_shortfall
                elif hasattr(exc, 'placement_shortfall'):
                    required = exc.placement_shortfall
                elif not device_alloc.routing():
                    required = getattr(exc, 'requested_device_bytes', 0)
                retry = (automatic and not attempt.weights_started and required > 0
                         and attempt.next_target(model, kv, required))
                if not retry:
                    if rejection is not None:
                        raise rejection from exc
                    raise
                tier, target = retry
                kv[f'minimum_{tier}_savings'] = target
                _log(f'replanning {tier} placement for {target} bytes after GPU allocation pressure')
                del error, rejection
            finally:
                if automatic:
                    del kv['_load_placement']
        store = getattr(model, 'moe_offload_plan', None)
        if store is not None:
            store.close()
        del model, store
        startup = None
        gc.collect()
        release_unused_host_mappings(mappings)
        device_alloc.trim()


def _scheduled_build(factory):
    parameters = signature(factory)

    @wraps(factory)
    def wrapped(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        scheduler = bound.arguments.get('scheduler')
        if scheduler is not None:
            return scheduler.build(partial(factory, *args, **kwargs))
        from .execution import ExecutionScheduler
        scheduler = ExecutionScheduler()
        bound.arguments['scheduler'] = scheduler
        try:
            state = scheduler.build(partial(factory, *bound.args, **bound.kwargs))
            state.engine._owns_scheduler = True
            return state
        except BaseException:
            scheduler.shutdown()
            raise

    return wrapped


def _process_config(limits, host_alloc):
    from dataclasses import asdict
    budget = asdict(limits)
    if limits.max_gpu_mem_util is None and limits.max_gpu_mem_gib is None:
        budget['max_gpu_mem_util'] = DEFAULT_GPU_UTIL
    return dict(budget=budget, host_alloc=host_alloc)


def _clear_build_frames(exc):
    import traceback
    from .errors import fatal_gpu_message

    fatal = fatal_gpu_message(exc)
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__
    return fatal


def _mapped_build(factory):
    @wraps(factory)
    def wrapped(*args, **kwargs):
        from .ops._common import capture_host_mappings, release_unused_host_mappings

        with capture_host_mappings(reuse=True) as mappings:
            try:
                state = factory(*args, **kwargs)
            except BaseException as exc:
                if mappings and not _clear_build_frames(exc):
                    import gc
                    gc.collect()
                    release_unused_host_mappings(mappings)
                raise
            state.engine._host_mappings = mappings
            state.engine._state_ref = weakref.ref(state)
            return state
    return wrapped


@_scheduled_build
@_mapped_build
@startup_report
def build(model_path: str, max_num_seqs: int, max_model_len: int, num_kv_blocks: int | None,
          default_max_tokens: int | None, seed: int | None, profile_dir: str | None,
          enforce_eager: bool = False, num_spec: int = 0, kv_int8: bool = False,
          mtp_window: int = 0,
          mtp_sinks: int = 64,
          dflash: str | None = None, dflash_block: int = 0,
          dflash_p_min: float | None = None,
          dspark_adaptive: bool = False,
          prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
          served_names: list[str] | None = None, batch_prefill: bool = False,
          allow_image_urls: bool = False, limit_mm_per_prompt: int = 4,
          stats_interval: float = 0.0, exact_stats: bool = False,
          max_gpu_mem_util: float | None = None, max_gpu_mem_gib: float | None = None,
          max_host_mem_util: float | None = None, max_host_mem_gib: float | None = None,
          max_disk_mem_gib: float | None = None,
          device_map: str = "",
          moe_cache_experts: int = 0, moe_cache_mode: str = 'all',
          host_offload: int | str | None = None,
          serve_as: str | None = None,
          prefix_memory_ratio: float | None = None,
          offload_ratio: float | None = None, host_alloc: bool = False, scheduler=None,
          mtp_adaptive: bool | None = None,
          mtp_prompt_lookup: bool = False, mtp_tool_draft: bool = False,
          dflash_adaptive: bool = False, vision_head: str | None = None, vision_placement: str = "auto",
          mtp_head_shortlist: bool = False, kv_cache_dtype: str | None = None,
          recipe_model: str | None = None, mtp_head: str | None = None,
          processor_dir: str | None = None, chat_template: str | None = None,
          dsv41_expert_cache_ratio: float | None = None,
          mtp_head_shortlist_quant: str | None = None) -> "ServerState":
    from .capacity import MemoryBudget, configure, placement_options
    limits = MemoryBudget(max_gpu_mem_util, max_host_mem_util, max_host_mem_gib,
                          max_gpu_mem_gib=max_gpu_mem_gib, max_disk_mem_gib=max_disk_mem_gib)
    from ._platform import host_total
    limits.host_limit(host_total())
    if max_model_len <= 0 or prefill_chunk <= 0:
        from .errors import SnowLLMError
        raise SnowLLMError('context and prefill chunk must be positive')
    host_offload, _ = placement_options(host_alloc=host_alloc, device_map=device_map,
        host_offload=host_offload, offload_ratio=offload_ratio, max_disk_bytes=limits.disk_limit(),
        moe_cache_experts=moe_cache_experts, moe_cache_mode=moe_cache_mode)
    memory_auto = (not host_alloc and device_map in ('', 'auto') and host_offload is None
                   and offload_ratio is None and not moe_cache_experts)
    from . import device_alloc, host_alloc as allocation
    device_alloc.check_mode(host_alloc)
    configure(limits)
    if host_alloc:
        allocation.enable()
    device_alloc.configure(limits, host=host_alloc)
    from .engine.async_engine import AsyncEngine
    from .engine import Engine
    from .checkpoint.reader import read_bytes
    from .serve.state import ServerState, model_aliases
    from .checkpoint import loader
    from ._capi import SnowLLMError
    from . import ops
    from ._platform import device_mem_info, windows_pagefile_info
    from .tensor import cuda
    graph_bytes = cuda.warmup_device(graphs=not enforce_eager and not host_alloc)
    from .engine.startup import windows_driver_costs
    driver_costs = (0, 0) if host_alloc else windows_driver_costs(
        graphs=not enforce_eager,
        disk=bool(limits.disk_limit() or moe_cache_experts or 'disk' in (device_map or '')))
    free, physical = device_mem_info()
    gpu_memory_utilization = 1. if host_alloc else limits.gpu_utilization(physical)
    limits.host_limit(host_total())
    from .capacity import host_room
    report = memory_report()
    if report is not None:
        gpu_room = max(0, min(free, limits.gpu_limit(physical) - (physical-free)))
        report.available(gpu_room, host_room(ops.host_pinned_bytes()), pagefile=windows_pagefile_info())
    if host_alloc:
        _log('host allocation: hipHostMalloc-backed tensors; weights, KV and workspace use system RAM')
    if prefix_memory_ratio is None:
        prefix_memory_ratio = DEFAULT_PREFIX_MEMORY_RATIO
    if not 0 <= prefix_memory_ratio < 1:
        raise SnowLLMError('--prefix-memory-ratio must be in [0, 1)')

    root = pathlib.Path(model_path).expanduser()
    tok, eos = loader.load_tokenizer(root, chat_template)

    def _single(s: str) -> int | None:
        e = tok.encode(s, add_special_tokens=False)
        return e[0] if len(e) == 1 else None

    _log(f"loading {root.name} ...")
    t0 = time.time()
    from .engine import plan_draft, draft_num_spec
    draft = plan_draft(dflash, candidate_search=dflash_adaptive)
    draft.check_host_capacity()
    kv = dict(ctx=max_model_len, slots=max_num_seqs, max_images=limit_mm_per_prompt,
              util=gpu_memory_utilization,
              chunk=prefill_chunk, batch_prefill=batch_prefill, reserve=draft.load_peak_bytes,
              dsv41_expert_cache_ratio=dsv41_expert_cache_ratio,
              draft_weight_bytes=draft.device_bytes, draft_host_weight_bytes=draft.host_bytes,
              draft_pinned_bytes=draft.pinned_bytes,
              taps=draft.geo.tap_layers if dflash else (), draft_geo=draft.geo,
              draft_workspace=draft.workspace,
              driver_costs=driver_costs,
              graphs=not enforce_eager, graph_bytes=graph_bytes,
              prefix_ratio=prefix_memory_ratio, kv_int8=kv_int8, kv_cache_dtype=kv_cache_dtype,
              num_spec=draft_num_spec(draft.geo, dflash_block) if dflash else num_spec,
              host_taken=draft.host_load_peak_bytes, blocks=num_kv_blocks,
              dflash_block=dflash_block,
              dflash_p_min=DEFAULT_DSPARK_P_MIN if dflash_p_min is None else dflash_p_min,
              dspark_adaptive=dspark_adaptive, dflash_adaptive=dflash_adaptive,
              mtp_adaptive=mtp_adaptive, mtp_prompt_lookup=mtp_prompt_lookup, mtp_tool_draft=mtp_tool_draft,
              mtp_window=mtp_window, mtp_sinks=mtp_sinks,
              offload_ratio=offload_ratio,
              memory_auto=memory_auto,
              host_offload_allowed=limits.host_offload_enabled,
              max_disk_bytes=limits.disk_limit(),
              draft_resident=draft.device_bytes,
              draft_scratch_bytes=draft.weights.scratch_bytes if draft.weights else 0)

    def load():
        return loader.load(root, device_map=device_map, moe_cache_experts=moe_cache_experts,
                           moe_cache_mode=moe_cache_mode, host_offload=host_offload,
                           mtp=bool(num_spec) and not dflash, mtp_head=mtp_head, vision=vision_head != 'none',
                           vision_head=vision_head if vision_head != 'none' else None, kv=kv,
                           vision_placement=vision_placement, mtp_head_shortlist=mtp_head_shortlist,
                           mtp_head_shortlist_quant=mtp_head_shortlist_quant)

    def start(model):
        dt = time.time() - t0
        gib = read_bytes() / (1 << 30)
        _log(f"loaded in {dt:.1f}s"
             + (f", {gib:.1f} GiB off disk at {gib * (1 << 30) / dt / 1e9:.2f} GB/s" if gib else ""))
        store = getattr(model, 'moe_offload_plan', None)
        if store is not None:
            mode = store.mode if store.active else 'resident'
            selected = f'auto -> {mode}' if moe_cache_mode == 'auto' else mode
            counts = getattr(store, 'capacities', {})
            slots = store.capacity if store.active else 0
            if store.active and len(set(counts.values())) > 1:
                slots = f'{min(counts.values())}–{max(counts.values())}'
            _log(f'MoE offload ({selected}): GPU cache holds {slots} routed experts per layer across '
                 f'{len(store.specs) if store.active else 0} disk-cached layers; {len(store.host_layers)} host layers; '
                 + ('expert cache transfers enabled' if store.active else 'no disk cache transfers'))
            _log(f'MoE offload: net {store.saved_bytes} bytes ({store.saved_bytes / (1 << 30):.3f} GiB) '
                 f'saved, host {store.host_bytes / (1 << 30):.3f} GiB + disk net '
                 f'{store.disk_saved_bytes / (1 << 30):.3f} GiB' +
                 (f'; disk target {store.offload_target} bytes' if store.offload_target is not None else ''))
            iq = getattr(store, 'iq_cache', None)
            if iq is not None and iq.layers:
                _log(f'Persistent IQ expert cache: {iq.ready} packed experts available, '
                     f'{iq.ready - iq.reused} built, {iq.reused} reused, {iq.capacity / (1 << 30):.3f} GiB')
            disk_cache = store.disk_cache if store.active else None
            if disk_cache is not None:
                _log('MoE prepacked cache: ' + ', '.join(map(str, disk_cache.directories)) +
                     '; records are built on first use and striped across directories')

        effective_num_spec = num_spec
        if dflash:
            if num_spec:
                _log(f"--num-spec {num_spec} ignored: --dflash proposes a whole block "
                     f"in one forward instead of a chain of {num_spec}")
            effective_num_spec = 0
        elif num_spec and model.mtp is None:
            _log(f"--num-spec {num_spec} ignored: {root.name} carries no MTP head "
                 f"(scripts/make-mtp-gguf.py builds one for a GGUF), decoding plainly")
            effective_num_spec = 0

        t1 = time.time()
        engine = Engine(model, num_kv_blocks=num_kv_blocks, max_num_seqs=max_num_seqs,
                max_model_len=max_model_len, stop_token_ids=eos, seed=seed,
                enforce_eager=enforce_eager, num_spec=effective_num_spec, kv_int8=kv_int8, kv_cache_dtype=kv_cache_dtype,
                mtp_window=mtp_window, mtp_sinks=mtp_sinks, mtp_adaptive=mtp_adaptive,
                mtp_prompt_lookup=mtp_prompt_lookup, mtp_tool_draft=mtp_tool_draft,
                dflash_path=dflash, dflash_block=dflash_block,
                dflash_p_min=(DEFAULT_DSPARK_P_MIN if dflash_p_min is None
                              else dflash_p_min),
                dspark_adaptive=dspark_adaptive, dflash_adaptive=dflash_adaptive,
                prefill_chunk=prefill_chunk, batch_prefill=batch_prefill,
                account=exact_stats or stats_interval > 0 or telemetry_enabled(), exact_stats=exact_stats,
                gpu_memory_utilization=kv['util'],
                prefix_memory_ratio=prefix_memory_ratio, draft_plan=draft,
                defer_capture=scheduler.defer_capture)
        _log_mtp_tip(engine)
        from ._platform import device_memory_snapshot
        release_device_cache()
        memory = device_memory_snapshot()
        room = memory.allowance(limits.gpu_limit(memory.total))
        if dspark_adaptive and getattr(model.geo, "v41", False):
            # V4.1 has no captured target graphs, so post-profile weight moves are safe.
            from .models.placement import ensure_room
            while room < 0 and ensure_room(model, -room):
                release_device_cache()
                memory = device_memory_snapshot()
                room = memory.allowance(limits.gpu_limit(memory.total))
        if room < 0:
            if memory_report() is not None:
                memory_report().shortfall(-room)
            engine.runner._discard_pools()
            from .capacity import memory_shortage
            raise memory_shortage(-room)
        return engine, memory.resident, memory.total, t1

    model, (engine, device_used, total, t1) = device_alloc.run(_start_with_placement_retry, load, start, kv)
    store = getattr(model, 'moe_offload_plan', None)
    report = memory_report()
    if report is not None and report.values:
        padding = sum(n for group, n in getattr(model, '_weight_padding', {}).items()
                      if group is None or not model.device_map.on_host(*group))
        report.ready(weights=model.device_map.device_bytes + padding + draft.device_bytes,
                     host_weights=model.device_map.host_bytes + draft.host_bytes, workspace=engine.runner.act_bytes,
                     snapshot_count=engine.runner.prefix_slots, device_used=device_used, runner=engine.runner)
        if host_alloc:
            report.values['host_allocated'] = allocation.allocated_bytes()
    if host_alloc:
        _log(f'Host allocation: {allocation.allocated_bytes() / (1 << 30):.3f} GiB in tensor pools; '
             f'physical VRAM in use {device_used / (1 << 20):.1f} MiB (driver/runtime included)')
    dmap = getattr(model, 'device_map', None)
    actual_offload = dmap.host_bytes / dmap.total_bytes if dmap and dmap.total_bytes else 0.
    if host_offload is not None:
        _log(f'Host offload: {dmap.host_bytes} bytes ({dmap.host_bytes / (1 << 30):.3f} GiB); '
             f'host target {host_offload} bytes')
    _log(f'capacity: shared KV {engine.kv_capacity_tokens} tokens, '
         f'context {engine.max_model_len} tokens per request (input + output), '
         f'offload {actual_offload:.4%}, '
         f'{max_num_seqs} concurrent requests; chunk {engine.prefill_chunk}')
    from snowllm import tensor as st
    gpu = st.cuda.get_device_properties(st.cuda.current_device())
    engine.runtime_config = dict(model_path=str(root.resolve()), moe_cache_experts=moe_cache_experts, moe_cache_mode=moe_cache_mode,
                                 stats_exact=engine.exact_stats, device_map=device_map or 'auto',
                                 vision_placement=(('disk' if getattr(model.visual, 'streamed', False) else 'gpu')
                                                   if model.visual is not None else None),
                                 disk_offload_gpu_cache_experts=store.capacity if store and store.active else 0,
                                 disk_offload_gpu_cache_by_layer=getattr(store, 'capacities', {}) if store and store.active else {},
                                 gpu_arch=gpu.gcnArchName.split(":", 1)[0], gpu_name=gpu.name,
                                 host_total_bytes=host_total(), version=__version__,
                                 max_disk_mem_gib=limits.max_disk_mem_gib,
                                 disk_offloaded_weight_bytes=getattr(store, "disk_weight_bytes", 0),
                                 disk_expert_cache_bytes=getattr(store, "expert_cache_bytes", 0),
                                 host_offload=host_offload,
                                 host_alloc=host_alloc,
                                 max_model_len=engine.max_model_len,
                                 kv_capacity_tokens=engine.kv_capacity_tokens,
                                 model_context_limit=engine.model_context_limit,
                                 max_num_seqs=engine.max_num_seqs, kv_cache_dtype=engine.runner.kv_cache_dtype,
                                 max_gpu_mem_util=((limits.max_gpu_mem_util or DEFAULT_GPU_UTIL) if limits.max_gpu_mem_gib is None else None),
                                 max_gpu_mem_gib=limits.max_gpu_mem_gib,
                                 max_gpu_mem_bytes=limits.gpu_limit(total),
                                 max_host_mem_util=limits.max_host_mem_util,
                                 automatic_host_weight_offload=memory_auto and limits.host_offload_enabled,
                                 max_host_mem_gib=limits.max_host_mem_gib,
                                 max_host_mem_bytes=limits.host_limit(host_total()),
                                 offload_ratio=actual_offload,
                                 num_spec=0 if engine.dflash else engine.num_spec,
                                 mtp_adaptive=engine.mtp_adaptive, mtp_head_shortlist=mtp_head_shortlist,
                                 mtp_head_shortlist_quant=(mtp_head_shortlist_quant or 'q4') if mtp_head_shortlist else None,
                                 mtp_prompt_lookup=engine.mtp_prompt_lookup,
                                 mtp_tool_draft=engine.mtp_tool_draft,
                                 dflash_path=str(pathlib.Path(dflash).resolve()) if dflash else None,
                                 dflash_block=engine.dflash_block if engine.dflash else None,
                                 prefix_memory_ratio=prefix_memory_ratio, batch_prefill=batch_prefill,
                                 mtp_window=mtp_window, mtp_sinks=mtp_sinks,
                                 dflash_p_min=getattr(engine.dflash, 'p_min', None),
                                 dspark_adaptive=dspark_adaptive,
                                 dflash_adaptive=getattr(engine.dflash, "adaptive_verification", False),
                                 enforce_eager=enforce_eager, prefill_chunk=engine.prefill_chunk)
    blocks = engine.blocks.total
    graph_status = ('pending shared workspace initialization' if scheduler.defer_capture
                    and not enforce_eager else engine.graph_sizes or 'off (eager)')
    _log(f"decode graphs: {graph_status} "
         f"(engine init + capture {time.time() - t1:.1f}s total)")

    aliases = model_aliases(served_names or [serve_as or root.name], engine)
    tok.model_max_length = engine.max_model_len
    proc = None
    if model.visual is not None:
        proc = loader.load_processor(root, tok, vision_head, processor_dir)
        _log("vision tower loaded; /v1/chat/completions accepts image_url parts")

    sampling, non_thinking_sampling = loader.sampling_profiles(root, recipe_model)
    _log(f"model sampling defaults: {sampling or 'none'}")
    if non_thinking_sampling:
        _log(f"non-thinking sampling defaults: {non_thinking_sampling}")
    state = ServerState(
        engine=AsyncEngine(engine, profile_dir, stats_interval=stats_interval, scheduler=scheduler),
        tokenizer=tok, model=model, processor=proc,
        model_name=next(iter(aliases)), aliases=aliases,
        think_open_id=_single("<think>"), think_close_id=_single("</think>"),
        created=int(time.time()),
        default_max_tokens=default_max_tokens, allow_image_urls=allow_image_urls,
        limit_mm_per_prompt=limit_mm_per_prompt, sampling=sampling, non_thinking_sampling=non_thinking_sampling)

    page = engine.runner.block_size
    tokens = blocks * page
    where = (f"{blocks} KV blocks, a {engine.ring_blocks * page}-token window each"
             if engine.ring_blocks else
             f"{blocks} KV blocks = {tokens} tokens ({tokens // max_num_seqs} per slot at full "
             f"concurrency)")
    act = getattr(engine.runner, "act_bytes", 0)
    act_kind = "allocated up front" if engine.runner.arena is not None else "planned peak"
    _log(f"{max_num_seqs} slots, {where}, "
         f"{engine.runner.kv_bytes / (1 << 30):.1f} GiB of KV in all, "
         f"prefill chunk {engine.prefill_chunk}"
         f"{f' ({act / (1 << 30):.1f} GiB of activations, {act_kind})' if act else ''}, "
         f"ctx/request {engine.max_model_len}, shared capacity {engine.kv_capacity_tokens}, stop {eos}")
    if engine.dflash is not None:
        pool = engine.dflash.blocks
        g = engine.dflash_geo
        stages = getattr(g, "stack", g).num_layers
        p_min = getattr(engine.dflash, "p_min", 0.0)
        cut = f", cut at confidence {p_min}" if p_min else ", whole block every step"
        if dspark_adaptive:
            cut = f", adaptive DSpark verification K=0..{engine.dflash_block}"
        elif policy := getattr(engine.dflash, "inkling_policy", None):
            cut = ", adaptive greedy verification K=" + "/".join(str(n - 1) for n in policy.widths)
        elif getattr(engine.dflash, "block_history", None) is not None:
            cut = f", adaptive draft and verification K=1..{engine.dflash.width - 1}"
        elif getattr(engine.dflash, "prefix_feedback", None) is not None:
            cut = f", adaptive verification K={engine.dflash.short_width - 1}/{engine.dflash.width - 1}"
        _log(f"dflash: block {engine.dflash_block}{cut}, {pool.total} draft KV blocks "
             f"({engine._dflash_pool_bytes(pool.total) / (1 << 30):.1f} GiB in {stages} pools of "
             f"its own) -- held back from the context above, not taken on top of it")
    if engine.cache is None:
        _log("prefix cache off")
    else:
        _log(f"prefix cache: {engine.cache.store.describe()}")
    _log(f"served: {', '.join(f'{n} (factor {a.factor}, ctx {a.ctx})' for n, a in aliases.items())}")
    if profile_dir:
        _log(f"profiling armed -> {profile_dir} (POST /start_profile, /stop_profile)")
    state.engine.process_config = _process_config(limits, host_alloc)
    state.engine.memory = dict(report.values) if report is not None else {}
    state.engine.memory.update(graph_bytes=engine.runner.budget.retained_bytes,
                               driver_graph_bytes=engine.runner.budget.driver_bytes)
    return state


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter,
                     argparse.RawDescriptionHelpFormatter):
    pass


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="snowllm",
        usage="snowllm webui [options]\n       snowllm PATH|RECIPE [options]\n       "
              "snowllm COMMAND [options]",
        description="Run models locally. Start with: snowllm webui\n\n"
                    "Commands:\n"
                    "  webui             Open model management and chat in your browser\n"
                    "  pull [RECIPE]     Download a model\n"
                    "  recipe            Create, copy, edit and validate local recipes\n"
                    "  preset            Manage presets in a local recipe\n"
                    "  recipes           List available models\n"
                    "  load MODEL [...]  Add models to the running service\n"
                    "  unload [ID|--all] Unload one model or all models\n"
                    "  default ID        Choose the default loaded model\n"
                    "  bench             Benchmark loaded models and review results\n"
                    "  status            Show service status",
        epilog="Use snowllm COMMAND --help for that command's options.",
        formatter_class=_HelpFormatter)
    p.add_argument("--version", action="version", version=f"snowllm {__version__}",
                   help="Show the installed version and exit.")

    g = p.add_argument_group("serving")
    g.add_argument("model", nargs="?", metavar="PATH", default=argparse.SUPPRESS,
                   help='Checkpoint directory, GGUF file (first shard), or downloaded recipe.')
    g.add_argument("--chat-template", metavar="FILE",
                   help="Use an external Jinja chat template for a GGUF model.")
    g.add_argument("--model", dest="model_flag", metavar="PATH", help=argparse.SUPPRESS)
    g.add_argument("--dir", type=pathlib.Path, metavar="DIR",
                   help="Load the selected recipe from its download receipt in this checkpoint directory.")
    from .hub.recipes import positive_gib
    g.add_argument("--recipe-memory", type=positive_gib, metavar="GiB",
                   help="Select a preset for this system RAM capacity.")
    preset = g.add_mutually_exclusive_group()
    preset.add_argument("--recipe-preset", metavar="PRESET",
                        help="Use this preset's inference and compatible draft settings with the selected weights.")
    preset.add_argument("--no-recipe-preset", dest="recipe_preset", action="store_const", const=False,
                        help="Use the model, weight variant and draft defaults without a preset.")
    g.add_argument("--bundle", action="store_true",
                   help="Use recipes bundled with this wheel (also available as b/RECIPE).")
    g.add_argument('--target', type=str.lower, choices=('gpu', 'npu'), default='gpu',
                   help='Execution device; NPU requires a dedicated backend and weights.')
    g.add_argument("--host", default="127.0.0.1", help="API listener address.")
    g.add_argument("--port", type=int, default=8000, help="API listener port.")
    g.add_argument("--api-key-file", type=pathlib.Path,
                   help="Inference key file, defaults to keys/inference.key beside the config when enabled.")
    g.add_argument("--enable-api-auth", action=argparse.BooleanOptionalAction,
                   help="Enable inference authentication and initialize its key file if needed.")
    g.add_argument("--served-model-name", action="append", metavar="NAME[=FACTOR]",
                   help='API model name with optional YaRN scaling factor. Repeatable.')
    g.add_argument("--default-max-tokens", type=int, default=None, metavar="N",
                   help='Default reply limit; unset uses remaining context.')
    g.add_argument("--seed", type=int, default=None, help="Random seed for sampling.")

    g = p.add_argument_group('capacity')
    g.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS, metavar="N",
                   help='Maximum concurrent requests (up to 256).')
    g.add_argument("--max-model-len", "--max-ctx-len", type=_size, default=DEFAULT_CONTEXT_TARGET, metavar="N",
                   help='Shared KV token capacity; each request is capped at the model context limit. Never increased to fill memory.')
    p.set_defaults(max_gpu_mem_util=None, max_gpu_mem_gib=None,
                   max_host_mem_util=None, max_host_mem_gib=None)
    budget = g.add_mutually_exclusive_group()
    budget.add_argument('--max-gpu-mem', type=_memory_limit, action=_MemoryLimit,
                        default=argparse.SUPPRESS, metavar='LIMIT',
                        help='GPU memory ceiling: fraction (0.9) or capacity (20GB, 20GiB); default 0.9.')
    budget.add_argument('--gpu-memory-utilization', dest='max_gpu_mem_util', type=_fraction,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g.add_argument('--max-host-mem', type=_memory_limit, action=_MemoryLimit,
                        default=argparse.SUPPRESS, metavar='LIMIT',
                        help='Host buffer ceiling: fraction (0.5) or capacity (20GB, 20GiB); enables automatic host weight offload.')
    g.add_argument("--device-map", type=str, default="", metavar="SPEC",
                   help='Default auto: GPU, then host, then disk within the configured limits. Manual example: *=gpu,experts[12]=host,experts[14-40]=disk.')
    g.add_argument('--host-alloc', action=argparse.BooleanOptionalAction, default=False,
                   help='Allocate GPU tensors in mapped host RAM using hipHostMalloc; excludes all offload modes.')
    host_size = g.add_mutually_exclusive_group()
    host_size.add_argument('--host-offload', type=lambda x: _offload_size(x, '--host-offload'),
                   default=None, metavar='SIZE',
                   help=argparse.SUPPRESS)
    host_size.add_argument('--offload-ratio', type=float, default=None, metavar='F',
                   help='Fraction of total weight bytes to offload; enable with --device-map auto.')
    g.add_argument('--disk-offload-gpu-cache-experts', '--moe-cache-experts', dest='moe_cache_experts', type=int, default=0, metavar='N',
                   help='GPU cache budget in routed experts per disk layer. Zero leaves cache sizing to the planner.')
    g.add_argument('--dsv41-expert-cache-ratio', type=float, metavar='R',
                       help='DeepSeek V4.1 Flash only: target ratio of full-length to replay expert cache '
                            'slots per disk layer. The model defaults to 1.2. Use 1 for uniform allocation.')
    g.add_argument('--max-disk-offload', dest='max_disk_mem_gib',
                   type=lambda x: _memory_limit(x, capacity_only=True)[1],
                   default=None, metavar='SIZE',
                   help='Maximum expert weights offloaded to disk when GPU/host budgets cannot fit; no cache file quota.')
    g.add_argument('--moe-cache-mode', choices=('all', 'down', 'auto'), default='all',
                   help='Cache both projections, only down, or auto-select within the all-mode GPU cache budget.')
    g.add_argument("--prefix-memory-ratio", type=float, default=DEFAULT_PREFIX_MEMORY_RATIO,
                   metavar="R",
                   help='Prefix snapshot memory budget as a fraction of base cache memory.')
    g.add_argument("--num-kv-blocks", type=_size, default=None, metavar="N",
                   help='Set the KV cache block count manually.')

    g = p.add_argument_group('throughput')
    g.add_argument("--num-spec", "--num-speculative-tokens", type=int, default=2,
                   metavar="K", dest="num_spec",
                   help='MTP draft tokens per step; 0 disables MTP.')
    g.add_argument("--mtp-head", metavar="FILE", help="Use this GGUF MTP head instead of auto-detection.")
    g.add_argument("--mtp-adaptive", action=argparse.BooleanOptionalAction, default=None,
                   help='Adapt native MTP depth from verification feedback, up to a positive --num-spec.')
    g.add_argument("--mtp-head-shortlist", action=argparse.BooleanOptionalAction, default=False,
                   help="screen MTP candidates and rescore them with the original output head")
    g.add_argument("--mtp-head-shortlist-quant", choices=("q4", "q2"),
                   help="MTP screening precision (default q4). q2 supports selected GGUF Qwen, Gemma 4 and GLM heads.")
    g.add_argument("--mtp-prompt-lookup", action=argparse.BooleanOptionalAction, default=False,
                   help='Reuse matching request text and tool results with MTP, DFlash or DSpark.')
    g.add_argument("--spec-tool-draft", "--mtp-tool-draft", dest="mtp_tool_draft", action=argparse.BooleanOptionalAction, default=False,
                   help='Draft native tool calls and schema-constrained tokens with adaptive MTP, DFlash or DSpark.')
    g.add_argument("--dflash", metavar="PATH", default=None,
                   help='Draft checkpoint for DFlash or DSpark; replaces MTP.')
    g.add_argument("--dflash-block", type=int, default=0, metavar="N",
                   help='Draft block size (an upper limit including the anchor for adaptive DFlash2). '
                        '0 uses 8 for DFlash/DFlash2 or the checkpoint size for DSpark.')
    g.add_argument("--dflash-p-min", type=float, default=DEFAULT_DSPARK_P_MIN, metavar="P",
                   help='DSpark confidence threshold; 0 disables early stopping.')
    g.add_argument("--dflash-adaptive", action=argparse.BooleanOptionalAction, default=False,
                   help="Adapt DFlash verification width; on Inkling DSpark, enable greedy candidate search and compact BF16 verification.")
    g.add_argument("--dspark-adaptive", action=argparse.BooleanOptionalAction, default=False,
                   help='Profile DSpark step costs at startup and schedule confidence prefixes.')
    g.add_argument("--kv-cache-dtype", choices=("bf16", "auto", "int8", "nvfp4"), default="bf16",
                   help='KV cache precision. Auto uses BF16. Qwen3.8-Flash-Next and Qwen4-35B-A3B support INT8 and NVFP4 KV.')
    g.add_argument("--max-num-batched-tokens", default=DEFAULT_PREFILL_CHUNK, metavar="N",
                   type=_size, help='Prefill chunk size, e.g. 8k; fixed independently of memory budgets.')
    g.add_argument("--batch-prefill", action="store_true",
                   help='Batch fresh prompts; requires --num-spec 0, may change output.')
    g.add_argument("--mtp-window", type=int, default=0, metavar="W",
                   help='Recent tokens visible to MTP or a full-attention Qwen DSpark draft (0 uses full context).')
    g.add_argument("--mtp-sinks", type=int, default=64, metavar="N",
                   help='Leading tokens retained with --mtp-window.')

    g = p.add_argument_group("multimodal")
    g.add_argument("--vision-placement", choices=("auto", "gpu", "disk"), default="auto",
                   help="Place vision projections on GPU or stream them from a local disk cache.")
    g.add_argument("--vision-head", metavar="FILE|none",
                   help="Load this GGUF vision head or disable image input.")
    g.add_argument("--processor-dir", metavar="DIR", help="Read GGUF vision processor configs from this directory.")
    g.add_argument("--limit-mm-per-prompt", type=int, default=4, metavar="N",
                   help='Maximum images per request.')
    g.add_argument("--allow-image-urls", action="store_true",
                   help='Allow fetching HTTP(S) images; data URLs always work.')

    g = p.add_argument_group("diagnostics")
    g.add_argument("--enforce-eager", action="store_true", help='Disable GPU graph execution.')
    profile_dir = os.environ.get("SNOWLLM_TORCH_PROFILER_DIR")
    g.add_argument("--enable-profiler", action="store_true", default=bool(profile_dir),
                   help='Enable host execution span profiling controlled by POST /start_profile and /stop_profile.')
    g.add_argument("--profiler-dir", "--profile-dir", dest="profile_dir", action=_ProfilerDirectory,
                   default=profile_dir or DEFAULT_PROFILER_DIR, metavar="DIR",
                   help='Directory for traces captured via profiling endpoints.')
    g.add_argument("--stats-interval", type=float, default=10.0, metavar="SECONDS",
                   help='Seconds between throughput logs; 0 disables logs.')
    g.add_argument("--stats-exact", action="store_true",
                   help='Synchronize each step for GPU timing; slows inference.')

    return p


def _equivalent_command(p, a, model, recipe):
    from .capacity import gibibytes

    def capacity_arg(gib):
        nbytes = gibibytes(gib) if gib else 0
        return f'{nbytes / (1 << 30)}GiB' if nbytes % (1 << 20) == 0 else f'{nbytes}B'

    values = vars(a).copy()
    for pool in ('gpu', 'host'):
        gib = values[f'max_{pool}_mem_gib']
        values[f'max_{pool}_mem'] = (capacity_arg(gib) if gib is not None
                                     else values[f'max_{pool}_mem_util'])
    if values['max_gpu_mem'] is None:
        values['max_gpu_mem'] = DEFAULT_GPU_UTIL
    if values['max_disk_mem_gib'] is not None:
        values['max_disk_mem_gib'] = capacity_arg(values['max_disk_mem_gib'])
    if not values['served_model_name'] and recipe.serve_as:
        values['served_model_name'] = [recipe.serve_as]
    important = set(recipe.defaults) | {'max_model_len', 'max_num_seqs',
        'max_num_batched_tokens', 'num_spec', 'kv_cache_dtype', 'prefix_memory_ratio'}
    command = ['snowllm', str(pathlib.Path(model).resolve())]
    if getattr(recipe, 'runtime', 'llm') == 'mineru':
        command[1] = ('b/' if recipe.bundle else '') + recipe.id
        if a.dir is not None:
            command.extend(('--dir', str(pathlib.Path(model).resolve())))
    for action in p._actions:
        if not action.option_strings or action.dest in (
                'model_flag', 'dir', 'bundle', 'recipe_memory', 'recipe_preset', 'max_gpu_mem_util', 'max_gpu_mem_gib', 'max_host_mem_util', 'max_host_mem_gib'):
            continue
        value = values.get(action.dest)
        if value is None or (value == action.default and action.dest not in important):
            continue
        flag = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            command.append(flag if value else '--no-' + flag[2:])
        elif action.nargs == 0:
            if value:
                command.append(flag)
        else:
            for item in value if isinstance(value, list) else [value]:
                command.extend((flag, str(item)))
    return term.shell_command(command)


def prepare(argv, *, managed=False):
    p = parser()
    if managed:
        def exit_with_error(status=0, message=None):
            raise ValueError(re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', message or 'invalid model load options').strip())
        p.exit = exit_with_error
    if not argv:
        p.print_help()
        return
    a = p.parse_args(argv)
    if managed and (a.api_key_file or a.enable_api_auth is not None):
        p.error("inference authentication is configured on the Web UI listener, not on a loaded model")
    if a.target == 'npu':
        from .errors import NPU_UNAVAILABLE
        p.error(NPU_UNAVAILABLE)
    from .capacity import MemoryBudget, placement_options
    from .errors import SnowLLMError
    def check_allocation(*, complete=True):
        try:
            limits = MemoryBudget(a.max_gpu_mem_util, a.max_host_mem_util, a.max_host_mem_gib,
                                  max_gpu_mem_gib=a.max_gpu_mem_gib, max_disk_mem_gib=a.max_disk_mem_gib)
            a.host_offload, _ = placement_options(host_alloc=a.host_alloc, device_map=a.device_map,
                host_offload=a.host_offload, offload_ratio=a.offload_ratio,
                max_disk_bytes=limits.disk_limit(), moe_cache_experts=a.moe_cache_experts,
                moe_cache_mode=a.moe_cache_mode, complete=complete)
        except SnowLLMError as exc:
            p.error(str(exc))
    # Recipe defaults can still supply device_map and the cache size.
    check_allocation(complete=False)
    positional = getattr(a, "model", None)
    if positional and a.model_flag:
        p.error("the checkpoint directory was given twice")
    model = positional or a.model_flag
    if not model:
        p.error("use `snowllm webui` to open the browser interface, or "
                "`snowllm PATH|RECIPE` to serve a model directly")

    from .hub import recipes
    try:
        found, recipe = recipes.locate(model, bundle=a.bundle, memory_gib=a.recipe_memory,
                                       preset=a.recipe_preset, directory=a.dir)
        model = str(found)
    except SnowLLMError as e:
        p.exit(2, f"{term.paint('snowllm:', term.BOLD, term.RED, stream=sys.stderr)} {e}\n")
    except KeyboardInterrupt:
        p.exit(130, "\n")

    from .hub.model_recipes import validate_parameter
    from .hub.serving import overridden_defaults
    given = p.parse_args(argv, namespace=argparse.Namespace(**dict.fromkeys(recipes.SETTABLE)))
    overrides = {k: v for k, v in vars(given).items() if k in recipes.SETTABLE and v is not None}
    for key, rule in (getattr(recipe, 'raw', {}) or {}).get('parameters', {}).items():
        value = overrides.get(key)
        if value is not None and not (key == 'num_spec' and value == 0):
            try:
                validate_parameter(key, value, rule)
            except SnowLLMError as e:
                p.error(str(e))
    if recipe and recipe.defaults:
        def _at(v: object) -> object:
            if not isinstance(v, str) or not (v == '@model' or v.startswith('@model/')):
                return v
            root = pathlib.Path(model)
            return str(root.parent if root.is_file() else root) + v[len('@model'):]

        replaced = overridden_defaults(recipe.defaults, overrides)
        for key, value in recipe.defaults.items():
            if key in recipes.SETTABLE and key not in replaced:
                setattr(a, key, _at(value))

    if a.mtp_head_shortlist_quant and not a.mtp_head_shortlist:
        p.error("--mtp-head-shortlist-quant requires --mtp-head-shortlist")
    if a.mtp_head_shortlist and (a.dflash or a.num_spec <= 0):
        p.error("--mtp-head-shortlist requires a positive --num-spec and cannot be used with --dflash")
    if a.mtp_head and (a.dflash or a.num_spec <= 0):
        p.error("--mtp-head requires a positive --num-spec and cannot be used with --dflash")
    if a.max_model_len <= 0 or a.max_num_batched_tokens <= 0:
        p.error('context and prefill chunk must be positive')
    check_allocation()
    if recipe:
        if a.vision_head is None:
            a.vision_head = getattr(recipe, 'raw', {}).get('vision_file')
        print(f'{term.stamp()} run {_equivalent_command(p, a, model, recipe)}', flush=True)

    return p, a, model, recipe


@_scheduled_build
def build_prepared(a, model, recipe, scheduler=None):
    if getattr(a, 'target', 'gpu') != 'gpu':
        from .errors import NPU_UNAVAILABLE
        raise ValueError(NPU_UNAVAILABLE)
    mineru = None
    if recipe and getattr(recipe, 'runtime', 'llm') == 'mineru':
        from .weight_map import WeightMap
        explicit = WeightMap.parse(a.device_map)
        gpu_only = (all(r.tier == 'gpu' for r in explicit.rules) if explicit
                    else a.device_map in ('', 'auto', 'none', 'off', 'device'))
        if a.host_alloc or a.host_offload or a.offload_ratio or a.moe_cache_experts or not gpu_only:
            raise ValueError('MinerU recipe uses GPU memory for all models')
        from .mineru.runtime import MinerURuntime
        from .capacity import MemoryBudget
        a.device_map = 'off'
        limits = MemoryBudget(a.max_gpu_mem_util, a.max_host_mem_util, a.max_host_mem_gib,
                              max_gpu_mem_gib=a.max_gpu_mem_gib)
    try:
        if recipe and getattr(recipe, 'runtime', 'llm') == 'mineru':
            from . import device_alloc
            device_alloc.configure(limits)
            mineru = device_alloc.run(MinerURuntime, model, limits, enforce_eager=a.enforce_eager)
        state = _build_prepared(a, model, recipe, scheduler)
        if mineru is not None:
            mineru.bind(state)
        return state
    except BaseException:
        if mineru is not None:
            mineru.close()
        raise


def _build_prepared(a, model, recipe, scheduler=None):
    return build(model, a.max_num_seqs, a.max_model_len, num_kv_blocks=a.num_kv_blocks,
              default_max_tokens=a.default_max_tokens, seed=a.seed,
              profile_dir=a.profile_dir if a.enable_profiler else None,
              stats_interval=a.stats_interval, exact_stats=a.stats_exact,
              enforce_eager=a.enforce_eager, num_spec=a.num_spec,
              mtp_window=a.mtp_window, mtp_sinks=a.mtp_sinks, mtp_adaptive=getattr(a, 'mtp_adaptive', None),
              mtp_prompt_lookup=getattr(a, 'mtp_prompt_lookup', False), mtp_tool_draft=getattr(a, 'mtp_tool_draft', False),
              mtp_head_shortlist=getattr(a, 'mtp_head_shortlist', False),
              mtp_head_shortlist_quant=getattr(a, 'mtp_head_shortlist_quant', None),
              mtp_head=a.mtp_head, chat_template=a.chat_template, processor_dir=a.processor_dir,
              served_names=a.served_model_name,
              dflash=a.dflash, dflash_block=a.dflash_block,
              dflash_p_min=a.dflash_p_min,
              dspark_adaptive=a.dspark_adaptive, dflash_adaptive=getattr(a, 'dflash_adaptive', False),
              batch_prefill=a.batch_prefill, allow_image_urls=a.allow_image_urls,
              prefill_chunk=a.max_num_batched_tokens, kv_int8=a.kv_cache_dtype == "int8", kv_cache_dtype=a.kv_cache_dtype,
              max_gpu_mem_util=a.max_gpu_mem_util, max_gpu_mem_gib=a.max_gpu_mem_gib,
              max_host_mem_util=a.max_host_mem_util, max_host_mem_gib=a.max_host_mem_gib,
              offload_ratio=a.offload_ratio,
              device_map=a.device_map,
              moe_cache_experts=a.moe_cache_experts, moe_cache_mode=a.moe_cache_mode,
              dsv41_expert_cache_ratio=a.dsv41_expert_cache_ratio,
              host_offload=a.host_offload,
              host_alloc=a.host_alloc,
              max_disk_mem_gib=a.max_disk_mem_gib,
              serve_as=(recipe.serve_as if recipe else None), recipe_model=getattr(recipe, "model", None),
              prefix_memory_ratio=a.prefix_memory_ratio,
              limit_mm_per_prompt=a.limit_mm_per_prompt, vision_head=a.vision_head, vision_placement=a.vision_placement, scheduler=scheduler)


def inference_app(p):
    from .serve.api import app
    return app


def main() -> None:
    from .common import check_cli_packages
    check_cli_packages()
    argv = sys.argv[1:]
    if "--managed-worker" in argv:
        from .daemon.worker import main as worker_main
        worker_main([arg for arg in argv if arg != "--managed-worker"])
        return
    if argv and argv[0] == 'bench':
        from .benchmark.cli import main as benchmark_main
        raise SystemExit(benchmark_main(argv[1:]))
    if argv and argv[0] in ("webui", "load", "unload", "default", "status"):
        from .daemon.cli import main as daemon_main
        raise SystemExit(daemon_main(argv))
    if argv and argv[0] in ("recipe", "preset"):
        from .hub.creator_cli import main as creator_main
        raise SystemExit(creator_main(argv[0], argv[1:]))
    if argv and argv[0] in ("pull", "recipes"):
        from .hub import recipes
        raise SystemExit(recipes.main(argv[0], argv[1:]))

    if not argv:
        parser().print_help()
        return
    p, a, model, recipe = prepare(argv)
    from .auth import auth_enabled, inference_auth_failure, startup_key
    from .config import default_config_path, read_config
    from .errors import SnowLLMError
    try:
        config_path = default_config_path().expanduser().resolve()
        config = read_config(config_path)
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))
    enabled = auth_enabled(p, a.enable_api_auth, config)
    api_key, api_key_path = startup_key(p, a.api_key_file, config_path, config, enabled=enabled)
    if api_key_path:
        print(f"Inference key file: {api_key_path}", flush=True)

    import uvicorn
    from .serve.state import install

    app = inference_app(p)
    try:
        state = build_prepared(a, model, recipe)
    except (RuntimeError, MemoryError) as exc:
        from .errors import MEMORY_GUIDE_URL, is_capacity_error
        capacity_error = is_capacity_error(f'{type(exc).__name__}: {exc}')
        if not isinstance(exc, SnowLLMError) and not capacity_error:
            raise
        message = str(exc) or type(exc).__name__
        if capacity_error:
            if not is_capacity_error(message):
                message = f'Out of memory: {message}'
            if 'budget exceeds physical' in message:
                message += ' Lower --max-gpu-mem or --max-host-mem to fit physical memory.'
            message += f' Help: {MEMORY_GUIDE_URL}'
        p.exit(2, f'snowllm: {message}\n')
    if a.max_host_mem_gib is not None or a.max_host_mem_util is not None:
        from ._platform import trim_host_heap
        trim_host_heap()
    install(state)
    if api_key is not None:
        @app.middleware("http")
        async def inference_auth(request, call_next):
            failure = inference_auth_failure(request, api_key, ready=True)
            return failure if failure is not None else await call_next(request)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
