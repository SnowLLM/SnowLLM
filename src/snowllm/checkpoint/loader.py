# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the HuggingFace transformers project

import contextlib
import dataclasses
import json
import math
import pathlib
from typing import TYPE_CHECKING

from snowllm import tensor as st

from .. import models, term
from .._capi import SnowLLMError
from .._platform import release_device_cache
from ..capacity import placement_options
from ..ops.rope import rope_table_from_config
from ..weight_map import WeightMap
from .reader import Reader, TensorMapping
from .sampling import recommended_sampling
from .tokenizer import is_gguf, load_tokenizer as load_tokenizer

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from ..models import TargetModel
    from ..models.placement import DeviceMap
    from ..models.vision import VisionModel
    from ..engine.resources import ActivationLayout
    from ..engine.startup import RuntimeBudget, StartupLayout
    from .weight_pool import WeightPlan


yarn_rope_table = rope_table_from_config


class WeightSource:
    def __init__(self, rd: Reader) -> None:
        self.rd = rd

    def has(self, key: str) -> bool:
        return key in self.rd.keys()

    def visual_keys(self) -> list[str]:
        return [k for k in self.rd.keys() if k.startswith(VISUAL_PREFIX)]

    def is_fp8(self, key: str) -> bool:
        return self.rd.spec(key)[0] is st.uint8

    def rows(self, key: str) -> int:
        return self.rd.spec(key)[1][0]

    def read(self, key: str, out: st.Tensor | None = None) -> st.Tensor:
        return self.rd.to_device(key, out=out) if out is not None else self.rd.to_device(key)

    def read_dequant(self, key: str) -> st.Tensor:
        if self.is_fp8(key):
            return block_dequant(self.rd.to_device(key), self.rd.to_device(key + "_scale_inv"))
        return self.rd.to_device(key)

    def concat(self, dst: st.Tensor, prefix: str, names: list[str]) -> int:
        off = 0
        for n in names:
            key = prefix + n
            rows = self.rows(key)
            if self.is_fp8(key):
                block_dequant(self.rd.to_device(key), self.rd.to_device(key + "_scale_inv"),
                              out=dst[off:off + rows])
            else:
                self.rd.to_device(key, out=dst[off:off + rows])
            off += rows
        return off

    def concat_fp8(self, dst8: st.Tensor, dst_s: st.Tensor, prefix: str,
                   names: list[str]) -> int:
        off = soff = 0
        for n in names:
            key = prefix + n
            rows = self.rows(key)
            self.rd.to_device(key, out=dst8[off:off + rows])
            scale_key = key + "_scale_inv"
            scale_dtype, shape, _, _ = self.rd.spec(scale_key)
            scale = dst_s[soff:soff + shape[0]]
            if scale_dtype == dst_s.dtype:
                self.rd.to_device(scale_key, out=scale)
            else:
                scale.copy_(self.rd.to_device(scale_key))
            off += rows
            soff += shape[0]
        return off


def block_dequant(w8: st.Tensor, scale: st.Tensor, bn: int = 128,
                  bk: int = 128, *, out=None) -> st.Tensor:
    from .gguf.dequant import fp8_blocks
    return fp8_blocks(w8.view(st.float8_e4m3fn), scale, bn, bk, st.bfloat16, out=out)


VISUAL_PREFIX = "model.visual."

def load_vision(w: WeightSource, vision_config: dict | None, **options) -> "VisionModel | None":
    keys = w.visual_keys()
    if not keys:
        return None
    if not vision_config:
        raise SnowLLMError("the checkpoint carries model.visual.* weights but no vision_config in "
                           "config.json, so there is nothing to read the tower's shape from")
    from ..models.vision import VisionModel
    return VisionModel.from_hf_state(TensorMapping(keys, w.read_dequant), vision_config,
                                     prefix=VISUAL_PREFIX, **options)


def sampling_profiles(root: pathlib.Path, recipe_model: str | None = None
                      ) -> tuple[dict[str, float | int], dict[str, float | int]]:
    name = recipe_model
    gguf = is_gguf(root)
    if gguf:
        from .gguf import GGUF, minicpmv
        from .gguf.files import find_gguf
        g = GGUF(find_gguf(root))
        name = name or ("MiniCPM-V-4.7-35B-A3B" if minicpmv.is_model(g) else g.get("general.name"))
        raw = {n: g.get(f"general.sampling.{k}") for n, k in
               (("temperature", "temp"), ("top_p", "top_p"), ("top_k", "top_k"),
                ("repetition_penalty", "penalty_repeat"))}
        # LiquidAI's published Q4 and Q8 files store the same revision hash as general.name.
        if g.arch == "lfm2moe" and name == "Feb5E04Da4910Dd56D33F0Cd03747Ff298C1E801":
            name = "LFM2.5-8B-A1B"
    else:
        if not name:
            name = root.parent.parent.name.split("--")[-1] if root.parent.name == "snapshots" else root.name
        path = root / "generation_config.json"
        cfg = json.loads(path.read_text()) if path.exists() else {}
        raw = {n: cfg.get(n) for n in ("temperature", "top_p", "top_k", "presence_penalty",
                                       "frequency_penalty", "repetition_penalty")}
        if cfg.get("do_sample") is False:
            raw["temperature"] = 0.0
    defaults = {k: int(v) if k == "top_k" else round(float(v), 6) for k, v in raw.items()
                if v is not None}
    general, off = recommended_sampling(name)
    if not general and not recipe_model and not gguf:
        card = root / "README.md"
        with contextlib.suppress(OSError), card.open(encoding="utf-8", errors="replace") as lines:
            title = next((line[2:].strip() for line in lines if line.startswith("# ")), None)
            general, off = recommended_sampling(title)
    return general | defaults, off


def sampling_defaults(root: pathlib.Path) -> dict[str, float | int]:
    return sampling_profiles(root)[0]


def _qwen_processor(root, tok):
    from transformers import AutoImageProcessor
    from ..models.qwen4exp.processing import QwenImageProcessor
    return QwenImageProcessor(tok, AutoImageProcessor.from_pretrained(str(root), backend="pil"))


def load_processor(root: pathlib.Path, tok: "PreTrainedTokenizerBase",
                   vision_head: str | None = None, processor_dir: str | None = None
                   ) -> "ProcessorMixin | PreTrainedTokenizerBase":
    if not is_gguf(root):
        config = root / "config.json"
        model = json.loads(config.read_text()) if config.is_file() else {}
        model_type = model.get("model_type", "")
        if model_type == "minicpmv4_7":
            from ..models.minicpmv.processing import processor
            return processor(tok, model["vision_config"], root=root)
        if model_type.startswith(("qwen2_vl", "qwen3", "qwen4")):
            return _qwen_processor(root, tok)
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(str(root), backend="pil")

    from .gguf import GGUF, minicpmv, model_dir
    from .gguf.source import find_mmproj
    root = model_dir(root)
    tower = find_mmproj(root, vision_head)
    if tower is not None:
        g = GGUF(tower)
        if (g.get("clip.vision.projector_type") in ("inkling2v", "gemma4v") or g.get("clip.projector_type") in ("glm5v", "deepseek41v")
                or g.get("{arch}.sidecar") == "vision" and g.get("{arch}.variant") == "v41_flash"):
            return tok
        if g.get("clip.projector_type") == "minicpmv4_7":
            from ..models.minicpmv.processing import processor
            return processor(tok, minicpmv.vision_config(g))

    if processor_dir is not None:
        root = root / processor_dir
    path = root / "preprocessor_config.json"
    if not path.is_file():
        raise SnowLLMError(
            f"Missing {path.name} in {root}. Use --processor-dir to select the "
            "vision processor directory or --vision-head none for text-only inference.")

    name = json.loads(path.read_text()).get("processor_class")
    if name in ("Qwen2VLProcessor", "Qwen2_5_VLProcessor", "Qwen3VLProcessor", "Qwen4VLProcessor"):
        return _qwen_processor(root, tok)
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(root), tokenizer=tok, backend="pil")


def _resolve_weight_map(device_map, cfg, kv, count, target, host_offload):
    explicit = WeightMap.parse(device_map)
    if explicit is None:
        if (count and device_map in ('', 'auto') and host_offload is None and kv
                and 'host_offload_allowed' in kv and kv.get('offload_ratio') is None):
            device_map = 'auto' if kv['host_offload_allowed'] else 'none'
        if host_offload == 0 and (kv or {}).get('max_disk_bytes') is not None and not count:
            kv = dict(kv, fixed_weight_map='none', memory_auto=True)
        return device_map, kv, count
    kv = dict(kv or {}, fixed_weight_map=device_map, memory_auto=False)
    if explicit.disk_experts:
        topk = cfg.get('num_experts_per_tok', 0)
        if not topk:
            raise SnowLLMError('experts=disk requires a model with routed experts')
        if not count and not target:
            if kv.get('max_disk_bytes') is None:
                count = topk
            else:
                kv['memory_auto'] = True
    return device_map, kv, count


def load(path: str | pathlib.Path, layers: range | None = None, shard_cache: int | None = None,
         mtp: bool = True, vision: bool = True, device_map: str = "",
         kv: dict | None = None, moe_cache_experts: int = 0,
         moe_cache_mode: str = 'all', disk_offload: int | str | None = None,
         host_offload: int | str | None = None, vision_head: str | None = None,
         vision_placement: str = "auto", mtp_head_shortlist: bool = False,
         mtp_head: str | None = None, mtp_head_shortlist_quant: str | None = None) -> "TargetModel":
    root = pathlib.Path(path)
    if is_gguf(root):
        return load_gguf(root, layers=layers, mtp=mtp, vision=vision, device_map=device_map,
                         kv=kv, moe_cache_experts=moe_cache_experts, moe_cache_mode=moe_cache_mode,
                         disk_offload=disk_offload, host_offload=host_offload, vision_head=vision_head,
                         vision_placement=vision_placement, mtp_head_shortlist=mtp_head_shortlist, mtp_head=mtp_head,
                         mtp_head_shortlist_quant=mtp_head_shortlist_quant)
    if mtp_head is not None:
        raise SnowLLMError("an external MTP head requires a GGUF model")
    if mtp_head_shortlist:
        raise SnowLLMError("MTP head shortlisting requires GGUF weights")
    if vision_head is not None:
        raise SnowLLMError("an external vision head requires a GGUF model")
    from ..host_alloc import enabled
    host_offload, disk_offload = placement_options(host_alloc=enabled(), device_map=device_map,
        host_offload=host_offload, disk_offload=disk_offload,
        offload_ratio=(kv or {}).get('offload_ratio'), max_disk_bytes=(kv or {}).get('max_disk_bytes'),
        moe_cache_experts=moe_cache_experts, moe_cache_mode=moe_cache_mode)
    raw = json.loads((root / "config.json").read_text())
    cfg = raw.get("text_config", raw)
    device_map, kv, moe_cache_experts = _resolve_weight_map(
        device_map, cfg, kv, moe_cache_experts, disk_offload, host_offload)
    arch = raw.get("architectures") or cfg.get("architectures")
    if not arch:
        raise SnowLLMError(f"{root}/config.json names no architectures")
    mod, load_weights = models.resolve(arch)
    cache_policy = models.expert_cache_policy(mod, cfg, kv)
    if load_weights is None:
        raise SnowLLMError(f"{arch[0]} is served from GGUF only in this build, and {root} is a "
                           f"safetensors tree. Convert it, or point at the GGUF.")
    want = layers if layers is not None else range(cfg["num_hidden_layers"])
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    fp8 = quant.get("quant_method") == "fp8"
    if raw.get("model_type") == "minicpmv4_7" and (raw.get("quantization_config") or cfg.get("quantization_config")):
        raise SnowLLMError("MiniCPM-V quantized safetensors are not supported; use BF16 or GGUF")

    if shard_cache is None:
        shard_cache = 6 if fp8 else 0
    from .. import ops
    with Reader(root, shard_cache=shard_cache) as rd:
        if kv:
            kv = _with_activation_layouts(kv, reader_bytes=rd._io_bytes)
        prepare = getattr(mod, "prepare_safetensors_config", None)
        if prepare is not None:
            cfg = prepare(rd, cfg, quant, model_type=raw.get("model_type"))
        mod.validate_config(cfg)
        w = WeightSource(rd)
        from ..models.vision_layers import RESIDENT_VISION
        vc = raw.get("vision_config")
        model_type = raw.get("model_type")
        if vc and model_type == "minicpmv4_7":
            vc = {**vc, "downsample_mode": raw.get("downsample_mode", "16x"),
                  "insert_layer_id": raw.get("insert_layer_id", 6), "out_hidden_size": cfg["hidden_size"],
                  "scale_resolution": 448, "max_slice_nums": 9}
        def visual(weights):
            if model_type == "qwen2_vl":
                from ..models.mineru.qwen2_vl.vision import Qwen2Vision
                return Qwen2Vision(w, vc, weights)
            if model_type == "minicpmv4_7":
                from ..models.minicpmv.vision import MiniCPMVision
                return MiniCPMVision(TensorMapping(rd.keys(), w.read_dequant), vc, weights)
            return load_vision(w, vc, weights=weights)

        cache = None
        if vision and vc and (vision_placement == "disk" or
                              (vision_placement == "auto" and model_type != "qwen2_vl")):
            from .vision_cache import TowerWeightCache
            prefixes = {"qwen2_vl": ("visual.",), "minicpmv4_7": ("model.vision_tower.", "model.merger.")}
            keys = [k for k in rd.keys() if k.startswith(prefixes.get(model_type, (VISUAL_PREFIX,)))]
            if keys:
                files = sorted({root / rd.weight_map[k] for k in keys})
                files.append(root / "config.json")
                index = root / "model.safetensors.index.json"
                if index.exists():
                    files.append(index)
                def streamed_visual(weights):
                    with rd.individual_tensors():
                        return visual(weights)
                cache = TowerWeightCache(files, model_type, streamed_visual)
        if cache is not None and kv:
            kv['_prepare_vision'] = cache.prepare
        def build(dmap=None, *, offload=None):
            if cache is not None and not kv and ops.drying() is None:
                with st.core.device_storage(None):
                    cache.prepare()
            with rd.loading():
                model = load_weights(w, cfg, want, fp8, mtp, device_map=dmap)
                model.multimodal_config = raw
                model.vision_config = vc
                model.visual = (cache.tower() if cache else visual(RESIDENT_VISION)) if vision else None
                model.image_token_id = raw.get("image_token_id")
                return model

        model = _place_model(build, cfg, kv, device_map, host_offload, moe_cache_experts,
                             moe_cache_mode, disk_offload, cache_policy=cache_policy)
    if kv:
        _set_host_reserve(model, kv, loaded=True)
    release_device_cache()
    return model


def _batch_limit(kv):
    from ..defaults import DEFAULT_PREFILL_CHUNK
    chunk = (kv or {}).get('chunk', 'auto')
    chunk = DEFAULT_PREFILL_CHUNK if chunk == 'auto' else int(chunk)
    return min(chunk, (kv or {}).get('ctx') or chunk)


def _with_activation_layouts(kv, **options):
    # Offset tables belong to one startup, including retries with a different weight budget.
    return dict(kv, _activation_layouts=getattr(kv.get('_load_placement'), 'layouts', {}), **options)


def _place_model(materialize, cfg, kv, device_map, host_offload, count, mode, target, *, cache_policy=None):
    from ..host_alloc import enabled
    from ..models import placement
    from ..ops.disk_moe import Catalog, Store, building
    if kv and '_activation_layouts' not in kv:
        kv = _with_activation_layouts(kv)
    catalog = Catalog()
    explicit = WeightMap.parse(device_map)
    requested = bool(count or target or (kv or {}).get('max_disk_bytes') or (explicit and explicit.disk_experts))
    automatic = _automatic_placement(kv, device_map, host_offload)
    memory_auto = (kv or {}).get('memory_auto')
    initial = None
    # A disk limit alone does not change storage structure. Record the
    # catalog alongside the ordinary trace, then retrace only an actual Store.
    reusable = not (count or target or (explicit and explicit.disk_experts) or enabled())
    if reusable:
        empty = placement.DeviceMap(frozenset(), {})
        # A LoadPlacement spans retries of this model only. A new load, a
        # different structural config or disk caching cannot inherit its trace.
        cache = getattr((kv or {}).get('_load_placement'), 'weight_plans', {})
        options = kv or {}
        shape_keys = ('ctx', 'slots', 'chunk', 'blocks', 'num_spec', 'max_images', 'batch_prefill',
                      'kv_int8', 'kv_cache_dtype', 'prefix_ratio', 'graphs', 'graph_bytes', 'taps',
                      'mtp_window', 'mtp_sinks', 'mtp_adaptive', 'mtp_prompt_lookup', 'mtp_tool_draft',
                      'draft_geo', 'draft_resident', 'draft_scratch_bytes', 'dflash_block',
                      'dflash_p_min', 'dspark_adaptive', 'dflash_adaptive', 'driver_costs')
        key = (repr(cfg), _plan_runtime(kv), automatic, requested,
               tuple(repr(options.get(name)) for name in shape_keys))
        if key not in cache:
            print('[planner] tracing weight storages and planning KV cache and workspace', flush=True)
            with building(catalog if requested else None):
                initial = _plan_load(lambda: materialize(empty), cfg, kv, automatic, measure=True)
            initial.weights.storage_ids = initial.weights.trace.assignments(set())
            cache[key] = initial, catalog
        else:
            print('[planner] reusing weight storage trace and activation layout', flush=True)
            baseline, catalog = cache[key]
            initial = baseline.project(empty, kv, automatic)
            if memory_auto:
                _check_weight_capacity(initial.total, kv, sum(initial.weights.movable_bytes.values()))
        total, sizes, by = placement.weight_sizes(initial.total, initial.weights.movable_bytes)
    else:
        with building(catalog if requested else None):
            total, sizes, by = placement.measure_weights(materialize)
    unspecified = object()

    def build(dmap=None, *, offload=unspecified):
        amount = target if offload is unspecified else offload
        if not count and not amount:
            return materialize(dmap)
        graph_bytes = 0
        if memory_auto and not count:
            graph_bytes = max(kv.get('graph_estimate', 0), kv.get('disk_graph_bytes', 0))
        store = Store(catalog, dmap, cfg.get('num_experts_per_tok', 0), mode, count, amount,
                      _batch_limit(kv), cache_policy, (kv or {}).get('max_disk_bytes'),
                      adaptive_layout=bool(memory_auto or automatic),
                      graph_bytes=graph_bytes)
        try:
            with building(store):
                model = materialize(dmap)
        except BaseException:
            store.close()
            raise
        model.moe_offload_plan = store
        return model

    eligibility = None
    selected = initial
    if memory_auto:
        def evaluate(candidate):
            nonlocal selected
            selected = _plan_load(candidate, cfg, kv, automatic)
            return selected.need

        def project(dmap):
            nonlocal selected
            selected = initial.project(dmap, kv, automatic)
            return selected.need, max(0, selected.mapped - dmap.host_bytes)

        dmap, target, eligibility = _memory_device_map(
            cfg, kv, build, sizes, by, total, disk_candidates=catalog.layers,
            initial=initial, evaluate=evaluate, project=project if reusable else None)
    else:
        dmap = _device_map(device_map, cfg, kv, build, sizes, by, total_bytes=total,
                           host_offload=host_offload, disk_candidates=catalog.layers if requested else None,
                           initial=initial)
        if dmap is not None and dmap.host_bytes:
            selected = initial.project(dmap, kv, automatic) if initial else None
    if dmap is None:
        dmap = placement.DeviceMap(frozenset(), sizes, per_layer=by, total_bytes=total)
    else:
        dmap = dataclasses.replace(dmap, total_bytes=total)
    if not dmap.host_bytes and not count and not target and initial is not None:
        selected = initial
    disk_target = (target or 0) if count or target else None
    return _load_placed(build, cfg, kv, dmap, device_map, host_offload=host_offload,
                        eligibility=eligibility, planned=selected, disk_target=disk_target)


def _automatic_placement(kv, device_map, host_offload=None):
    if not kv or kv.get('fixed_weight_map'):
        return False
    if kv.get('memory_auto'):
        return kv.get('host_offload_allowed', False)
    return host_offload is None and device_map.strip() == 'auto' and kv.get('offload_ratio') is None


def _plan_runtime(kv):
    from ..host_alloc import enabled
    from ..workspace import current_workspace
    # A weights-only loader has no engine to bind the reserved KV and state slots.
    return bool(kv and kv.get('ctx') and current_workspace() is not None and not enabled())


def dry_need(build: "Callable[[], TargetModel]", cfg: dict, kv: dict | None,
             budget: int, *, device_map='auto') -> int:
    from .. import ops
    from ..engine import carve_out_need
    from .weight_pool import plan_weights
    if not kv:
        return 0
    automatic = _automatic_placement(kv, device_map)
    if _plan_runtime(kv):
        return _plan_load(build, cfg, kv, automatic).need
    with ops.dry_load() as d:
        model, weights = plan_weights(d, build, automatic=automatic)
        return carve_out_need(model, cfg, kv, budget, weights.device, load_peak=weights.peak_device,
                              host_weights=d.host)


def _host_reserve(kv, *, loaded=False, mapped=False):
    if not kv:
        return 0
    peak = int(kv.get('aux_host_peak', kv.get('host_taken')) or 0)
    if mapped:
        peak = kv.get('aux_mapped_peak', peak)
    if loaded:
        return peak
    # Readers are already charged and close before the runtime buffers are allocated.
    engram = 0 if mapped else kv.get('engram_bytes', 0)
    return max(0, peak + engram - kv.get('reader_bytes', 0))


def _set_host_reserve(model, kv, *, loaded=False):
    total = _host_reserve(kv, loaded=loaded)
    model._placement_host_reserve = total
    model._placement_pageable = total - _host_reserve(kv, loaded=loaded, mapped=True)


def _offload_budget(kv, *, transient=0):
    from ..models import placement
    total = max(transient, _host_reserve(kv))
    pageable = total - max(transient, _host_reserve(kv, mapped=True))
    return max(0, placement.auto_budget(minimum=total, pageable=pageable) - total)


def _check_weight_capacity(total, kv, movable):
    if kv.get('max_disk_bytes') is not None:
        return
    from .._platform import gpu_mem_info
    from ..defaults import DEFAULT_GPU_UTIL
    from ..memory_report import current, size
    free, physical = gpu_mem_info()
    gpu = max(0, int(physical * float(kv.get('util') or DEFAULT_GPU_UTIL)) - (physical-free))
    host = min(movable, _offload_budget(kv)) if kv.get('host_offload_allowed', False) else 0
    weights = total + int(kv.get('draft_weight_bytes', kv.get('draft_resident')) or 0)
    missing = weights - gpu - host
    if missing <= 0:
        return
    report = current()
    if report is not None:
        report.weight_lower_bound = weights, gpu, host
    else:
        print(f'[planner] weights need at least {size(weights)}; available: '
              f'GPU {size(gpu)} + host up to {size(host)}', flush=True)
    host_help = ' or --max-host-mem' if kv.get('host_offload_allowed', False) and movable > host else ''
    raise SnowLLMError(
        f'weights alone need at least {size(missing)} more memory '
        '(KV cache and workspace not included); '
        f'increase --max-gpu-mem{host_help} if more memory is available, '
        'or use a smaller or more heavily quantized checkpoint')


def _device_map(spec: str, cfg: dict, kv: dict | None,
                build: "Callable[[], TargetModel]", sizes: dict[str, int],
                per_layer: dict[str, dict[int, int]], *, total_bytes=None,
                disk_candidates=None, host_reserve=0, host_offload=None, initial=None) -> "DeviceMap | None":
    if not spec and host_offload is None:
        return None
    from ..models import placement
    budget = max(0, _offload_budget(kv) - host_reserve)
    if host_offload is not None:
        planner = placement.plan_moe if disk_candidates is not None else placement.plan
        dmap = placement.check_budget(planner(sizes, budget, host_offload, per_layer), budget)
        if dmap.short:
            raise SnowLLMError('--host-offload exceeds movable weights or available host memory')
        print(f'{term.stamp()} {dmap.describe()}', flush=True)
        return dmap
    if disk_candidates is not None and spec == 'all':
        dmap = placement.plan_moe(sizes, budget, budget, per_layer)
        dmap = dataclasses.replace(dmap, short=0)
        print(f'{term.stamp()} {dmap.describe()}', flush=True)
        return dmap
    if kv and kv.get('offload_ratio') is not None:
        total = sum(sizes.values()) if total_bytes is None else total_bytes
        need = math.ceil(total * float(kv['offload_ratio']))
        dmap = placement.check_budget(placement.plan(sizes, budget, need, per_layer), budget)
        if dmap.short:
            raise SnowLLMError('the requested offload ratio exceeds movable weights or available host memory')
        print(f'{term.stamp()} {dmap.describe()}', flush=True)
        return dmap
    need = 0
    if spec in ('auto', 'all'):
        need = initial.need if initial is not None else dry_need(build, cfg, kv, budget, device_map=spec)
        budget = max(0, _offload_budget(kv) - host_reserve)
    dmap = (placement.plan_moe(sizes, budget, need, per_layer)
            if disk_candidates is not None and spec == 'auto' else
            placement.parse(spec, sizes, budget=budget, need=need, per_layer=per_layer,
                            disk_candidates=disk_candidates))
    dmap = placement.check_budget(dmap, budget)
    print(f"{term.stamp()} {dmap.describe()}", flush=True)
    return dmap


def _memory_device_map(cfg, kv, build, sizes, per_layer, total, *, hash_layers=(), disk_candidates=None,
                       initial=None, evaluate=None, project=None):
    from .. import ops
    from ..capacity import memory_shortage
    from ..models import placement
    eligible, by = dict(sizes), {g: dict(v) for g, v in per_layer.items()}
    if cfg.get('model_type') == 'deepseek_v4':
        for group in ('shared', 'shared.gate_up', 'shared.down'):
            eligible[group], by[group] = 0, {}
        for group in ('experts', 'experts.gate_up', 'experts.down'):
            by[group] = {i: n for i, n in by.get(group, {}).items() if i not in hash_layers}
            eligible[group] = sum(by[group].values())
    empty = placement.DeviceMap(frozenset(), sizes, per_layer=per_layer, total_bytes=total)
    if initial is None or cfg.get('model_type') == 'deepseek_v4':
        _check_weight_capacity(total, kv, sum(eligible.values()))
    if evaluate is None:
        def evaluate(candidate):
            return dry_need(candidate, cfg, kv, 0)
    from ..memory_report import current
    report = current()
    if report is not None:
        report.max_host_offload = placement.max_host_bytes(empty, (eligible, by))
    if initial is None:
        print('[planner] planning KV cache and workspace', flush=True)
        needed = evaluate(lambda: build(empty, offload=None))
    else:
        needed = initial.need
    baseline = needed
    needed = max(needed, kv.get('minimum_host_savings', 0))
    if _host_reserve(kv):
        _check_host_plan(kv, 0)
    fixed = kv.get('fixed_weight_map')
    disk_floor = kv.get('minimum_disk_savings', 0)
    if needed <= 0 and not fixed and not disk_floor:
        return empty, None, (eligible, by)
    fixed_map = (placement.parse(fixed, sizes, per_layer=by if hash_layers else per_layer,
                                 disk_candidates=disk_candidates) if fixed else None)
    allow_host = kv.get('host_offload_allowed', False)
    disk_limit = kv.get('max_disk_bytes') or None
    reserve, target = 0, 0
    for _ in range(8):
        host_room = _offload_budget(kv)
        host_budget = max(0, host_room - reserve) if allow_host else 0
        planner = (placement.plan_moe if cfg.get('model_type') == 'deepseek_v4' or
                   (disk_limit and cfg.get('num_experts_per_tok')) else placement.plan)
        if fixed_map is not None:
            dmap = placement.check_budget(fixed_map, host_room)
        else:
            dmap = planner(eligible, host_budget, needed, by)
        dmap = dataclasses.replace(dmap, sizes=sizes, per_layer=per_layer, total_bytes=total)
        padding = 0
        def placed_build():
            nonlocal padding
            model = build(dmap, offload=None)
            if (layout := ops.drying()) is not None:
                padding = max(0, layout.mapped_host_bytes - dmap.host_bytes)
            return model
        if not dmap.host_bytes and (initial is not None or not allow_host and not fixed):
            remaining = baseline
        else:
            print('[planner] checking host weight placement', flush=True)
            if project is None:
                remaining = evaluate(placed_build)
            else:
                remaining, padding = project(dmap)
        if dmap.host_bytes:
            if fixed and dmap.host_bytes + padding > host_room:
                _check_host_plan(kv, dmap.host_bytes + padding)
            if not fixed and dmap.host_bytes + padding > host_room and padding > reserve:
                reserve = padding
                continue
        if project is not None and not disk_limit and not fixed:
            remaining = max(remaining, kv.get('minimum_host_savings', 0) - dmap.host_bytes)
        if remaining <= 0 and not disk_floor:
            return dmap, None, (eligible, by)
        host_help = not fixed and planner(eligible, sum(eligible.values()), needed, by).host_bytes > dmap.host_bytes
        # Alignment changes can leave a small deficit. Try a larger logical
        # target before switching tiers, but do not repeat an exhausted map.
        if (project is not None and not fixed and not disk_floor and allow_host
                and needed <= dmap.host_bytes < host_budget and dmap.host_bytes < sum(eligible.values())):
            needed = dmap.host_bytes + remaining
            continue
        if not disk_limit:
            if report is not None:
                report.shortfall(remaining)
            raise memory_shortage(remaining, host_help=host_help)
        if not cfg.get('num_experts_per_tok') and cfg.get('model_type') != 'deepseek_v4':
            raise SnowLLMError('this model has no routed experts to offload')
        target = max(target, remaining, disk_floor)
        try:
            with ops.dry_load():
                probe = build(dmap, offload=target)
                store = probe.moe_offload_plan
                stage, weights = store.host_staging_bytes, store.disk_weight_bytes
                saved = store.disk_saved_bytes
        except SnowLLMError as exc:
            raise SnowLLMError(f'{memory_shortage(remaining)}; {exc}') from exc
        if weights > disk_limit:
            raise SnowLLMError(f'--max-disk-offload permits {disk_limit} bytes of offloaded expert '
                               f'weights, but this layout needs {weights} bytes; '
                               f'{memory_shortage(remaining, host_help=host_help, disk_help=True)}')
        if not fixed and dmap.host_bytes + padding + stage > host_room and allow_host and padding + stage > reserve:
            reserve = padding + stage
            continue
        _check_host_plan(kv, dmap.host_bytes + padding, stage)
        if (kv.get('graphs') and 'disk_graph_bytes' not in kv
                and getattr(store, 'graph_native', False)):
            from .. import device_alloc
            from ..engine.startup import estimate_disk_offload_graph_bytes
            try:
                kv['disk_graph_bytes'] = estimate_disk_offload_graph_bytes(len(store.specs))
            except (st.OutOfMemoryError, device_alloc.SegmentError) as exc:
                device_alloc.check_optional_failure(exc)
                kv['disk_graph_bytes'] = 0
        del probe
        shortage = evaluate(lambda: build(dmap, offload=target))
        if shortage <= 0:
            return dmap, target, (eligible, by)
        # Expert slots are discrete. Advance beyond the savings of the current layout.
        target = max(target, saved) + shortage
    raise memory_shortage(max(needed, target))


def _check_host_plan(kv, weights, staging=0, *, transient=0):
    from .. import ops
    from ..capacity import check_host
    reserve = staging + max(transient, _host_reserve(kv))
    mapped = staging + max(transient, _host_reserve(kv, mapped=True))
    check_host(weights + reserve, ops.host_pinned_bytes(), minimum=reserve, pageable=reserve - mapped)


@dataclasses.dataclass
class _LoadPlan:
    weights: "WeightPlan"
    device: int
    total: int
    host: int
    mapped: int
    host_peak: int
    staging: int
    disk: int | None
    need: int = 0
    activation_layout: "ActivationLayout | None" = None
    runtime_bytes: int = 0
    workspace_bytes: int = 0
    unified: bool = False
    startup: "StartupLayout | None" = None
    fit_startup: "Callable | None" = None
    runtime_spec: "RuntimeBudget | None" = None
    device_ple: bool | None = None
    report_base: tuple | None = None
    runtime_options: dict = dataclasses.field(default_factory=dict)

    def project(self, dmap, kv, automatic):
        from .. import engine
        from ..memory_report import current
        weights, ledger = self.weights.trace.project(dmap, automatic, self.unified)
        plan = dataclasses.replace(self, weights=weights, device=ledger.device, host=ledger.pinned_host,
                                   mapped=ledger.mapped_host_bytes, host_peak=ledger.peak_host)
        if self.runtime_spec is None:
            return plan
        kv.update(self.runtime_options)
        plan.need, peak, load_room, room = self.runtime_spec.fit(
            engine.gpu_memory_snapshot(), kv, plan, weights.device, weights.peak_device,
            plan.host_peak, plan.host, prepare=self.fit_startup)
        if self.report_base is not None and (report := current()) is not None:
            base_device, base_host, values = self.report_base
            delta = weights.device - base_device
            report.values.update(values)
            report.values.update(weights=values['weights'] + delta, total=values['total'] + delta,
                                 host_weights=values['host_weights'] + ledger.host - base_host,
                                 room=room, load_room=load_room, load_peak=peak)
            self.runtime_spec.report(report, plan.startup)
            if not plan.need:
                report.suggestion = None
        return plan


def _plan_load(build, cfg, kv, automatic, *, measure=False):
    plan = _trace_load(build, cfg, kv, automatic, measure=measure)
    if plan.need and plan.device_ple:
        # Keep the requested KV capacity and weight placement before reserving an optional PLE table.
        plan = _trace_load(build, cfg, kv, automatic, measure=measure, device_ple=False)
    return plan


def _trace_load(build, cfg, kv, automatic, *, measure, device_ple=True):
    from .. import ops
    from .weight_pool import plan_weights
    unified = _plan_runtime(kv)
    with ops.dry_load() as dry:
        probe, weights = plan_weights(dry, build, automatic=automatic, unified=unified)
        store = getattr(probe, 'moe_offload_plan', None)
        if getattr(store, 'iq_cache', None) is not None:
            store.iq_cache.check_space()
        limit = (kv or {}).get('max_disk_bytes')
        if store is not None and limit is not None and store.disk_weight_bytes > limit:
            raise SnowLLMError(f'expert placement needs {store.disk_weight_bytes} bytes on disk, '
                               f'over --max-disk-offload {limit}')
        # Save weight totals before the runner adds its own meta tensors.
        plan = _LoadPlan(weights, dry.device, dry.device + dry.host, dry.pinned_host, dry.mapped_host_bytes,
                         dry.peak_host, getattr(store, 'host_staging_bytes', 0),
                         store.disk_saved_bytes if store is not None else None, unified=unified)
        if measure and (kv or {}).get('memory_auto'):
            _check_weight_capacity(plan.total, kv, sum(weights.movable_bytes.values()))
        if kv:
            from ..engine import carve_out_need
            if not device_ple:
                probe._device_ple_enabled = False
            plan.need = carve_out_need(probe, cfg, kv, 0, weights.device, load_peak=weights.peak_device,
                                       host_weights=dry.host, load_plan=plan)
            plan.activation_layout = getattr(probe, '_activation_layout', None)
            plan.runtime_options = {k: kv[k] for k in ('aux_host_peak', 'aux_mapped_peak', 'graph_estimate')
                                    if k in kv}
    return plan


def _load_placed(build, cfg, kv, dmap, device_map, *, host_offload=None, eligibility=None,
                 planned=None, disk_target=None):
    from ..host_alloc import enabled
    from ..models import placement
    from ..snow import storage
    from ..workspace import current_workspace
    memory_auto = bool((kv or {}).get('memory_auto'))
    automatic = _automatic_placement(kv, device_map, host_offload)
    if planned is None:
        planned = _plan_load(lambda: build(dmap), cfg, kv, automatic)
    if disk_target is not None:
        savings = dmap.total_bytes - dmap.host_bytes - planned.device
        if disk_target and savings < disk_target:
            raise SnowLLMError(f'disk placement saves {savings} bytes, requested {disk_target}')
        dmap = dataclasses.replace(dmap, disk_savings=savings)
    weights, activation_layout = planned.weights, planned.activation_layout
    workspace = startup = buffer = None
    if enabled() or kv or dmap.host_bytes or dmap.disk_savings:
        from .._platform import gpu_mem_info
        attempt = (kv or {}).get('_load_placement')
        if not memory_auto or kv.get('fixed_weight_map'):
            attempt = None
        host, mapped, host_peak, staging = planned.host, planned.mapped, planned.host_peak, planned.staging
        from ..memory_report import current
        report = current()
        if kv and (report is not None or (attempt is not None and automatic)):
            frozen = ('experts', 'experts.gate_up', 'experts.down') if planned.disk is not None else ()
            limit = placement.max_host_bytes(dmap, eligibility, frozen=frozen)
            if report is not None:
                report.max_host_offload = limit
        transient = host_peak - host
        _check_host_plan(kv, mapped, staging + host - mapped, transient=transient)
        if attempt is not None:
            # Preserve only the scalar plan if materializing the weights fails midway.
            attempt.disk = planned.disk or 0
            attempt.experts = bool(cfg.get('num_experts_per_tok'))
            if automatic and not attempt.disk:
                attempt.host = dmap.host_bytes
                attempt.max_host = limit
                remaining = _offload_budget(kv, transient=transient) - host - staging
                attempt.host_limit = attempt.host + max(0, remaining)
        # A cold vision cache packs weights before the model occupies its GPU buffer.
        if kv and (prepare := kv.get('_prepare_vision')) is not None:
            with st.core.device_storage(None):
                prepare()
        free, physical = gpu_mem_info(host_change=host_peak + staging)
        room = (free if enabled() else
                int(physical * float((kv or {}).get('util', 1.))) - (physical-free))
        peak = weights.peak_device
        if planned.startup is not None:
            from ..capacity import memory_shortage
            from ..engine.startup import reserve_startup
            if planned.need:
                raise memory_shortage(planned.need)
            startup = reserve_startup(planned.startup, room, host_change=host_peak + staging,
                                      util=float(kv.get('util', 1.)))
            layout = startup.layout
            if report is not None and layout is not planned.startup:
                report.startup_layout(layout, report.values['total'] - planned.startup.total)
            buffer = startup.region(0, layout.weights)
            shared = current_workspace()
            workspace = startup.weight_scratch(shared)
            print(f'[planner] before weight loading: model={layout.size} shared={shared.nbytes} '
                  f'packing={layout.packing} bytes reserved', flush=True)
            peak = layout.load_peak
            automatic = False
        elif planned.workspace_bytes:
            shared = current_workspace()
            if shared is not None and shared.nbytes >= planned.workspace_bytes:
                workspace = shared.buffer
                peak = weights.device
            elif weights.device + planned.workspace_bytes <= room:
                workspace = storage.buffer(planned.workspace_bytes)
                peak = weights.device + planned.workspace_bytes
                if activation_layout is not None and planned.workspace_bytes == activation_layout.arena_bytes:
                    activation_layout = dataclasses.replace(activation_layout, buffer=workspace)
        if peak > room:
            if memory_auto:
                from ..capacity import memory_shortage
                raise memory_shortage(peak-room)
            kind = '--host-alloc: loading' if enabled() else 'loading'
            raise SnowLLMError(f'{kind} needs {peak} bytes, but only {max(0, room)} bytes '
                               'remain within the memory budget')
    with (placement.capture_allocations() if automatic else contextlib.nullcontext(())) as allocations:
        with weights.materialize(workspace=workspace, buffer=buffer) as padding:
            if startup is not None and attempt is not None:
                # Replanning is cheap only until the checkpoint reader starts.
                attempt.weights_started = True
            model = build(dmap)
    del workspace
    if weights.storage_ids is not None:
        print(f'[planner] verified {sum(map(len, weights.storage_ids.values()))} weight allocations, '
              f'{dmap.host_bytes} logical host bytes, {planned.mapped} mapped bytes', flush=True)
    model._weight_padding = padding
    if planned.device_ple is not None and getattr(model, 'ple_table', None) is not None:
        model._device_ple_enabled = planned.device_ple
    model.device_map = dmap
    model._automatic_placement = automatic
    if startup is not None:
        model._startup_storage = startup
        model._startup_padding = startup.layout.padding
    if eligibility is not None:
        model._placement_eligibility = eligibility
    if automatic:
        model._initial_host_bytes = dmap.host_bytes
        model._placement_allocations = tuple(allocations)
        plan = getattr(model, 'moe_offload_plan', None)
        # Allocated I/O staging is already reflected in MemAvailable.
        _set_host_reserve(model, kv)
        if plan is not None:
            model._placement_frozen_groups = ('experts', 'experts.gate_up', 'experts.down')
        release_device_cache()
        budget = placement.host_budget(model)
        if planned.runtime_bytes:
            from .._platform import gpu_memory_snapshot
            from ..defaults import DEFAULT_GPU_UTIL
            memory = gpu_memory_snapshot()
            limit = int(memory.total * float(kv.get('util') or DEFAULT_GPU_UTIL))
            change = kv.get('aux_mapped_peak', 0) - kv.get('reader_bytes', 0)
            room = memory.allowance(limit, host_change=change)
            held = activation_layout.buffer.nbytes if activation_layout and activation_layout.buffer is not None else 0
            placement.ensure_room(model, planned.runtime_bytes - held - room, budget=budget)
    if activation_layout is not None:
        model._activation_layout = activation_layout
    return model


def load_gguf(root: pathlib.Path, layers: range | None = None, mtp: bool = True,
              vision: bool = True, device_map: str = "",
              kv: dict | None = None, moe_cache_experts: int = 0,
              moe_cache_mode: str = 'all', disk_offload: int | str | None = None,
              host_offload: int | str | None = None, vision_head: str | None = None,
              vision_placement: str = "auto", mtp_head_shortlist: bool = False,
              mtp_head: str | None = None, mtp_head_shortlist_quant: str | None = None) -> "TargetModel":
    from ..host_alloc import enabled
    host_offload, disk_offload = placement_options(host_alloc=enabled(), device_map=device_map,
        host_offload=host_offload, disk_offload=disk_offload,
        offload_ratio=(kv or {}).get('offload_ratio'), max_disk_bytes=(kv or {}).get('max_disk_bytes'),
        moe_cache_experts=moe_cache_experts, moe_cache_mode=moe_cache_mode)
    from .gguf import model_dir
    from .gguf.names import config, vision_config
    from .gguf.source import (
        GGUFReader,
        GGUFWeightSource,
        find_gguf,
        find_mmproj,
        find_mtp_gguf,
        vision_state,
    )
    from .gguf.tokenizer import image_token_id

    directory = model_dir(root)
    side = find_mtp_gguf(directory, mtp_head) if mtp else None
    tower = find_mmproj(directory, vision_head) if vision else None
    with (
        GGUFReader(find_gguf(root)) as rd,
        GGUFReader(side) if side else contextlib.nullcontext() as mtp_rd,
        GGUFReader(tower) if tower else contextlib.nullcontext() as vrd,
    ):
        raw = config(rd.gguf)
        cfg = raw.get("text_config", raw)
        device_map, kv, moe_cache_experts = _resolve_weight_map(
            device_map, cfg, kv, moe_cache_experts, disk_offload, host_offload)
        mod, load_weights = models.resolve(raw["architectures"])
        cache_policy = models.expert_cache_policy(mod, cfg, kv)
        if mtp_head_shortlist_quant not in (None, "q4", "q2") or (mtp_head_shortlist_quant and not mtp_head_shortlist):
            raise SnowLLMError("invalid MTP head shortlist configuration")
        shortlist_args = {}
        if mtp_head_shortlist:
            q2 = mtp_head_shortlist_quant == "q2"
            capability = "supports_mtp_head_q2" if q2 else "supports_mtp_head_shortlist"
            if not mtp or not getattr(mod, capability, False):
                mode = "Q2" if q2 else "Q4"
                raise SnowLLMError(f"{mode} head shortlisting requires a compatible GGUF model with native MTP")
            shortlist_args["mtp_head_shortlist"] = True
            if q2:
                shortlist_args["mtp_head_shortlist_quant"] = "q2"
        mod.validate_config(cfg)
        engram = None
        if cfg.get('engram_layer_ids'):
            from ..models.deepseek_v4.engram import EngramWorkspace, Tables
            engram = Tables(rd.gguf)
            decode = 1 + (kv or {}).get('num_spec', 0) if (kv or {}).get('draft_geo') else 1
            engram.workspace = EngramWorkspace(engram.tables, _batch_limit(kv), decode)
        if kv:
            staging = sum(r._io_bytes for r in (rd, mtp_rd, vrd) if r is not None)
            kv = _with_activation_layouts(kv, reader_bytes=staging,
                                          engram_bytes=engram.workspace.nbytes if engram else 0)
        want = layers if layers is not None else range(cfg["num_hidden_layers"])
        unspecified = object()
        from .gguf.sequential import WeightReads
        from .. import ops
        reads = WeightReads()
        vision_budgets = {}
        from ..models.vision_layers import RESIDENT_VISION
        def visual(weights):
            if rd.gguf.arch == "gemma4":
                from ..models.gemma4.vision import Gemma4Vision
                return Gemma4Vision(vrd, weights, (kv or {}).get("max_images", 4), vision_budgets)
            if raw.get("model_type") == "inkling2_loop":
                from ..models.inkling2.vision import InklingVision
                return InklingVision(vrd, vc, weights)
            if raw.get("model_type") == "minicpmv4_7":
                from ..models.minicpmv.vision import MiniCPMVision
                return MiniCPMVision.from_gguf(vrd, weights)
            from ..models.vision import VisionModel
            return VisionModel.from_hf_state(vision_state(vrd), vc, weights=weights)

        vision_cache = tower_cache = vc = None
        vision_cls = None
        if vrd is not None:
            if raw.get('model_type') == 'glm5_next':
                from ..models.glm5_next.vision import Glm5NextVision
                vision_cls = Glm5NextVision
            elif rd.gguf.arch == 'deepseek41':
                from ..models.deepseek_v4.vision import DeepSeekV41ClipVision
                vision_cls = DeepSeekV41ClipVision
            elif rd.gguf.get('{arch}.variant') == 'v41_flash':
                from ..models.deepseek_v4.vision import DeepSeekV41Vision
                vision_cls = DeepSeekV41Vision
            if vision_cls is not None:
                if vision_placement != 'gpu':
                    from .vision_cache import VisionWeightCache
                    vision_cache = VisionWeightCache(vrd.gguf, vision_cls)
            else:
                from .gguf import minicpmv
                if rd.gguf.arch == 'gemma4':
                    if vrd.gguf.get('clip.vision.projector_type') != 'gemma4v':
                        raise SnowLLMError('Gemma 4 requires a gemma4v vision projector')
                else:
                    vc = (minicpmv.vision_config if raw.get('model_type') == 'minicpmv4_7'
                          else vision_config)(vrd.gguf)
                if vision_placement != 'gpu':
                    from .vision_cache import TowerWeightCache
                    tower_cache = TowerWeightCache(vrd.gguf.parts, raw.get('model_type'), visual)

        def prepare_vision():
            if vision_cache is not None:
                vision_cache.prepare(vrd)
            if tower_cache is not None:
                tower_cache.prepare()

        if kv and (vision_cache is not None or tower_cache is not None):
            kv['_prepare_vision'] = prepare_vision

        def build(dmap=None, **options):
            if not kv and ops.drying() is None:
                with st.core.device_storage(None):
                    prepare_vision()
            if enabled() or disk_offload or moe_cache_experts or (dmap and dmap.host_bytes):
                return materialize(dmap, **options)
            with reads.loading(ops.drying() is not None):
                return materialize(dmap, **options)

        def materialize(dmap: "DeviceMap | None" = None, *, cache_experts=moe_cache_experts,
                  cache_mode=moe_cache_mode, offload=unspecified) -> "TargetModel":
            offload = disk_offload if offload is unspecified else offload
            reads_raw = getattr(mod, "load_gguf_weights", None)
            if reads_raw is not None:
                extra = (dict(moe_cache_experts=cache_experts, moe_cache_mode=cache_mode,
                              disk_offload=offload) if cache_experts or offload else {})
                if getattr((kv or {}).get("draft_geo"), "inkling", False) and (kv or {}).get("dflash_adaptive") and cfg.get("model_type") == "inkling2_loop":
                    extra["fast_draft"] = True
                if cfg.get("model_type") == "gemma4":
                    extra["mtp_rd"] = mtp_rd
                if cache_policy is not None and (cache_experts or offload):
                    extra["cache_policy"] = cache_policy
                extra.update(shortlist_args)
                if engram is not None:
                    extra["engram"] = engram
                m = reads_raw(rd, cfg, want, device_map=dmap, mtp=mtp, **extra)
            else:
                m = load_weights(GGUFWeightSource(rd, cfg, mtp_rd), cfg, want, False, mtp,
                                 device_map=dmap, **shortlist_args)
            m.vision_config = None
            m.visual = None
            m.multimodal_config = raw
            m.image_token_id = image_token_id(rd.gguf)
            if vrd is not None:
                if vision_cls is not None:
                    if m.image_token_id is None:
                        raise SnowLLMError("the main GGUF tokenizer is missing its image marker")
                    options = {"main": rd} if rd.gguf.arch == "deepseek41" else {}
                    vision_cls.attach(m, vrd, weights=vision_cache, budgets=vision_budgets, **options,
                                      max_images=(kv or {}).get("max_images", 4))
                else:
                    m.vision_config = vc
                    m.visual = tower_cache.tower() if tower_cache else visual(RESIDENT_VISION)
            return m

        from ..models import placement
        legacy = getattr(mod, "use_legacy_expert_cache", None)
        if legacy is None or not legacy(rd, cfg, moe_cache_experts):
            def resident(dmap):
                return build(dmap, cache_experts=0, offload=None)
            model = _place_model(resident, cfg, kv, device_map, host_offload, moe_cache_experts,
                                 moe_cache_mode, disk_offload, cache_policy=cache_policy)
        else:
            memory_auto = bool((kv or {}).get('memory_auto'))
            eligibility = None
            if memory_auto:
                total, sizes, by = placement.measure_weights(lambda dm: build(dm, offload=None))
                hashed = tuple(i for i in range(cfg['num_hidden_layers']) if
                               i < int(cfg.get('num_hash_layers', 0)) or
                               f'blk.{i}.ffn_gate_tid2eid.weight' in rd.gguf)
                dmap, disk_offload, eligibility = _memory_device_map(
                    cfg, kv, build, sizes, by, total, hash_layers=hashed, disk_candidates=set(want) - set(hashed))
            else:
                total, sizes, by = placement.measure_weights(
                    (lambda dm: build(dm, cache_experts=1, cache_mode='all', offload=None))
                    if moe_cache_experts or disk_offload else build)
            moe_plan = None
            if moe_cache_experts or disk_offload:
                with ops.dry_load():
                    probe = build()
                    moe_plan = probe.moe_offload_plan
                del probe
            if not memory_auto:
                dmap = _device_map(device_map, cfg, kv, build, sizes, by, total_bytes=total,
                                   disk_candidates=moe_plan.specs if moe_plan is not None else None,
                                   host_offload=host_offload)
            dmap = (placement.DeviceMap(frozenset(), sizes, per_layer=by, total_bytes=total)
                    if dmap is None else dataclasses.replace(dmap, total_bytes=total))
            if moe_plan is not None:
                if device_map not in ('', 'auto', 'all', 'off', 'none', 'device') and any(
                        group in dmap.host for group in ('shared', 'shared.gate_up', 'shared.down')):
                    raise SnowLLMError('shared experts must stay on GPU while MoE offload is enabled')
                with ops.dry_load() as planned:
                    probe = build(dmap)
                    stage = probe.moe_offload_plan.host_staging_bytes
                    planned_device = planned.device
                del probe
                budget = max(0, _offload_budget(kv) - stage)
                if dmap.host_bytes > budget:
                    if device_map in ('auto', 'all') or host_offload is not None:
                        dmap = _device_map(device_map, cfg, kv, build, sizes, by, total_bytes=total,
                                           disk_candidates=moe_plan.specs, host_reserve=moe_plan.host_staging_bytes,
                                           host_offload=host_offload)
                        dmap = dataclasses.replace(dmap, total_bytes=total)
                        with ops.dry_load() as planned:
                            probe = build(dmap)
                            planned_device = planned.device
                        del probe
                    else:
                        placement.check_budget(dmap, budget)
                dmap = dataclasses.replace(dmap, disk_savings=total - dmap.host_bytes - planned_device)
            model = _load_placed(build, cfg, kv, dmap, device_map,
                                 host_offload=host_offload, eligibility=eligibility)
    if engram is not None:
        engram.workspace.allocate()
    if kv:
        _set_host_reserve(model, kv, loaded=True)
    release_device_cache()
    return model
