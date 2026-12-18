# SPDX-License-Identifier: Apache-2.0
import re
import sys
from pathlib import Path

from ..errors import SnowLLMError


_PLACEMENT_ALTERNATIVES = (
    {'max_gpu_mem_util', 'max_gpu_mem_gib'},
    {'max_host_mem_util', 'max_host_mem_gib'},
    {'host_offload', 'offload_ratio'},
    {'host_offload', 'device_map'},
)
_OFFLOAD_FIELDS = {'device_map', 'host_offload', 'offload_ratio', 'moe_cache_experts', 'moe_cache_mode', 'max_disk_mem_gib'}


def _placement_overrides(options):
    from ..weight_map import WeightMap
    replaced = set()
    for fields in _PLACEMENT_ALTERNATIVES:
        if fields.intersection(options):
            replaced.update(fields)
    if options.get('host_alloc'):
        replaced.update(_OFFLOAD_FIELDS)
    if _OFFLOAD_FIELDS.intersection(options):
        replaced.add('host_alloc')
    # A disk budget replaces a fixed cache size, but an explicit size can use an inherited budget.
    if 'max_disk_mem_gib' in options:
        replaced.add('moe_cache_experts')
    if 'device_map' in options and (placement := WeightMap.parse(options['device_map'])):
        replaced.add('offload_ratio')
        if not placement.disk_experts:
            replaced.update(('moe_cache_experts', 'moe_cache_mode'))
    return replaced


def _draft_overrides(defaults, options):
    replaced = set()
    disable_mtp = options.get('num_spec') == 0 or 'dflash' in options
    if disable_mtp:
        replaced.add('mtp_head_shortlist')
    if defaults.get('mtp_adaptive') and (disable_mtp or options.get('mtp_adaptive') is False):
        replaced.update(('mtp_adaptive', 'mtp_prompt_lookup', 'mtp_tool_draft'))
    return replaced


def overridden_defaults(defaults, options):
    replaced = options.keys() | _placement_overrides(options) | _draft_overrides(defaults, options)
    return defaults.keys() & replaced


def version(v: str) -> tuple[tuple[int, ...], bool, int]:
    release, dev, serial = v.partition(".dev")
    parts = tuple(int(n) for n in re.findall(r"\d+", release)[:3])
    return (parts + (0, 0, 0))[:3], not dev, int(serial) if serial.isdecimal() else 0


def system_memory_gib():
    from .._platform import WINDOWS, host_total
    if WINDOWS:
        import ctypes
        kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
            return kib.value / (1 << 20)
    else:
        try:
            data = Path('/run/udev/data/+dmi:id').read_text()
            sizes = re.findall(r'^E:MEMORY_DEVICE_\d+_SIZE=(\d+)$', data, re.M)
            total = sum(map(int, sizes))
            if total:
                return total / (1 << 30)
        except OSError:
            pass
    return round(host_total() / (1 << 30))


def validate_parameter(name, value, rule):
    if 'values' in rule:
        valid = any(type(value) is type(v) and value == v for v in rule['values'])
    else:
        valid = (rule['type'] == 'integer' and type(value) is int and rule['min'] <= value <= rule['max'])
    if not valid:
        raise SnowLLMError(f"{name}={value!r} is outside the recipe range {rule}")


def draft_specs(model):
    specs = model['specs'].copy()
    for name, spec in specs.items():
        if 'checkpoint' in spec:
            checkpoint = spec['checkpoint']
            subdir = model['sources'][checkpoint].get('subdir')
            sources = list(dict.fromkeys([*spec.get('sources', []), checkpoint]))
            defaults = {**spec.get('defaults', {}), 'dflash': f'@model/{subdir}' if subdir else '@model'}
            specs[name] = {**spec, 'sources': sources, 'defaults': defaults}
    return specs


def variant_specs(specs, variant):
    shared = [name for name, spec in specs.items()
              if name == 'none' or (spec.get('sources') and not spec.get('include')
                                    and spec.get('defaults', {}).get('dflash'))]
    local = variant.get('specs', [])
    excluded = variant.get('exclude_specs', [])
    unknown = (set(local) | set(excluded)) - specs.keys()
    if unknown:
        raise ValueError(f"unknown draft methods: {sorted(unknown)}")
    return [name for name in dict.fromkeys([*local, *shared]) if name not in excluded]


def draft_methods(model):
    specs = draft_specs(model)
    # Flattened v3 catalogues can specify a different draft definition for each precision.
    return {name: v['drafts'] if 'drafts' in v else {k: specs[k] for k in variant_specs(specs, v)}
            for name, v in model['variants'].items()}


def expand(model):
    presets, variants = model['presets'], model['variants']
    methods = draft_methods(model)
    rule = model['recommended']
    if rule['mode'] == 'fixed':
        candidates, tiers = [rule['preset']], {}
    elif rule['mode'] == 'by_memory':
        candidates, tiers = rule['candidates'], rule['min_system_gib']
        if set(candidates) != set(tiers):
            raise ValueError('each memory candidate needs a system RAM tier')
    else:
        raise ValueError(f"unknown recommendation mode {rule['mode']}")
    if not candidates or not set(candidates) <= presets.keys() or len(set(candidates)) != len(candidates):
        raise ValueError('invalid recommended presets')

    def resolve(key, variant, draft, preset, alias):
        if draft not in methods[variant]:
            raise ValueError(f"{variant} does not support {draft}")
        v, s = variants[variant], methods[variant][draft]
        raw = {k: model[k] for k in ('model', 'type', 'family', 'serve_as', 'runtime') if k in model}
        raw['sources'] = [model['sources'][n] for n in v.get('sources', []) + s.get('sources', [])]
        if 'local_files' in v:
            raw.update(repo='TBD', include=v['local_files'])
        else:
            draft_files = s.get('include', [])
            if draft_files and 'draft_source' in v:
                raw['sources'].append({**model['sources'][v['draft_source']], 'include': draft_files})
                draft_files = []
            raw.update(model['sources'][v['source']], revision=v['revision'],
                       include=v['include'] + draft_files, exclude=v.get('exclude', []))
        base = model.get('defaults', {}) | v.get('defaults', {}) | s.get('defaults', {})
        for name in v.get('engine_defaults', []):
            base.pop(name, None)
        defaults = base | preset.get('draft_params', {}) | preset.get('inference', {}) | alias.get('defaults', {})
        if not alias:
            raw['base_defaults'] = {k: value for k, value in base.items() if value is not None}
            if 'spec_label' in s:
                raw['spec_label'] = s['spec_label']
        raw.update(id=key, precision=v['precision'], dir=alias.get('dir', v['dir']),
                   modalities=v['modalities'], spec=alias.get('spec_label', draft), bytes=v.get('download_bytes', {}).get(draft, 0),
                   defaults={k: value for k, value in defaults.items() if value is not None})
        if 'expert_cache_bytes' in v:
            capacity = v['expert_cache_bytes']
            if type(capacity) is not int or capacity <= 0:
                raise ValueError(f"{variant} requires a positive expert cache size in bytes")
            raw['expert_cache_bytes'] = capacity
        for source in (s, preset):
            raw.update({k: source[k] for k in ('summary', 'note') if k in source})
        raw.update({k: alias[k] for k in ('priority', 'status') if k in alias})
        requirements = [str(source['requires']) for source in (model, v, s, preset, alias) if 'requires' in source]
        if requirements:
            raw['requires'] = max(requirements, key=version)
        heads = model.get('vision_heads', {}).get(v.get('source'))
        if heads:
            for key, head in heads.items():
                if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', key) or key.casefold() == 'none'
                        or not re.fullmatch(r'(?:mmproj-[\w.-]+|[\w.-]+\.vision)\.gguf', head['file']) or head['bytes'] <= 0):
                    raise ValueError(f"{variant} has an invalid vision head {key!r}")
            selected = [key for key, head in heads.items() if head['file'] in raw['include']]
            if 'default_vision_head' in v:
                default = v['default_vision_head']
                if default != 'none' and default not in selected:
                    raise ValueError(f"{variant} must download its default vision head {default!r}")
                selected = [] if default == 'none' else [default]
            if len(selected) != int('image' in v['modalities']):
                raise ValueError(f"{variant} must include its declared default vision head")
            raw['vision_head'] = selected[0] if selected else 'none'
            raw['vision_file'] = heads[selected[0]]['file'] if selected else 'none'
            raw['vision_heads'] = heads
        return raw

    for name, preset in presets.items():
        draft = preset['draft']
        row = resolve(model['id'] + ':' + name, preset['variant'], draft, preset, {})
        parameters = methods[preset['variant']][draft].get('parameters', {})
        for k, v in preset['draft_params'].items():
            validate_parameter(k, v, parameters[k])
        row.update(model_id=model['id'], variant=preset['variant'], preset=name, parameters=parameters,
                   inference=preset['inference'], draft_params=preset['draft_params'])
        if name in candidates:
            tier = tiers.get(name, 0)
            row.update(recommend_order=candidates.index(name), min_system_gib=tier)
        yield row
    covered = {(p['variant'], p['draft']) for p in presets.values()}
    for variant, choices in methods.items():
        for draft in choices:
            if (variant, draft) in covered:
                continue
            key = f"{model['id']}:{variant}:{draft}"
            row = resolve(key, variant, draft, {}, {})
            row.update(model_id=model['id'], variant=variant, parameters=choices[draft].get('parameters', {}))
            yield row
    for key, alias in model.get('legacy_ids', {}).items():
        preset = presets[alias['preset']] if 'preset' in alias else {}
        variant = preset.get('variant', alias.get('variant'))
        row = resolve(key, variant, preset.get('draft', alias.get('spec')), preset, alias)
        if model['id'] == 'qwen3.8-flash-next' and variant.endswith('-pre-ud3.1'):
            row['compatibility_version'] = 'UD3'
        yield row


def recommended(name, candidates, memory_gib=None):
    ordered = sorted((r for r in candidates if 'recommend_order' in r.raw),
                     key=lambda r: r.raw['recommend_order'])
    for r in ordered:
        tier = r.raw['min_system_gib']
        if isinstance(tier, dict):
            tier = tier.get(sys.platform, tier['default'])
        if not tier:
            return r
        if memory_gib is None:
            memory_gib = system_memory_gib()
        if memory_gib >= tier:
            return r
    raise SnowLLMError(f"No recommended {name} preset for {memory_gib:g} GiB system RAM. "
                       f"Select a preset explicitly using {name}:PRESET.")
