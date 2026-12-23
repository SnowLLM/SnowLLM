# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

import os
import pathlib
import sys
from typing import TYPE_CHECKING

from .. import term
from ..common import COMMAND, SnowLLMError
from ..limits import MemoryBudget, placement_options
from .download import human
from .model_recipes import version

if TYPE_CHECKING:
    from . import recipes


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
        replaced.update(('mtp_head', 'mtp_head_shortlist'))
    if disable_mtp or 'mtp_head_shortlist' in options:
        replaced.add('mtp_head_shortlist_quant')
    if 'mtp_head' in options:
        replaced.add('dflash')
    if defaults.get('mtp_adaptive') and (disable_mtp or options.get('mtp_adaptive') is False):
        replaced.update(('mtp_adaptive', 'mtp_prompt_lookup', 'mtp_tool_draft'))
    return replaced


def overridden_defaults(defaults, options):
    replaced = options.keys() | _placement_overrides(options) | _draft_overrides(defaults, options)
    return defaults.keys() & replaced


def validate_placement(defaults):
    budget_keys = ('max_gpu_mem_util', 'max_gpu_mem_gib', 'max_host_mem_util',
                   'max_host_mem_gib', 'max_disk_mem_gib')
    placement_keys = ('host_alloc', 'device_map', 'host_offload', 'offload_ratio',
                      'moe_cache_experts', 'moe_cache_mode')
    budget = MemoryBudget(**{key: defaults[key] for key in budget_keys if key in defaults})
    options = {key: defaults[key] for key in placement_keys if key in defaults}
    host_offload, _ = placement_options(max_disk_bytes=budget.disk_limit(), complete=False, **options)
    if host_offload is not None:
        defaults['host_offload'] = host_offload


def fetched_bytes(recipe: recipes.Recipe, dest: pathlib.Path) -> int:
    from . import recipes
    return sum(p.stat().st_size for p in recipes._on_disk_files(dest, recipe)
               if any(recipes._wanted(p.relative_to(dest).as_posix(), s) for s in recipe.sources))


def shortfall(recipe: recipes.Recipe, dest: pathlib.Path) -> int:
    from . import recipes
    if not recipes.unfetched(recipe, dest):
        return 0
    return max(0, recipe.bytes - fetched_bytes(recipe, dest))


def checkpoint(name: str) -> pathlib.Path:
    return locate(name)[0]


def preset_inference(preset, variant, draft):
    values = preset.get('inference', {})
    if variant == preset.get('variant') and draft == preset.get('draft', preset.get('spec')):
        return values
    return {k: v for k, v in values.items() if k not in ('mtp_head_shortlist', 'mtp_head_shortlist_quant')}


def _with_preset(recipe: recipes.Recipe, preset, book) -> recipes.Recipe:
    from .recipes import Recipe
    raw = recipe.raw
    if preset is False:
        if 'base_defaults' not in raw:
            raise SnowLLMError(f"{recipe.id} has no separate variant and draft defaults")
        return Recipe({**raw, 'defaults': raw['base_defaults']}, bundle=recipe.bundle)

    base = next((r for r in book if r.raw.get('model_id') == raw.get('model_id')
                 and r.raw.get('preset') == preset), None)
    if base is None or 'inference' not in base.raw or 'base_defaults' not in raw:
        raise SnowLLMError(f"cannot apply preset {preset!r} to {recipe.id}")
    draft = base.raw['draft_params'] if base.spec == recipe.spec else {}
    inference = preset_inference(base.raw, raw.get('variant'), recipe.spec)
    defaults = raw['base_defaults'] | draft | inference
    for key in base.raw.get('engine_defaults', []):
        defaults.pop(key, None)
    minimum = max(recipe.requires, base.requires, key=version)
    return Recipe({**raw, 'defaults': defaults, 'requires': minimum}, bundle=recipe.bundle)


def locate(name: str, *, bundle: bool = False, memory_gib=None, preset=None,
           directory: pathlib.Path | None = None) -> tuple[pathlib.Path, recipes.Recipe | None]:
    from . import recipes
    from ..checkpoint.gguf.files import is_gguf_file

    local = name.startswith("local/")
    if local and (bundle or directory is not None):
        raise SnowLLMError("local recipes cannot use --bundle or --dir")
    prefixed = name.startswith("b/")
    if prefixed:
        bundle = True
        name = name[2:]
    here = pathlib.Path(name).expanduser()
    if directory is None and not prefixed and not local:
        if here.is_dir() or (is_gguf_file(here) and here.is_file()):
            if preset is not None:
                raise SnowLLMError("preset selection requires a model recipe")
            return here, None
    if not local and (os.sep in name or name.startswith("~")):
        raise SnowLLMError(f"no checkpoint directory or GGUF file at {here}")

    if local:
        from .local_recipes import Store
        book = Store().book(name)
    elif directory is None:
        book = recipes.catalogue(bundle=bundle)
    else:
        directory = directory.expanduser().resolve()
        book = recipes._installed_profiles(directory, bundle=bundle)
        if not book:
            raise SnowLLMError(f"no installed recipe receipt in {directory}")
    recipe = recipes.find(name, book, memory_gib=memory_gib)
    if preset is not None:
        recipe = _with_preset(recipe, preset, book)
    if not recipe.servable:
        raise SnowLLMError(recipes.why(recipe))
    if directory is not None:
        if not all(recipes._matches_file(directory, entry) for entry in recipe.files):
            raise SnowLLMError(f"{directory} is an incomplete copy of {recipe.id}")
        return directory, recipe
    if local:
        from .local_recipes import bind_resources, local_error
        if error := local_error(recipe):
            raise SnowLLMError(error)
        if recipe.local_path and not recipe.sources:
            return recipe.local_path, recipe
    roots = recipes.models_roots()
    root = roots[0]
    dest = recipes.installed(recipe, roots)
    if recipe.runtime == 'mineru':
        dest = dest or recipe.path(root)
        if not recipes.complete(recipe, dest):
            dest = recipe.path(root)
            recipes.pull(recipe, dest)
        return dest, recipe
    if dest is not None:
        if recipe.local_path:
            return recipe.local_path, bind_resources(recipe, dest)
        if recipes.unfetched(recipe, dest):
            short = max(0, recipe.bytes - fetched_bytes(recipe, dest))
            size = f" and is {human(short)} short" if short else ""
            print(f"{term.stamp()} {dest} is an incomplete copy of {recipe.id}{size}; "
                  f"`{COMMAND} pull {recipe.ref}` fetches the rest", file=sys.stderr)
        return dest, recipe
    dest = recipe.path(root)
    raise SnowLLMError(f"{recipe.id} is not in {dest}. "
                       f"Run `{COMMAND} pull {recipe.ref}` to download it.")
