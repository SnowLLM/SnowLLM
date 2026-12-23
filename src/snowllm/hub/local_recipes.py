# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile

from ..config import default_config_path, recipes_source
from ..errors import SnowLLMError
from . import recipes
from .model_recipes import expand
from .serving import overridden_defaults, preset_inference

PART = r'[A-Za-z0-9][A-Za-z0-9_.-]*'


def identifier(value, *, preset=False):
    pattern = PART + (rf'(?::{PART})?' if preset else '')
    if not isinstance(value, str) or not re.fullmatch(pattern, value) or len(value) > 128:
        raise SnowLLMError(f"invalid {'preset' if preset else 'recipe'} ID {value!r}")
    return value


def empty_model(name, path=None, title=''):
    variants = {}
    if path is not None:
        variants['local'] = dict(precision='Local', dir=name, modalities=['text'],
                                 local_files=['*'], local_path=path, specs=['auto'])
    return dict(schema=3, id=name, model=title or name, sources={}, variants=variants,
                specs={'auto': {}}, presets={})


def blank(name, path='', title=''):
    model = empty_model(name, path, title)
    model['presets']['default'] = dict(variant='local', draft='auto', draft_params={}, inference={})
    model['recommended'] = dict(mode='fixed', preset='default')
    return model


def _absolute(value):
    if not isinstance(value, str) or '\x00' in value or not Path(value).expanduser().is_absolute():
        raise ValueError('use an absolute checkpoint path')
    return str(Path(value).expanduser())


def _resources(raw, variant):
    # Keep the pinned HF plan in the editable model and resolve overrides per preset.
    method = variant.get('drafts', {}).get(raw['spec'], {})
    sizes = variant.get('download_bytes', {})
    base = sizes.get('auto', sizes.get('none', 0))
    if 'local_path' in method:
        option = 'mtp_head' if 'mtp_head' in method['defaults'] else 'dflash'
        path = _absolute(method['local_path'])
        raw['base_defaults'][option] = path
        raw['defaults'][option] = path
        raw['sources'] = raw['sources'][:len(variant.get('sources', []))]
        raw['include'] = variant.get('include', [])
        raw['bytes'] = base
    if heads := raw.get('vision_heads'):
        raw['vision_heads'] = {key: dict(head, repo=head.get('repo', raw['repo']),
                                         revision=head.get('revision', raw.get('revision', 'main')))
                               for key, head in heads.items()}
        for head in raw['vision_heads'].values():
            if 'local_path' in head:
                head['local_path'] = _absolute(head['local_path'])
    if 'local_path' not in variant:
        return
    if 'local_path' not in method:
        if method.get('include') and 'draft_source' not in variant and 'local_files' not in variant:
            raw['sources'].append(dict(repo=raw['repo'], revision=raw['revision'], include=method['include']))
        if method.get('include') or method.get('sources'):
            raw['managed_draft'] = True
    # A managed download must never target the user's checkpoint directory.
    key = hashlib.sha256(f"{raw['model_id']}:{raw['variant']}".encode()).hexdigest()[:16]
    raw.update(local_path=_absolute(variant['local_path']), repo='TBD', include=[],
               bytes=max(0, raw['bytes'] - base) if raw['sources'] else 0, dir='aux-' + key)


def bind_resources(recipe, directory):
    raw = recipe.raw
    defaults = dict(recipe.defaults)
    vision = raw.get('vision_file')
    if raw.get('managed_draft'):
        for key in ('dflash', 'mtp_head'):
            if defaults.get(key, '').startswith('@model/'):
                defaults[key] = str(directory / defaults[key].removeprefix('@model/'))
    if vision and vision.startswith('vision/') and raw.get('vision_head') not in (None, 'none'):
        vision = str(directory / vision)
    return recipes.Recipe({**raw, 'defaults': defaults, 'vision_file': vision})


def local_error(recipe):
    return checkpoint_error(recipe.local_path, recipe)


def checkpoint_error(path, recipe=None):
    from ..checkpoint import has_safetensors
    from ..checkpoint.gguf import model_dir, split_parts
    from ..checkpoint.gguf.files import find_gguf
    try:
        if path is not None:
            if not path.exists():
                return f"missing checkpoint: {path}"
            if not has_safetensors(path):
                split_parts(find_gguf(path))
        if recipe:
            for key in ('dflash', 'mtp_head', 'vision_file'):
                value = (recipe.raw if key == 'vision_file' else recipe.defaults).get(key)
                if not value or value == 'none':
                    continue
                target = Path(value.removeprefix('@model/')).expanduser()
                if not target.is_absolute():
                    managed = (recipe.raw.get('vision_head') not in (None, 'none') and value.startswith('vision/')
                               if key == 'vision_file' else recipe.raw.get('managed_draft'))
                    if path is None or managed:
                        continue
                    target = model_dir(path) if value == '@model' else model_dir(path) / target
                if not target.exists():
                    return f"missing auxiliary weights: {target}"
                if target.is_file():
                    split_parts(find_gguf(target))
                elif key != 'dflash' or not has_safetensors(target):
                    return f"invalid auxiliary weights: {target}"
    except (SnowLLMError, OSError, ValueError, RuntimeError) as exc:
        return str(exc)


def _validate_options(values):
    for key, value in values.items():
        if key not in recipes.SETTABLE:
            raise SnowLLMError(f"unknown load setting {key!r}")
        if key == 'mtp_head_shortlist_quant':
            valid = value in ('q4', 'q2')
        elif key in ('device_map', 'dflash', 'mtp_head', 'kv_cache_dtype', 'moe_cache_mode', 'vision_placement'):
            valid = isinstance(value, str)
        elif key in ('mtp_adaptive', 'mtp_head_shortlist', 'mtp_prompt_lookup', 'mtp_tool_draft',
                     'dflash_adaptive', 'dspark_adaptive', 'host_alloc', 'enforce_eager'):
            valid = type(value) is bool
        elif key.endswith(('_util', '_gib', '_ratio')) or key == 'dflash_p_min':
            valid = type(value) in (float, int) and math.isfinite(value) and value >= 0
        else:
            valid = type(value) is int and value >= 0
        if not valid:
            raise SnowLLMError(f"invalid {key}={value!r}")
    for key, choices in [('kv_cache_dtype', ('auto', 'bf16', 'int8', 'nvfp4')),
                         ('vision_placement', ('auto', 'disk', 'gpu')), ('moe_cache_mode', ('all', 'down', 'auto'))]:
        if key in values and values[key] not in choices:
            raise SnowLLMError(f"invalid {key}={values[key]!r}")
    if (not 1 <= values.get('max_num_seqs', 1) <= 256 or not values.get('max_model_len', 1)
            or not values.get('max_num_batched_tokens', 1) or values.get('dflash_p_min', 0) > 1):
        raise SnowLLMError("invalid context, concurrency, prefill chunk or draft threshold")


def entries(model):
    try:
        name = identifier(model['id'])
        if model['schema'] != 3 or not isinstance(model['model'], str) or not model['model'].strip():
            raise ValueError('expected a v3 model with a display name')
        if not model.get('presets'):
            raise ValueError('create at least one preset before saving the recipe')
        if model.get('legacy_ids'):
            raise ValueError('local recipes do not provide legacy aliases')
        for key in ('family', 'type', 'serve_as'):
            if not isinstance(model.get(key, ''), str):
                raise ValueError(f'expected text for {key}')
        for source in model['sources'].values():
            if set(source) - {'repo', 'revision', 'include', 'exclude', 'subdir'}:
                raise ValueError('unexpected source fields')
            if not isinstance(source['repo'], str) or not source['repo']:
                raise ValueError('expected a repository name')
            rel = PureWindowsPath(source.get('subdir', ''))
            if rel.anchor or '..' in rel.parts:
                raise ValueError('invalid source directory')
        for key, v in model['variants'].items():
            identifier(key)
            if PureWindowsPath(v['dir']).name != v['dir'] or ':' in v['dir']:
                raise ValueError('invalid weight directory')
            if not isinstance(v['precision'], str) or not isinstance(v['modalities'], list):
                raise ValueError('expected a precision and a list of modalities')
            for draft in v.get('drafts', {}):
                identifier(draft)
        for key in model['specs']:
            identifier(key)
        for key, preset in model['presets'].items():
            identifier(key, preset=True)
            if not all(isinstance(preset.get(k, ''), str) for k in ('label', 'summary', 'vision_head', 'vision_file')):
                raise ValueError('expected text for preset name, summary and vision head')
            if 'vision_head' in preset and 'vision_file' in preset:
                raise ValueError('select a vision head or supply a file, not both')
            if set(preset.get('engine_defaults', [])) - set(recipes.SETTABLE):
                raise ValueError('unknown engine default')
        book = []
        for raw in expand(model):
            variant = model['variants'][raw['variant']]
            preset = model['presets'].get(raw.get('preset'), {})
            raw.update(id='local/' + raw['id'], model_id='local/' + name)
            _resources(raw, variant)
            tier = raw.get('min_system_gib', 0)
            limits = list(tier.values()) if isinstance(tier, dict) and 'default' in tier else [tier]
            if any(type(value) not in (int, float) or value < 0 or not math.isfinite(value) for value in limits):
                raise ValueError('invalid memory recommendation')
            if 'engine_defaults' in preset:
                raw['engine_defaults'] = preset['engine_defaults']
            for key in preset.get('engine_defaults', []):
                raw['defaults'].pop(key, None)
            if 'label' in preset:
                raw['label'] = preset['label']
            if 'vision_file' in preset:
                raw['vision_file'] = preset['vision_file']
                raw['modalities'] = ['text'] if preset['vision_file'] == 'none' else ['text', 'image']
            if 'local_path' in variant:
                draft = raw['defaults'].get('dflash')
                if isinstance(draft, str) and not draft.startswith('@model'):
                    raw['defaults']['dflash'] = str(Path(draft).expanduser())
                    if not Path(raw['defaults']['dflash']).is_absolute():
                        raw['defaults']['dflash'] = '@model/' + draft
            _validate_options(raw['defaults'])
            row = recipes.Recipe(raw)
            for source in row.sources:
                if not all(isinstance(items, list) and all(isinstance(k, str) for k in items)
                           for items in (source.include, source.exclude)):
                    raise ValueError('expected lists of file patterns')
            if 'vision_head' in preset:
                option = recipes.with_vision(row, preset['vision_head'])
                updated = {**option.raw, 'id': row.id}
                updated.pop('vision_base', None)
                row = recipes.Recipe(updated)
            book.append(row)
        if len({row.id for row in book}) != len(book):
            raise ValueError('duplicate preset or combination ID')
        return book
    except SnowLLMError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, IndexError, RuntimeError) as exc:
        raise SnowLLMError(f'invalid local recipe: {exc}') from exc


class Store:
    def __init__(self, config=None):
        self.root = (config or default_config_path()).resolve().parent / 'recipes'

    def path(self, name):
        return self.root / (identifier(name) + '.json')

    def read(self, name, *, validate=True):
        path = self.path(name)
        try:
            data = path.read_bytes()
            model = json.loads(data)
            if not isinstance(model, dict) or model.get('id') != name:
                raise ValueError('recipe ID must match the file name')
            if validate:
                entries(model)
            return model, hashlib.sha256(data).hexdigest()
        except (OSError, ValueError) as exc:
            raise SnowLLMError(f'{path}: {exc}') from exc

    def book(self, ref=None, errors=None):
        names = [ref.removeprefix('local/').split(':')[0]] if ref else sorted(p.stem for p in self.root.glob('*.json'))
        rows = []
        for name in names:
            try:
                rows.extend(entries(self.read(name, validate=False)[0]))
            except SnowLLMError as exc:
                if errors is None:
                    raise
                errors.append(f'{name}: {exc}')
        return rows

    def check_revision(self, name, revision):
        if not revision or revision != self.read(name)[1]:
            raise SnowLLMError(f'{name} has changed. Reopen the recipe before saving.')

    def delete(self, name, revision):
        self.check_revision(name, revision)
        self.path(name).unlink()

    def save(self, model, revision=None):
        entries(model)
        name = model['id']
        path = self.path(name)
        data = json.dumps(model, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.root, suffix='.tmp', delete=False) as f:
            temp = Path(f.name)
        try:
            temp.write_text(data, encoding='utf-8')
            if revision is None:
                try:
                    os.link(temp, path)
                except FileExistsError:
                    raise SnowLLMError(f'local/{name} already exists. Choose another ID.') from None
            else:
                self.check_revision(name, revision)
                temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return path

    def copy(self, ref, url=None):
        if ref.startswith('local/'):
            return self.read(ref[6:])[0]
        if ref.startswith('b/'):
            name = ref[2:]
            models = recipes.bundled_models()
        else:
            name = ref
            url = recipes_source(override=url)[0]
            data = recipes.catalogue_data(url)
            if isinstance(data, list):
                raise SnowLLMError('offline receipts lack the full model definition. Copy the bundled recipe instead.')
            if 'models' not in data:
                rows = [r.raw for r in recipes._catalogue(data, url) if r.raw.get('model_id') == name]
                if not rows:
                    raise SnowLLMError(f'no v3 recipe {ref!r}')
                return from_rows(name, rows)
            models = data['models']
        for model in models:
            if model['id'] == name:
                model.pop('legacy_ids', None)
                model.pop('bundled_only', None)
                return model
        raise SnowLLMError(f'no v3 recipe {ref!r}')


def from_rows(name, rows):
    # Some v3 feeds distribute expanded rows to preserve version gates for older clients.
    first = rows[0]
    model = {key: first[key] for key in ('model', 'family', 'type', 'serve_as', 'runtime') if key in first}
    model.update(schema=3, id=name, sources={}, variants={}, specs={}, presets={})
    recommended = sorted((r for r in rows if 'recommend_order' in r), key=lambda r: r['recommend_order'])
    tiers = {r['preset']: r.get('min_system_gib', 0) for r in recommended}
    if not tiers:
        raise SnowLLMError(f'{name} has no recommended presets')
    model['recommended'] = (dict(mode='by_memory', candidates=list(tiers), min_system_gib=tiers)
                            if len(tiers) > 1 or any(tiers.values()) else dict(mode='fixed', preset=next(iter(tiers))))
    for variant in dict.fromkeys(r['variant'] for r in rows):
        group = [r for r in rows if r['variant'] == variant]
        base = group[0]
        source = f'weights-{variant}'
        model['sources'][source] = {'repo': base['repo']}
        if 'vision_heads' in base:
            model.setdefault('vision_heads', {})[source] = base['vision_heads']
        v = {k: base[k] for k in ('dir', 'revision', 'precision', 'modalities', 'exclude', 'expert_cache_bytes') if k in base}
        common = [f for f in base['include'] if all(f in r['include'] for r in group)]
        v.update(source=source, drafts={}, include=common, download_bytes={})
        if base['repo'] == 'TBD':
            v['local_files'] = common
        if 'vision_head' in base:
            v['default_vision_head'] = base['vision_head']
        model['variants'][variant] = v
        for row in group:
            spec = {k: row[k] for k in ('parameters', 'spec_label', 'requires') if k in row}
            spec.update(defaults=row['base_defaults'], include=[f for f in row['include'] if f not in common], sources=[])
            for item in row.get('sources', []):
                key = next((k for k, s in model['sources'].items() if s == item), f'aux-{len(model["sources"])}')
                model['sources'][key] = item
                spec['sources'].append(key)
            draft = row['spec']
            v['drafts'].setdefault(draft, spec)
            v['download_bytes'][draft] = row.get('bytes', 0)
            if 'preset' in row:
                p = {k: row[k] for k in ('summary', 'note', 'inference', 'draft_params', 'requires') if k in row}
                model['presets'][row['preset']] = dict(p, variant=variant, draft=draft)
    return model


def parse_options(options):
    from ..cli import parser
    source = parser()
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    allowed = {*recipes.SETTABLE, 'max_gpu_mem', 'max_host_mem', 'vision_head'}
    for action in source._actions:
        if action.dest in allowed:
            action.default = argparse.SUPPRESS
            p._add_action(action)
    try:
        args, extra = p.parse_known_args(options)
    except argparse.ArgumentError as exc:
        raise SnowLLMError(str(exc)) from exc
    if extra:
        raise SnowLLMError(f"unsupported preset option: {extra[0]}")
    return {k: v for k, v in vars(args).items() if v is not None}


def make_preset(model, options, *, base=None, variant=None, draft=None, vision=None, reset=()):
    rows = entries(model)
    if base and base not in model['presets']:
        raise SnowLLMError(f'unknown preset {base!r}')
    original = model['presets'][base] if base else {}
    variant = variant or original.get('variant')
    draft = draft or original.get('draft')
    row = next((r for r in rows if r.raw['variant'] == variant and r.spec == draft), None)
    if not row:
        raise SnowLLMError(f'unsupported combination {variant}/{draft}')
    changes = parse_options(options)
    same = draft == original.get('draft')
    preset = {**original, 'variant': variant, 'draft': draft}
    draft_params = original.get('draft_params', {}) if same else {}
    values = draft_params | preset_inference(original, variant, draft)
    if row.requires and recipes.version(row.requires) > recipes.version(preset.get('requires', '')):
        preset['requires'] = row.requires
    if variant != original.get('variant') or vision is not None:
        preset.pop('vision_head', None)
        preset.pop('vision_file', None)
    if vision:
        preset['vision_head'] = vision
    if 'vision_head' in changes:
        preset.pop('vision_head', None)
        preset['vision_file'] = changes.pop('vision_head')
    base_defaults = row.raw['base_defaults']
    engine_defaults = set(original.get('engine_defaults', ())) | set(reset)
    defaults = {k: v for k, v in (base_defaults | values).items() if k not in engine_defaults}
    replaced = overridden_defaults(defaults, changes)
    # Dropping a preset value alone would expose the variant or draft default again.
    engine_defaults.update(replaced & base_defaults.keys())
    engine_defaults.difference_update(changes)
    if engine_defaults:
        preset['engine_defaults'] = sorted(engine_defaults)
    else:
        preset.pop('engine_defaults', None)
    values = {k: v for k, v in values.items() if k not in replaced and k not in engine_defaults} | changes
    rules = row.raw['parameters']
    preset['draft_params'], preset['inference'] = {}, {}
    for key, value in values.items():
        section = 'draft_params' if key in rules and not (key == 'num_spec' and value == 0) else 'inference'
        preset[section][key] = value
    return preset


def set_default(model, key):
    if key not in model['presets']:
        raise SnowLLMError(f'unknown preset {key!r}')
    model['recommended'] = dict(mode='fixed', preset=key)


def check_paths(model):
    for row in entries(model):
        if error := local_error(row):
            raise SnowLLMError(error)
