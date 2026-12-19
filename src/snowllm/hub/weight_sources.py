# SPDX-License-Identifier: Apache-2.0
import hashlib
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit

from ..checkpoint.gguf.files import (find_gguf, is_gguf_file, part_paths, split_parts,
                                     unsharded_name)
from ..errors import SnowLLMError
from ..model_files import read_json_stream, relative_parts
from ..models import supported
from ..safetensors_files import has_safetensors
from . import recipes


def _repo(value, revision):
    value = value.strip().rstrip('/')
    if '://' in value:
        url = urlsplit(value)
        if url.scheme != 'https' or url.netloc.lower() not in ('huggingface.co', 'www.huggingface.co', 'hf.co'):
            raise ValueError('Enter a Hugging Face model URL or owner/repo.')
        parts = url.path.strip('/').split('/')
        if len(parts) > 2:
            if len(parts) < 4 or parts[2] not in ('tree', 'blob', 'resolve'):
                raise ValueError('Invalid Hugging Face model URL.')
            revision = revision or unquote(parts[3])
        value = '/'.join(parts[:2])
    revision = revision.strip() or 'main'
    if not re.fullmatch(r'[\w-][\w.-]*/[\w-][\w.-]*', value, re.ASCII) or '..' in value:
        raise ValueError('Enter a Hugging Face model ID such as owner/repo.')
    if not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)*', revision, re.ASCII) or any(
            p in ('.', '..') for p in revision.split('/')):
        raise ValueError('Invalid model revision.')
    return value, revision


def _precision(name):
    match = re.search(r'(?:^|[-.])((?:UD-)?(?:I?Q\d[\w.]*|BF16|F(?:16|32)|FP8|MXFP\d+))$', name, re.I)
    return match[1].upper() if match else ''


def _architecture(config):
    architectures = config.get('architectures') or []
    if not architectures:
        return {}
    if not isinstance(architectures, list) or not all(isinstance(a, str) for a in architectures):
        raise ValueError('Invalid model architectures.')
    known = set(supported())
    return dict(architectures=architectures, supported=bool(known.intersection(architectures)))


def _dtype(config):
    quant = config.get('quantization_config') or {}
    kind = quant.get('quant_method') or config.get('dtype') or config.get('torch_dtype') or ''
    return {'bfloat16': 'BF16', 'float16': 'FP16', 'float32': 'FP32'}.get(kind, str(kind).upper())


def _sidecar(name):
    lower = unsharded_name(name).lower()
    if lower.startswith('mmproj') or lower.endswith('.vision.gguf'):
        return 'vision'
    if lower.startswith('mtp-'):
        return 'mtp'
    if re.search(r'(?:^|[-_.])(dspark|dflash\d*)(?:[-_.]|$)', lower):
        return 'draft'
    return 'model'


def _spec_type(name, config=None):
    config = config or {}
    for text in [*(config.get('architectures') or []), name]:
        if 'dspark' in text.lower():
            return 'dspark'
        if 'dflash' in text.lower():
            return 'dflash'
    return 'dflash' if 'dflash_config' in config else None


def _local_resource(path, kind):
    parts = split_parts(path) if path.is_file() else []
    key = hashlib.sha256(str(path).encode()).hexdigest()[:12]
    return dict(key='local-' + key, name=path.name, path=str(path), kind=kind,
                bytes=sum(p.stat().st_size for p in parts))


def inspect_local(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.exists():
        raise ValueError('Choose an existing absolute model path.')
    if has_safetensors(path):
        with (path / 'config.json').open('rb') as stream:
            config = read_json_stream(stream)
        if spec := _spec_type(path.name, config):
            return dict(resource=_local_resource(path, spec))
        return dict(path=str(path), format='Safetensors', precision=_dtype(config), **_architecture(config))
    first = find_gguf(path)
    kind = _sidecar(first.name)
    if kind != 'model':
        return dict(resource=_local_resource(first, _spec_type(first.name) if kind == 'draft' else kind))
    shards = split_parts(first)
    root = first.parent
    resources = []
    for directory in (root, root / 'dspark', root / 'drafts', root / 'MTP', root / 'vision'):
        if directory.is_dir():
            for p in sorted(directory.glob('*.gguf')):
                kind = _sidecar(p.name)
                if kind != 'model' and p.is_file() and part_paths(p)[0] == p:
                    resources.append(_local_resource(p, _spec_type(p.name) if kind == 'draft' else kind))
    return dict(path=str(path), format='GGUF', precision=_precision(unsharded_name(first.name)[:-5]),
                parts=len(shards), bytes=sum(p.stat().st_size for p in shards), resources=resources)


def _safetensors(names, read):
    index = 'model.safetensors.index.json'
    if index in names:
        shards = set(read(index)['weight_map'].values())
        if not shards or not all(s.endswith('.safetensors') and s in names for s in shards):
            raise ValueError('Incomplete Safetensors index or missing shard.')
    elif 'model.safetensors' in names:
        shards = {'model.safetensors'}
    else:
        shards = {s for s in names if '/' not in s and s.endswith('.safetensors')}
        if len(shards) != 1 or re.search(r'-\d+-of-\d+\.safetensors$', next(iter(shards))):
            raise ValueError('Expected model.safetensors or a complete Safetensors index.')
    metadata = {s for s in names if (s.startswith('tokenizer-compat/') or '/' not in s)
                and (s.endswith(('.model', '.jinja', '.tiktoken', '.vocab', '_config.json'))
                     or s.split('/')[-1] in {index, 'config.json', 'configuration.json', 'tokenizer.json',
                                             'vocab.json', 'vocab.txt', 'merges.txt', 'added_tokens.json',
                                             'special_tokens_map.json', 'chat_template.json'})}
    return sorted(shards | metadata)


def inspect_hub(value, revision=''):
    repo, ref = _repo(value, revision)
    base = recipes.endpoint()
    info, _ = recipes._fetch_json(f'{base}/api/models/{repo}/revision/{quote(ref, safe="")}')
    sha = info['sha']
    if not re.fullmatch('[a-f0-9]{40}', sha):
        raise ValueError('Unable to pin the repository revision.')
    files = {row['path']: int((row.get('lfs') or {}).get('size', row['size']))
             for row in recipes.tree(repo, sha) if row.get('type') == 'file'}
    result = dict(repo=repo, revision=sha, weights=[], vision={}, drafts=[], warnings=[])

    def read(name):
        return recipes._fetch_json(f'{base}/{repo}/resolve/{sha}/{name}')[0]

    def item(name, paths):
        for path in paths:
            relative_parts(path)
            if '[' in path or files[path] < 0:
                raise ValueError(f'Invalid checkpoint file: {path}')
        digest = hashlib.sha256(f'{repo}@{sha}/{name}'.encode()).hexdigest()[:12]
        return dict(key='hf-' + digest, name=name, files=paths, bytes=sum(files[p] for p in paths))

    if 'config.json' in files and any(p.endswith('.safetensors') for p in files):
        try:
            config = read('config.json')
            paths = _safetensors(files, read)
            spec = _spec_type(repo.split('/')[-1], config)
            if spec:
                paths = [p for p in paths if p.endswith('.safetensors') or p in ('config.json', 'model.safetensors.index.json')]
                result['drafts'].append(dict(**item('Safetensors', paths), kind=spec, format='Safetensors'))
            else:
                result['weights'].append(dict(**item('Safetensors', paths),
                    format='Safetensors', precision=_dtype(config) or _precision(repo) or 'Safetensors',
                    vision=bool(config.get('vision_config')), **_architecture(config)))
        except (KeyError, TypeError, ValueError, SnowLLMError) as exc:
            result['warnings'].append(str(exc))

    seen = set()
    for name in sorted(files):
        path = PurePosixPath(name)
        if not is_gguf_file(path):
            continue
        try:
            parts = [str(p) for p in part_paths(path)]
            if parts[0] in seen:
                continue
            seen.add(parts[0])
            if missing := next((p for p in parts if p not in files), None):
                raise ValueError(f'Missing GGUF shard: {missing}')
            kind = _sidecar(path.name)
            row = item(parts[0], parts)
            if kind == 'vision':
                if len(parts) == 1 and re.fullmatch(r'(?:mmproj-[\w.-]+|[\w.-]+\.vision)\.gguf', name):
                    result['vision'][path.stem] = dict(file=name, bytes=row['bytes'], key=row['key'])
                else:
                    result['warnings'].append(f'Unsupported vision path: {name}')
            elif kind in ('draft', 'mtp'):
                result['drafts'].append(dict(**row, kind=_spec_type(path.name) if kind == 'draft' else kind, format='GGUF'))
            else:
                precision = _precision(unsharded_name(path.name)[:-5]) or path.parent.name or 'GGUF'
                result['weights'].append(dict(**row, format='GGUF', precision=precision))
        except (SnowLLMError, ValueError) as exc:
            result['warnings'].append(str(exc))
    return result
