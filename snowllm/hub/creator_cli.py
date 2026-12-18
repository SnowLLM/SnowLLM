# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from ..errors import SnowLLMError
from .local_recipes import Store, blank, check_paths, identifier, make_preset, set_default


def edit(data):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'recipe.json'
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        editor = os.getenv('VISUAL') or os.getenv('EDITOR') or ('notepad' if os.name == 'nt' else 'vi')
        subprocess.run([*shlex.split(editor, posix=os.name != 'nt'), str(path)], check=True)
        return json.loads(path.read_text(encoding='utf-8-sig'))


def recipe_command(store, argv):
    p = argparse.ArgumentParser(prog='snowllm recipe')
    sub = p.add_subparsers(dest='action', required=True)
    create = sub.add_parser('create', help='start with a blank recipe or a local checkpoint')
    create.add_argument('id')
    create.add_argument('--model', type=Path, help='checkpoint directory or first GGUF shard')
    create.add_argument('--name')
    clone = sub.add_parser('clone', help='copy a catalogue, b/ or local/ recipe')
    clone.add_argument('source')
    clone.add_argument('id')
    load = sub.add_parser('import', help='import a standalone v3 JSON file')
    load.add_argument('file', type=Path)
    load.add_argument('--id')
    for action in ('show', 'edit', 'validate', 'delete', 'export'):
        cmd = sub.add_parser(action)
        cmd.add_argument('id')
        if action == 'export':
            cmd.add_argument('file', type=Path)
    args = p.parse_args(argv)
    name = args.id.removeprefix('local/') if args.id else None
    revision = None
    if args.action == 'create':
        model = blank(name, str(args.model.expanduser().absolute()) if args.model else '', args.name)
        if not args.model:
            model = edit(model)
        check_paths(model)
    elif args.action == 'clone':
        model = store.copy(args.source)
        model['id'] = name
    elif args.action == 'import':
        model = json.loads(args.file.read_text(encoding='utf-8-sig'))
        model.pop('legacy_ids', None)
        if name:
            model['id'] = name
    else:
        model, revision = store.read(name)
        if args.action == 'delete':
            store.delete(name, revision)
            return
        if args.action == 'validate':
            check_paths(model)
            print(f'local/{name} OK')
            return
        if args.action in ('show', 'export'):
            data = json.dumps(model, ensure_ascii=False, indent=2)
            if args.action == 'show':
                print(data)
            else:
                with args.file.open('x', encoding='utf-8') as stream:
                    print(data, file=stream)
            return
        model = edit(model)
        if model['id'] != name:
            raise SnowLLMError('use clone to create a different recipe ID')
    print(store.save(model, revision))


def preset_command(store, argv):
    p = argparse.ArgumentParser(prog='snowllm preset', allow_abbrev=False,
                                epilog='Example: snowllm preset create my-model:long --from default --max-model-len 64k')
    p.add_argument('action', choices=['create', 'edit', 'delete', 'default', 'show'])
    p.add_argument('ref', help='local recipe ID followed by :PRESET')
    p.add_argument('--from', dest='base', help='copy this preset within the recipe')
    p.add_argument('--variant')
    p.add_argument('--draft')
    p.add_argument('--vision')
    p.add_argument('--label')
    p.add_argument('--summary')
    p.add_argument('--default', action='store_true')
    p.add_argument('--reset', action='append', default=[], help='use the engine default for this setting')
    args, options = p.parse_known_args(argv)
    name, _, key = args.ref.removeprefix('local/').partition(':')
    identifier(key, preset=True)
    model, revision = store.read(name)
    presets = model['presets']
    if args.action == 'create' and key in presets:
        raise SnowLLMError(f'{key} already exists')
    if args.action != 'create' and key not in presets:
        raise SnowLLMError(f'unknown preset {key!r}')
    if args.action not in ('create', 'edit') and (options or any([args.base, args.variant, args.draft, args.vision,
                                                                args.label, args.summary, args.default, args.reset])):
        p.error('editing options require create or edit')
    if args.action == 'show':
        print(json.dumps(presets[key], indent=2, ensure_ascii=False))
        return
    if args.action == 'delete':
        del presets[key]
    elif args.action == 'default':
        set_default(model, key)
    else:
        base = args.base
        if not base:
            rule = model['recommended']
            base = key if args.action == 'edit' else rule.get('preset') or rule['candidates'][0]
        if args.action == 'edit' and len(argv) == 2:
            presets[key] = edit(presets[key])
        else:
            preset = make_preset(model, options, base=base, variant=args.variant, draft=args.draft,
                                 vision=args.vision, reset=args.reset)
            if args.action == 'create':
                preset.pop('label', None)
            if args.label is not None:
                preset['label'] = args.label
            if args.summary is not None:
                preset['summary'] = args.summary
            presets[key] = preset
        if args.default:
            set_default(model, key)
    print(store.save(model, revision))


def main(command, argv):
    try:
        (recipe_command if command == 'recipe' else preset_command)(Store(), argv)
        return 0
    except (SnowLLMError, OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.CalledProcessError) as exc:
        print(f'snowllm {command}: {exc}', file=sys.stderr)
        return 1
