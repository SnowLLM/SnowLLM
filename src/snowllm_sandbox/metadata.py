# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from . import runtime
from .common import SnowLLMError
from .hub import recipes
from .model_files import MAX_JSON_BYTES, read_metadata

_WORKER = """
import importlib.util as util, sys
spec = util.spec_from_file_location('snowllm_sandbox', sys.argv[1])
package = sys.modules[spec.name] = util.module_from_spec(spec)
spec.loader.exec_module(package)
from snowllm_sandbox.metadata import worker
worker()
"""


def _parse(options, documents):
    # Load the package directly so Windows need not grant access to its parent directory.
    root = Path(__file__).resolve().parent
    check = runtime.access_check()
    check(root)
    args = ['-B', '-S', '-c', _WORKER, str(root / '__init__.py')]
    with runtime.launch(root, args, check_access=check, launcher=True, pipes=True, probe=True) as process:
        with process.stdin as stream:
            stream.write(json.dumps(options).encode() + b'\n')
            for data in documents:
                stream.write(len(data).to_bytes(4, 'big'))
                stream.write(data)
        result = read_metadata(process.stdout)
        if process.wait(timeout=10):
            raise SnowLLMError('Could not parse metadata in the offline sandbox.')
    value = json.loads(result)
    if not isinstance(value, list):
        raise SnowLLMError(value if isinstance(value, str) else 'Invalid metadata response.')
    return value


def catalogue(data, official):
    return _parse(dict(official=official), [data])


def metadata_reader(config_path):
    budget = 64 << 20

    def fetch(url, cache=None):
        nonlocal budget
        paths = {urlsplit(url).path}
        if cache:
            paths.add(urlsplit(cache).path)
        raw, response = recipes.fetch_metadata(url, config_path, read_metadata, redirect_paths=paths)
        budget -= len(raw)
        if budget < 0:
            raise ValueError('Repository metadata exceeds 64 MiB.')
        return raw, response
    return fetch


def files(source, base):
    pages = recipes.tree_pages(source.repo, source.revision, base, metadata_reader(None), same_path=True)
    return _parse(dict(include=source.include, exclude=source.exclude), pages)


def worker():
    stream = sys.stdin.buffer
    options = json.loads(stream.readline())
    documents = []
    while size := stream.read(4):
        documents.append(stream.read(int.from_bytes(size, 'big')))
    try:
        if 'pre' in options:
            from .releases import select, select_launcher
            if options.get('launcher'):
                select = select_launcher
            result = [select(documents[0], options['pre'])]
        elif 'official' in options:
            url = recipes.CATALOGUE_URL if options['official'] else 'custom catalogue'
            raw = recipes._as_catalogue(json.loads(documents[0]))
            result = [r.raw for r in recipes._catalogue(raw, url)]
        else:
            rows = recipes.collect_tree(map(json.loads, documents))
            result = recipes.selected_files(rows, recipes.Source(options))
        data = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()
        if len(data) > MAX_JSON_BYTES:
            raise ValueError('Expanded metadata exceeds 16 MiB.')
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError, SnowLLMError) as exc:
        data = json.dumps(str(exc)[:512]).encode()
    sys.stdout.buffer.write(data)
