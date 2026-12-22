# SPDX-License-Identifier: Apache-2.0
import http.client
import json
import re
import subprocess
import sys
from urllib.parse import urlsplit

from . import __version__
from .hub.download import open_http
from .hub.model_recipes import version

PYPI = 'https://pypi.org/pypi/snowllm-sandbox/json'
VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:\.(?:dev|post)[0-9]+)?')
MAX_INDEX_BYTES = 256 << 10


def valid(value):
    return isinstance(value, str) and len(value) <= 64 and VERSION.fullmatch(value) is not None


def rank(value):
    release, _, post = value.partition('.post')
    return version(release), int(post) if post else -1


def select_launcher(data, pre):
    candidates = [v for v, files in json.loads(data)['releases'].items()
                  if valid(v) and (pre or '.dev' not in v)
                  and any(f['filename'] == f'snowllm_sandbox-{v}-py3-none-any.whl'
                          and not f['yanked'] for f in files)]
    return max(candidates, key=rank, default=None)


def check_updates(manager):
    from .metadata import _parse
    try:
        with open_http(PYPI, {}, redirect_paths={urlsplit(PYPI).path}) as response:
            data = response.read(MAX_INDEX_BYTES + 1)
        if not data or len(data) > MAX_INDEX_BYTES:
            return
        newer, = _parse(dict(pre='.dev' in __version__), [data])
        if not valid(newer) or rank(newer) <= rank(__version__):
            return
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, http.client.HTTPException):
        return
    command = f'python -m pip install --upgrade "snowllm-sandbox=={newer}"'
    print(f'SnowLLM Sandbox {newer} is available (installed: {__version__}). Update: {command}',
          file=sys.stderr, flush=True)
    manager.update = dict(releases=[dict(component='Sandbox', current=__version__, version=newer, command=command)])
