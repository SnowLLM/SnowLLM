# SPDX-License-Identifier: Apache-2.0
import argparse
import http.client
import json
import os
import re
import subprocess
import sys
from urllib.parse import urlsplit

from . import __version__, term
from ._version import SANDBOX_ABI
from .hub.download import open_http
from .hub.model_recipes import version

INDEX = 'https://snowllm.dev/runtime-index.json'
PYPI = 'https://pypi.org/pypi/snowllm-sandbox/json'
VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:\.(?:dev|post)[0-9]+)?')
MAX_INDEX_BYTES = 256 << 10


def valid(value):
    return isinstance(value, str) and len(value) <= 64 and VERSION.fullmatch(value) is not None


def rank(value):
    release, _, post = value.partition('.post')
    return version(release), int(post) if post else -1


def exact_version(value):
    if not valid(value):
        raise argparse.ArgumentTypeError('expected an exact SnowLLM version, e.g. 0.4.8.dev6')
    return value


def select(data, pre):
    index = json.loads(data)
    if not isinstance(index, dict) or str(SANDBOX_ABI) not in index:
        raise ValueError(f'No Runtime listed for Sandbox ABI {SANDBOX_ABI}.')
    group = index[str(SANDBOX_ABI)]
    if not isinstance(group, dict):
        raise ValueError('Invalid Runtime index.')
    stable, dev = group.get('stable', []), group.get('dev', [])
    for channel, items in [('stable', stable), ('dev', dev)]:
        if not isinstance(items, list) or any(not valid(v) or ('.dev' in v) != (channel == 'dev') for v in items):
            raise ValueError(f'Invalid Runtime {channel} versions.')
    candidates = stable + dev if pre or (not stable and '.dev' in __version__) else stable
    if not candidates:
        hint = ' Use --pre to include development versions.' if dev else ''
        raise ValueError(f'No matching Runtime for Sandbox ABI {SANDBOX_ABI}.{hint}')
    return max(candidates, key=rank)


def select_launcher(data, pre):
    candidates = [v for v, files in json.loads(data)['releases'].items()
                  if valid(v) and (pre or '.dev' not in v)
                  and any(f['filename'] == f'snowllm_sandbox-{v}-py3-none-any.whl'
                          and not f['yanked'] for f in files)]
    return max(candidates, key=rank, default=None)


def latest(pre=False, *, launcher=False):
    from .metadata import _parse
    url = PYPI if launcher else INDEX
    try:
        with open_http(url, {}, redirect_paths={urlsplit(url).path}) as response:
            data = response.read(MAX_INDEX_BYTES + 1)
    except OSError as exc:
        raise RuntimeError(f'Cannot read {url}. Specify --runtime-version for an exact release. {exc}') from exc
    if not data or len(data) > MAX_INDEX_BYTES:
        raise ValueError('Empty or oversized Runtime index.')
    versions = _parse(dict(pre=pre, launcher=launcher), [data])
    if len(versions) != 1 or not valid(versions[0]):
        raise ValueError('Invalid Runtime selection.')
    return versions[0]


def check_updates(manager, current, directory):
    external = directory is None and os.getenv('SNOWLLM_RUNTIME')
    notices = []
    for component, installed in [('Runtime', current), ('Sandbox', __version__)]:
        launcher = component == 'Sandbox'
        if not launcher and external:
            continue
        try:
            newer = latest('.dev' in installed, launcher=launcher)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, http.client.HTTPException):
            continue
        if rank(newer) <= rank(installed):
            continue
        if launcher:
            command = f'python -m pip install --upgrade "snowllm-sandbox=={newer}"'
        else:
            args = ['snowllm-sandbox', 'upgrade']
            if '.dev' in newer:
                args.append('--pre')
            if directory is not None:
                args.extend(['--runtime-dir', str(directory)])
            command = term.shell_command(args)
        print(f'SnowLLM {component} {newer} is available (installed: {installed}). Update: {command}',
              file=sys.stderr, flush=True)
        notices.append(dict(component=component, current=installed, version=newer, command=command))
        manager.update = dict(releases=notices.copy())
