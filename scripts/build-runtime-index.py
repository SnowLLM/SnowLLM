#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:\.(?:dev|post)[0-9]+)?')


def tagged_abi(version):
    source = subprocess.run(['git', 'show', f'refs/tags/v{version}:src/snowllm_common/_version.py'],
                            cwd=ROOT, text=True, capture_output=True)
    if source.returncode:
        return None
    abi = re.search(r'^SANDBOX_ABI = ([1-9][0-9]*)$', source.stdout, re.M)
    if abi:
        if f'__version__ = "{version}"' not in source.stdout:
            raise ValueError(f'Wrong Runtime version in tag v{version}')
        return abi[1]


def build(releases, require=None):
    index = {}
    for version, files in releases.items():
        if not VERSION.fullmatch(version):
            continue
        wheel = f'snowllm-{version}-py3-none-any.whl'
        if not any(f['filename'] == wheel and not f['yanked'] for f in files):
            continue
        abi = tagged_abi(version)
        if abi:
            group = index.setdefault(abi, dict(stable=[], dev=[]))
            group['dev' if '.dev' in version else 'stable'].append(version)
    if require and not any(require in versions for group in index.values() for versions in group.values()):
        raise ValueError(f'Runtime {require} needs an ABI declaration, release tag and published wheel.')
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--require', help='fail if this release is absent')
    args = parser.parse_args()
    with urlopen('https://pypi.org/pypi/snowllm/json', timeout=15) as response:
        index = build(json.load(response)['releases'], args.require)
    (ROOT / 'web/runtime-index.json').write_text(json.dumps(index, indent=2, sort_keys=True) + '\n', encoding='utf-8')
