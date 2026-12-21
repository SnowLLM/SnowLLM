# SPDX-License-Identifier: Apache-2.0
import json
import re
import shutil
from urllib.parse import quote
from uuid import uuid4

from .hub import recipes
from .management import request
from .metadata import metadata_reader
from .model_files import read_metadata


def inspect_repository(manager, bridge, data):
    base = manager.storage['hf_endpoint']
    repo, ref = recipes.hub_repository(data.get('value'), data.get('revision', ''), base)
    folder = manager.catalogue.parent / uuid4().hex
    body = json.dumps(dict(snapshot=folder.name, repo=repo)).encode()
    fetch = metadata_reader(manager.config_path)

    def parse():
        with request(bridge, 'POST', '/daemon/local-recipes/inspect-snapshot', body) as response:
            if response.status == 202:
                return response.read(41)
            if response.status == 404:
                raise ValueError('Update the SnowLLM Runtime to inspect Hugging Face repositories.')
            if response.status not in (200, 400, 422):
                raise ValueError('Runtime could not inspect the repository.')
            return response.status, read_metadata(response)

    # Only the launcher chooses URLs and filenames. The Runtime sees the snapshot read-only.
    folder.mkdir()
    try:
        raw, _ = fetch(f'{base}/api/models/{repo}/revision/{quote(ref, safe="")}')
        (folder / 'revision').write_bytes(raw)
        result = parse()
        if isinstance(result, tuple):
            return result
        if not re.fullmatch(b'[a-f0-9]{40}', result):
            raise ValueError('Invalid repository revision from Runtime.')
        sha = result.decode('ascii')
        pages = recipes.tree_pages(repo, sha, base, fetch, same_path=True)
        for index, raw in enumerate(pages):
            (folder / f'page-{index}').write_bytes(raw)
        result = parse()
        if result in (b'config', b'index'):
            names = ['config.json']
            if result == b'index':
                names.append('model.safetensors.index.json')
            for name in names:
                raw, _ = fetch(f'{base}/{repo}/resolve/{sha}/{name}',
                               f'{base}/api/resolve-cache/models/{repo}/{sha}/{name}')
                (folder / name).write_bytes(raw)
            result = parse()
        if not isinstance(result, tuple):
            raise ValueError('Unexpected metadata request from Runtime.')
        return result
    finally:
        shutil.rmtree(folder)
