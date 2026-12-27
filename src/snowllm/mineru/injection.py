# SPDX-License-Identifier: Apache-2.0
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .assets import configure_models
from .client import RemoteSession


def require_version():
    from importlib.metadata import PackageNotFoundError, version

    try:
        found = version('mineru')
    except PackageNotFoundError as exc:
        raise RuntimeError('install snowllm[mineru] to use snowllm-mineru') from exc
    if found != '4.1.3':
        raise RuntimeError(f'snowllm-mineru requires mineru==4.1.3; found {found}')


def install(stack, client):
    require_version()
    from mineru.config import get_config
    from mineru.model.runtime import hybrid

    if hybrid.AtomModelSingleton._models or hybrid.HybridLocalModelContextSingleton._models:
        raise RuntimeError('install the MinerU inference adapter before loading any models')
    from mineru.model.ocr import pp_ocr_v6_onnx
    from mineru.model.table.rec.slanet_plus.table_structure_utils import OrtInferSession

    directory = stack.enter_context(TemporaryDirectory(prefix='snowllm-mineru-models-'))
    root = Path(directory)
    for name, value in client.description['assets'].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name:
            raise ValueError('invalid model metadata path')
        target = root / 'small-models' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value, encoding="utf-8")

    def prepare_rec(path):
        return SimpleNamespace(path=str(path), num_classes=client.components['ocr_rec']['num_classes'])

    def verify_slanet(path):
        if RemoteSession(client, path).component != 'table_slanet':
            raise ValueError('expected the remote SLANet checkpoint')

    stack.enter_context(patch.object(OrtInferSession, '_verify_model', staticmethod(verify_slanet)))
    stack.enter_context(patch.object(pp_ocr_v6_onnx, 'prepare_rec_model', prepare_rec))
    configure_models(stack, root, lambda path, *args, **kw: RemoteSession(client, path))
    config = get_config()
    config.model.vlm.server_url = client.url
    config.model.vlm.model = client.model
    config.model.vlm.api_key = client.http.headers.get('Authorization', '').removeprefix('Bearer ')
