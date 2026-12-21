# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from ..errors import SnowLLMError
from ..settings import hf_endpoint
from ..hub.model_recipes import draft_methods
from ..hub.local_recipes import Store, blank, empty_model, entries, make_preset, local_error
from ..hub.weight_sources import inspect_hub, inspect_local, inspect_snapshot


class WeightLookup(BaseModel):
    source: Literal['local', 'huggingface']
    value: str = Field(min_length=1, max_length=4096)
    revision: str = Field(default='', max_length=256)


class PresetChanges(BaseModel):
    options: list[str]
    reset: list[str] = Field(default_factory=list)


class Settings(BaseModel):
    model: dict
    changes: dict[str, PresetChanges]


class Draft(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str | None = None
    imported: dict | None = None
    path: str = ''
    options: list[str] | None = None
    base: str | None = None
    variant: str | None = None
    draft: str | None = None
    vision: str | None = None


class Change(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: Literal['save', 'check', 'delete']
    model: dict
    revision: str | None = Field(None, min_length=64, max_length=64)


def creator_routes(manager):
    router = APIRouter(prefix='/daemon/local-recipes')
    sandbox = os.getenv('SNOWLLM_SANDBOX_CHILD') == '1'

    if sandbox:
        @router.post('/inspect-snapshot', include_in_schema=False)
        def parse_snapshot(snapshot: str = Body(pattern='^[0-9a-f]{32}$'), repo: str = Body(max_length=4096)):
            folder = Path(os.environ['SNOWLLM_RECIPES_URL']).parent / snapshot
            try:
                result = inspect_snapshot(repo, folder)
                if isinstance(result, str):
                    return PlainTextResponse(result, status_code=202)
                return result
            except (SnowLLMError, OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
                raise HTTPException(400, str(exc)) from exc

    @router.post('/inspect')
    def inspect(body: WeightLookup):
        try:
            if body.source == 'local':
                return inspect_local(body.value)
            if sandbox:
                raise ValueError('Update the Sandbox launcher to inspect Hugging Face repositories.')
            return inspect_hub(body.value, body.revision, base=hf_endpoint(manager.config)[0],
                               config_path=manager.config_path)
        except (SnowLLMError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post('/settings')
    def settings(body: Settings):
        try:
            for key, change in body.changes.items():
                body.model['presets'][key] = make_preset(body.model, change.options, base=key, reset=change.reset)
            return body.model
        except (SnowLLMError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post('/draft')
    def start(body: Draft):
        store = Store(manager.config_path)
        try:
            revision = None
            if body.imported is not None:
                model = body.imported
                model.pop('legacy_ids', None)
                entries(model)
            elif body.source and body.source.startswith('local/'):
                model, revision = store.read(body.source[6:])
            elif body.source:
                model = store.copy(body.source, manager.status()['recipes_url'])
            elif body.options is not None:
                model = blank('my-model', body.path)
            else:
                model = empty_model('my-model', body.path or None)
            methods = draft_methods(model)
            result = dict(model=model, revision=revision, path_template=str(store.root / '{id}.json'),
                          methods={k: list(v) for k, v in methods.items()}, method_details=methods)
            if body.options is not None:
                result['preset'] = make_preset(model, body.options, base=body.base if body.source else 'default',
                                               variant=body.variant, draft=body.draft, vision=body.vision)
            return result
        except (SnowLLMError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post('')
    def change(body: Change):
        store = Store(manager.config_path)
        try:
            name = body.model['id']
            if body.action == 'delete':
                store.delete(name, body.revision)
                return {'deleted': name}
            if body.action == 'check':
                warnings = []
                for row in entries(body.model):
                    if error := local_error(row):
                        warnings.append(f'{row.id}: {error}')
                return {'warnings': warnings}
            path = store.save(body.model, body.revision)
            return {'id': f'local/{name}', 'path': str(path)}
        except (SnowLLMError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    return router
