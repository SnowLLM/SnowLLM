# SPDX-License-Identifier: Apache-2.0
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..errors import SnowLLMError
from ..hub.model_recipes import draft_methods
from ..hub.local_recipes import Store, blank, entries, make_preset, checkpoint_error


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
            else:
                model = blank('my-model', body.path)
            result = dict(model=model, revision=revision,
                          methods={key: list(v) for key, v in draft_methods(model).items()})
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
                    if 'local_path' in row.raw and (error := checkpoint_error(row.path(), row)):
                        warnings.append(f'{row.id}: {error}')
                return {'warnings': warnings}
            store.save(body.model, body.revision)
            return {'id': f'local/{name}'}
        except (SnowLLMError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    return router
