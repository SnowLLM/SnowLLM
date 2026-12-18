# SPDX-License-Identifier: Apache-2.0
from pydantic import BaseModel, ConfigDict, Field

from .targets import Target


MODEL_LOADING_GUIDE = 'https://snowllm.dev/docs/webui#loading-multiple-models'


def model_name_key(name):
    _, sep, suffix = name.rpartition('-')
    if sep and suffix[-1:] in ('K', 'M') and suffix[:-1].isascii() and suffix[:-1].isdigit():
        return name[:-1] + name[-1].lower()
    return name


def match_model_name(name, aliases):
    if name in aliases:
        return name
    if name.endswith(('k', 'm', 'K', 'M')):
        alternate = name[:-1] + name[-1].swapcase()
        if alternate in aliases and model_name_key(alternate) == model_name_key(name):
            return alternate
    return None


def serving_model_row(rows, name, default=None):
    if name is not None:
        for row in rows:
            if match_model_name(name, row.get('aliases', [])) is not None:
                return row
    return next((row for row in rows if row['id'] == (name or default)), None)


class ModelLoad(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    id: str | None = Field(default=None, min_length=1, max_length=256)
    target: Target | None = None


class LoadBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    models: list[ModelLoad] = Field(min_length=1)
