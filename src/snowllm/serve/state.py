# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..control import validate_model_id
from ..context import validate_rope_factor
from ..errors import SnowLLMError
from ..loading import match_model_name

if TYPE_CHECKING:
    from snowllm.tensor import nn
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from ..engine import Engine
    from ..engine.async_engine import AsyncEngine


@dataclass(frozen=True)
class Alias:
    factor: float
    ctx: int


def model_aliases(names: list[str], engine: Engine) -> dict[str, Alias]:
    aliases = {}
    for spec in names:
        name, separator, value = spec.partition("=")
        try:
            validate_model_id(name)
        except ValueError as exc:
            raise SnowLLMError(f"--served-model-name {spec}: {exc}") from exc
        try:
            factor = float(value) if separator else engine.default_rope_factor
        except ValueError as exc:
            raise SnowLLMError(f"--served-model-name {spec}: invalid YaRN factor") from exc
        validate_rope_factor(factor)
        if factor != 1.0 and not engine.runner.supports_scaled_rope:
            raise SnowLLMError(f"--served-model-name {spec}: this runner cannot apply a YaRN factor")
        existing = match_model_name(name, aliases)
        if existing is not None and existing != name:
            if aliases[existing].factor != factor:
                raise SnowLLMError(f"--served-model-name {spec}: conflicting factors for {existing}")
            continue
        aliases[name] = Alias(factor, engine.max_model_len)

    if engine.runner.auto_yarn and engine.runner.supports_scaled_rope:
        targets = {"256k": 262144, "512k": 524288, "1m": 1_000_000}
        configured_names = tuple(aliases)
        for name in configured_names:
            parent, _, suffix = name.rpartition("-")
            if parent in configured_names and suffix.lower() in targets:
                continue
            for suffix, tokens in targets.items():
                factor = max(1.0, tokens / engine.runner.context_capacity.original)
                preset = f"{name}-{suffix}"
                if match_model_name(preset, aliases) is None:
                    aliases[preset] = Alias(factor, engine.max_model_len)
    return aliases


@dataclass(frozen=True)
class ServerState:
    engine: AsyncEngine
    tokenizer: PreTrainedTokenizerBase
    model: nn.Module
    processor: ProcessorMixin | PreTrainedTokenizerBase | None

    model_name: str
    aliases: Mapping[str, Alias]
    think_open_id: int | None
    think_close_id: int | None
    created: int

    default_max_tokens: int | None
    allow_image_urls: bool
    limit_mm_per_prompt: int
    sampling: Mapping[str, float | int]
    non_thinking_sampling: Mapping[str, float | int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "aliases", MappingProxyType(dict(self.aliases)))


def dispose_model(api, state):
    import gc
    from snowllm import tensor as st
    from .. import device_alloc

    engine = api.engine
    mappings = getattr(api, '_host_mappings', None)
    st.cuda.current_stream().synchronize()
    if getattr(api, 'mineru', None) is not None:
        api.mineru.close()
    if hasattr(engine.runner, '_discard_pools'):
        engine.runner._discard_pools()
    for name in list(vars(engine)):
        setattr(engine, name, None)
    # A suspended stream can still finish its queue cleanup after the model is gone.
    api.engine = None
    for name in ('_task', '_host_mappings', 'mineru'):
        if hasattr(api, name):
            setattr(api, name, None)
    if state is not None:
        for name in ('model', 'processor', 'tokenizer'):
            object.__setattr__(state, name, None)
    gc.collect()
    if mappings:
        from ..ops._common import release_unused_host_mappings
        release_unused_host_mappings(mappings)
    device_alloc.trim()


_REQUEST_STATE = ContextVar('snowllm_serving_state', default=None)


def serving() -> ServerState:
    if (state := _REQUEST_STATE.get()) is not None:
        return state
    from .api import app
    registry = getattr(app.state, 'registry', None)
    if registry is not None and (record := registry.records.get(registry.default)) is not None:
        if record.status == 'ready' and not registry.closing and not registry.schedulers[record.target].failed:
            return record.state
    raise RuntimeError("no default model is ready")


def install(state: ServerState) -> None:
    from .api import app
    from .registry import ModelRegistry
    if getattr(app.state, 'registry', None) is not None:
        raise RuntimeError("a model registry is already installed")
    app.state.registry = ModelRegistry(prepared=state)
