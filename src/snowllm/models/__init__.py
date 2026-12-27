# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .deepseek_v4.model import DeepSeekV4ForCausalLM
    from .deepseek_v4.v41 import DeepSeekV41ForCausalLM
    from .deepseek_v4.weights import ExpertCachePolicy
    from .gemma4.model import Gemma4TextModel
    from .glm5_next.model import Glm5NextForConditionalGeneration
    from .inkling2.model import InklingTextModel
    from .lfm2.model import Lfm2MoeForCausalLM
    from .mineru.qwen2_vl import Qwen2VLForConditionalGeneration
    from .minicpm5.model import MiniCPM5MoEForCausalLM
    from .qwen3_5.model import Qwen3_5MoeForCausalLM
    from .qwen4exp.model import Qwen4ExpForConditionalGeneration

    TargetModel = (
        DeepSeekV4ForCausalLM | DeepSeekV41ForCausalLM | Gemma4TextModel
        | Glm5NextForConditionalGeneration | InklingTextModel | Lfm2MoeForCausalLM
        | MiniCPM5MoEForCausalLM | Qwen2VLForConditionalGeneration
        | Qwen3_5MoeForCausalLM | Qwen4ExpForConditionalGeneration
    )

_MODELS = {
    "Qwen2VLForConditionalGeneration": ("mineru.qwen2_vl", "load_weights"),
    "Gemma4ForConditionalGeneration": ("gemma4", None),
    "Gemma4ForCausalLM": ("gemma4", None),
    "Inkling2LoopForConditionalGeneration": ("inkling2", None),
    "Lfm2MoeForCausalLM": ("lfm2", "load_weights"),
    "MiniCPM5MoEForCausalLM": ("minicpm5", None),
    "MiniCPMV4_7ForConditionalGeneration": ("minicpmv", "load_weights"),
    "Glm5NextForConditionalGeneration": ("glm5_next", None),
    "Qwen3_5MoeForCausalLM": ("qwen3_5", "load_weights"),
    "Qwen3_5MoeForConditionalGeneration": ("qwen3_5", "load_weights"),
    "Qwen3_5ForCausalLM": ("qwen3_5", "load_weights"),
    "Qwen3_5ForConditionalGeneration": ("qwen3_5", "load_weights"),
    "DeepseekV4ForCausalLM": ("deepseek_v4", None),
    "Qwen4MoeForConditionalGeneration": ("qwen4exp", "load_weights"),
    "Qwen4ExpForConditionalGeneration": ("qwen4exp", "load_weights"),
}


def supported() -> list[str]:
    return sorted(_MODELS)


def resolve(architectures: list[str]) -> tuple[ModuleType, Callable | None]:
    for arch in architectures:
        if arch in _MODELS:
            mod_name, fn = _MODELS[arch]
            mod = importlib.import_module(f".{mod_name}", __name__)
            return mod, (getattr(mod, fn) if fn else None)
    from .._capi import SnowLLMError
    raise SnowLLMError(f"no implementation for {architectures}; this build has {supported()}")


def expert_cache_policy(module: ModuleType, cfg: dict, kv: dict | None) -> "ExpertCachePolicy | None":
    policy = getattr(module, "ExpertCachePolicy", None)
    ratio = (kv or {}).get("dsv41_expert_cache_ratio")
    result = policy.from_config(cfg, ratio) if policy is not None else None
    if ratio is not None and result is None:
        from ..errors import SnowLLMError
        raise SnowLLMError("--dsv41-expert-cache-ratio requires DeepSeek V4.1 Flash")
    return result
