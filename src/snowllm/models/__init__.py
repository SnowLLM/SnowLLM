# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from collections.abc import Callable
from types import ModuleType

_MODELS = {
    "PPOCRModel": ("mineru.ppocr", "load_weights"),
    "MinerUTableModel": ("mineru.table", "load_weights"),
    "PPFormulaNetModel": ("mineru.pp_formulanet", "load_weights"),
    "PPDocLayoutV2Model": ("mineru.pp_doclayout_v2", "load_weights"),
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
