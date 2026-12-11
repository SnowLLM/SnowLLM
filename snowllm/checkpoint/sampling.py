# SPDX-License-Identifier: Apache-2.0

_QWEN_THINKING = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, repetition_penalty=1.0)
_DIRECT = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, repetition_penalty=1.0)
_DEEPSEEK = dict(temperature=1.0, top_p=1.0)
_MINERU = dict(temperature=0.01, top_p=0.001, top_k=1)

# Each entry pairs the general-purpose settings with any separate non-thinking recommendation.
_PROFILES = {
    "qwen3.6-27b": (_QWEN_THINKING, _DIRECT),
    "qwen3.6-35b-a3b": ({**_QWEN_THINKING, "presence_penalty": 1.5}, _DIRECT),
    "qwen3.8-27b": (_QWEN_THINKING, _DIRECT),
    "qwen3.8-flash-next": (_QWEN_THINKING, _DIRECT),
    "qwen4-35b-a3b": (_QWEN_THINKING, _DIRECT),
    "minicpm5-15b-a2.5b": (dict(temperature=1.0, top_p=0.95), _DIRECT),
    "minicpm-v-4.7-35b-a3b": (
        dict(temperature=1.0, top_p=0.95, top_k=20),
        dict(temperature=0.7, top_p=0.95, top_k=100, presence_penalty=0.0, repetition_penalty=1.03),
    ),
    "gemma-4-26b-a4b-it": (dict(temperature=1.0, top_p=0.95, top_k=64), {}),
    "deepseek-v4-flash-0731": (_DEEPSEEK, {}),
    "deepseek-v4.1-flash-1017": (_DEEPSEEK, {}),
    "glm-5.3-flash": (dict(temperature=1.0, top_p=0.95), {}),
    "inkling-2-mini": (dict(temperature=1.0), {}),
    "lfm2.5-8b-a1b": (dict(temperature=0.2, top_k=80, repetition_penalty=1.05), {}),
    "mineru-vlm": (_MINERU, {}),
    "mineru": (_MINERU, {}),
}

_ALIASES = {
    "minicpm5-15b-a2.5b-job1616654-iter000164": "minicpm5-15b-a2.5b",
    "mineru2.5-pro-2605-1.2b": "mineru-vlm",
}


def recommended_sampling(name: str | None) -> tuple[dict, dict]:
    key = (name or "").lower().replace(" ", "-").removesuffix("-fp8")
    general, non_thinking = _PROFILES.get(_ALIASES.get(key, key), ({}, {}))
    return general.copy(), non_thinking.copy()
