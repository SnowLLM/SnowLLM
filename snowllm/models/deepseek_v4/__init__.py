# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module

_exports = {
    "DeepSeekV4ForCausalLM": ".deepseek4",
    "Layer": ".layers",
    "load": ".deepseek4_weights",
    "load_gguf_weights": ".deepseek4_weights",
    "validate_config": ".deepseek4_weights",
}
__all__ = list(_exports)


def __getattr__(name):
    if name not in _exports:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_exports[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
