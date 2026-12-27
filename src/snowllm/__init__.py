# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from snowllm_common import term as term


# Editable installs and source checkouts use the same module names as the merged wheel.
def _include_common(paths, subdir=""):
    source = Path(__file__).resolve().parent.parent
    if source.name == "src" and (source / "snowllm_common").is_dir():
        paths.append(str(source / "snowllm_common" / subdir))


_include_common(__path__)

from ._version import __version__
from .errors import SnowLLMError

if sys.platform == "win32":
    # Set this before the first HIP query, which may precede _capi (ROCm/rocm-systems#12571).
    os.environ.setdefault("PAL_DISABLE_SDMA", "1")
    os.environ.setdefault("GPU_RESOURCE_CACHE_SIZE", "0")


__all__ = ["ABI_VERSION", "ModelGeometry", "SnowLLMError", "__version__", "synchronize"]


def __getattr__(name: str):
    # Management commands must work without loading the GPU runtime.
    if name == "ModelGeometry":
        from .models.geometry import ModelGeometry
        value = ModelGeometry
    elif name in ("ABI_VERSION", "synchronize"):
        from . import _capi
        value = getattr(_capi, name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
