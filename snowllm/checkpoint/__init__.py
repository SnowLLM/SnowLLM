# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from pathlib import Path


def has_safetensors(root: Path) -> bool:
    return (root / "config.json").is_file() and (
        (root / "model.safetensors.index.json").is_file() or
        any(path.is_file() for path in root.glob("*.safetensors")))
