# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
import json
from pathlib import Path


def has_safetensors(root: Path) -> bool:
    if not (root / "config.json").is_file():
        return False
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return any(path.is_file() for path in root.glob("*.safetensors"))
    try:
        shards = set(json.loads(index.read_text())["weight_map"].values())
        return bool(shards) and all((root / shard).is_file() for shard in shards)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
