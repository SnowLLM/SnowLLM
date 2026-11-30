# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
import json
import re
from pathlib import Path


def single_safetensors(root: Path) -> Path | None:
    model = root / "model.safetensors"
    if model.is_file():
        return model
    candidate = None
    for path in root.glob("*.safetensors"):
        if not path.is_file():
            continue
        shard = re.search(r"-(\d+)-of-(\d+)$", path.stem)
        if shard and (int(shard[1]), int(shard[2])) != (1, 1):
            return None
        if candidate is None:
            candidate = path
    return candidate


def has_safetensors(root: Path) -> bool:
    if not (root / "config.json").is_file():
        return False
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return single_safetensors(root) is not None
    try:
        shards = set(json.loads(index.read_text())["weight_map"].values())
        return bool(shards) and all((root / shard).is_file() for shard in shards)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
