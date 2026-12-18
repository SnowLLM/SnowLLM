# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
import re
from pathlib import Path

from .common import SnowLLMError
from .model_files import model_file, read_json_stream, visible


def single_safetensors(root: Path) -> Path | None:
    model = root / "model.safetensors"
    if visible(model) and model.is_file():
        return model
    candidate = None
    for path in root.glob("*.safetensors"):
        if not visible(path) or not path.is_file():
            continue
        shard = re.search(r"-(\d+)-of-(\d+)$", path.stem)
        if shard and (int(shard[1]), int(shard[2])) != (1, 1):
            return None
        if candidate is None:
            candidate = path
    return candidate


def has_safetensors(root: Path) -> bool:
    if not visible(root / "config.json") or not (root / "config.json").is_file():
        return False
    index = root / "model.safetensors.index.json"
    if not visible(index):
        return False
    if not index.is_file():
        return single_safetensors(root) is not None
    try:
        with index.open("rb") as stream:
            shards = set(read_json_stream(stream)["weight_map"].values())
        return bool(shards) and all(model_file(root, shard).is_file() for shard in shards)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, SnowLLMError):
        return False
