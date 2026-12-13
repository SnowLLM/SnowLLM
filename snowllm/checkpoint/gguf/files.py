# SPDX-License-Identifier: Apache-2.0
import pathlib

from ...errors import SnowLLMError
from . import part_number, unsharded_name

SIDECARS = ("mmproj", "mtp-", "dspark-")


def is_gguf_file(path: pathlib.Path) -> bool:
    return path.suffix.lower() == ".gguf" or part_number(path.name) is not None


def model_dir(path: pathlib.Path) -> pathlib.Path:
    return path.parent if path.is_file() else path


def gguf_files(root: pathlib.Path, pattern: str = "*") -> list[pathlib.Path]:
    return [p for p in root.glob(pattern) if is_gguf_file(p) and p.is_file()]


def sidecars_in(root: pathlib.Path, prefix: str, pattern: str = "*") -> list[pathlib.Path]:
    return sorted(p for p in gguf_files(root, pattern)
                  if p.name.lower().startswith(prefix) and part_number(p.name) in (None, 1))


def models_in(d: pathlib.Path) -> list:
    return [p for p in gguf_files(d)
            if not p.name.lower().startswith(SIDECARS) and not unsharded_name(p.name).lower().endswith(".vision.gguf")]


def gguf_dir(root: pathlib.Path) -> pathlib.Path:
    if models_in(root):
        return root
    subs = sorted(d for d in root.iterdir() if d.is_dir() and models_in(d))
    if len(subs) == 1:
        return subs[0]
    if len(subs) > 1:
        raise SnowLLMError(f"{root} holds GGUFs in {len(subs)} subdirectories and no way to tell "
                           f"which is the model: {', '.join(d.name for d in subs)}. Point "
                           f"--model at one of them.")
    return root


def find_gguf(root: str | pathlib.Path) -> pathlib.Path:
    root = pathlib.Path(root)
    if root.is_file():
        if not is_gguf_file(root) or part_number(root.name) not in (None, 1):
            raise SnowLLMError(f"select a GGUF file or its first shard: {root}")
        return root
    root = gguf_dir(root)
    files = sorted(models_in(root))
    if not files:
        raise SnowLLMError(f"{root} holds no GGUF (mmproj-*.gguf is the vision tower, "
                           f"mtp-*.gguf the draft head and dspark-*.gguf the DSpark drafter, "
                           f"not models)")
    files = [p for p in files if part_number(p.name) in (None, 1)]
    if not files:
        raise SnowLLMError(f"{root} is missing the first GGUF shard")
    if len(files) > 1:
        raise SnowLLMError(f"{root} holds {len(files)} GGUFs and no way to tell which is the "
                           f"model: {', '.join(p.name for p in files)}")
    return files[0]
