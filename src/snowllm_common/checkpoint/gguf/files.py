# SPDX-License-Identifier: Apache-2.0
import pathlib
import re

from ...common import SnowLLMError
from ...model_files import visible

SIDECARS = ("mmproj", "mtp-", "dspark-", "dflash-", "dflash2-")
MAX_GGUF_PARTS = 256


_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<total>\d{5})(?i:\.gguf)$")
_RANGE_RE = re.compile(r"^(?P<stem>.+(?i:\.gguf))\.part(?P<no>\d+)-of-(?P<total>\d+)$")


def part_number(name: str) -> int | None:
    m = _SPLIT_RE.match(name) or _RANGE_RE.match(name)
    return int(m["no"]) if m else None


def unsharded_name(name: str) -> str:
    if m := _SPLIT_RE.match(name):
        return m["stem"] + pathlib.Path(name).suffix
    if m := _RANGE_RE.match(name):
        return m["stem"]
    return name


def part_paths(path):
    byte_range = _RANGE_RE.match(path.name)
    m = byte_range or _SPLIT_RE.match(path.name)
    if not m:
        return [path]
    total, width = int(m["total"]), len(m["no"])
    if not 1 <= int(m["no"]) <= total:
        raise SnowLLMError(f"Invalid GGUF shard: {path.name}")
    if total > MAX_GGUF_PARTS:
        raise SnowLLMError(f"{path.name}: GGUF exceeds the limit of {MAX_GGUF_PARTS} parts")
    parts = []
    for i in range(1, total + 1):
        number = f"{i:0{width}d}"
        part = path.with_name(path.name[:m.start("no")] + number + path.name[m.end("no"):])
        parts.append(part)
    return parts


def split_parts(path: pathlib.Path) -> list[pathlib.Path]:
    if part_number(path.name) is None:
        return [path]
    parts = part_paths(path)
    for part in parts:
        if not visible(part) or not part.is_file():
            raise SnowLLMError(f"{path.name}: missing GGUF part {part.name}")
    return parts


def is_gguf_file(path: pathlib.Path) -> bool:
    return path.suffix.lower() == ".gguf" or part_number(path.name) is not None


def gguf_files(root: pathlib.Path, pattern: str = "*") -> list[pathlib.Path]:
    return [p for p in root.glob(pattern) if is_gguf_file(p) and visible(p) and p.is_file()]


def models_in(d: pathlib.Path) -> list:
    return [p for p in gguf_files(d)
            if not p.name.lower().startswith(SIDECARS) and not unsharded_name(p.name).lower().endswith(".vision.gguf")]


def gguf_dir(root: pathlib.Path) -> pathlib.Path:
    if models_in(root):
        return root
    subs = sorted(d for d in root.iterdir() if visible(d) and d.is_dir() and models_in(d))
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
