# SPDX-License-Identifier: Apache-2.0
import json
import os
import re
import stat
from pathlib import Path

from .common import LAUNCHER, SnowLLMError

MAX_JSON_BYTES = 16 << 20
_DEVICE = re.compile(r'(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³])(?:\..*)?', re.I)


def relative_parts(name):
    if not isinstance(name, str) or re.search(r'[\x00-\x1f\\:*?"<>|]', name):
        raise SnowLLMError(f'Invalid model path: {name!r}')
    parts = name.split('/')
    if any(not p or p.endswith((' ', '.')) or (os.name == 'nt' and _DEVICE.fullmatch(p)) for p in parts):
        raise SnowLLMError(f'Invalid model path: {name!r}')
    return parts


def linked(path):
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def under(root: Path, name: str) -> Path:
    # Check every component before descending, including junctions on Windows.
    path = root
    for part in relative_parts(name):
        path /= part
        if linked(path):
            raise SnowLLMError(f'Refusing linked model path: {path}')
    return path


def model_file(root: Path, name: str) -> Path:
    # Native read-only snapshots can link to a shared blob store. Downloads always use under().
    return under(root, name) if LAUNCHER else root.joinpath(*relative_parts(name))


def visible(path):
    return not LAUNCHER or not linked(path)


def read_json(path):
    if linked(path) or not path.is_file():
        raise FileNotFoundError(path)
    with path.open('rb') as stream:
        return read_json_stream(stream)


def read_json_stream(stream):
    return json.loads(read_metadata(stream))


def read_metadata(stream):
    data = stream.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError('JSON metadata exceeds 16 MiB')
    return data
