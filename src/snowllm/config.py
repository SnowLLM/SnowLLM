# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

from . import settings
from .settings import (DEFAULT_RECIPES_URL, configured_value, default_config_path, models_directories,
                       normalize_model_directories, recipes_source, write_config)


def read_config(path: Path | None = None) -> dict:
    path = (path or default_config_path()).expanduser().resolve()
    values = settings.read_config(path)
    if "graph_backend" in values:
        level = values["graph_backend"]
        if type(level) is not int or level not in (0, 1, 2):
            raise ValueError(f"graph_backend in {path} must be 0, 1 or 2")
    for key in ("enable_profiler", "record_resource_history"):
        if key in values and not isinstance(values[key], bool):
            raise ValueError(f"{key} in {path} must be a boolean")
    for key in ("library_path", "disk_offload_dir"):
        if values.get(key) is not None and (not isinstance(values[key], str) or not values[key].strip()):
            raise ValueError(f"{key} in {path} must be a non-empty string or null")
    if values.get("moe_cache_dirs") is not None:
        values["moe_cache_dirs"] = normalize_expert_cache_dirs(values["moe_cache_dirs"], path.parent)
    return values


def normalize_expert_cache_dirs(value: str, base: Path) -> str:
    if not isinstance(value, str) or not all(part.strip() for part in value.split(os.pathsep)):
        raise ValueError("moe_cache_dirs must contain non-empty directory paths")
    paths = [(base / Path(part.strip()).expanduser()).resolve() for part in value.split(os.pathsep)]
    if len(set(paths)) != len(paths):
        raise ValueError("moe_cache_dirs must contain distinct directories")
    if any(os.pathsep in str(path) for path in paths):
        raise ValueError(f"expert cache directory paths cannot contain {os.pathsep!r}")
    return os.pathsep.join(map(str, paths))


def models_directory(path: Path | None = None, values: dict | None = None,
                     override: str | list[str] | None = None) -> tuple[Path, str]:
    directories, source = models_directories(path, values, override)
    return directories[0], source


def disk_offload_directory(path: Path | None = None, values: dict | None = None) -> Path | None:
    path = path or default_config_path()
    values = read_config(path) if values is None else values
    raw = values.get("disk_offload_dir")
    return (path.parent / Path(raw).expanduser()).resolve() if raw else None


def library_path(path=None, values=None):
    if values is None:
        values = read_config(path)
    return configured_value("library_path", "SNOWLLM_LIB", None, path, values, filesystem=True)


def bundled_library_path():
    """Locate the packaged default without importing a GPU/kernel module."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("snowllm_kernels")
    except (ImportError, ValueError):
        return None
    if not spec or not spec.origin:
        return None
    here = Path(spec.origin).parent
    for directory in (here, *(here.parent / tree / 'lib' for tree in ('build-release', 'build', 'build-win'))):
        for name in ('libsnowllm.so', 'snowllm.dll'):
            if (directory / name).is_file():
                return str(directory / name)
    return None
