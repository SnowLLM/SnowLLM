# SPDX-License-Identifier: Apache-2.0
"""CPU-only configuration shared by the CLI and daemon."""
import json
import os
from pathlib import Path
import sys
import tempfile


def default_config_path() -> Path:
    if custom := os.environ.get("SNOWLLM_CONFIG"):
        return Path(custom).expanduser().resolve()
    legacy = Path.home() / ".config" / "snowllm" / "config.json"
    if sys.platform == "win32":
        roaming = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        current = roaming / "SnowLLM" / "config.json"
        # Existing Windows daemon installations keep their saved configuration.
        return legacy if legacy.is_file() and not current.exists() else current
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "snowllm" / "config.json"


def read_config(path: Path | None = None) -> dict:
    path = (path or default_config_path()).expanduser().resolve()
    if not path.exists():
        return {}
    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"invalid JSON configuration at {path}: {exc}") from exc
    if not isinstance(values, dict):
        raise ValueError(f"configuration at {path} must be a JSON object")
    if "models_dir" in values and (not isinstance(values["models_dir"], str) or not values["models_dir"].strip()):
        raise ValueError(f"models_dir in {path} must be a non-empty string")
    if "models_dirs" in values:
        if not isinstance(values['models_dirs'], list):
            raise ValueError(f'models_dirs in {path} must be a list of paths')
        _model_paths(values['models_dirs'], 'models_dirs')
    for key in ("enable_profiler", "record_resource_history"):
        if key in values and not isinstance(values[key], bool):
            raise ValueError(f"{key} in {path} must be a boolean")
    for key in ("recipes_url", "library_path", "disk_offload_dir"):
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


def _model_paths(value, name):
    paths = [value] if isinstance(value, (str, os.PathLike)) else value
    if not isinstance(paths, (list, tuple)) or not paths or any(
            not isinstance(item, (str, os.PathLike)) or not str(item).strip() for item in paths):
        raise ValueError(f'{name} must be a non-empty list of non-empty paths')
    return [os.fspath(item) for item in paths]


def normalize_model_directories(value, base: Path | None = None) -> list[Path]:
    result, seen = [], set()
    for item in _model_paths(value, 'model directories'):
        directory = Path(item).expanduser()
        if base is not None and not directory.is_absolute():
            directory = base / directory
        directory = directory.resolve()
        identity = os.path.normcase(str(directory))
        if identity not in seen:
            result.append(directory)
            seen.add(identity)
    return result


def models_directories(path: Path | None = None, values: dict | None = None,
                       override: str | list[str] | None = None) -> tuple[list[Path], str]:
    path = (path or default_config_path()).expanduser().resolve()
    values = read_config(path) if values is None else values
    if override is not None and override != '':
        raw, source = override, "command-line"
    elif environment := os.environ.get("SNOWLLM_MODEL_DIRS"):
        try:
            raw = json.loads(environment)
        except ValueError as exc:
            raise ValueError('SNOWLLM_MODEL_DIRS must be a JSON array of paths') from exc
        if not isinstance(raw, list):
            raise ValueError('SNOWLLM_MODEL_DIRS must be a JSON array of paths')
        _model_paths(raw, 'SNOWLLM_MODEL_DIRS')
        source = 'environment'
    elif environment := os.environ.get("SNOWLLM_MODELS"):
        raw, source = environment, "environment"
    elif values.get('models_dirs') is not None:
        raw, source = values['models_dirs'], 'config'
    elif values.get("models_dir"):
        raw, source = values["models_dir"], "config"
    else:
        raw, source = "~/models", "default"
    return normalize_model_directories(raw, path.parent if source == 'config' else None), source


def models_directory(path: Path | None = None, values: dict | None = None,
                     override: str | list[str] | None = None) -> tuple[Path, str]:
    directories, source = models_directories(path, values, override)
    return directories[0], source


def disk_offload_directory(path: Path | None = None, values: dict | None = None) -> Path | None:
    path = path or default_config_path()
    values = read_config(path) if values is None else values
    raw = values.get("disk_offload_dir")
    return (path.parent / Path(raw).expanduser()).resolve() if raw else None


def write_config(path: Path, values: dict) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".config-", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            json.dump(values, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


DEFAULT_RECIPES_URL = "https://snowllm.dev/recipe-v3.json"


def configured_value(key: str, environment: str, default=None, path: Path | None = None,
                     values: dict | None = None, override: str | None = None,
                     filesystem: bool = False) -> tuple[str | None, str]:
    path = (path or default_config_path()).expanduser().resolve()
    values = read_config(path) if values is None else values
    if override:
        raw, source = override, "command-line"
    elif raw := os.environ.get(environment):
        source = "environment"
    elif raw := values.get(key):
        source = "config"
    else:
        raw, source = default, "default"
    if raw and (filesystem or (key == "recipes_url" and not raw.startswith(("http://", "https://")))):
        resolved = Path(raw).expanduser()
        if source == "config" and not resolved.is_absolute():
            resolved = path.parent / resolved
        raw = str(resolved.resolve())
    return raw, source


def recipes_source(path=None, values=None, override=None):
    url, source = configured_value("recipes_url", "SNOWLLM_RECIPES_URL", DEFAULT_RECIPES_URL,
                                   path, values, override)
    if source == "config" and url in ("https://snowllm.dev/recipe.json", "https://snowllm.dev/recipe-v2.json"):
        url = DEFAULT_RECIPES_URL
    return url, source


def library_path(path=None, values=None):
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
