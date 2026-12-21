# SPDX-License-Identifier: Apache-2.0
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
    url = values.get('recipes_url')
    if url is not None and (not isinstance(url, str) or not url.strip()):
        raise ValueError(f"recipes_url in {path} must be a non-empty string or null")
    if values.get('hf_endpoint') is not None:
        values['hf_endpoint'] = normalize_hf_endpoint(values['hf_endpoint'])
    if 'recipe_sources' in values:
        values['recipe_sources'] = recipe_sources(path, values['recipe_sources'])
    return values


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


def atomic_write(path: Path, text: str | bytes, *, sync=False):
    binary = isinstance(text, bytes)
    stream = tempfile.NamedTemporaryFile(mode="wb" if binary else "w", encoding=None if binary else "utf-8",
                                         dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
            if sync:
                stream.flush()
                os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_config(path: Path, values: dict) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(values, ensure_ascii=False, indent=2) + "\n", sync=True)


DEFAULT_RECIPES_URL = "https://snowllm.dev/recipe-v3.json"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"


def normalize_hf_endpoint(value):
    from .hub.download import DownloadError, origin
    url = value.strip() if isinstance(value, str) else ''
    try:
        origin(url)
        if any(ch in url for ch in '?#\\'):
            raise ValueError
    except (ValueError, DownloadError):
        raise ValueError('Enter an HTTP or HTTPS endpoint without credentials, query or fragment.') from None
    return url.rstrip('/')


def hf_endpoint(values=None):
    if url := os.environ.get('HF_ENDPOINT'):
        return normalize_hf_endpoint(url), 'environment'
    if url := (read_config() if values is None else values).get('hf_endpoint'):
        return url, 'config'
    return DEFAULT_HF_ENDPOINT, 'default'


def hf_token_path(path):
    return path.with_name(path.name + '.hf-token')


def hf_credentials(path):
    try:
        return json.loads(hf_token_path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def _hf_change(path, config, changes):
    if not {'hf_endpoint', 'hf_token', 'hf_send_token'}.intersection(changes):
        return None
    if 'hf_endpoint' in changes:
        url = changes.pop('hf_endpoint')
        if url in (None, ''):
            config.pop('hf_endpoint', None)
        else:
            config['hf_endpoint'] = normalize_hf_endpoint(url)
    endpoint = hf_endpoint(config)[0]
    old = hf_credentials(path)
    approved = old.get('mirror') == endpoint
    allow = changes.pop('hf_send_token', approved)
    if not isinstance(allow, bool):
        raise ValueError('hf_send_token must be a boolean')
    # A management client may authorize a new mirror only with a token it supplies.
    if allow and not approved and not changes.get('hf_token'):
        raise ValueError('Enter the HF token to authorize this mirror.')
    token = changes.pop('hf_token', old.get('token'))
    if token is not None and (not isinstance(token, str) or not token.isascii() or
                              not token.isprintable() or any(c.isspace() for c in token)):
        raise ValueError('Enter an HF token without spaces or line breaks.')
    if not token:
        return {}
    data = {'token': token}
    if allow and endpoint != DEFAULT_HF_ENDPOINT:
        data['mirror'] = endpoint
    return data


def save_settings(path, config, credentials):
    if credentials is not None:
        if credentials:
            write_config(hf_token_path(path), credentials)
        else:
            hf_token_path(path).unlink(missing_ok=True)
    write_config(path, config)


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


_FORMER_DEFAULTS = ("https://snowllm.dev/recipe.json", "https://snowllm.dev/recipe-v2.json",
                    "https://snowllm.dev/recipe-v3.json")


def initialize_config(path, values):
    if _implicit_catalogue(values):
        values.pop('recipes_url')
        values.pop('library_path')
    elif path.exists():
        return
    write_config(path, values)


def _implicit_catalogue(values):
    # Previous versions wrote all three defaults together on first launch.
    return ('models_dir' in values and 'library_path' in values and values['library_path'] is None
            and values.get('recipes_url') in _FORMER_DEFAULTS)


def recipes_source(path=None, values=None, override=None):
    values = read_config(path) if values is None else values
    return configured_value("recipes_url", "SNOWLLM_RECIPES_URL", DEFAULT_RECIPES_URL,
                            path, {} if _implicit_catalogue(values) else values, override)


def source_url(entry):
    return entry['url'] if isinstance(entry, dict) else entry


def recipe_sources(path, entries):
    if not isinstance(entries, list):
        raise ValueError('recipe_sources must be a list of URLs or JSON file paths')
    result, seen = [], {DEFAULT_RECIPES_URL}
    for entry in entries:
        name = ''
        if isinstance(entry, dict):
            name = entry.get('name', '')
            if not isinstance(name, str) or entry.keys() - {'url', 'name'}:
                raise ValueError('Expected a recipe URL or path and an optional name.')
            name = name.strip()
            entry = entry.get('url')
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError('Enter a URL or JSON file path.')
        value = entry.strip()
        if value.startswith(('http://', 'https://')):
            from .hub.download import DownloadError, origin
            try:
                origin(value)
            except (DownloadError, ValueError):
                raise ValueError('Enter an HTTP or HTTPS URL without embedded credentials.') from None
        else:
            value = str((path.parent / Path(value).expanduser()).resolve())
        if value in seen:
            raise ValueError('This recipe source already exists.')
        seen.add(value)
        result.append(dict(url=value, name=name) if name else value)
    return result


def storage_status(path, config, models=None, catalogue=None, *, credentials=None):
    from .hub.recipes import bundle_directory
    roots, source = models_directories(path, config, models)
    url, origin = recipes_source(path, config, catalogue)
    endpoint, endpoint_source = hf_endpoint(config)
    if credentials is None:
        credentials = hf_credentials(path)
    sources = list(config.get('recipe_sources', []))
    saved = config.get('recipes_url')
    if saved:
        if not saved.startswith(('http://', 'https://')):
            saved = str((path.parent / Path(saved).expanduser()).resolve())
        if saved != DEFAULT_RECIPES_URL and saved not in map(source_url, sources):
            sources.append(saved)
    return dict(config_file=str(path), models_dir=str(roots[0]), models_dirs=list(map(str, roots)),
                recipe_sources=sources, bundled_recipes_dir=str(bundle_directory()),
                hf_endpoint=endpoint, hf_endpoint_source=endpoint_source,
                hf_token_saved=bool(credentials.get('token')), hf_send_token=credentials.get('mirror') == endpoint,
                saved_hf_endpoint=config.get('hf_endpoint'), default_hf_endpoint=DEFAULT_HF_ENDPOINT,
                models_dir_source=source, saved_models_dir=config.get('models_dir'),
                saved_models_dirs=config.get('models_dirs'), recipes_url=url, recipes_url_source=origin,
                saved_recipes_url=saved, default_recipes_url=DEFAULT_RECIPES_URL)


class ModelDirectoryConflict(ValueError):
    def __init__(self, template, *paths):
        self.template = template
        self.paths = list(map(str, paths))
        super().__init__(template.format(*self.paths))


def configure_storage(updated, config_path, directory, settings, check_directory=None):
    directories = settings.pop('models_dirs', None)
    if directories is not None or directory is not None:
        if directory is not None and not isinstance(directory, str):
            raise ValueError("models_dir must be a path")
        if directories is not None and not isinstance(directories, list):
            raise ValueError('models_dirs must be a list of paths')
        paths = normalize_model_directories(directories if directories is not None else directory,
                                            config_path.parent)
        if directories is not None and directory is not None and normalize_model_directories(
                directory, config_path.parent)[0] != paths[0]:
            raise ValueError('models_dir must match the first models_dirs entry')
        roots = set(paths)
        for path in paths:
            if check_directory:
                check_directory(path)
            for parent in path.parents:
                if parent in roots:
                    raise ModelDirectoryConflict(
                        'Cannot save. Model directory "{0}" is inside "{1}". Choose separate directories.',
                        path, parent)
            if path.exists() and not path.is_dir():
                raise ValueError(f'model directory is not a directory: {path}')
        path = paths[0]
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
        updated["models_dir"] = str(path)
        if directories is None:
            updated.pop('models_dirs', None)
        else:
            updated['models_dirs'] = list(map(str, paths))
    credentials = _hf_change(config_path, updated, settings)
    if 'recipe_sources' in settings:
        sources = recipe_sources(config_path, settings.pop('recipe_sources'))
        if sources:
            updated['recipe_sources'] = sources
        else:
            updated.pop('recipe_sources', None)
    if 'recipes_url' in settings:
        value = settings.pop('recipes_url')
        if updated.get('library_path') is None:
            updated.pop('library_path', None)
        if value is None or value == '':
            updated.pop('recipes_url', None)
            return credentials
        if not isinstance(value, str) or not value.strip():
            raise ValueError("recipes_url must be a non-empty string")
        value = value.strip()
        if not value.startswith(('http://', 'https://')):
            path = (config_path.parent / Path(value).expanduser()).resolve()
            if not path.is_file():
                raise ValueError(f"recipes_url file does not exist: {path}")
            value = str(path)
        updated['recipes_url'] = value
    return credentials
