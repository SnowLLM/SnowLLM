# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import fnmatch
import glob
import hashlib
import http.client
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
from collections.abc import Callable

from .. import term
from .._version import __version__
from ..common import COMMAND, DEFAULT_CONTEXT_TARGET, DEFAULT_MAX_NUM_SEQS, LAUNCHER, SnowLLMError
from ..model_files import linked, model_file, read_json, read_json_stream, read_metadata, relative_parts, under, visible
from ..settings import (DEFAULT_HF_ENDPOINT, DEFAULT_RECIPES_URL, atomic_write, default_config_path,
                        hf_credentials, hf_endpoint, models_directories, read_config, recipe_sources, recipes_source,
                        source_url)
from .download import DEFAULT_JOBS, PART_SUFFIX, USER_AGENT, Blob, fetch, held, human, open_http, origin
from .model_recipes import expand, recommended, version

if not LAUNCHER:
    from .serving import checkpoint, fetched_bytes, locate, shortfall, validate_placement

CATALOGUE_URL = DEFAULT_RECIPES_URL
CATALOGUE_TTL = 3600.0
BUNDLE_HELP = (f"To view recipes bundled with this wheel, use `{COMMAND} recipes --bundle`; "
               "use `b/RECIPE` to pull or run a bundled recipe.")
DEFAULT_CONTEXT = DEFAULT_CONTEXT_TARGET
DEFAULT_SLOTS = DEFAULT_MAX_NUM_SEQS
SCHEMA = 3
MANIFEST = "snowllm-recipe.json"
_PROFILE_DIR = ".snowllm-recipes"
SETTABLE = (
    "num_spec", "mtp_head", "mtp_head_shortlist", "mtp_head_shortlist_quant",
    "mtp_adaptive", "mtp_prompt_lookup", "mtp_tool_draft",
    "max_model_len", "max_num_seqs", "max_num_batched_tokens", "device_map",
    "vision_placement", "dflash_p_min", "dflash", "dflash_block", "dflash_adaptive", "dspark_adaptive", "kv_cache_dtype",
    "max_gpu_mem_util", "max_gpu_mem_gib", "max_host_mem_util", "max_host_mem_gib", "max_disk_mem_gib",
    "prefix_memory_ratio", "mtp_window", "mtp_sinks", "moe_cache_experts", "moe_cache_mode",
    "offload_ratio", "host_offload", "host_alloc", "enforce_eager", "limit_mm_per_prompt",
)
SUPPORTED = "supported"
COMING_SOON = "coming soon"
RECIPE_TYPES = {
    "qwen38fn": "Qwen3.8 Flash-Next",
    "minicpm": "MiniCPM",
    "qwen35moe": "Qwen 35B MoE",
    "lfm": "LFM",
    "deepseek": "DeepSeek",
    "glm": "GLM",
    "qwen35dense": "Qwen 27B Dense",
    "mineru": "MinerU",
    "inkling": "Inkling",
}
RECOMMENDED = (("simple tasks", ("qwen3.6-35b-a3b-fp8-dflash",
                                  "qwen3.6-35b-a3b-q4-k-xl-dflash")),
               ("complex tasks", ("qwen3.8-flash-next-iq4-xs",)))


def hub_repository(value, revision, base):
    if not isinstance(value, str) or not 1 <= len(value) <= 4096 or not isinstance(revision, str) or len(revision) > 256:
        raise ValueError('Invalid repository ID or revision.')
    value = value.strip().rstrip('/')
    if '://' in value:
        url = urllib.parse.urlsplit(value)
        if value.startswith(base + '/'):
            path = url.path[len(urllib.parse.urlsplit(base).path):]
        elif url.scheme == 'https' and url.netloc.lower() in ('huggingface.co', 'www.huggingface.co', 'hf.co'):
            path = url.path
        else:
            raise ValueError('Enter a Hugging Face model URL or owner/repo.')
        parts = path.strip('/').split('/')
        if len(parts) > 2:
            if len(parts) < 4 or parts[2] not in ('tree', 'blob', 'resolve'):
                raise ValueError('Invalid Hugging Face model URL.')
            revision = revision or urllib.parse.unquote(parts[3])
        value = '/'.join(parts[:2])
    revision = revision.strip() or 'main'
    if not re.fullmatch(r'[\w-][\w.-]*/[\w-][\w.-]*', value, re.ASCII) or '..' in value:
        raise ValueError('Enter a Hugging Face model ID such as owner/repo.')
    if not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)*', revision, re.ASCII) or any(
            p in ('.', '..') for p in revision.split('/')):
        raise ValueError('Invalid model revision.')
    return value, revision


def endpoint() -> str:
    return hf_endpoint()[0]


def models_root() -> pathlib.Path:
    return models_roots()[0]


def models_roots(root=None) -> list[pathlib.Path]:
    if root is not None:
        values = [root] if isinstance(root, (str, os.PathLike)) else root
        return [pathlib.Path(value).expanduser() for value in values]
    try:
        return models_directories()[0]
    except (OSError, ValueError) as exc:
        raise SnowLLMError(str(exc)) from exc


def cache_dir() -> pathlib.Path:
    base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return pathlib.Path(base).expanduser() / "snowllm"


def token_path() -> pathlib.Path:
    home = os.environ.get("HF_HOME") or "~/.cache/huggingface"
    return pathlib.Path(home).expanduser() / "token"


def token(url=DEFAULT_HF_ENDPOINT, config_path=None) -> str | None:
    destination = origin(url)
    trusted = destination == origin(os.environ.get('HF_ENDPOINT') or DEFAULT_HF_ENDPOINT)
    if trusted:
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            if v := os.environ.get(name):
                return v.strip()
    path = config_path or default_config_path()
    credentials = hf_credentials(path)
    mirror = credentials.get('mirror')
    if credentials.get('token') and (
            destination == origin(DEFAULT_HF_ENDPOINT) or
            (mirror and destination == origin(mirror) and url.startswith(mirror + '/')
             and hf_endpoint(read_config(path))[0] == mirror)):
        return credentials['token']
    if not trusted:
        return None
    try:
        return token_path().read_text().strip() or None
    except OSError:
        return None


def headers(url: str, config_path=None) -> dict[str, str]:
    h = {"User-Agent": USER_AGENT}
    if t := token(url, config_path):
        h["Authorization"] = f"Bearer {t}"
    return h


class Source:
    def __init__(self, raw: dict) -> None:
        self.repo = raw.get("repo", "")
        self.revision = raw.get("revision", "main")
        self.include = raw.get("include") or ["*"]
        self.exclude = raw.get("exclude") or []
        self.subdir = raw.get("subdir", "")

    def __str__(self) -> str:
        return f"{self.repo}@{self.revision}"


class Recipe:
    def __init__(self, raw: dict, *, bundle: bool = False, from_receipt: bool = False) -> None:
        self.raw = raw
        self.from_receipt = from_receipt
        self.runtime = raw.get('runtime', 'llm')
        if self.runtime not in ('llm', 'mineru'):
            raise SnowLLMError(f'unsupported recipe runtime: {self.runtime!r}')
        self.bundle = bundle
        self.id = raw["id"]
        self.serve_as = raw.get("serve_as", "")
        self.model = raw.get("model", self.id)
        self.precision = raw.get("precision", "")
        self.dir = raw.get("dir", self.id)
        self.summary = raw.get("summary", "")
        self.spec = raw.get("spec", "")
        self.status = raw.get("status", SUPPORTED)
        if self.status not in (SUPPORTED, COMING_SOON):
            raise SnowLLMError(f"recipe {self.id!r} has an unknown status: {self.status!r}")
        self.requires = str(raw.get("requires", ""))
        self.note = raw.get("note", "")
        self.bytes = int(raw.get("bytes", 0))
        self.priority = int(raw.get("priority", 0))
        self.files = raw.get("files") or []
        self.defaults = dict(raw.get("defaults") or {})
        if not self.stale:
            self._validate_defaults()
        self.local_path = pathlib.Path(raw['local_path']).expanduser() if 'local_path' in raw else None
        self.sources = [Source(raw)] if raw.get("repo") and not self.local_path else []
        self.sources.extend(Source(item) for item in raw.get("sources") or [])
        if not self.sources and not self.files and not self.local_path:
            raise SnowLLMError(f"recipe {self.id!r} names neither a repo nor any files")
        self.repo = self.sources[0].repo if self.sources else ("TBD" if self.local_path else "")
        self.revision = self.sources[0].revision if self.sources else "main"
        if len(relative_parts(self.dir)) != 1:
            raise SnowLLMError(f"recipe {self.id!r} has an unusable dir {self.dir!r}")
        for source in self.sources:
            if not source.repo:
                raise SnowLLMError(f"recipe {self.id!r} has a source with no repo")
            if source.subdir:
                relative_parts(source.subdir)
        for entry in self.files:
            relative_parts(entry["path"])
            if entry.get("url") is not None:
                origin(entry["url"])
            if type(entry.get("size")) is not int or entry["size"] < 0:
                raise SnowLLMError(f"invalid file size in {self.id!r}")

    def _validate_defaults(self):
        for old, new, label in (
            ('disk_offload_gpu_cache_experts', 'moe_cache_experts', 'GPU expert cache sizes'),
            ('gpu_memory_utilization', 'max_gpu_mem_util', 'GPU memory limits'),
        ):
            if old in self.defaults:
                value = self.defaults.pop(old)
                if self.defaults.setdefault(new, value) != value:
                    raise SnowLLMError(f"recipe {self.id!r} sets conflicting {label}")
        for key in self.defaults:
            if key not in SETTABLE:
                raise SnowLLMError(
                    f"recipe {self.id!r} sets {key!r}, which is not a recipe's to set. "
                    f"One of: {', '.join(SETTABLE)}")
        if not LAUNCHER:
            validate_placement(self.defaults)

    @property
    def ref(self) -> str:
        return f"b/{self.id}" if self.bundle else self.id

    @property
    def servable(self) -> bool:
        return self.status == SUPPORTED and not self.stale

    @property
    def stale(self) -> bool:
        return bool(self.requires and __version__) and version(__version__) < version(self.requires)

    @property
    def state(self) -> str:
        if self.status == COMING_SOON:
            return COMING_SOON
        return f"needs {self.requires}" if self.stale else SUPPORTED

    def path(self, root: pathlib.Path | None = None) -> pathlib.Path:
        if self.local_path and not self.sources:
            return self.local_path
        return (root or models_root()) / self.dir

    def offline(self):
        if not self.files:
            return self.raw
        files = []
        for item in self.files:
            entry = {key: item[key] for key in ("path", "size", "sha256", "source_id") if key in item}
            if url := item.get("url"):
                entry["source_id"] = hashlib.sha256(url.encode()).hexdigest()
            files.append(entry)
        return {**self.raw, "files": files, "source_digest": source_digest(self)}

    def source(self) -> str:
        named = list(dict.fromkeys(str(s) for s in self.sources))
        return " + ".join(named) if named else "snowllm.dev"


def recipe_rank(raw: dict, client: str) -> tuple:
    unavailable = (raw.get("status", SUPPORTED) != SUPPORTED
                   or (bool(client) and version(str(raw.get("requires") or "0")) > version(client)))
    return (-int(raw.get("priority", 0)), unavailable, int(raw.get("bytes", 0)), raw["id"])


def _fetch_json(url: str, *, config_path=None) -> tuple[dict, http.client.HTTPResponse]:
    return fetch_metadata(url, config_path, read_json_stream)


def fetch_metadata(url, config_path, read, *, redirect_paths=None):
    try:
        with open_http(url, headers(url, config_path), redirect_paths=redirect_paths) as r:
            return read(r), r
    except urllib.error.HTTPError as e:
        detail = {401: " (needs a token: set HF_TOKEN)",
                  403: " (this repository is gated; accept its terms, then set HF_TOKEN)",
                  404: " (no such repository or revision)"}.get(e.code, "")
        raise SnowLLMError(f"{origin(url)[1]}: HTTP {e.code}{detail}") from e
    except (urllib.error.URLError, TimeoutError, ValueError, RecursionError) as e:
        raise SnowLLMError(f"{origin(url)[1]}: {e}") from e


def cached_at(url: str) -> pathlib.Path:
    tag = hashlib.sha256(url.encode()).hexdigest()[:12]
    return cache_dir() / f"recipe-{tag}.json"


def _installed_profiles(directory: pathlib.Path, *, bundle: bool = False) -> list[Recipe]:
    profiles = {}
    profiles_dir = directory / _PROFILE_DIR
    extra = [] if linked(profiles_dir) else sorted(profiles_dir.glob("*.json"))
    for receipt in (directory / MANIFEST, *extra):
        try:
            raw = read_json(receipt)
            if 'local_path' in raw or raw.get('id', '').startswith('local/'):
                continue
            if LAUNCHER and any("url" in item for item in raw.get("files", ())):
                continue
            recipe = Recipe({**raw, "dir": directory.name or raw["id"]}, bundle=bundle, from_receipt=True)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, SnowLLMError):
            continue
        profiles[recipe.id] = recipe
    return list(profiles.values())


def on_disk(root=None) -> list[Recipe]:
    profiles = {}
    for directory in models_roots(root):
        for d in sorted(directory.glob("*")):
            if not visible(d) or not d.is_dir():
                continue
            for recipe in _installed_profiles(d):
                profiles.setdefault(recipe.id, recipe)
    return list(profiles.values())


def bundle_directory() -> pathlib.Path:
    directory = pathlib.Path(__file__).with_name("bundle")
    if not directory.is_dir():
        directory = pathlib.Path(__file__).resolve().parents[3] / "recipes-v3"
    return directory


def bundled_models() -> list[dict]:
    directory = bundle_directory()
    try:
        entries = [json.loads(path.read_text(encoding="utf-8"))
                   for path in sorted(directory.glob("*.json"))]
    except (OSError, ValueError) as exc:
        raise SnowLLMError(f"bundled recipes: {exc}") from exc
    if not entries:
        raise SnowLLMError("no bundled recipes found; reinstall snowllm")
    return entries


def _bundled_entries() -> list[dict]:
    return _model_entries(bundled_models(), "bundled recipes")


def catalogue_for_display(book, url, *, bundle, packaged=None):
    if bundle:
        return [(r, r.raw.get("type")) for r in book]
    if packaged is None:
        try:
            packaged = _bundled_entries()
        except SnowLLMError:
            packaged = []
    bundled = {entry["id"]: entry for entry in packaged}
    if bundled and url == CATALOGUE_URL:
        book = sorted(book, key=lambda r: recipe_rank(bundled.get(r.id, r.raw), __version__))
    return [(r, r.raw.get("type") or bundled.get(r.id, {}).get("type")) for r in book]


def catalogue(url: str | None = None, refresh: bool = False, *, bundle: bool = False,
              roots: list[pathlib.Path] | None = None, quiet: bool = False) -> list[Recipe]:
    if not quiet and os.getenv("SNOWLLM_SANDBOX_CHILD") != "1":
        print(f"{term.stamp()} {BUNDLE_HELP}", file=sys.stderr, flush=True)
    if bundle:
        book = _catalogue({"recipes": _bundled_entries()}, "bundled recipes", bundle=True)
        return sorted(book, key=lambda recipe: recipe_rank(recipe.raw, __version__))
    try:
        url = recipes_source(override=url)[0]
    except (OSError, ValueError) as exc:
        raise SnowLLMError(str(exc)) from exc
    return _load_catalogue(url, refresh, roots, raw_only=False)


def check_sources(path, previous, entries, selected=None):
    known = set(map(source_url, previous))
    for url in map(source_url, recipe_sources(path, entries)):
        if url not in known or url == selected:
            catalogue(url, roots=[], quiet=True)


def catalogue_data(url, refresh=False, roots=None):
    return _load_catalogue(url, refresh, roots, raw_only=True)


def _as_catalogue(raw):
    if isinstance(raw, dict) and raw.get('schema') == 3 and 'id' in raw and 'presets' in raw:
        return {'schema': 3, 'models': [raw]}
    return raw


def _load_catalogue(url, refresh, roots, *, raw_only):
    if not url.startswith(("http://", "https://")):
        return _read_catalogue(pathlib.Path(url).expanduser(), url, raw_only)

    cached = cached_at(url)
    try:
        if not refresh and time.time() - cached.stat().st_mtime < CATALOGUE_TTL:
            return _read_catalogue(cached, url, raw_only)
    except OSError:
        pass
    try:
        if LAUNCHER:
            raw, _ = fetch_metadata(url, None, read_metadata)
        else:
            raw, _ = _fetch_json(url)
    except SnowLLMError:
        if LAUNCHER and refresh:
            raise
        warning = f"{term.stamp()} {term.paint(origin(url)[1], term.YELLOW)} is unreachable"
        if cached.exists():
            print(f"{warning}; using the catalogue cached at {cached}", file=sys.stderr)
            return _read_catalogue(cached, url, raw_only)
        if not (installed := on_disk(roots)):
            if url == CATALOGUE_URL and not refresh and not raw_only:
                print(f"{warning}; using bundled recipes", file=sys.stderr)
                return [Recipe(raw) for raw in _bundled_entries()]
            raise
        print(f"{warning} and nothing is cached; going by the "
              f"{len(installed)} locally installed recipe(s)", file=sys.stderr)
        return installed
    result = _parse_catalogue(raw, url, raw_only)
    cached.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(cached, raw if LAUNCHER else json.dumps(_as_catalogue(raw)))
    return result


def _read_catalogue(path, url, raw_only):
    try:
        with path.open("rb") as stream:
            raw = read_metadata(stream) if LAUNCHER else read_json_stream(stream)
    except (OSError, ValueError, RecursionError) as exc:
        raise SnowLLMError(f"{url}: {exc}") from exc
    return _parse_catalogue(raw, url, raw_only)


def _parse_catalogue(raw, url, raw_only):
    if LAUNCHER:
        from .. import metadata
        # Revalidate the normalized entries at the host's filesystem boundary.
        raw = {'schema': SCHEMA, 'recipes': metadata.catalogue(raw, url == CATALOGUE_URL)}
    else:
        raw = _as_catalogue(raw)
    book = _catalogue(raw, url)
    return raw if raw_only else book


def _model_entries(models, source):
    rows = []
    for model in models:
        try:
            if model['schema'] != 3:
                raise ValueError('expected a v3 model recipe')
            rows.extend(expand(model))
        except (KeyError, TypeError, ValueError) as exc:
            raise SnowLLMError(f"{source}: invalid model recipe {model.get('id')!r}: {exc}") from exc
    return rows


def _catalogue(raw: dict, url: str, *, bundle: bool = False) -> list[Recipe]:
    if not isinstance(raw, dict) or not isinstance(raw.get("models", raw.get("recipes")), list):
        raise SnowLLMError("Expected a catalogue containing models or recipes")
    if int(raw.get("schema", 0)) > SCHEMA:
        raise SnowLLMError(
            f"{url} is schema {raw['schema']}, this snowllm understands {SCHEMA}. "
            f"Upgrade: pip install --upgrade {'snowllm-sandbox' if LAUNCHER else 'snowllm'}")
    try:
        entries = _model_entries(raw["models"], url) if "models" in raw else raw["recipes"]
        if any("local_path" in r or r.get("id", "").startswith("local/") for r in entries):
            raise SnowLLMError("local/ references are reserved for local recipes")
        out = [Recipe(r, bundle=bundle) for r in entries]
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise SnowLLMError("Invalid catalogue entry") from exc
    seen = {r.id for r in out}
    if len(seen) != len(out):
        raise SnowLLMError(f"{url} lists the same recipe id twice")
    if 'models' in raw:
        # Older v3 feeds have no byte count for newly inherited combinations.
        missing = {r.id: r for r in out if r.raw.get('variant') and not r.bytes and r.repo != 'TBD'}
        # The initial official v3 feed listed only the preset's block size for DFlash.
        fixed_blocks = {r.id: r for r in out if url == CATALOGUE_URL and r.spec in ('dflash', 'dflash2')
                        and r.raw.get('parameters', {}).get('dflash_block') in ({'values': [0]}, {'values': [4]})}
        missing_heads = {r.id: r for r in out if url == CATALOGUE_URL and 'vision_head' not in r.raw}
        if missing or fixed_blocks or missing_heads:
            try:
                packaged = _bundled_entries()
            except SnowLLMError:
                packaged = []
            for entry in packaged:
                head = missing_heads.get(entry['id']) if 'vision_head' in entry else None
                recipe = missing.get(entry['id']) or fixed_blocks.get(entry['id']) or head
                if not recipe or source_digest(recipe) != source_digest(Recipe(entry)):
                    continue
                if recipe.id in missing and entry.get('bytes'):
                    recipe.bytes = recipe.raw['bytes'] = entry['bytes']
                if head:
                    recipe.raw.update({key: entry[key] for key in ('vision_head', 'vision_file', 'vision_heads') if key in entry})
                block_rule = entry.get('parameters', {}).get('dflash_block')
                if recipe.id in fixed_blocks and block_rule and block_rule.get('type') == 'integer':
                    recipe.raw['parameters'] = {**recipe.raw['parameters'], 'dflash_block': block_rule}
    return out


def with_vision(recipe: Recipe, choice: str) -> Recipe:
    raw = recipe.raw
    heads = raw.get('vision_heads', {})
    selected = next((key for key in (*heads, 'none') if key.casefold() == choice.casefold()), None)
    if not heads or selected is None or 'vision_base' in raw:
        raise SnowLLMError(f"{recipe.id} has no vision head {choice!r}")
    previous = raw['vision_head']
    if selected == previous:
        return recipe
    old = heads.get(previous, {})
    new = heads.get(selected, {})
    include = [name for name in raw['include'] if name != old.get('file')]
    sources = list(raw.get('sources', []))
    local = recipe.id.startswith('local/')
    if old and raw.get('vision_file') == 'vision/' + old['file']:
        sources = [s for s in sources if not (s.get('subdir') == 'vision' and s.get('include') == [old['file']])]
    path = 'none'
    included = new.get('file') in include
    if local and new.get('local_path'):
        path = new['local_path']
    elif included:
        path = new['file']
    elif new:
        path = 'vision/' + new['file']
        sources.append(dict(repo=new.get('repo', recipe.repo) if local else recipe.repo,
                            revision=new.get('revision', recipe.revision) if local else recipe.revision,
                            subdir='vision', include=[new['file']]))
    size = recipe.bytes
    if size or local:
        if not included and not (local and new.get('local_path')):
            size += new.get('bytes', 0)
        if not (local and old.get('local_path')):
            size -= old.get('bytes', 0)
    return Recipe({**raw, 'id': recipe.id + ':vision=' + selected.lower(),
                   'vision_base': recipe.id, 'vision_head': selected, 'vision_file': path,
                   'include': include, 'sources': sources, 'bytes': size,
                   'modalities': ['text', 'image'] if new else ['text']}, bundle=recipe.bundle)


def find(name: str, recipes: list[Recipe], *, memory_gib=None) -> Recipe:
    if name.startswith("b/"):
        recipes = [r for r in recipes if r.bundle]
        name = name[2:]
    for r in recipes:
        if name in (r.id, r.ref):
            return r
    base, separator, choice = name.rpartition(':vision=')
    if separator:
        return with_vision(find(base, recipes, memory_gib=memory_gib), choice)
    parts = name.casefold().split(':')
    if len(parts) == 3 and '@' in parts[2]:
        model, variant, label = parts
        matches = [r for r in recipes if r.raw.get('model_id') == model and r.raw.get('variant') == variant
                   and r.raw.get('spec_label', '').casefold() == label]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise SnowLLMError(f"{name!r} matches multiple recipes: {', '.join(r.ref for r in matches)}")
    candidates = [r for r in recipes if r.raw.get('model_id') == (name if name.startswith('local/') else name.lower())]
    if candidates:
        return recommended(name, candidates, memory_gib)
    if name.startswith('local/'):
        raise SnowLLMError(f"unknown local recipe or preset {name!r}")
    near = [r for r in recipes if name.casefold() in r.id.casefold()]
    # A new preset can contain a shorthand that uniquely identified a flat recipe.
    legacy = [r for r in near if 'model_id' not in r.raw]
    if len(legacy) == 1:
        return legacy[0]
    if len(near) == 1:
        return near[0]
    hint = f" Did you mean: {', '.join(r.id for r in near)}?" if near else ""
    raise SnowLLMError(f"no recipe {name!r}.{hint} `{COMMAND} recipes` lists them all.")


def _keep(path: str, include: list[str], exclude: list[str]) -> bool:
    if not any(fnmatch.fnmatchcase(path, p) for p in include):
        return False
    return not any(fnmatch.fnmatchcase(path, p) for p in exclude)


def tree(repo: str, revision: str, *, base=None, config_path=None) -> list[dict]:
    def fetch(url):
        return _fetch_json(url, config_path=config_path)
    return collect_tree(tree_pages(repo, revision, base or endpoint(), fetch))


def tree_pages(repo, revision, base, fetch, *, same_path=False):
    url = (f"{base}/api/models/{urllib.parse.quote(repo)}/tree/"
           f"{urllib.parse.quote(revision)}?recursive=1")
    path = urllib.parse.urlsplit(url)[:3]
    seen = set()
    while url:
        if same_path and urllib.parse.urlsplit(url)[:3] != path:
            raise SnowLLMError("Unexpected repository pagination URL")
        if url in seen or len(seen) >= 100:
            raise SnowLLMError("Too many or repeated repository pages")
        seen.add(url)
        page, resp = fetch(url)
        yield page
        link = resp.headers.get("link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = urllib.parse.urljoin(resp.geturl(), m.group(1)) if m else ""


def collect_tree(pages):
    out = []
    for page in pages:
        if not isinstance(page, list) or len(out) + len(page) > 100_000:
            raise SnowLLMError("Invalid or oversized repository listing")
        out.extend(page)
    return out


def selected_files(rows, source):
    result = []
    for entry in rows:
        if entry.get('type') == 'file' and _keep(entry['path'], source.include, source.exclude):
            lfs = entry.get('lfs') or {}
            result.append((entry['path'], int(lfs.get('size', entry['size'])), lfs.get('oid')))
    return result


def resolve(recipe: Recipe, dest: pathlib.Path) -> list[Blob]:
    if recipe.files:
        blobs = [Blob(url=f.get("url"), dest=under(dest, f["path"]), size=int(f["size"]),
                      sha256=f.get("sha256"), receipt_source_id=f.get("source_id")) for f in recipe.files]
    else:
        blobs = []
        hub = endpoint()
        for s in recipe.sources:
            if s.repo == "TBD":
                raise SnowLLMError(f"recipe {recipe.id!r}: download location is TBD; "
                                   "use local weights until a download source is available")
            if LAUNCHER:
                from .. import metadata
                if hub_repository(s.repo, s.revision, hub) != (s.repo, s.revision):
                    raise SnowLLMError('Invalid repository source.')
                files = metadata.files(s, hub)
            else:
                files = selected_files(tree(s.repo, s.revision, base=hub), s)
            base = f"{hub}/{s.repo}/resolve/{urllib.parse.quote(s.revision)}"
            for path, size, sha in files:
                relative_parts(path)
                if type(size) is not int or not 0 <= size < 2**63 or (
                        sha is not None and (not isinstance(sha, str) or not re.fullmatch('[0-9a-f]{64}', sha))):
                    raise SnowLLMError('Invalid repository file metadata.')
                blobs.append(Blob(url=f"{base}/{urllib.parse.quote(path)}",
                                  dest=under(dest, f"{s.subdir}/{path}" if s.subdir else path),
                                  size=size, sha256=sha))
    if not blobs:
        raise SnowLLMError(f"recipe {recipe.id!r} matches no file in {recipe.source()}")
    by_path = {}
    for b in blobs:
        rel = b.dest.relative_to(dest)
        if (rel.parts[0].casefold() in (MANIFEST, _PROFILE_DIR) or
                any(p.casefold().endswith((PART_SUFFIX, PART_SUFFIX + ".json")) for p in rel.parts)):
            raise SnowLLMError(f"Reserved download path: {rel}")
        if b.size < 0:
            raise SnowLLMError(f"Invalid file size: {rel}")
        if b.dest in by_path and by_path[b.dest] != b:
            raise SnowLLMError(f"recipe {recipe.id!r} has conflicting downloads for {rel}")
        by_path[b.dest] = b
    return sorted(by_path.values(), key=lambda b: (b.size > (1 << 20), str(b.dest)))


def _profile_receipt(recipe: Recipe, dest: pathlib.Path) -> pathlib.Path:
    key = hashlib.sha256(recipe.id.encode()).hexdigest()
    return under(dest, f"{_PROFILE_DIR}/{key}.json")


def manifest(recipe: Recipe, dest: pathlib.Path) -> dict | None:
    for path in (_profile_receipt(recipe, dest), dest / MANIFEST):
        try:
            got = read_json(path)
        except (OSError, ValueError, RecursionError):
            continue
        if isinstance(got, dict) and got.get("id") == recipe.id:
            return got
    return None


def write_manifest(recipe: Recipe, dest: pathlib.Path, blobs: list[Blob]) -> None:
    fields = ("id", "serve_as", "model", "precision", "repo", "revision", "defaults", "status", "requires", "runtime")
    receipt = {
        **{key: getattr(recipe, key) for key in fields},
        "source_digest": source_digest(recipe),
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bytes": sum(b.size for b in blobs),
        "files": [{"path": b.dest.relative_to(dest).as_posix(), "size": b.size, "sha256": b.sha256,
                   "source_id": b.source_id}
                  for b in blobs],
    }
    profile = recipe.defaults.get("mtp_adaptive") or "model_id" in recipe.raw or 'vision_base' in recipe.raw
    receipt.update({k: recipe.raw[k] for k in ("model_id", "variant", "spec", "spec_label", "preset", "parameters", "recommend_order",
                                               "min_system_gib", "base_defaults", "inference", "draft_params",
                                               "vision_head", "vision_file", "modalities", "expert_cache_bytes") if k in recipe.raw})
    primary = dest / MANIFEST
    path = _profile_receipt(recipe, dest) if profile else primary
    if profile:
        path.parent.mkdir(exist_ok=True)
    encoded = json.dumps(receipt, indent=2) + "\n"
    atomic_write(path, encoded)
    if not profile or recipe.id.startswith("local/"):
        return

    # Presets sharing weights retain separate receipts and the existing primary profile.
    try:
        with primary.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
    except FileExistsError:
        pass


def source_digest(recipe):
    sources = [vars(source) for source in recipe.sources]
    if recipe.files:
        # An offline recipe is reconstructed from a receipt, which omits download URLs.
        if all("url" not in entry for entry in recipe.files) and recipe.raw.get("source_digest"):
            return recipe.raw["source_digest"]
        files = [{key: entry.get(key) for key in ("path", "url", "size", "sha256")} for entry in recipe.files]
        sources.append({"files": sorted(files, key=lambda entry: entry["path"])})
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def _matches_file(dest, entry):
    try:
        path = model_file(dest, entry["path"])
        return path.is_file() and path.stat().st_size == entry["size"]
    except (OSError, KeyError, TypeError, SnowLLMError):
        return False


def complete(recipe, dest, *, allow_manual=False):
    if not visible(dest):
        return False
    saved = manifest(recipe, dest)
    if not saved:
        return allow_manual and all(_matches_file(dest, f) for f in recipe.files)
    if saved.get('source_digest') != source_digest(recipe):
        return allow_manual and not recipe.files
    return bool(saved.get('files')) and all(_matches_file(dest, f) for f in (recipe.files or saved['files']))


def plan(blobs: list[Blob], dest: pathlib.Path, *, verify: bool = True,
         refresh: frozenset[pathlib.Path] = frozenset()) -> list[tuple[str, str, int, int]]:
    rows = []
    for b in blobs:
        got = held(b, verify=verify, refresh=b.dest in refresh)
        rows.append(("have" if got == b.size else "partial" if got else "missing",
                     str(b.dest.relative_to(dest)), b.size, got))
    return rows


def pull(recipe: Recipe, dest: pathlib.Path, jobs: int = DEFAULT_JOBS, verify: bool = True,
         force: bool = False, dry_run: bool = False,
         log: Callable[..., None] = print) -> pathlib.Path:
    if not LAUNCHER and recipe.id.startswith('local/'):
        from .local_recipes import local_error
        if error := local_error(recipe):
            raise SnowLLMError(error)
        if recipe.local_path:
            path = recipe.local_path.resolve()
            target = dest.resolve()
            if not recipe.sources or target.is_relative_to(path) or path.is_relative_to(target):
                raise SnowLLMError("cannot download into a local checkpoint")
    if linked(dest):
        raise SnowLLMError(f"Refusing linked model directory: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    blobs = resolve(recipe, dest)
    refresh = frozenset()
    saved = manifest(recipe, dest) or {}
    if recipe.files or (saved and saved.get('source_digest') != source_digest(recipe)):
        previous = {item["path"]: item.get("source_id") for item in saved.get("files", [])}
        refresh = frozenset(b.dest for b in blobs if not b.sha256 and
                            previous.get(b.dest.relative_to(dest).as_posix()) != b.source_id)
    log(f"{term.stamp()} {recipe.id} from {recipe.source()} -> {dest}")
    if dry_run:
        rows = ([("missing", str(b.dest.relative_to(dest)), b.size, 0) for b in blobs] if force
                else plan(blobs, dest, verify=verify, refresh=refresh))
        total = sum(b.size for b in blobs)
        have = sum(n for *_, n in rows)
        for state, path, size, got in rows:
            what = f"{human(got)} of {human(size)}" if state == "partial" else human(size)
            log(f"{term.stamp()}   {state:>7}  {what:>19}  {path}")
        log(f"{term.stamp()} {len(blobs)} files, {human(total)}: {human(total - have)} to fetch, "
            f"{human(have)} present")
        return dest
    fetch(blobs, jobs=jobs, verify=verify, headers=headers, refresh=refresh, force=force)
    if all(b.url for b in blobs):
        write_manifest(recipe, dest, blobs)
    log(f"{term.stamp()} {recipe.id} is in {dest}")
    return dest


def why(recipe: Recipe) -> str:
    if recipe.status == COMING_SOON:
        return f"{recipe.id}: coming soon; this model is not supported for serving yet"
    if LAUNCHER or os.getenv("SNOWLLM_SANDBOX_CHILD") == "1":
        return f"{recipe.id} needs SnowLLM {recipe.requires} or newer. Run python -m pip install -U snowllm-sandbox."
    return (f"{recipe.id} wants snowllm {recipe.requires} or newer and this is "
            f"{__version__}: pip install --upgrade snowllm snowllm-kernels")


def _wanted(rel: str, s: Source) -> bool:
    if s.subdir:
        prefix = s.subdir.strip("/") + "/"
        if not rel.startswith(prefix):
            return False
        rel = rel[len(prefix):]
    return _keep(rel, s.include, s.exclude)


def directory_files(root):
    # Prune junctions before walking into them, even on Python versions without is_junction().
    for folder, dirs, names in os.walk(root):
        folder = pathlib.Path(folder)
        dirs[:] = [name for name in dirs if name != _PROFILE_DIR and not linked(folder / name)]
        for name in names:
            if name != MANIFEST and not name.endswith(PART_SUFFIX + '.json'):
                path = folder / name
                if visible(path) and path.is_file():
                    yield path


def _on_disk_files(dest, recipe, *, include_partial=False, scan=directory_files):
    roots = {dest}
    if not LAUNCHER:
        # Native manual installations may share a read-only draft directory.
        roots.update(dest / s.subdir for s in recipe.sources if s.subdir and (dest / s.subdir).is_symlink())
    for root in roots:
        for path in scan(root):
            if include_partial or not path.name.endswith(PART_SUFFIX):
                yield path


def unfetched(recipe: Recipe, dest: pathlib.Path, *, scan=directory_files) -> list[Source]:
    if not recipe.sources:
        return []
    if not dest.is_dir():
        return list(recipe.sources)
    here = [p.relative_to(dest).as_posix() for p in _on_disk_files(dest, recipe, scan=scan)]
    missing = []
    for source in recipe.sources:
        required = [name for name in source.include if not glob.has_magic(name)
                    and _keep(name, source.include, source.exclude)]
        prefix = source.subdir.strip('/') + '/' if source.subdir else ''
        if not any(_wanted(path, source) for path in here) or any(prefix + name not in here for name in required):
            missing.append(source)
    return missing


def loadable(path: pathlib.Path, recipe: Recipe | None = None, *, scan=directory_files) -> bool:
    if not visible(path) or not path.is_dir():
        return False
    from ..safetensors_files import has_safetensors
    if not has_safetensors(path):
        from ..checkpoint.gguf.files import find_gguf, split_parts
        try:
            split_parts(find_gguf(path))
        except (SnowLLMError, OSError):
            return False
    if recipe is None:
        return True
    return not unfetched(recipe, path, scan=scan) and complete(recipe, path, allow_manual=True)


DOWNLOADED = "downloaded"
INCOMPLETE = "incomplete"
NOT_DOWNLOADED = "not downloaded"
LOCAL_UNAVAILABLE = "local weights unavailable"


def local_copy(recipe, root, *, scan=directory_files):
    if not LAUNCHER and recipe.id.startswith('local/'):
        from .local_recipes import local_error
        if local_error(recipe):
            return None, LOCAL_UNAVAILABLE
        if recipe.local_path and not recipe.sources:
            return recipe.local_path, DOWNLOADED
    partial = None
    explicit = {entry['path'] for entry in recipe.files}
    for directory in models_roots(root):
        here = recipe.path(directory)
        if not visible(here) or not here.is_dir():
            continue
        if recipe.local_path:
            if not unfetched(recipe, here, scan=scan) and complete(recipe, here, allow_manual=True):
                return here, DOWNLOADED
        elif loadable(here, recipe, scan=scan):
            return here, DOWNLOADED
        if partial is None:
            for path in _on_disk_files(here, recipe, include_partial=True, scan=scan):
                rel = path.relative_to(here).as_posix().removesuffix(PART_SUFFIX)
                if rel in explicit or any(_wanted(rel, source) for source in recipe.sources):
                    partial = here
                    break
    return (partial, INCOMPLETE) if partial else (None, NOT_DOWNLOADED)


def installation(recipe, root):
    path, status = local_copy(recipe, root)
    if recipe.id.startswith('local/'):
        return (path if status == DOWNLOADED else None), status
    if status == DOWNLOADED or (not recipe.files and path is not None and loadable(path)):
        return path, status
    # Older manual checkpoints can have filenames outside the recipe's download patterns.
    for directory in models_roots(root):
        here = recipe.path(directory)
        if visible(here) and not (here / MANIFEST).is_file() and loadable(here, recipe if recipe.files else None):
            return here, status
    return None, status


def installed(recipe: Recipe, root: pathlib.Path) -> pathlib.Path | None:
    return installation(recipe, root)[0]


def positive_gib(text):
    size = int(text)
    if size <= 0:
        from argparse import ArgumentTypeError
        raise ArgumentTypeError('system RAM must be a positive number of GiB')
    return size


def main(cmd: str, argv: list[str]) -> int:
    from .recipe_cli import main as run
    return run(cmd, argv)
