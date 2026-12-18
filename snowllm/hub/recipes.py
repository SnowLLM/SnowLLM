# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import argparse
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
import urllib.request
import uuid
from collections.abc import Callable
from typing import TextIO

from .. import term
from ..config import models_directory, models_directories, recipes_source
from ..errors import SnowLLMError
from .._version import __version__
from ..defaults import DEFAULT_CONTEXT_TARGET, DEFAULT_MAX_NUM_SEQS
from .model_recipes import expand, recommended, version
from .download import DEFAULT_JOBS, PART_SUFFIX, USER_AGENT, Blob, fetch, held, human

from ..config import DEFAULT_RECIPES_URL

CATALOGUE_URL = DEFAULT_RECIPES_URL
CATALOGUE_TTL = 3600.0
BUNDLE_HELP = ("To view recipes bundled with this wheel, use `snowllm recipes --bundle`; "
               "use `b/RECIPE` to pull or run a bundled recipe.")
DEFAULT_CONTEXT = DEFAULT_CONTEXT_TARGET
DEFAULT_SLOTS = DEFAULT_MAX_NUM_SEQS
SCHEMA = 3
MANIFEST = "snowllm-recipe.json"
_PROFILE_DIR = ".snowllm-recipes"
SETTABLE = ("num_spec", "mtp_head_shortlist", "mtp_adaptive", "mtp_prompt_lookup", "mtp_tool_draft", "max_model_len", "max_num_seqs", "max_num_batched_tokens", "device_map",
            "vision_placement", "dflash_p_min", "dflash", "dflash_block", "dflash_adaptive", "dspark_adaptive", "kv_cache_dtype", "max_gpu_mem_util", "max_gpu_mem_gib", "max_host_mem_util", "max_host_mem_gib", "max_disk_mem_gib",
            "prefix_memory_ratio", "mtp_window", "mtp_sinks", "moe_cache_experts", "moe_cache_mode",
            "offload_ratio", "host_offload", "host_alloc", "enforce_eager", "limit_mm_per_prompt")
TIMEOUT = 30.0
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


def endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def models_root() -> pathlib.Path:
    try:
        return models_directory()[0]
    except (OSError, ValueError) as exc:
        raise SnowLLMError(str(exc)) from exc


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


def token() -> str | None:
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if v := os.environ.get(name):
            return v.strip()
    home = os.environ.get("HF_HOME") or "~/.cache/huggingface"
    path = pathlib.Path(home).expanduser() / "token"
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc


def headers(url: str) -> dict[str, str]:
    h = {"User-Agent": USER_AGENT}
    if host(url) == host(endpoint()) and (t := token()):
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
            if 'disk_offload_gpu_cache_experts' in self.defaults:
                count = self.defaults.pop('disk_offload_gpu_cache_experts')
                if self.defaults.setdefault('moe_cache_experts', count) != count:
                    raise SnowLLMError(f"recipe {self.id!r} sets conflicting GPU expert cache sizes")
            if "gpu_memory_utilization" in self.defaults:
                previous = self.defaults.pop("gpu_memory_utilization")
                if "max_gpu_mem_util" in self.defaults and self.defaults["max_gpu_mem_util"] != previous:
                    raise SnowLLMError(f"recipe {self.id!r} sets conflicting GPU memory limits")
                self.defaults.setdefault("max_gpu_mem_util", previous)
            for k in self.defaults:
                if k not in SETTABLE:
                    raise SnowLLMError(
                        f"recipe {self.id!r} sets {k!r}, which is not a recipe's to set. "
                        f"One of: {', '.join(SETTABLE)}")
            from ..capacity import MemoryBudget, placement_options
            limits = MemoryBudget(**{k: self.defaults[k] for k in
                            ('max_gpu_mem_util', 'max_gpu_mem_gib', 'max_host_mem_util', 'max_host_mem_gib', 'max_disk_mem_gib') if k in self.defaults})
            host_offload, _ = placement_options(max_disk_bytes=limits.disk_limit(), complete=False, **{
                k: self.defaults[k] for k in ('host_alloc', 'device_map', 'host_offload', 'offload_ratio',
                                             'moe_cache_experts', 'moe_cache_mode') if k in self.defaults})
            if host_offload is not None:
                self.defaults['host_offload'] = host_offload
        self.sources = ([Source(raw)] if raw.get("repo") else []) \
            + [Source(s) for s in (raw.get("sources") or [])]
        if not self.sources and not self.files:
            raise SnowLLMError(f"recipe {self.id!r} names neither a repo nor any files")
        for s in self.sources:
            if not s.repo:
                raise SnowLLMError(f"recipe {self.id!r} has a source with no repo")
        self.repo = self.sources[0].repo if self.sources else ""
        self.revision = self.sources[0].revision if self.sources else "main"
        if "/" in self.dir or self.dir in ("", ".", ".."):
            raise SnowLLMError(f"recipe {self.id!r} has an unusable dir {self.dir!r}")

    @property
    def ref(self) -> str:
        return f"b/{self.id}" if self.bundle else self.id

    @property
    def servable(self) -> bool:
        return self.status == SUPPORTED and not self.stale

    @property
    def stale(self) -> bool:
        return bool(self.requires) and version(__version__) < version(self.requires)

    @property
    def state(self) -> str:
        if self.status == COMING_SOON:
            return COMING_SOON
        return f"needs {self.requires}" if self.stale else SUPPORTED

    def path(self, root: pathlib.Path | None = None) -> pathlib.Path:
        if 'local_path' in self.raw:
            return pathlib.Path(self.raw['local_path']).expanduser()
        return (root or models_root()) / self.dir

    def source(self) -> str:
        named = list(dict.fromkeys(str(s) for s in self.sources))
        return " + ".join(named) if named else "snowllm.dev"


def recipe_rank(raw: dict, client: str) -> tuple:
    unavailable = (raw.get("status", SUPPORTED) != SUPPORTED
                   or version(str(raw.get("requires") or "0")) > version(client))
    return (-int(raw.get("priority", 0)), unavailable, int(raw.get("bytes", 0)), raw["id"])


def _open(url: str) -> http.client.HTTPResponse:
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers(url)),
                                  timeout=TIMEOUT)


def _fetch_json(url: str) -> tuple[dict, http.client.HTTPResponse]:
    try:
        with _open(url) as r:
            return json.loads(r.read().decode()), r
    except urllib.error.HTTPError as e:
        detail = {401: " (needs a token: set HF_TOKEN)",
                  403: " (this repository is gated; accept its terms, then set HF_TOKEN)",
                  404: " (no such repository or revision)"}.get(e.code, "")
        raise SnowLLMError(f"{url}: HTTP {e.code}{detail}") from e
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise SnowLLMError(f"{url}: {e}") from e


def cached_at(url: str) -> pathlib.Path:
    tag = hashlib.sha256(url.encode()).hexdigest()[:12]
    return cache_dir() / f"recipe-{tag}.json"


def _installed_profiles(directory: pathlib.Path, *, bundle: bool = False) -> list[Recipe]:
    profiles = {}
    for receipt in (directory / MANIFEST, *sorted((directory / _PROFILE_DIR).glob("*.json"))):
        try:
            raw = json.loads(receipt.read_text(encoding="utf-8"))
            recipe = Recipe({**raw, "dir": directory.name or raw["id"]}, bundle=bundle, from_receipt=True)
        except (OSError, ValueError, SnowLLMError):
            continue
        profiles[recipe.id] = recipe
    return list(profiles.values())


def on_disk(root=None) -> list[Recipe]:
    profiles = {}
    for directory in models_roots(root):
        for d in sorted(directory.glob("*")):
            for recipe in _installed_profiles(d):
                if recipe.id.startswith("local/"):
                    continue
                profiles.setdefault(recipe.id, recipe)
    return list(profiles.values())


def bundled_models() -> list[dict]:
    directory = pathlib.Path(__file__).with_name("bundle")
    if not directory.is_dir():
        directory = pathlib.Path(__file__).resolve().parents[2] / "recipes-v3"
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


def catalogue_for_display(book: list[Recipe], url: str, *, bundle: bool) -> list[tuple[Recipe, str | None]]:
    bundled = {}
    if not bundle:
        try:
            bundled = {entry["id"]: entry for entry in _bundled_entries()}
        except SnowLLMError:
            pass
    if bundled and url == CATALOGUE_URL:
        book = sorted(book, key=lambda r: recipe_rank(bundled.get(r.id, r.raw), __version__))
    return [(r, r.raw.get("type") or bundled.get(r.id, {}).get("type")) for r in book]


def catalogue(url: str | None = None, refresh: bool = False, *, bundle: bool = False,
              roots: list[pathlib.Path] | None = None) -> list[Recipe]:
    print(f"{term.stamp()} {BUNDLE_HELP}", file=sys.stderr, flush=True)
    if bundle:
        book = _catalogue({"recipes": _bundled_entries()}, "bundled recipes", bundle=True)
        return sorted(book, key=lambda recipe: recipe_rank(recipe.raw, __version__))
    try:
        url = recipes_source(override=url)[0]
    except (OSError, ValueError) as exc:
        raise SnowLLMError(str(exc)) from exc
    raw = catalogue_data(url, refresh, roots)
    return raw if isinstance(raw, list) else _catalogue(raw, url)


def catalogue_data(url, refresh=False, roots=None):
    remote = url.startswith(("http://", "https://"))
    cached = cached_at(url)
    fresh = False
    try:
        fresh = remote and not refresh and time.time() - cached.stat().st_mtime < CATALOGUE_TTL
    except OSError:
        pass

    if fresh:
        raw = json.loads(cached.read_text())
    elif remote:
        try:
            raw, _ = _fetch_json(url)
        except SnowLLMError:
            if cached.exists():
                print(f"{term.stamp()} {term.paint(url, term.YELLOW)} is unreachable; using "
                      f"the catalogue cached at {cached}",
                      file=sys.stderr)
                raw = json.loads(cached.read_text())
            elif here := on_disk(roots):
                print(f"{term.stamp()} {term.paint(url, term.YELLOW)} is unreachable and "
                      f"nothing is cached; going by the "
                      f"{len(here)} locally installed recipe(s)", file=sys.stderr)
                return here
            else:
                raise
        else:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(raw))
    else:
        try:
            raw = json.loads(pathlib.Path(url).expanduser().read_text())
        except (OSError, ValueError) as e:
            raise SnowLLMError(f"{url}: {e}") from e

    if not isinstance(raw, dict):
        raise SnowLLMError(f"{url}: expected a catalogue object")
    return raw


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
    if int(raw.get("schema", 0)) > SCHEMA:
        raise SnowLLMError(
            f"{url} is schema {raw['schema']}, this snowllm understands {SCHEMA}. "
            f"Upgrade: pip install --upgrade snowllm")
    entries = _model_entries(raw["models"], url) if "models" in raw else raw.get("recipes", [])
    if any("local_path" in r or r.get("id", "").startswith("local/") for r in entries):
        raise SnowLLMError("local/ references are reserved for local recipes")
    out = [Recipe(r, bundle=bundle) for r in entries]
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
    path = 'none'
    included = new.get('file') in include
    if included:
        path = new['file']
    elif new:
        path = 'vision/' + new['file']
        sources.append(dict(repo=recipe.repo, revision=recipe.revision, subdir='vision', include=[new['file']]))
    size = recipe.bytes + (0 if included else new.get('bytes', 0)) - old.get('bytes', 0) if recipe.bytes else 0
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
    raise SnowLLMError(f"no recipe {name!r}.{hint} `snowllm recipes` lists them all.")


def _keep(path: str, include: list[str], exclude: list[str]) -> bool:
    if not any(fnmatch.fnmatchcase(path, p) for p in include):
        return False
    return not any(fnmatch.fnmatchcase(path, p) for p in exclude)


def tree(repo: str, revision: str) -> list[dict]:
    url = (f"{endpoint()}/api/models/{urllib.parse.quote(repo)}/tree/"
           f"{urllib.parse.quote(revision)}?recursive=1")
    out: list[dict] = []
    while url:
        page, resp = _fetch_json(url)
        out.extend(page)
        link = resp.headers.get("link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else ""
    return out


def under(dest: pathlib.Path, rel: str) -> pathlib.Path:
    here = dest / rel
    if pathlib.Path(rel).is_absolute() or not here.resolve().is_relative_to(dest.resolve()):
        raise SnowLLMError(f"{rel!r} would write outside {dest}, so it will not be fetched")
    return here


def resolve(recipe: Recipe, dest: pathlib.Path) -> list[Blob]:
    if recipe.files:
        blobs = [Blob(url=f.get("url"), dest=under(dest, f["path"]), size=int(f["size"]),
                      sha256=f.get("sha256"), receipt_source_id=f.get("source_id")) for f in recipe.files]
    else:
        blobs = []
        for s in recipe.sources:
            if s.repo == "TBD":
                raise SnowLLMError(f"recipe {recipe.id!r}: download location is TBD; "
                                   "use local weights until a download source is available")
            base = f"{endpoint()}/{s.repo}/resolve/{urllib.parse.quote(s.revision)}"
            for e in tree(s.repo, s.revision):
                if e.get("type") != "file" or not _keep(e["path"], s.include, s.exclude):
                    continue
                lfs = e.get("lfs") or {}
                blobs.append(Blob(url=f"{base}/{urllib.parse.quote(e['path'])}",
                                  dest=under(dest, f"{s.subdir}/{e['path']}" if s.subdir
                                             else e["path"]),
                                  size=int(lfs.get("size", e["size"])),
                                  sha256=lfs.get("oid")))
    if not blobs:
        raise SnowLLMError(f"recipe {recipe.id!r} matches no file in {recipe.source()}")
    seen: dict[pathlib.Path, str | None] = {}
    for b in blobs:
        if b.dest in seen and seen[b.dest] != b.url:
            raise SnowLLMError(f"recipe {recipe.id!r} draws {b.dest.name} from two sources "
                               f"({seen[b.dest]} and {b.url}); one of them has to be excluded")
        seen[b.dest] = b.url
    return sorted(blobs, key=lambda b: (b.size > (1 << 20), str(b.dest)))


def _profile_receipt(recipe: Recipe, dest: pathlib.Path) -> pathlib.Path:
    key = hashlib.sha256(recipe.id.encode()).hexdigest()
    return dest / _PROFILE_DIR / (key + ".json")


def manifest(recipe: Recipe, dest: pathlib.Path) -> dict | None:
    for path in (_profile_receipt(recipe, dest), dest / MANIFEST):
        try:
            got = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if got.get("id") == recipe.id:
            return got
    return None


def write_manifest(recipe: Recipe, dest: pathlib.Path, blobs: list[Blob]) -> None:
    receipt = {
        "id": recipe.id,
        "serve_as": recipe.serve_as,
        "model": recipe.model,
        "precision": recipe.precision,
        "repo": recipe.repo,
        "revision": recipe.revision,
        "defaults": recipe.defaults,
        "status": recipe.status,
        "requires": recipe.requires,
        "runtime": recipe.runtime,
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
    path = primary
    if profile:
        path = _profile_receipt(recipe, dest)
        path.parent.mkdir(exist_ok=True)
    encoded = json.dumps(receipt, indent=2) + "\n"
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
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
    rel = pathlib.Path(entry['path'])
    if rel.is_absolute() or '..' in rel.parts or rel.drive:
        return False
    path = dest / rel
    return path.is_file() and path.stat().st_size == entry['size']


def complete(recipe, dest):
    saved = manifest(recipe, dest)
    return bool(saved and saved.get('source_digest') == source_digest(recipe)
                and saved.get('files') and all(_matches_file(dest, entry) for entry in (recipe.files or saved['files'])))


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
    dest.mkdir(parents=True, exist_ok=True)
    blobs = resolve(recipe, dest)
    refresh = frozenset()
    saved = manifest(recipe, dest) or {}
    if recipe.files or (saved and saved.get('source_digest') != source_digest(recipe)):
        previous = {item["path"]: item.get("source_id") for item in saved.get("files", [])}
        refresh = frozenset(b.dest for b in blobs if not b.sha256 and
                            previous.get(b.dest.relative_to(dest).as_posix()) != b.source_id)
    if dry_run:
        rows = ([("missing", str(b.dest.relative_to(dest)), b.size, 0) for b in blobs] if force
                else plan(blobs, dest, verify=verify, refresh=refresh))
        total = sum(b.size for b in blobs)
        have = sum(n for *_, n in rows)
        log(f"{term.stamp()} {recipe.id} from {recipe.source()} -> {dest}")
        for state, path, size, got in rows:
            what = f"{human(got)} of {human(size)}" if state == "partial" else human(size)
            log(f"{term.stamp()}   {state:>7}  {what:>19}  {path}")
        log(f"{term.stamp()} {len(blobs)} files, {human(total)}: {human(total - have)} to fetch, "
            f"{human(have)} present")
        return dest
    log(f"{term.stamp()} {recipe.id} from {recipe.source()} -> {dest}")
    fetch(blobs, jobs=jobs, verify=verify, headers=headers, refresh=refresh, force=force)
    if all(b.url for b in blobs):
        write_manifest(recipe, dest, blobs)
    log(f"{term.stamp()} {recipe.id} is in {dest}")
    return dest


def why(recipe: Recipe) -> str:
    if recipe.status == COMING_SOON:
        return f"{recipe.id}: coming soon; this model is not supported for serving yet"
    return (f"{recipe.id} wants snowllm {recipe.requires} or newer and this is "
            f"{__version__}: pip install --upgrade snowllm snowllm-kernels")


def _wanted(rel: str, s: Source) -> bool:
    if s.subdir:
        prefix = s.subdir.strip("/") + "/"
        if not rel.startswith(prefix):
            return False
        rel = rel[len(prefix):]
    return _keep(rel, s.include, s.exclude)


def _on_disk_files(dest, recipe, *, include_partial=False):
    roots = {dest}
    for source in recipe.sources:
        subdir = pathlib.Path(source.subdir)
        if not subdir.is_absolute() and '..' not in subdir.parts and (dest / subdir).is_symlink():
            roots.add(dest / subdir)
    for root in roots:
        for path in root.rglob('*'):
            if (path.is_file() and path.relative_to(dest).parts[0] not in (MANIFEST, _PROFILE_DIR)
                    and not path.name.endswith(PART_SUFFIX + '.json')
                    and (include_partial or not path.name.endswith(PART_SUFFIX))):
                yield path


def unfetched(recipe: Recipe, dest: pathlib.Path) -> list[Source]:
    if not dest.is_dir():
        return list(recipe.sources)
    here = [p.relative_to(dest).as_posix() for p in _on_disk_files(dest, recipe)]
    missing = []
    for source in recipe.sources:
        required = [name for name in source.include if not glob.has_magic(name)
                    and _keep(name, source.include, source.exclude)]
        prefix = source.subdir.strip('/') + '/' if source.subdir else ''
        if not any(_wanted(path, source) for path in here) or any(prefix + name not in here for name in required):
            missing.append(source)
    return missing


def fetched_bytes(recipe: Recipe, dest: pathlib.Path) -> int:
    return sum(p.stat().st_size for p in _on_disk_files(dest, recipe)
               if any(_wanted(p.relative_to(dest).as_posix(), s) for s in recipe.sources))


def shortfall(recipe: Recipe, dest: pathlib.Path) -> int:
    if not unfetched(recipe, dest):
        return 0
    return max(0, recipe.bytes - fetched_bytes(recipe, dest))


def loadable(path: pathlib.Path, recipe: Recipe | None = None) -> bool:
    if not path.is_dir():
        return False
    from ..checkpoint import has_safetensors
    if not has_safetensors(path):
        from ..checkpoint.gguf import split_parts
        from ..checkpoint.gguf.files import find_gguf
        try:
            if not all(p.is_file() for p in split_parts(find_gguf(path))):
                return False
        except (SnowLLMError, OSError):
            return False
    if recipe is None:
        return True
    if unfetched(recipe, path):
        return False
    saved = manifest(recipe, path)
    if saved and (recipe.files or saved.get('source_digest') == source_digest(recipe)):
        return complete(recipe, path)
    return all(_matches_file(path, entry) for entry in recipe.files)


DOWNLOADED = "downloaded"
INCOMPLETE = "incomplete"
NOT_DOWNLOADED = "not downloaded"


def local_copy(recipe, root):
    if path := recipe.raw.get('local_path'):
        from .local_recipes import checkpoint_error
        path = pathlib.Path(path).expanduser()
        return path, INCOMPLETE if checkpoint_error(path, recipe) else DOWNLOADED
    partial = None
    explicit = {entry['path'] for entry in recipe.files}
    for directory in models_roots(root):
        here = recipe.path(directory)
        if not here.is_dir():
            continue
        if loadable(here, recipe):
            return here, DOWNLOADED
        if partial is None:
            for path in _on_disk_files(here, recipe, include_partial=True):
                rel = path.relative_to(here).as_posix().removesuffix(PART_SUFFIX)
                if rel in explicit or any(_wanted(rel, source) for source in recipe.sources):
                    partial = here
                    break
    return (partial, INCOMPLETE) if partial else (None, NOT_DOWNLOADED)


def installed(recipe: Recipe, root: pathlib.Path) -> pathlib.Path | None:
    path, status = local_copy(recipe, root)
    if 'local_path' in recipe.raw:
        return path if status == DOWNLOADED else None
    if status == DOWNLOADED or (not recipe.files and path is not None and loadable(path)):
        return path
    # Older manual checkpoints can have filenames outside the recipe's download patterns.
    for directory in models_roots(root):
        here = recipe.path(directory)
        if not (here / MANIFEST).is_file() and loadable(here, recipe if recipe.files else None):
            return here
    return None


def _tokens(n: int) -> str:
    for unit, size in (("M", 1 << 20), ("K", 1 << 10)):
        if n >= size and n % size == 0:
            return f"{n // size}{unit}"
    return str(n)


def _on_disk(recipe: Recipe, root: pathlib.Path) -> str:
    return local_copy(recipe, root)[1]


def _where(recipe: Recipe, root: pathlib.Path) -> str:
    here = installed(recipe, root)
    if here is None:
        return ''
    return str(here) if len(models_roots(root)) > 1 else recipe.dir


DISK_COLOUR = {DOWNLOADED: term.GREEN, NOT_DOWNLOADED: term.DIM}


def _rows(recipes: list[Recipe], root: pathlib.Path) -> list[tuple[str, ...]]:
    rows = [("RECIPE", "PRECISION", "SIZE", "CONTEXT", "SLOTS", "SPEC", "STATUS", "LOCAL COPY",
             "DIRECTORY")]
    for r in recipes:
        spec = r.raw.get('spec_label', r.spec) or "-"
        if r.defaults.get("max_disk_mem_gib"):
            spec += " (disk offload)"
        rows.append((r.ref, r.precision, human(r.bytes) if r.bytes else "-",
                     str(r.defaults.get("max_model_len", DEFAULT_CONTEXT)),
                     str(r.defaults.get("max_num_seqs", DEFAULT_SLOTS)), spec,
                     r.state, _on_disk(r, root), _where(r, root)))
    return rows


def _paint_row(row: tuple[str, ...], recommended: set[str], out: TextIO) -> tuple[str, ...]:
    rid, precision, size, ctx, slots, spec, state, disk, where = row
    return (term.paint(rid, term.BOLD, stream=out) if rid in recommended else rid, precision,
            term.paint(size, term.DIM, stream=out), ctx, slots,
            term.paint(spec, term.DIM, stream=out) if spec == "none" else spec,
            term.paint(state, term.GREEN if state == SUPPORTED else term.YELLOW, stream=out),
            term.paint(disk, DISK_COLOUR.get(disk, term.YELLOW), stream=out),
            term.paint(where, term.DIM, stream=out))


def show(recipes: list[Recipe], root: pathlib.Path, stream: TextIO = sys.stdout) -> None:
    directories = models_roots(root)
    label = str(directories[0]) if len(directories) == 1 else '; '.join(map(str, directories))
    print(term.paint(f"Models root: {label}", term.DIM, stream=stream), file=stream)
    presets = [r for r in recipes if 'model_id' in r.raw]
    if presets:
        for model in dict.fromkeys(r.raw['model_id'] for r in presets):
            try:
                selected = find(model, presets)
            except SnowLLMError:
                continue
            print(f"  {model} -> {selected.ref}", file=stream)
        print(file=stream)
    book = sorted(presets or recipes, key=lambda r: (-r.priority, r.id))
    by_id = {r.id: r for r in book}
    picks = []
    for use, ids in RECOMMENDED:
        got = [by_id[i] for i in ids if i in by_id]
        if got:
            picks.append((use, got))
    if picks:
        print(term.paint("Recommended:", term.BOLD, stream=stream), file=stream)
        for use, got in picks:
            names = " or ".join(term.paint(r.ref, term.BOLD, stream=stream) for r in got)
            print(f"  {names} for {use}", file=stream)
        print(file=stream)
    recommended = {r.ref for _, got in picks for r in got}
    rows = _rows(book, root)
    width = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    head, *rest = rows
    print("  ".join(term.paint(c.ljust(w), term.BOLD, stream=stream)
                    for c, w in zip(head, width)).rstrip(), file=stream)
    for row in rest:
        print("  ".join(term.pad(c, w) for c, w in zip(_paint_row(row, recommended, stream),
                                                       width)).rstrip(), file=stream)
    print(file=stream)


def choose(recipes: list[Recipe], root: pathlib.Path, *, memory_gib=None) -> Recipe:
    for i, r in enumerate(recipes, 1):
        here = "  (already downloaded)" if installed(r, root) else ""
        size = human(r.bytes) if r.bytes else "?"
        flag = "" if r.servable else f"  [{r.state}]"
        print(f"  {i:2d})  {r.ref:<32} {size:>9}{flag}{here}")
        if r.summary:
            print(f"       {r.summary}")
    try:
        answer = input("\nrecipe (number or name, empty to cancel): ").strip()
    except EOFError:
        answer = ""
    if not answer:
        raise SnowLLMError("nothing chosen")
    if answer.isdigit() and 1 <= int(answer) <= len(recipes):
        return recipes[int(answer) - 1]
    if answer.startswith("b/"):
        return find(answer, catalogue(bundle=True), memory_gib=memory_gib)
    return find(answer, recipes, memory_gib=memory_gib)


def positive_gib(text):
    size = int(text)
    if size <= 0:
        raise argparse.ArgumentTypeError('system RAM must be a positive number of GiB')
    return size


def _parser(cmd: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=f"snowllm {cmd}",
        description={"pull": "Download a model SnowLLM knows how to run.",
                     "recipes": "List the models SnowLLM knows how to run."}[cmd])
    p.add_argument("--catalogue", metavar="URL", default=None,
                   help=f"where the recipe list comes from (default: {CATALOGUE_URL}, "
                        f"overridden by $SNOWLLM_RECIPES_URL or JSON recipes_url). A path works too.")
    p.add_argument("--refresh", action="store_true",
                   help=f"refetch the catalogue instead of reusing the copy cached for "
                        f"{CATALOGUE_TTL / 60:.0f} minutes")
    p.add_argument("--bundle", action="store_true",
                   help="use recipes bundled with this wheel instead of fetching the catalogue")
    storage = p.add_mutually_exclusive_group()
    storage.add_argument("--models-dir", metavar="DIR", default=None,
                   help="where checkpoints live (otherwise $SNOWLLM_MODELS, JSON config, or ~/models)")
    storage.add_argument('--models-dirs', nargs='+', metavar='DIR',
                         help='ordered model roots; downloads use the first, reads search all')
    if cmd == "recipes":
        p.add_argument("--local", action="store_true", help="list local recipes without fetching the catalogue")
        p.add_argument("--json", action="store_true", help="print the catalogue as JSON")
        return p
    p.add_argument("--recipe-memory", type=positive_gib, metavar="GiB",
                   help="select a recommended preset for this system RAM capacity")
    p.add_argument("recipe", nargs="?", metavar="RECIPE",
                   help="recipe to download; append :vision=HEAD or :vision=none to select a projector")
    p.add_argument("--dir", metavar="DIR", default=None,
                   help="download here instead of MODELS_DIR/<the recipe's dir>")
    p.add_argument("--jobs", "-j", type=int, default=DEFAULT_JOBS, metavar="N",
                   help="how many ranges to fetch at once. One connection rarely saturates a "
                        "link; the files are fetched in pieces and reassembled in place, and an "
                        "interrupted pull resumes from where it stopped.")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the sha256 check. Every byte is checked against the digest the "
                        "repository publishes; that costs one read of the checkpoint.")
    p.add_argument("--dry-run", "-n", action="store_true",
                   help="say what would be fetched and stop. Each file is listed as have, "
                        "partial or missing, so a directory that predates a recipe's newer "
                        "files shows exactly what is short.")
    p.add_argument("--force", action="store_true", help="refetch files that are already present")
    p.add_argument("--yes", "-y", action="store_true",
                   help="accepted for compatibility; pull does not ask for confirmation")
    return p


def main(cmd: str, argv: list[str]) -> int:
    a = _parser(cmd).parse_args(argv)
    try:
        roots = models_roots(a.models_dirs or a.models_dir)
        root = roots[0]
        name = getattr(a, "recipe", None)
        bundle = a.bundle or bool(name and name.startswith("b/"))
        local = getattr(a, 'local', False) or bool(name and name.startswith('local/'))
        if local:
            from .local_recipes import Store
            if bundle or a.catalogue:
                raise SnowLLMError("local recipes cannot use --bundle or --catalogue")
            errors = [] if not name else None
            recipes = Store().book(name, errors)
            for message in errors or ():
                print(message, file=sys.stderr)
        else:
            recipes = catalogue(a.catalogue, a.refresh, bundle=bundle, roots=roots)
        if not recipes and not local:
            raise SnowLLMError("the catalogue is empty")
        if cmd == "recipes":
            if a.json:
                json.dump([r.raw for r in recipes], sys.stdout, indent=2)
                print()
            else:
                show(recipes, roots)
            return 0

        recipe = (find(name, recipes, memory_gib=a.recipe_memory) if name else
                  choose(recipes, roots, memory_gib=a.recipe_memory))
        if local and ('local_path' in recipe.raw or a.dir):
            raise SnowLLMError("local checkpoints cannot be downloaded or redirected with --dir")
        dest = pathlib.Path(a.dir).expanduser() if a.dir else recipe.path(root)
        if not recipe.servable and not a.dry_run:
            print(f"{term.stamp()} {why(recipe)}\n{term.stamp()} the weights download either way.",
                  file=sys.stderr)
        pull(recipe, dest, jobs=a.jobs, verify=not a.no_verify, force=a.force,
             dry_run=a.dry_run)
        if recipe.servable and not a.dry_run:
            if local and (a.models_dir or a.models_dirs):
                print(f"{term.stamp()} include {dest.parent} in your model directories to serve {recipe.ref}.")
                return 0
            command = ["snowllm", recipe.ref]
            if a.dir or a.models_dir or a.models_dirs or a.catalogue:
                command.extend(["--dir", str(dest.resolve())])
            print(f"{term.stamp()} serve it: {term.shell_command(command)}")
        return 0
    except KeyboardInterrupt:
        print("\n[snowllm] stopped. The same command picks up where this left off.",
              file=sys.stderr)
        return 130
    except SnowLLMError as e:
        print(f"snowllm {cmd}: {e}", file=sys.stderr)
        return 1


def checkpoint(name: str) -> pathlib.Path:
    return locate(name)[0]


def locate(name: str, *, bundle: bool = False, memory_gib=None, preset=None,
           directory: pathlib.Path | None = None) -> tuple[pathlib.Path, "Recipe | None"]:
    local = name.startswith("local/")
    if local:
        if bundle or directory is not None:
            raise SnowLLMError("local recipes cannot use --bundle or --dir")
    elif name.startswith("b/"):
        bundle = True
        name = name[2:]
    elif directory is None:
        from ..checkpoint.gguf.files import is_gguf_file
        here = pathlib.Path(name).expanduser()
        if here.is_dir() or (is_gguf_file(here) and here.is_file()):
            if preset is not None:
                raise SnowLLMError("preset selection requires a model recipe")
            return here, None
    here = pathlib.Path(name).expanduser()
    if not local and (os.sep in name or name.startswith("~")):
        raise SnowLLMError(f"no checkpoint directory or GGUF file at {here}")

    if local:
        from .local_recipes import Store
        book = Store().book(name)
    elif directory is None:
        book = catalogue(bundle=bundle)
    else:
        directory = directory.expanduser().resolve()
        book = _installed_profiles(directory, bundle=bundle)
        if not book:
            raise SnowLLMError(f"no installed recipe receipt in {directory}")
    recipe = find(name, book, memory_gib=memory_gib)
    if preset is False:
        if 'base_defaults' not in recipe.raw:
            raise SnowLLMError(f"{recipe.id} has no separate variant and draft defaults")
        recipe = Recipe({**recipe.raw, 'defaults': recipe.raw['base_defaults']}, bundle=recipe.bundle)
    elif preset is not None:
        base = next((r for r in book if r.raw.get('model_id') == recipe.raw.get('model_id')
                     and r.raw.get('preset') == preset), None)
        if base is None or 'inference' not in base.raw or 'base_defaults' not in recipe.raw:
            raise SnowLLMError(f"cannot apply preset {preset!r} to {recipe.id}")
        draft = base.raw['draft_params'] if base.spec == recipe.spec else {}
        defaults = recipe.raw['base_defaults'] | draft | base.raw['inference']
        for key in base.raw.get('engine_defaults', []):
            defaults.pop(key, None)
        minimum = max(recipe.requires, base.requires, key=version)
        recipe = Recipe({**recipe.raw, 'defaults': defaults, 'requires': minimum}, bundle=recipe.bundle)
    if not recipe.servable:
        raise SnowLLMError(why(recipe))
    if directory is not None:
        if not all(_matches_file(directory, entry) for entry in recipe.files):
            raise SnowLLMError(f"{directory} is an incomplete copy of {recipe.id}")
        return directory, recipe
    if local and 'local_path' in recipe.raw:
        from .local_recipes import checkpoint_error
        path = recipe.path()
        if error := checkpoint_error(path, recipe):
            raise SnowLLMError(error)
        return path, recipe
    roots = models_roots()
    root = roots[0]
    dest = installed(recipe, roots)
    if recipe.runtime == 'mineru':
        dest = dest or recipe.path(root)
        if not complete(recipe, dest):
            dest = recipe.path(root)
            pull(recipe, dest)
        return dest, recipe
    if dest is not None:
        if unfetched(recipe, dest):
            short = shortfall(recipe, dest)
            size = f" and is {human(short)} short" if short else ""
            print(f"{term.stamp()} {dest} is an incomplete copy of {recipe.id}{size}; "
                  f"`snowllm pull {recipe.ref}` fetches the rest", file=sys.stderr)
        return dest, recipe
    dest = recipe.path(root)
    raise SnowLLMError(f"{recipe.id} is not in {dest}. "
                       f"Run `snowllm pull {recipe.ref}` to download it.")
