#!/usr/bin/env python3
import argparse
import fnmatch
import json
import pathlib
import re
import subprocess
import sys
import urllib.request
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from snowllm.hub.model_recipes import draft_specs, expand, variant_specs
from snowllm.hub.recipes import RECIPE_TYPES, SCHEMA, SETTABLE, _catalogue, recipe_rank, version as parts

SOURCE = ROOT / "recipes"
OUT = ROOT / "web" / "recipe-v2.json"
UNVERSIONED_CLIENT = "0.3.13"
ENDPOINT = "https://huggingface.co"
VERSION = re.search(r'__version__ = "([^"]+)"',
                    (ROOT / "src/snowllm_common/_version.py").read_text()).group(1)


# These field sets are wire contracts for clients already on PyPI.
V13_DEFAULTS = frozenset(("num_spec", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
    "device_map", "dflash", "dflash_block", "dspark_adaptive", "kv_cache_dtype",
    "gpu_memory_utilization", "prefix_memory_ratio", "mtp_window", "mtp_sinks"))
CLIENT_DEFAULTS = {"0.3.13": V13_DEFAULTS}


def client_defaults(recipe: dict, client: str) -> dict:
    defaults = dict(recipe.get("defaults") or {})
    if client == "0.3.13" and "max_gpu_mem_util" in defaults:
        defaults["gpu_memory_utilization"] = defaults.pop("max_gpu_mem_util")
    return defaults


def for_client(book: list[dict], client: str) -> list[dict]:
    result = []
    for recipe in book:
        if parts(str(recipe.get("requires") or "0")) > parts(client):
            continue
        defaults = client_defaults(recipe, client)
        unknown = set(defaults) - CLIENT_DEFAULTS[client]
        if unknown:
            raise ValueError(f"{recipe['id']}: defaults {sorted(unknown)} require a version newer than {client}")
        legacy = {**recipe, "defaults": defaults}
        legacy.pop("type", None)
        result.append(legacy)
    return result


def needs_newer(r: dict) -> bool:
    return bool(r.get("requires")) and parts(VERSION) < parts(str(r["requires"]))

REQUIRED = ("id", "type", "model", "precision", "dir", "repo")
OPTIONAL = ("revision", "include", "exclude", "bytes", "priority", "requires", "summary", "note",
            "files", "sources", "defaults", "serve_as", "spec", "status", "family", "modalities", "runtime")
LISTS = ("include", "exclude")
SOURCE_FIELDS = ("repo", "revision", "include", "exclude", "subdir")

problems = []


def complain(path: pathlib.Path, msg: str) -> None:
    problems.append(f"{path.relative_to(ROOT)}: {msg}")


def load(path: pathlib.Path) -> dict | None:
    before = len(problems)
    try:
        r = json.loads(path.read_text())
    except ValueError as e:
        complain(path, f"is not valid JSON: {e}")
        return None
    if not isinstance(r, dict):
        complain(path, "must hold one recipe object, not a list")
        return None

    for field in REQUIRED:
        if not r.get(field):
            complain(path, f"has no {field}")
    if len(problems) > before:
        return None

    if path.name != f"{r['id']}.json":
        complain(path, f"is the recipe {r['id']!r}, so it should be named {r['id']}.json")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.\-]*", r["id"]):
        complain(path, f"has an id that is not a-z, 0-9, dot and dash: {r['id']!r}")
    if not isinstance(r["type"], str) or r["type"] not in RECIPE_TYPES:
        complain(path, f"has unknown recipe type {r['type']!r}")
    if not isinstance(r.get("defaults", {}), dict):
        complain(path, "has a defaults that is not an object")
    for k in (r.get("defaults") or {}):
        if k not in SETTABLE and k != 'disk_offload_gpu_cache_experts':
            complain(path, f"sets {k!r} in defaults, which is not a recipe's to set. "
                           f"One of: {', '.join(SETTABLE)}")
        elif k in ("mtp_adaptive", "mtp_prompt_lookup", "mtp_tool_draft", "dflash_adaptive") and (
                parts(str(r.get("requires") or "0")) < parts("0.3.25")):
            complain(path, f"{k!r} requires SnowLLM 0.3.25 or newer")
    if not problems[before:]:
        for client in CLIENT_DEFAULTS:
            try:
                for_client([r], client)
            except ValueError as exc:
                complain(path, str(exc))
    if r.get("status", "supported") not in ("supported", "coming soon"):
        complain(path, "status must be 'supported' or 'coming soon'")
    if "family" in r and not (isinstance(r["family"], str) and r["family"].strip()):
        complain(path, "family must be a nonempty string")
    if r.get('runtime', 'llm') not in ('llm', 'mineru'):
        complain(path, 'runtime must be llm or mineru')
    if "modalities" in r and not (isinstance(r["modalities"], list) and r["modalities"]
                                  and all(m in ("text", "image", "audio", "video") for m in r["modalities"])
                                  and len(set(r["modalities"])) == len(r["modalities"])):
        complain(path, "modalities must be a nonempty list of distinct text, image, audio or video inputs")
    if "serve_as" in r and not (isinstance(r["serve_as"], str) and r["serve_as"].strip()
                                and "/" not in r["serve_as"]):
        complain(path, f"has a serve_as that is not a plain model name: {r.get('serve_as')!r}")
    if "/" in r["dir"] or r["dir"] in (".", ".."):
        complain(path, f"has a dir that is not a plain directory name: {r['dir']!r}")
    if r["repo"] != "TBD" and "/" not in r["repo"]:
        complain(path, f"has a repo that is not owner/name: {r['repo']!r}")
    if r["repo"] != "TBD" and not re.fullmatch(r"[0-9a-f]{40}", str(r.get("revision", ""))):
        complain(path, "revision must pin a full commit SHA; publish a new recipe for new weights")
    for field in LISTS:
        if field in r and not (isinstance(r[field], list)
                               and all(isinstance(p, str) for p in r[field])):
            complain(path, f"has a {field} that is not a list of patterns")
    if "bytes" in r and not (isinstance(r["bytes"], int) and r["bytes"] > 0):
        complain(path, f"has a bytes that is not a positive whole number: {r['bytes']!r}")
    if "priority" in r and (isinstance(r["priority"], bool) or not isinstance(r["priority"], int)):
        complain(path, f"has a priority that is not a whole number: {r['priority']!r}")
    if "requires" in r and not re.fullmatch(r"\d+(\.\d+)*(?:\.dev\d+)?", str(r["requires"])):
        complain(path, f"has a requires that is not a version: {r['requires']!r}")
    if "sources" in r:
        if not isinstance(r["sources"], list) or not all(isinstance(s, dict) for s in r["sources"]):
            complain(path, "has a sources that is not a list of objects")
        else:
            for s in r["sources"]:
                if "/" not in str(s.get("repo", "")):
                    complain(path, f"has a source whose repo is not owner/name: "
                                   f"{s.get('repo')!r}")
                if not re.fullmatch(r"[0-9a-f]{40}", str(s.get("revision", ""))):
                    complain(path, "source revision must pin a full commit SHA")
                for field in LISTS:
                    if field in s and not (isinstance(s[field], list)
                                           and all(isinstance(p, str) for p in s[field])):
                        complain(path, f"has a source with a {field} that is not a list "
                                       f"of patterns")
                d = s.get("subdir", "")
                if not isinstance(d, str) or d.startswith("/") or ".." in pathlib.Path(d).parts:
                    complain(path, f"has a source whose subdir is not a plain relative "
                                   f"directory: {d!r}")
                for field in set(s) - set(SOURCE_FIELDS):
                    complain(path, f"has a source field nothing reads: {field!r}")
    for field in set(r) - set(REQUIRED) - set(OPTIONAL):
        complain(path, f"has a field nothing reads: {field!r}")
    return None if len(problems) > before else r


def recipes() -> list[dict]:
    found = {}
    directories = {}
    source_revisions = {}
    for path in sorted(SOURCE.glob("*.json")):
        r = load(path)
        if r is None:
            continue
        if r["id"] in found:
            complain(path, f"is a second recipe called {r['id']!r}")
        spec_of(r, path)
        identity = (r["repo"], r.get("revision", "main"))
        previous = directories.setdefault(r["dir"], identity)
        if previous != identity:
            complain(path, f"shares dir {r['dir']!r} across different repositories or revisions; "
                           "each model revision needs its own directory")
        for source in [r] + list(r.get('sources') or []):
            key = (r['dir'], source.get('subdir', ''), source['repo'])
            revision = source.get('revision', 'main')
            if source_revisions.setdefault(key, revision) != revision:
                complain(path, f"shares source {source['repo']!r} across revisions in {r['dir']!r}; "
                               "use a separate directory")
        found[r["id"]] = r
    if not found:
        problems.append(f"{SOURCE.relative_to(ROOT)}/ holds no recipe")
    return [found[k] for k in sorted(found, key=lambda i: rank(found[i]))]


NAMED_DRAFTER = {"dflash": "DFlash", "dflash2": "DFlash2", "dspark": "DSpark"}


def spec_of(r: dict, path: pathlib.Path | None = None) -> str:
    declared = r.get("spec")

    def settle(value: str) -> str:
        if path and declared and declared != value:
            complain(path, f"says \"spec\": {declared!r} but its defaults settle it as {value!r}")
        return value

    d = r.get("defaults", {})
    drafter = d.get("dflash")
    if drafter and drafter != "@model":
        return settle(NAMED_DRAFTER.get(drafter.rsplit("/", 1)[-1], drafter.rsplit("/", 1)[-1]))
    if drafter == "@model":
        if not declared and path:
            complain(path, "sets \"dflash\": \"@model\" and has to name it with \"spec\"")
        return declared or ""
    k = d.get("num_spec")
    if k == 0:
        return settle("none")
    if k:
        return settle(f"MTP adaptive k≤{k}" if d.get("mtp_adaptive") else f"MTP k={k}")
    if not declared and path:
        complain(path, "leaves num_spec unset -- --num-spec defaults to 2, so it has to say "
                       "with \"spec\" whether that is MTP or plain decoding")
    return declared or ""


def url_of(repo: str, revision: str = "main") -> str:
    if repo == "TBD":
        return "TBD"
    return f"{ENDPOINT}/{repo}" + (f"/tree/{revision}" if revision and revision != "main" else "")


def website_v3(rows) -> dict:
    entries = []
    for recipe in rows:
        raw = recipe.raw
        if "model_id" not in raw or recipe.repo == "TBD":
            continue
        fields = ("model", "family", "type", "precision", "modalities", "summary", "model_id", "variant", "preset",
                  "recommend_order", "inference", "draft_params", "base_defaults", "defaults", "parameters",
                  "vision_head", "vision_heads")
        entry = {key: raw[key] for key in fields if key in raw}
        entry.update(id=f"b/{recipe.id}", repo=recipe.repo, url=url_of(recipe.repo, recipe.revision),
                     spec=recipe.spec, spec_label=raw.get("spec_label", recipe.spec), bytes=recipe.bytes,
                     sources=[dict(repo=source["repo"], url=url_of(source["repo"], source.get("revision", "main")))
                              for source in raw.get("sources", [])])
        entries.append(entry)
    return {"schema": SCHEMA, "version": VERSION, "recipe_types": RECIPE_TYPES, "recipes": entries}


def rank(r: dict) -> tuple:
    return recipe_rank(r, VERSION)


def updated() -> str:
    try:
        stamp = subprocess.run(["git", "log", "-1", "--format=%cs", "--", "recipes", "scripts/build-recipes.py", "src/snowllm_common/hub/recipes.py"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        stamp = ""
    return stamp or date.today().isoformat()


def weigh(r: dict) -> int:
    return sum(weigh_source(s) for s in [r] + list(r.get("sources") or []))


def weigh_source(s: dict) -> int:
    url = f"{ENDPOINT}/api/models/{s['repo']}/tree/{s.get('revision', 'main')}?recursive=1"
    with urllib.request.urlopen(url, timeout=30) as resp:
        tree = json.load(resp)
    include, exclude = s.get("include") or ["*"], s.get("exclude") or []
    return sum(e["size"] for e in tree
               if e.get("type") == "file"
               and any(fnmatch.fnmatchcase(e["path"], p) for p in include)
               and not any(fnmatch.fnmatchcase(e["path"], p) for p in exclude))


def sizes(book: list[dict]) -> None:
    for r in book:
        if any(s["repo"] == "TBD" for s in [r] + list(r.get("sources") or [])):
            print(f"  {r['id']}: download location TBD; size unavailable")
            continue
        path = SOURCE / f"{r['id']}.json"
        try:
            n = weigh(r)
        except OSError as e:
            problems.append(f"{r['id']}: cannot reach {r['repo']}: {e}")
            continue
        if not n:
            problems.append(f"{r['id']}: matches no file in {r['repo']}")
            continue
        was = r.get("bytes")
        if was == n:
            print(f"  {r['id']:<28} {n / 2 ** 30:8.1f} GiB")
            continue
        r["bytes"] = n
        path.write_text(json.dumps(r, indent=2) + "\n")
        print(f"  {r['id']:<28} {n / 2 ** 30:8.1f} GiB  (was {(was or 0) / 2 ** 30:.1f})")


def public_catalogue(models: list[dict]) -> dict:
    public_models = [model for model in models if not model.get('bundled_only')]
    entries = [row for model in public_models for row in expand(model)]
    # Released v3 clients only retain requires on flat entries and legacy aliases.
    if any('model_id' in row and 'requires' in row for row in entries):
        return {"schema": SCHEMA, "recipes": entries}
    for model in public_models:
        model['specs'] = draft_specs(model)
        for variant in model['variants'].values():
            variant['specs'] = variant_specs(model['specs'], variant)
    return {"schema": SCHEMA, "models": public_models}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--check", action="store_true")
    a.add_argument("--sizes", action="store_true")
    a = a.parse_args()

    book = recipes()
    if a.sizes and not problems:
        sizes(book)
        book = recipes()

    for p in problems:
        print(f"::error::{p}", file=sys.stderr)
    if problems:
        sys.exit(f"\nbuild-recipes.py: {len(problems)} problem(s) in {SOURCE.relative_to(ROOT)}/")

    models = [json.loads(path.read_text()) for path in sorted((ROOT / "recipes-v3").glob("*.json"))]
    payload = {"schema": SCHEMA, "models": models}
    rows = _catalogue(payload, "recipes-v3")
    if not models or {r.id for r in rows if 'model_id' not in r.raw} != {r['id'] for r in book}:
        sys.exit("v3 model recipes must preserve the legacy recipe IDs")
    if a.check:
        print(f"build-recipes.py: {len(book)} recipe(s) in {SOURCE.relative_to(ROOT)}/ "
              f"are well formed")
        return

    for r in book:
        r["spec"] = spec_of(r)
        r["url"] = url_of(r["repo"], r.get("revision", "main"))
        for src in r.get("sources", ()):
            src["url"] = url_of(src["repo"], src.get("revision", "main"))
    stamp = updated()
    OUT.with_name("recipe-v3.json").write_text(json.dumps(public_catalogue(models), indent=2) + "\n")
    (OUT.parent / "recipe-catalogue-v3.json").write_text(json.dumps(website_v3(rows), indent=2) + "\n")
    OUT.write_text(json.dumps({"schema": 2, "version": VERSION, "updated": stamp,
                               "recipe_types": RECIPE_TYPES, "recipes": book}, indent=2) + "\n")
    destination = OUT.parent / "recipes"
    destination.mkdir(parents=True, exist_ok=True)
    for client in CLIENT_DEFAULTS:
        payload = {"schema": 1, "version": VERSION, "client_version": client,
                   "updated": stamp, "recipes": for_client(book, client)}
        encoded = json.dumps(payload, indent=2) + "\n"
        (destination / f"{client}.json").write_text(encoded)
        if client == UNVERSIONED_CLIENT:
            (OUT.parent / "recipe.json").write_text(encoded)
    served = sum(1 for r in book if r.get("status", "supported") == "supported" and not needs_newer(r))
    print(f"build-recipes.py: {OUT.relative_to(ROOT)} <- {len(book)} recipe(s), {served} servable")


if __name__ == "__main__":
    main()
