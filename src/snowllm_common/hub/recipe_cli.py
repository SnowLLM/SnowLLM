# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
import argparse
import json
import pathlib
import sys
from typing import TextIO

from .. import term
from ..common import COMMAND, LAUNCHER, SnowLLMError
from . import recipes as hub
from .download import DEFAULT_JOBS, human


def _table(book, roots, recommended, stream):
    columns = ("RECIPE", "PRECISION", "SIZE", "CONTEXT", "SLOTS", "SPEC", "STATUS", "LOCAL COPY", "DIRECTORY")
    rows = []
    for recipe in book:
        path, state = hub.installation(recipe, roots)
        directory = str(path) if len(roots) > 1 else recipe.dir
        spec = recipe.raw.get("spec_label", recipe.spec) or "-"
        if recipe.defaults.get("max_disk_mem_gib"):
            spec += " (disk offload)"
        rows.append((recipe.ref, recipe.precision, human(recipe.bytes) if recipe.bytes else "-",
                     str(recipe.defaults.get("max_model_len", hub.DEFAULT_CONTEXT)),
                     str(recipe.defaults.get("max_num_seqs", hub.DEFAULT_SLOTS)),
                     spec, recipe.state, state, directory if path else ""))

    widths = [max(map(len, column)) for column in zip(columns, *rows)]
    header = "  ".join(name.ljust(w) for name, w in zip(columns, widths)).rstrip()
    print(term.paint(header, term.BOLD, stream=stream), file=stream)
    for row in rows:
        cells = [value.ljust(w) for value, w in zip(row, widths)]
        if row[0] in recommended:
            cells[0] = term.paint(cells[0], term.BOLD, stream=stream)
        print("  ".join(cells).rstrip(), file=stream)


def show(recipes: list[hub.Recipe], root: list[pathlib.Path], stream: TextIO = sys.stdout) -> None:
    directories = hub.models_roots(root)
    label = '; '.join(map(str, directories))
    print(term.paint(f"Models root: {label}", term.DIM, stream=stream), file=stream)
    presets = [r for r in recipes if 'model_id' in r.raw]
    if presets:
        for model in dict.fromkeys(r.raw['model_id'] for r in presets):
            try:
                selected = hub.find(model, presets)
            except SnowLLMError:
                continue
            print(f"  {model} -> {selected.ref}", file=stream)
        print(file=stream)
    book = sorted(presets or recipes, key=lambda r: (-r.priority, r.id))
    by_id = {r.id: r for r in book}
    picks = []
    for use, ids in hub.RECOMMENDED:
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
    _table(book, directories, recommended, stream)
    print(file=stream)


def choose(recipes: list[hub.Recipe], root: list[pathlib.Path], *, memory_gib=None) -> hub.Recipe:
    for i, r in enumerate(recipes, 1):
        here = "  (already downloaded)" if hub.installed(r, root) else ""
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
        return hub.find(answer, hub.catalogue(bundle=True), memory_gib=memory_gib)
    return hub.find(answer, recipes, memory_gib=memory_gib)


def _parser(cmd: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=f"{COMMAND} {cmd}",
        description={"pull": "Download a model SnowLLM knows how to run.",
                     "recipes": "List the models SnowLLM knows how to run."}[cmd])
    p.add_argument("--catalogue", metavar="URL", default=None,
                   help=f"where the recipe list comes from (default: {hub.CATALOGUE_URL}, "
                        f"overridden by $SNOWLLM_RECIPES_URL or JSON recipes_url). A path works too.")
    p.add_argument("--refresh", action="store_true",
                   help=f"refetch the catalogue instead of reusing the copy cached for "
                        f"{hub.CATALOGUE_TTL / 60:.0f} minutes")
    p.add_argument("--bundle", action="store_true",
                   help="use recipes bundled with this wheel instead of fetching the catalogue")
    storage = p.add_mutually_exclusive_group()
    storage.add_argument("--models-dir", metavar="DIR", default=None,
                         help="where checkpoints live (otherwise $SNOWLLM_MODELS, JSON config, or ~/models)")
    storage.add_argument('--models-dirs', nargs='+', metavar='DIR',
                         help='ordered model roots; downloads use the first, reads search all')
    if cmd == "recipes":
        if not LAUNCHER:
            p.add_argument("--local", action="store_true", help="list local recipes without fetching the catalogue")
        p.add_argument("--json", action="store_true", help="print the catalogue as JSON")
        return p
    p.add_argument("--recipe-memory", type=hub.positive_gib, metavar="GiB",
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
        roots = hub.models_roots(a.models_dirs or a.models_dir)
        root = roots[0]
        name = getattr(a, "recipe", None)
        bundle = a.bundle or bool(name and name.startswith("b/"))
        local = getattr(a, 'local', False) or bool(name and name.startswith('local/'))
        if local and LAUNCHER:
            raise SnowLLMError("local recipes require the regular snowllm command")
        if local:
            from .local_recipes import Store
            if bundle or a.catalogue:
                raise SnowLLMError("local recipes cannot use --bundle or --catalogue")
            errors = [] if not name else None
            recipes = Store().book(name, errors)
            for message in errors or ():
                print(message, file=sys.stderr)
        else:
            recipes = hub.catalogue(a.catalogue, a.refresh, bundle=bundle, roots=roots)
        if not recipes and not local:
            raise SnowLLMError("the catalogue is empty")
        if cmd == "recipes":
            if a.json:
                json.dump([r.raw for r in recipes], sys.stdout, indent=2)
                print()
            else:
                show(recipes, roots)
            return 0

        recipe = (hub.find(name, recipes, memory_gib=a.recipe_memory) if name else
                  choose(recipes, roots, memory_gib=a.recipe_memory))
        if local and ('local_path' in recipe.raw or a.dir):
            raise SnowLLMError("local checkpoints cannot be downloaded or redirected with --dir")
        dest = pathlib.Path(a.dir).expanduser().resolve() if a.dir else hub.under(root, recipe.dir)
        if not recipe.servable and not a.dry_run:
            print(f"{term.stamp()} {hub.why(recipe)}\n{term.stamp()} the weights download either way.",
                  file=sys.stderr)
        hub.pull(recipe, dest, jobs=a.jobs, verify=not a.no_verify, force=a.force,
                 dry_run=a.dry_run)
        if recipe.servable and not a.dry_run:
            if local and (a.models_dir or a.models_dirs):
                print(f"{term.stamp()} include {dest.parent} in your model directories to serve {recipe.ref}.")
                return 0
            command = [COMMAND, recipe.ref]
            if a.dir or a.models_dir or a.models_dirs or a.catalogue:
                command.extend(["--dir", str(dest.resolve())])
            print(f"{term.stamp()} serve it: {term.shell_command(command)}")
        return 0
    except KeyboardInterrupt:
        print("\n[snowllm] stopped. The same command picks up where this left off.",
              file=sys.stderr)
        return 130
    except SnowLLMError as e:
        print(f"{COMMAND} {cmd}: {e}", file=sys.stderr)
        return 1
