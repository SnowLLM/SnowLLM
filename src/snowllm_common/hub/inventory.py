# SPDX-License-Identifier: Apache-2.0
from functools import cache

from ..common import SnowLLMError
from . import recipes
from .model_recipes import recommended, system_memory_gib


def catalogue_rows(book, roots, url, *, bundle, packaged=None, local=False):
    @cache
    def scan(directory):
        return tuple(recipes.directory_files(directory))

    candidates = {}
    for recipe in book:
        if 'recommend_order' in recipe.raw:
            candidates.setdefault(recipe.raw['model_id'], []).append(recipe)
    picks = set()
    if candidates:
        memory = system_memory_gib()
        for name, choices in candidates.items():
            try:
                picks.add(recommended(name, choices, memory).ref)
            except SnowLLMError:
                continue

    def local_state(recipe):
        path, state = recipes.local_copy(recipe, roots, scan=scan)
        path = path or recipe.path(roots[0])
        data = {'id': recipe.ref, 'path': str(recipe.local_path or path), 'bytes': recipe.bytes,
                'download_path': str(recipe.path(roots[0])),
                'loadable': state == recipes.DOWNLOADED, 'partial': state == recipes.INCOMPLETE,
                'downloaded': recipes.complete(recipe, path), 'exists': recipes.visible(path) and path.is_dir()}
        if local:
            data.update(repo=recipe.repo, local_unavailable=state == recipes.LOCAL_UNAVAILABLE)
            if recipe.raw.get('managed_draft'):
                data['draft_root'] = str(path)
        return data

    rows = []
    for recipe, recipe_type in recipes.catalogue_for_display(book, url, bundle=bundle or local, packaged=packaged):
        row = {**recipe.raw, **local_state(recipe), "type": recipe_type,
               "servable": recipe.servable, "recommended": recipe.ref in picks, "from_receipt": recipe.from_receipt}
        if local:
            row['model'] = f"{recipe.model} · {recipe.raw['model_id']}"
            if 'local_path' in recipe.raw:
                row['parameters'] = None
        heads = recipe.raw.get('vision_heads')
        if heads and 'vision_base' not in recipe.raw:
            options = []
            for key in (*heads, 'none'):
                if key == recipe.raw['vision_head']:
                    continue
                option = recipes.with_vision(recipe, key)
                options.append({**local_state(option), 'vision_head': key,
                                'vision_file': option.raw['vision_file'], 'modalities': option.raw['modalities']})
            row['vision_options'] = options
        rows.append(row)
    return rows
