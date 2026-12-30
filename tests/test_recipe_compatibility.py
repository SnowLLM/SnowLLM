import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snowllm import config
from snowllm.errors import SnowLLMError
from snowllm.hub import recipes

TEST_TAGS = ('cpu', 'unit')

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('recipe_builder', ROOT / 'scripts/build-recipes.py')
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def recipe(**updates):
    return {'id': 'example', 'type': 'qwen35moe', 'repo': 'example/model', 'revision': 'a' * 40, **updates}


class RecipeCompatibilityTests(unittest.TestCase):
    def test_vision_selection_reuses_weights_and_loads_exact_projector(self):
        from snowllm import cli
        book = recipes.catalogue(bundle=True)
        ink = recipes.find('b/inkling-2-mini:ud-q4-k-m-dspark', book)
        mini = recipes.find('b/minicpm-v-4.7-35b-a3b:q4-k-m-dspark', book)
        glm = recipes.find('b/glm-5.3-flash:ud-iq2-xxs-mtp', book)
        for base, key, filename, delta in (
            (glm, 'bf16', 'mmproj-BF16.gguf', 1164010176),
            (ink, 'bf16', 'mmproj-BF16.gguf', 641805760),
            (ink, 'f16', 'mmproj-F16.gguf', 639348160),
            (mini, 'f16-4x', 'mmproj-model-f16-4x.gguf', 910491648 - 1119575840),
            (mini, 'none', None, -1119575840),
        ):
            with self.subTest(key=key):
                ref = base.ref + ':vision=' + key
                chosen = recipes.find(ref, book)
                self.assertEqual(chosen.ref, ref)
                self.assertEqual((chosen.dir, chosen.spec, chosen.defaults), (base.dir, base.spec, base.defaults))
                self.assertEqual(chosen.bytes, base.bytes + delta)
                self.assertEqual(chosen.sources[0].include, [p for p in base.sources[0].include if not p.startswith('mmproj-')])
                self.assertEqual([vars(s) for s in chosen.sources[1:len(base.sources)]], [vars(s) for s in base.sources[1:]])
                if filename:
                    source = chosen.sources[-1]
                    self.assertEqual((source.repo, source.revision, source.subdir, source.include),
                                     (base.repo, base.revision, 'vision', [filename]))
                self.assertEqual('image' in chosen.raw['modalities'], bool(filename))
                with patch.object(recipes, 'locate', return_value=(Path('/example'), chosen)):
                    _, args, _, _ = cli.prepare([ref])
                    self.assertEqual(args.vision_head, 'vision/' + filename if filename else 'none')
        ds = recipes.find('b/deepseek-v4.1-flash-1017:vq-q4-k-dspark', book)
        self.assertEqual(ds.raw['vision_file'], 'none')
        vision = recipes.find(ds.ref + ':vision=bf16', book)
        self.assertEqual(vision.raw['vision_file'], 'DeepSeek-V4.1-Flash.vision.gguf')
        self.assertEqual(vision.bytes, ds.bytes)
        self.assertEqual(recipes.source_digest(vision), recipes.source_digest(ds))
        with self.assertRaisesRegex(SnowLLMError, 'no vision head'):
            recipes.find('b/qwen3.8-flash-next:q4-fast:none:vision=bf16', book)
        alias = recipes.find('b/inkling-2-mini-ud-q4-k-m-dspark:vision=bf16', book)
        for row in book:
            heads = row.raw.get('vision_heads', {})
            if 'BF16' in heads:
                has_f16 = row.repo in ('unsloth/Inkling-2-Mini-GGUF', 'unsloth/Qwen4-35B-A3B-GGUF',
                                       'unsloth/Qwen3.6-35B-A3B-GGUF')
                self.assertEqual(set(heads), {'BF16', 'F16'} if has_f16 else {'BF16'}, row.id)
        with self.assertRaisesRegex(SnowLLMError, 'no vision head'):
            recipes.find(glm.ref + ':vision=f16', book)
        self.assertEqual(alias.dir, ink.dir)
        self.assertEqual(alias.raw['vision_file'], 'vision/mmproj-BF16.gguf')

    def test_old_official_catalogue_inherits_heads_only_for_matching_sources(self):
        model = json.loads((ROOT / 'recipes-v3/inkling-2-mini.json').read_text())
        del model['vision_heads']
        ref = 'inkling-2-mini:ud-q4-k-m-dspark:vision=bf16'
        book = recipes._catalogue({'models': [model]}, recipes.CATALOGUE_URL)
        self.assertEqual(recipes.find(ref, book).raw['vision_file'], 'vision/mmproj-BF16.gguf')
        model['variants']['ud-q4-k-m']['revision'] = 'c' * 40
        book = recipes._catalogue({'models': [model]}, recipes.CATALOGUE_URL)
        with self.assertRaisesRegex(SnowLLMError, 'no vision head'):
            recipes.find(ref, book)

    def test_dflash_block_accepts_integers_in_the_verification_range(self):
        from snowllm.hub.model_recipes import validate_parameter
        model = json.loads((ROOT / 'recipes-v3/qwen3.8-flash-next.json').read_text())
        params = model['specs']['dflash2']['parameters']
        rule = params['dflash_block']
        self.assertEqual(rule['suggestions'], [4, 8])
        self.assertEqual(rule['max'], 8)
        for size in (0, 1, 4, 6, 7, 8):
            validate_parameter('dflash_block', size, rule)
        for size in (-1, 4.5, 9):
            with self.assertRaises(SnowLLMError):
                validate_parameter('dflash_block', size, rule)
        params['dflash_block'] = {'values': [4]}
        model['specs']['dflash2']['defaults']['dflash_block'] = 4
        name = f"{model['id']}:ud-iq4-xs-ud3.1:dflash2"
        for url, expected in ((recipes.CATALOGUE_URL, rule), ('custom', {'values': [4]})):
            entry = recipes.find(name, recipes._catalogue({'models': [model]}, url))
            self.assertEqual(entry.raw['parameters']['dflash_block'], expected)
            self.assertEqual(entry.defaults['dflash_block'], 4)

    def test_external_draft_is_shared_unless_the_variant_excludes_it(self):
        model = json.loads((ROOT / 'recipes-v3/qwen3.8-flash-next.json').read_text())
        variant = model['variants']['ud-iq4-xs-ud3.1']
        # The original online v3 feed listed only MTP for this variant.
        variant['specs'] = ['mtp-adaptive']
        expected_bytes = variant['download_bytes'].pop('dflash2')
        model['variants']['q4-fast']['exclude_specs'] = ['dflash2', 'dflash2-san-digital', 'dspark']
        book = recipes._catalogue({'models': [model]}, 'test')
        for quant in ('ud-iq4-xs-ud3.1', 'ud-q3-k-xl-ud3.1', 'ud-iq4-xs-pre-ud3.1', 'ud-q3-k-xl-pre-ud3.1'):
            entry = recipes.find(f"{model['id']}:{quant}:dflash2", book)
            self.assertEqual(entry.revision, model['variants'][quant]['revision'])
            self.assertEqual(entry.sources[-1].repo, model['sources']['dflash2']['repo'])
            self.assertEqual(entry.defaults['dflash'], '@model/dflash2')
            self.assertTrue(entry.defaults['dflash_adaptive'])
            self.assertEqual(recipes.find(f"{model['id']}:{quant}:none", book).defaults['num_spec'], 0)
        self.assertEqual([r.spec for r in book if r.raw.get('variant') == 'q4-fast'], ['none'])
        inherited = f"{model['id']}:ud-iq4-xs-ud3.1:dflash2"
        self.assertEqual(recipes.find(inherited, book).bytes, expected_bytes)
        variant['revision'] = 'a' * 40
        changed = recipes._catalogue({'models': [model]}, 'test')
        self.assertEqual(recipes.find(inherited, changed).bytes, 0)
        variant['exclude_specs'] = ['mtp-adaptive']
        with self.assertRaisesRegex(SnowLLMError, 'does not support mtp-adaptive'):
            recipes._catalogue({'models': [model]}, 'test')

    def test_flash_next_alternative_heads_resolve_in_separate_directories(self):
        model = json.loads((ROOT / 'recipes-v3/qwen3.8-flash-next.json').read_text())
        book = recipes._catalogue({'models': [model]}, 'test')
        for spec, block in [('dflash2', 8), ('dflash2-san-digital', 16), ('dspark', 7)]:
            entry = recipes.find(f"{model['id']}:ud-q3-k-xl-ud3.1:{spec}", book)
            self.assertEqual(entry.defaults['dflash'], '@model/' + spec)
            self.assertEqual(entry.defaults['dflash_block'], block)
            self.assertEqual(entry.sources[-1].subdir, spec)
            self.assertEqual(entry.sources[-1].revision, model['sources'][spec]['revision'])

    def test_named_checkpoint_uses_the_source_and_directory_declared_in_the_recipe(self):
        model = json.loads((ROOT / 'recipes-v3/qwen3.8-flash-next.json').read_text())
        model['sources']['alternate'] = {**model['sources']['dflash2'], 'repo': 'example/alternate', 'subdir': 'heads/v2'}
        model['specs']['experimental'] = {**model['specs']['dflash2'], 'checkpoint': 'alternate',
                                          'spec_label': 'DFlash2@experiment'}
        book = recipes._catalogue({'models': [model]}, 'test')
        prefix = f"{model['id']}:ud-iq4-xs-ud3.1:"
        entry = recipes.find(prefix + 'dflash2@experiment', book)
        self.assertIs(entry, recipes.find(prefix + 'experimental', book))
        self.assertEqual(entry.defaults['dflash'], '@model/heads/v2')
        self.assertEqual(entry.sources[-1].repo, 'example/alternate')
        self.assertEqual(entry.sources[-1].subdir, 'heads/v2')

    def test_bundled_recipe_order_matches_the_website_catalogue(self):
        book = builder.recipes()
        ids = [row['id'] for row in book]
        self.assertEqual([row.id for row in recipes.catalogue(bundle=True) if "model_id" not in row.raw], ids)
        self.assertEqual(ids[:3], [
            'qwen3.8-flash-next-q3-k-xl-ud3.1',
            'qwen3.8-flash-next-q3-k-xl-dflash2-ud3.1',
            'qwen3.8-flash-next-iq4-xs-ud3.1',
        ])
        self.assertEqual({r['model'] for r in book if r['type'] == 'qwen35dense'},
                         {'Qwen3.6-27B', 'Qwen3.8-27B'})
        self.assertEqual({r['type'] for r in book if r['model'].endswith('-27B')}, {'qwen35dense'})

    def test_v3_legacy_ids_preserve_sources_and_runtime_defaults(self):
        book = recipes.catalogue(bundle=True)
        old = [recipes.Recipe(row) for row in builder.recipes()]
        self.assertEqual({r.id for r in old}, {r.id for r in book if 'model_id' not in r.raw})
        for previous in old:
            with self.subTest(recipe=previous.id):
                current = recipes.find(previous.id, book)
                for field in ('dir', 'bytes', 'runtime', 'requires', 'defaults', 'serve_as', 'precision'):
                    self.assertEqual(getattr(current, field), getattr(previous, field))
                self.assertEqual(recipes.source_digest(current), recipes.source_digest(previous))

    def test_v3_memory_tiers_and_explicit_presets(self):
        book = recipes.catalogue(bundle=True)
        for model, memory, preset in (
            ('qwen3.8-flash-next', 128, 'iq4-mtp-adaptive'),
            ('qwen3.8-flash-next', 96, 'q3-mtp-adaptive'),
            ('minicpm5-15b-a2.5b', 64, 'q4-k-m'),
            ('minicpm-v-4.7-35b-a3b', 64, 'q4-k-m-dspark'),
            ('minicpm-v-4.7-35b-a3b', 32, 'mix-q3gud-im-dspark-32g'),
            ('gemma-4-26b-a4b-it', 64, 'q4-k-m:mtp-adaptive'),
            ('qwen4-35b-a3b', 64, 'ud-q4-k-m:mtp-adaptive'),
            ('inkling-2-mini', 64, 'ud-q8-k-xl-dspark'),
            ('inkling-2-mini', 32, 'ud-q4-k-m-dspark'),
            ('lfm2.5-8b-a1b', 16, 'q4-k-m-dspark'),
        ):
            with self.subTest(model=model, memory=memory):
                picked = recipes.find(model, book, memory_gib=memory)
                self.assertIs(picked, recipes.find(f'b/{model}:{preset}', book, memory_gib=1))
        with self.assertRaisesRegex(SnowLLMError, 'system RAM'):
            recipes.find('qwen3.8-flash-next', book, memory_gib=32)
        presets = [r for r in book if 'preset' in r.raw and r.spec != 'none']
        minicpm5 = {r.raw['preset']: r.defaults for r in presets if r.raw['model_id'] == 'minicpm5-15b-a2.5b'}
        self.assertEqual(minicpm5, {
            'q4-k-m-dspark': {'dflash': '@model/dspark'},
            'q4-k-m-dspark-adaptive': {'dflash': '@model/dspark', 'dspark_adaptive': True,
                                      'mtp_prompt_lookup': True, 'mtp_tool_draft': True},
        })
        model = 'b/deepseek-v4.1-flash-1214'
        rows = [r for r in presets if r.raw['model_id'] == model[2:]]
        self.assertEqual({r.precision for r in rows}, {'UD-IQ1_S', 'UD-IQ1_M'})
        self.assertEqual(len(rows), 2)
        self.assertIs(recipes.find(model, book), recipes.find(f'{model}:ud-iq1-m-dspark-adaptive', book))
        for size, total in [('m', 258910637373), ('s', 241485894877)]:
            plain = recipes.find(f'{model}:ud-iq1-{size}:none', book)
            self.assertEqual(plain.defaults['max_num_seqs'], 1)
            preset = recipes.find(f'{model}:ud-iq1-{size}-dspark-adaptive', book)
            self.assertEqual(preset.dir, f'DeepSeek-V4.1-Flash-1214-UD-IQ1_{size.upper()}')
            self.assertEqual(preset.defaults, {
                'max_num_seqs': 1, 'max_disk_mem_gib': 128, 'max_gpu_mem_util': 0.97,
                'max_host_mem_gib': 10, 'dspark_adaptive': True,
                'mtp_prompt_lookup': True, 'mtp_tool_draft': True,
                'dflash': '@model/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf',
            })
            self.assertEqual(preset.requires, '0.4.8.dev1')
            with patch.object(recipes, '__version__', '0.4.7'):
                self.assertFalse(preset.servable)
            self.assertIn('(disk offload)', preset.summary)
            self.assertGreater(preset.raw['expert_cache_bytes'], 100 * 2**30)
            self.assertEqual(preset.bytes, total + 972208288)
            self.assertEqual(preset.raw['vision_file'], 'mmproj-BF16.gguf')
            self.assertEqual(preset.raw['modalities'], ['text', 'image'])
            self.assertEqual(recipes.with_vision(preset, 'none').bytes, total)
            for option in ('dspark_adaptive', 'mtp_tool_draft', 'mtp_prompt_lookup'):
                self.assertEqual(preset.raw['parameters'][option]['values'], [False, True])
        self.assertEqual(len(presets), 38)
        for variant in ('ud-iq4-xs-ud3.1', 'ud-q3-k-xl-ud3.1'):
            for draft, author in [('dflash2', 'incoai'), ('dflash2-san-digital', 'san-digital')]:
                name = f'{variant}:{draft}'
                picked = recipes.find(f'qwen3.8-flash-next:{name}', book)
                self.assertEqual(picked.raw['preset'], name)
                self.assertIs(picked, recipes.find(f'qwen3.8-flash-next:{variant}:DFlash2@{author}', book))
        for quant in ('ud-q4-k-m', 'ud-q8-k-xl'):
            vision = recipes.find(f'inkling-2-mini:{quant}-vision', book)
            text = recipes.find(f'inkling-2-mini:{quant}-dspark', book)
            self.assertEqual(vision.raw['modalities'], ['text', 'image'])
            self.assertEqual(vision.sources[0].include, [*text.sources[0].include, 'mmproj-BF16.gguf'])
            self.assertEqual(vision.bytes - text.bytes, 641805760)
        for r in book:
            if 'model_id' not in r.raw:
                continue
            adaptive = any(r.defaults.get(k) for k in ('dspark_adaptive', 'dflash_adaptive', 'mtp_adaptive'))
            if not adaptive:
                if r.raw.get('preset') and r.spec != 'none':
                    self.assertEqual(r.id, 'minicpm5-15b-a2.5b:q4-k-m-dspark')
                continue
            for key in ('mtp_prompt_lookup', 'mtp_tool_draft'):
                self.assertIs(r.defaults.get(key), True, r.id)
                self.assertEqual(r.raw['parameters'][key]['values'], [False, True], r.id)

    def test_published_sources_reject_mutable_or_missing_revisions(self):
        for update in ({'revision': 'main'}, {'revision': ''},
                       {'sources': [{'repo': 'example/draft', 'revision': 'main'}]}):
            raw = recipe(model='Example', precision='Q4', dir='Example',
                         defaults={'num_spec': 0}, **update)
            with self.subTest(update=update), tempfile.TemporaryDirectory(dir=ROOT) as folder:
                path = Path(folder) / 'example.json'
                path.write_text(json.dumps(raw))
                with patch.object(builder, 'problems', []):
                    self.assertIsNone(builder.load(path))
                    self.assertTrue(any('full commit SHA' in p for p in builder.problems))

    def test_flash_next_revisions_are_pinned_isolated_and_version_gated(self):
        book = {r['id']: r for r in builder.recipes()}
        for old in list(book.values()):
            if old['repo'] != 'unsloth/Qwen3.8-Flash-Next-GGUF' or old['id'].endswith('-ud3.1'):
                continue
            self.assertEqual(old['revision'], '766911a6b7369840a91dbcd95f9f997acaab6cd6')
            if old['id'] == 'qwen3.8-flash-next-iq4-xs-dflash2':
                self.assertNotIn(old['id'] + '-ud3.1', book)
                continue
            new = book[old['id'] + '-ud3.1']
            self.assertEqual(new['revision'], '084c631ac221016019d6e0a863afe92d90edd3b0')
            self.assertNotEqual(old['dir'], new['dir'])
            self.assertEqual(old['defaults'], new['defaults'])
            self.assertEqual(new['requires'], '0.3.22')
            self.assertEqual(builder.for_client([new], '0.3.13'), [])
            for source in [old, new, *old['sources'], *new['sources']]:
                self.assertRegex(source['revision'], r'^[0-9a-f]{40}$')

    def test_shared_directories_require_the_same_model_revision(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            directory = Path(folder)
            for name, revision in [('one', 'a' * 40), ('two', 'b' * 40)]:
                (directory / f'{name}.json').write_text(json.dumps(recipe(
                    id=name, model='Example', precision='Q4', dir='Shared',
                    revision=revision, defaults={'num_spec': 0})))
            with patch.object(builder, 'SOURCE', directory), patch.object(builder, 'problems', []):
                builder.recipes()
                self.assertTrue(any('each model revision needs its own directory' in p
                                    for p in builder.problems))

    def test_shared_directories_cannot_mix_auxiliary_revisions(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            directory = Path(folder)
            for name, revision in [('one', 'a' * 40), ('two', 'b' * 40)]:
                (directory / f'{name}.json').write_text(json.dumps(recipe(
                    id=name, model='Example', precision='Q4', dir='Shared',
                    sources=[{'repo': 'example/draft', 'revision': revision, 'subdir': 'draft'}],
                    defaults={'num_spec': 0})))
            with patch.object(builder, 'SOURCE', directory), patch.object(builder, 'problems', []):
                builder.recipes()
                self.assertTrue(any('shares source' in p for p in builder.problems))

    def test_revision_recipes_resolve_separate_installations(self):
        book = {r['id']: r for r in builder.recipes()}
        names = ['qwen3.8-flash-next-q3-k-xl', 'qwen3.8-flash-next-q3-k-xl-ud3.1']
        selected = [recipes.Recipe(book[name]) for name in names]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for entry in selected:
                dest = entry.path(root)
                dest.mkdir()
                (dest / 'model.gguf').touch()
            with patch.object(recipes, 'models_roots', return_value=[root]), \
                 patch.object(recipes, 'catalogue', return_value=selected), \
                 patch.object(recipes, '__version__', '0.3.22'):
                for entry in selected:
                    dest, resolved = recipes.locate(entry.id)
                    self.assertEqual(dest, entry.path(root))
                    self.assertEqual(resolved.revision, entry.revision)
            with patch.object(recipes, 'models_roots', return_value=[root]), \
                 patch.object(recipes, 'catalogue', return_value=selected), \
                 patch.object(recipes, '__version__', '0.3.21'), \
                 self.assertRaisesRegex(SnowLLMError, '0.3.22'):
                recipes.locate(names[1])

    def test_old_memory_limit_is_normalized_without_mutating_input(self):
        raw = recipe(defaults={'gpu_memory_utilization': .95})
        result = recipes.Recipe(raw)
        self.assertEqual(result.defaults, {'max_gpu_mem_util': .95})
        self.assertEqual(raw['defaults'], {'gpu_memory_utilization': .95})

    def test_runtime_validates_placement_before_loading(self):
        with self.assertRaisesRegex(SnowLLMError, 'max-gpu-mem'):
            recipes.Recipe(recipe(defaults={'max_gpu_mem_util': 2}))
        with self.assertRaisesRegex(SnowLLMError, 'device-map'):
            recipes.Recipe(recipe(defaults={'device_map': 'unknown=gpu'}))
        self.assertEqual(recipes.Recipe(recipe(defaults={'host_offload': '1GiB'})).defaults,
                         {'host_offload': 1 << 30})

    def test_conflicting_memory_limits_are_rejected(self):
        with self.assertRaisesRegex(SnowLLMError, 'conflicting'):
            recipes.Recipe(recipe(defaults={'gpu_memory_utilization': .9, 'max_gpu_mem_util': .95}))
        self.assertEqual(recipes.Recipe(recipe(defaults={
            'gpu_memory_utilization': .95, 'max_gpu_mem_util': .95})).defaults, {'max_gpu_mem_util': .95})

    def test_future_defaults_do_not_break_the_whole_catalogue(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'recipes.json'
            path.write_text(json.dumps({'schema': recipes.SCHEMA, 'recipes': [
                recipe(), recipe(id='future', requires='99.0.0', defaults={
                    'future_option': {'unrecognized': True}, 'max_gpu_mem_util': 'future-format'})]}))
            current, future = recipes.catalogue(str(path))
        self.assertTrue(current.servable)
        self.assertFalse(future.servable)
        self.assertEqual(future.state, 'needs 99.0.0')
        self.assertIn('pip install --upgrade', recipes.why(future))

    def test_unknown_defaults_on_a_supported_recipe_still_fail(self):
        with self.assertRaisesRegex(SnowLLMError, "not a recipe's to set"):
            recipes.Recipe(recipe(defaults={'future_option': True}))

    def test_v3_requires_applies_to_presets_combinations_and_aliases(self):
        model = json.loads((ROOT / 'recipes-v3/qwen4-35b-a3b.json').read_text())
        variant = 'ud-q4-k-m'
        draft = 'mtp-adaptive-shortlist'
        model['requires'] = '0.4.1'
        model['variants'][variant]['requires'] = '0.4.2'
        model['presets'][variant]['requires'] = '0.4.3'
        model['specs'][draft].update(requires='0.4.10', defaults={'future_option': True})
        model['legacy_ids'] = {
            'legacy-preset': {'preset': variant, 'requires': '0.4.1'},
            'legacy-draft': {'variant': variant, 'spec': draft, 'requires': '0.4.9'},
        }
        model_id = model['id']
        feed = builder.public_catalogue([model])
        self.assertNotIn('models', feed)  # Released clients prefer models when both forms are present.
        with patch.object(recipes, '__version__', '0.4.3'):
            for payload in ({'models': [model]}, feed):
                book = recipes._catalogue(payload, 'test')
                for name, minimum, servable in (
                    (f'{model_id}:{variant}', '0.4.3', True),
                    (f'{model_id}:{variant}:mtp-adaptive', '0.4.2', True),
                    (f'{model_id}:{variant}:{draft}', '0.4.10', False),
                    ('legacy-preset', '0.4.3', True),
                    ('legacy-draft', '0.4.10', False),
                ):
                    entry = recipes.find(name, book)
                    self.assertEqual((entry.requires, entry.servable), (minimum, servable))
        model['requires'] = '1.0.0'
        self.assertTrue(all(row['requires'] == '1.0.0' for row in recipes.expand(model)))

    def test_dev_minimum_distinguishes_dev_builds_and_stable(self):
        for client, required, allowed in (('0.4.4', '0.4.5.dev1', False),
                ('0.4.5.dev1', '0.4.5.dev1', True), ('0.4.5.dev1', '0.4.5', False),
                ('0.4.5.dev2', '0.4.5.dev10', False), ('0.4.5', '0.4.5.dev10', True)):
            with self.subTest(client=client, required=required), patch.object(recipes, '__version__', client):
                self.assertEqual(recipes.Recipe(recipe(requires=required)).servable, allowed)

    def test_explicit_preset_keeps_both_minimum_versions(self):
        model = json.loads((ROOT / 'recipes-v3/qwen4-35b-a3b.json').read_text())
        preset = 'ud-q4-k-m:mtp-adaptive'
        model['presets'][preset].update(requires='0.4.10', inference={'future_option': True})
        target = model['id'] + ':ud-q4-k-m'
        with patch.object(recipes, '__version__', '0.4.9'):
            book = recipes._catalogue(builder.public_catalogue([model]), 'test')
            self.assertTrue(recipes.find(target, book).servable)
            with patch.object(recipes, 'catalogue', return_value=book):
                for ref, overlay in ((target, preset), (model['id'] + ':' + preset, 'ud-q4-k-m')):
                    with self.subTest(ref=ref), self.assertRaisesRegex(SnowLLMError, 'wants snowllm 0.4.10'):
                        recipes.locate(ref, preset=overlay)

    def test_incompatible_catalogue_schema_has_an_upgrade_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'recipes.json'
            path.write_text(json.dumps({'schema': recipes.SCHEMA + 1, 'recipes': []}))
            with self.assertRaisesRegex(SnowLLMError, 'Upgrade:'):
                recipes.catalogue(str(path))

    def test_client_views_preserve_compatible_settings(self):
        book = builder.recipes()
        self.assertFalse(builder.problems)
        before = copy.deepcopy(book)
        old = {r['id']: r for r in builder.for_client(book, '0.3.13')}
        key = 'deepseek-v4-flash-iq2-xxs-400k'
        self.assertNotIn(key,old)
        current = {r['id']: r for r in book}
        self.assertEqual(current[key]['defaults']['max_gpu_mem_util'], .95)
        self.assertEqual(current[key]['defaults']['max_host_mem_util'], .75)
        future = 'deepseek-v4.1-flash-1017-vq-q4-k'
        self.assertNotIn(future, old)
        self.assertEqual(current[future]['defaults']['max_host_mem_util'], .75)
        self.assertEqual(book, before)

    def test_producer_requires_a_version_gate_for_new_options(self):
        raw = recipe(model='Example', precision='Q4', dir='Example',
                     requires='0.3.13', defaults={'max_host_mem_util': .9})
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'example.json'
            path.write_text(json.dumps(raw))
            with patch.object(builder, 'problems', []):
                self.assertIsNone(builder.load(path))
                self.assertTrue(any('newer than 0.3.13' in text for text in builder.problems))
        for option in ('mtp_adaptive', 'mtp_prompt_lookup', 'mtp_tool_draft', 'dflash_adaptive'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, 'newer than 0.3.13'):
                builder.for_client([{**raw, 'defaults': {option: True}}], '0.3.13')
            with self.subTest(option=option), tempfile.TemporaryDirectory(dir=ROOT) as folder:
                path = Path(folder) / 'example.json'
                path.write_text(json.dumps({**raw, 'requires': '0.3.24', 'defaults': {option: True}}))
                with patch.object(builder, 'problems', []):
                    self.assertIsNone(builder.load(path))
                    self.assertTrue(any('requires SnowLLM 0.3.25' in text for text in builder.problems))
        raw['requires'] = '0.3.14'
        self.assertEqual(builder.for_client([raw], '0.3.13'), [])

    def test_large_model_recipes_keep_single_request_capacity_settings(self):
        book = builder.recipes()
        expected = {'deepseek-v4-flash-iq2-xxs-400k': 409600,
                    'glm5.3-flash-iq2-xxs': 227328,
                    'glm5.3-flash-iq2-xxs-mtp': 227328}
        for view in (book, builder.for_client(book, '0.3.13')):
            selected = {r['id']: r for r in view}
            for key, context in expected.items():
                with self.subTest(recipe=key, legacy=view is not book):
                    if view is not book:
                        self.assertNotIn(key,selected)
                        continue
                    defaults = selected[key]['defaults']
                    self.assertEqual(defaults['max_num_seqs'], 1)
                    self.assertEqual(defaults['max_model_len'], context)
                    self.assertEqual(defaults['max_num_batched_tokens'], 8192)
                    memory = 'max_gpu_mem_util' if view is book else 'gpu_memory_utilization'
                    self.assertEqual(defaults[memory], .95)
                    self.assertEqual(defaults['max_host_mem_util'],.75)
            for key in ('qwen3.8-flash-next-iq4-xs', 'qwen3.8-flash-next-q3-k-xl'):
                with self.subTest(recipe=key, legacy=view is not book):
                    self.assertEqual(selected[key]['defaults']['max_model_len'], 409600)

    def test_generated_versioned_feeds_and_old_alias(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / 'recipe-v2.json'
            with patch.object(builder, 'OUT', path), patch('sys.argv', ['build-recipes.py']):
                builder.main()
            current = json.loads(path.read_text())
            feed = json.loads(path.with_name('recipe-v3.json').read_text())
            public = recipes._catalogue(feed, 'test')
            public_ids = {row.raw['model_id'] for row in public if 'model_id' in row.raw}
            bundled = [json.loads(path.read_text()) for path in (ROOT / 'recipes-v3').glob('*.json')]
            self.assertEqual(public_ids, {model['id'] for model in bundled if not model.get('bundled_only')})
            website = json.loads(path.with_name('recipe-catalogue-v3.json').read_text())
            entries = {row.ref: row for row in recipes.catalogue(bundle=True)
                       if 'model_id' in row.raw and row.repo != 'TBD'}
            self.assertEqual(website['schema'], 3)
            self.assertEqual({row['id'] for row in website['recipes']}, entries.keys())
            qwen4 = next(row for row in website['recipes'] if row['id'] == 'b/qwen4-35b-a3b:ud-q4-k-m')
            qwen4_rows = [row for row in public if row.raw.get('model_id') == 'qwen4-35b-a3b']
            self.assertEqual({row.spec for row in qwen4_rows},
                             {'none', 'mtp', 'mtp-adaptive', 'mtp-adaptive-shortlist', 'dflash2'})
            self.assertEqual({row.requires for row in qwen4_rows if row.raw['variant'] == 'fp8'}, {'0.4.5.dev1'})
            for row in qwen4_rows:
                if row.raw['variant'] != 'fp8':
                    expected = '0.4.5.dev2' if row.defaults.get('kv_cache_dtype') == 'nvfp4' else '0.4.1'
                    self.assertEqual(row.requires, expected, row.id)
            gemma_rows = [row for row in public if row.raw.get('model_id') == 'gemma-4-26b-a4b-it']
            self.assertEqual({row.spec for row in gemma_rows}, {'none', 'mtp', 'mtp-adaptive'})
            self.assertEqual({(row.raw['variant'], row.requires) for row in gemma_rows},
                             {('q4-k-m', '0.4.1'), ('ud-q4-k-m', '0.4.2')})
            self.assertEqual(qwen4['bytes'], entries[qwen4['id']].bytes)
            self.assertEqual(qwen4['family'], 'Qwen')
            for model in feed.get('models', []):
                for preset in model['presets'].values():
                    self.assertIn(preset['draft'], model['variants'][preset['variant']]['specs'])
            prefix = 'qwen3.8-flash-next:'
            for name in ('dflash2', 'dflash2-san-digital'):
                entry = recipes.find(prefix + 'ud-iq4-xs-ud3.1:' + name, public)
                self.assertEqual(entry.sources[-1].subdir, name)
                self.assertEqual(entry.defaults['dflash'], '@model/' + name)
            self.assertNotIn(prefix + 'q4-fast:mtp-adaptive', {row.id for row in public})
            old = json.loads((path.parent / 'recipes/0.3.13.json').read_text())
            self.assertEqual(current['schema'], 2)
            self.assertEqual(old['schema'], 1)
            self.assertEqual(list(current['recipe_types']), [
                'qwen38fn', 'minicpm', 'qwen35moe', 'lfm', 'deepseek', 'glm', 'qwen35dense', 'mineru', 'inkling',
            ])
            self.assertEqual({r['type'] for r in current['recipes']}, current['recipe_types'].keys())
            self.assertNotIn('recipe_types', old)
            self.assertTrue(all('type' not in r for r in old['recipes']))
            self.assertEqual((path.parent/'recipe.json').read_bytes(),
                             (path.parent/'recipes/0.3.13.json').read_bytes())

    def test_v41_dspark_recipe_reuses_the_base_download_and_stays_out_of_legacy_feed(self):
        book = builder.recipes()
        selected = {r['id']: r for r in book}
        base = selected['deepseek-v4.1-flash-1017-vq-q4-k']
        draft = selected[base['id'] + '-dspark']
        for key in ('dir', 'repo', 'revision', 'include', 'bytes'):
            self.assertEqual(draft[key], base[key])
        self.assertEqual(draft['defaults'], {**base['defaults'], 'dflash': '@model', 'dflash_block': 5})
        self.assertEqual(builder.spec_of(draft), 'DSpark')
        self.assertEqual(draft['defaults']['max_num_batched_tokens'], 8192)
        self.assertEqual(draft['defaults']['max_gpu_mem_util'], .94)
        self.assertEqual(draft['defaults']['max_host_mem_util'], .75)
        self.assertEqual(draft['requires'], '0.3.19')
        self.assertEqual(base['requires'], '0.3.19')
        self.assertEqual(draft['defaults']['prefix_memory_ratio'], .08)
        self.assertEqual(recipes.Recipe(draft).stale, builder.needs_newer(draft))
        self.assertNotIn(draft['id'], {r['id'] for r in builder.for_client(book, '0.3.13')})

    def test_flash_next_recipes_keep_four_slots_and_8k_prefill(self):
        book = builder.recipes()
        for view in (book, builder.for_client(book, '0.3.13')):
            selected = [r for r in view if r['id'].startswith('qwen3.8-flash-next-')]
            self.assertEqual(len(selected), 12 if view is book else 5)
            for raw in selected:
                with self.subTest(recipe=raw['id'], legacy=view is not book):
                    defaults = raw['defaults']
                    self.assertEqual(defaults['max_num_seqs'], 4)
                    self.assertEqual(defaults['max_num_batched_tokens'], 8192)
                    self.assertEqual(defaults.get('max_gpu_mem_util', .9), .9)
                    self.assertEqual(defaults.get('gpu_memory_utilization', .9), .9)

    def test_ud31_adaptive_shares_weights_and_preserves_fixed_installation(self):
        entries = {r.id: r for r in recipes.catalogue(bundle=True)}
        for quant in ('q3-k-xl', 'iq4-xs'):
            fixed = entries[f'qwen3.8-flash-next-{quant}-ud3.1']
            adaptive = entries[f'qwen3.8-flash-next-{quant}-mtp-adaptive-ud3.1']
            self.assertEqual(recipes.source_digest(adaptive), recipes.source_digest(fixed))
            self.assertEqual(adaptive.dir, fixed.dir)
            self.assertEqual(adaptive.defaults, {**fixed.defaults, 'num_spec': 7, 'mtp_adaptive': True})
            self.assertEqual(adaptive.requires, '0.3.25')
            with patch.object(recipes, '__version__', '0.3.24'):
                self.assertTrue(adaptive.stale)
                self.assertTrue(fixed.servable)
            for order in ((fixed, adaptive), (adaptive, fixed)):
                with tempfile.TemporaryDirectory() as folder:
                    dest = fixed.path(Path(folder))
                    dest.mkdir()
                    for entry in order:
                        recipes.write_manifest(entry, dest, [])
                    self.assertEqual(json.loads((dest / recipes.MANIFEST).read_text())['id'], fixed.id)
                    saved = {r.id: r.defaults for r in recipes.on_disk(Path(folder))}
                    self.assertEqual(saved, {r.id: r.defaults for r in order})
                    self.assertEqual(next(iter(saved)), fixed.id)
                    for entry in order:
                        self.assertEqual(recipes.manifest(entry, dest)['defaults'], entry.defaults)

    def test_old_saved_default_is_migrated_without_changing_explicit_overrides(self):
        old = 'https://snowllm.dev/recipe.json'
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {}, clear=True):
            path = Path(folder) / 'config.json'
            url, source = config.recipes_source(path, dict(models_dir=folder, library_path=None, recipes_url=old))
            self.assertEqual((url, source), (config.DEFAULT_RECIPES_URL, 'default'))
            self.assertEqual(config.recipes_source(path, {'recipes_url': old}), (old, 'config'))
            self.assertEqual(config.recipes_source(path, {}, override=old), (old, 'command-line'))
            pinned = 'https://snowllm.dev/recipes/0.3.13.json'
            self.assertEqual(config.recipes_source(path, {'recipes_url': pinned}), (pinned, 'config'))
            with patch.dict('os.environ', {'SNOWLLM_RECIPES_URL': old}):
                self.assertEqual(config.recipes_source(path, {}), (old, 'environment'))

    def test_old_manifest_remains_usable_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / 'model'
            model.mkdir()
            (model / recipes.MANIFEST).write_text(json.dumps(recipe(
                defaults={'gpu_memory_utilization': .95}, requires='0.3.13')))
            result, = recipes.on_disk(Path(folder))
        self.assertTrue(result.servable)
        self.assertEqual(result.defaults, {'max_gpu_mem_util': .95})


if __name__ == '__main__':
    unittest.main()
