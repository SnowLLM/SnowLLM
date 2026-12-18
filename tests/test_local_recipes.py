# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from snowllm import cli
from snowllm.daemon.api import create_app
from snowllm.daemon.manager import DaemonManager
from snowllm.errors import SnowLLMError
from snowllm.hub import creator_cli, local_recipes, recipes


class LocalRecipeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / 'config.json'
        self.model = self.root / 'existing weights'
        self.model.mkdir()
        self.file = self.model / 'model.gguf'
        self.file.touch()
        self.enterContext(patch.dict(os.environ, SNOWLLM_CONFIG=str(self.config),
                                     SNOWLLM_MODELS=str(self.root), SNOWLLM_MODEL_DIRS='',
                                     SNOWLLM_RECIPES_URL=str(self.root / 'offline')))
        self.store = local_recipes.Store()

    def run_cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = creator_cli.main(args[0], list(args[1:]))
        self.assertEqual(result, 0, output.getvalue())
        return output.getvalue()

    def test_offline_cli_roundtrip(self):
        self.run_cli('recipe', 'create', 'Mine', '--model', str(self.file))
        self.run_cli('preset', 'create', 'Mine:long', '--max-model-len', '64k', '--kv-cache-dtype', 'int8',
                     '--label', '长上下文', '--vision-placement', 'disk', '--default')
        model = json.loads(self.run_cli('recipe', 'show', 'local/Mine'))
        self.assertEqual(model['presets']['default']['inference'], {})
        self.assertEqual(model['presets']['long']['inference'],
                         dict(max_model_len=65536, kv_cache_dtype='int8', vision_placement='disk'))
        with patch.object(recipes, 'catalogue', side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            _, args, path, row = cli.prepare(['local/Mine', '--max-model-len', '32k'])
            self.assertEqual((args.max_model_len, args.kv_cache_dtype, args.vision_placement), (32768, 'int8', 'disk'))
            self.assertEqual((row.ref, path), ('local/Mine:long', str(self.file)))
            self.assertEqual(recipes.locate('local/Mine:default')[1].defaults, {})
            with self.assertRaises(SnowLLMError):
                recipes.locate('local/Mine:lon')
        self.run_cli('preset', 'edit', 'Mine:long', '--reset', 'max_model_len')
        self.assertNotIn('max_model_len', recipes.locate('local/Mine')[1].defaults)
        export = str(self.root / 'saved.json')
        self.run_cli('recipe', 'export', 'Mine', export)
        self.run_cli('recipe', 'import', export, '--id', 'other')
        self.run_cli('preset', 'default', 'Mine:default')
        self.run_cli('preset', 'delete', 'Mine:long')
        self.run_cli('recipe', 'delete', 'Mine')
        self.assertEqual(recipes.locate('local/other')[1].ref, 'local/other:long')
        self.assertEqual(list(self.model.iterdir()), [self.file])

    def test_copy_all_bundled_and_flattened_models(self):
        for model in recipes.bundled_models():
            name = model['id']
            with self.subTest(name):
                copied = self.store.copy('b/' + name)
                self.assertNotIn('legacy_ids', copied)
                book = local_recipes.entries(copied)
                flat = [r for r in local_recipes.expand(model) if 'model_id' in r]
                rebuilt = local_recipes.from_rows(name, flat)
                def signature(rows):
                    return {r.ref: (r.defaults, r.dir, r.spec, r.requires, r.raw.get('vision_file'),
                                    recipes.source_digest(r), r.raw.get('min_system_gib')) for r in rows}
                self.assertEqual(signature(book), signature(local_recipes.entries(rebuilt)))

    def test_local_clone_is_independent_and_reuses_downloads(self):
        model = self.store.copy('b/qwen4-35b-a3b')
        self.store.save(model)
        self.run_cli('recipe', 'clone', 'local/qwen4-35b-a3b', 'copy')
        self.run_cli('recipe', 'delete', 'qwen4-35b-a3b')
        self.run_cli('preset', 'create', 'copy:small', '--num-spec', '7', '--vision', 'none', '--default')
        row = recipes.find('local/copy', self.store.book())
        self.assertEqual(row.raw['vision_file'], 'none')
        self.assertEqual(row.dir, model['variants']['ud-q4-k-m']['dir'])
        self.assertEqual(row.defaults['num_spec'], 7)
        self.assertNotIn('max_model_len', row.defaults)
        self.assertNotIn('small', self.store.copy('b/qwen4-35b-a3b')['presets'])
        self.assertFalse(row.path().exists())
        with self.assertRaises(SnowLLMError):
            self.store.save(model | {'id': '../unsafe'})
        with self.assertRaises(SnowLLMError):
            local_recipes.parse_options(['--api-key-file', 'private.key'])

    def test_validation_missing_shards_collision_and_stale_edits(self):
        shard = self.model / 'split-00001-of-00002.gguf'
        shard.touch()
        model = local_recipes.blank('weights', str(shard))
        self.store.save(model)
        with self.assertRaisesRegex(SnowLLMError, 'split-00002-of-00002'):
            recipes.locate('local/weights')
        (self.model / 'split-00002-of-00002.gguf').touch()
        self.assertEqual(recipes.locate('local/weights')[0], shard)
        model, version = self.store.read('weights')
        with self.assertRaisesRegex(SnowLLMError, 'already exists'):
            self.store.save(model)
        self.store.save(model | {'model': 'updated'}, version)
        with self.assertRaisesRegex(SnowLLMError, 'changed'):
            self.store.save(model, version)
        with self.assertRaisesRegex(SnowLLMError, 'changed'):
            self.store.delete('weights', version)
        self.store.path('broken').write_text('{')
        errors = []
        self.assertEqual([r.id for r in self.store.book(errors=errors)], ['local/weights:default'])
        self.assertEqual(len(errors), 1)

    def test_explicit_overrides_match_cli_conflicts(self):
        model = self.store.copy('b/qwen4-35b-a3b')
        key = model['recommended']['preset']
        model['presets'][key]['inference']['max_gpu_mem_util'] = .9
        model['presets']['tiny'] = local_recipes.make_preset(model, ['--max-gpu-mem', '8GiB', '--num-spec', '0'], base=key)
        row = recipes.find('local/qwen4-35b-a3b:tiny', local_recipes.entries(model))
        self.assertEqual(row.defaults['max_gpu_mem_gib'], 8)
        self.assertNotIn('max_gpu_mem_util', row.defaults)
        self.assertNotIn('mtp_adaptive', row.defaults)
        self.assertEqual(row.defaults['num_spec'], 0)
        model['presets']['bad'] = local_recipes.make_preset(model, ['--num-spec', '9999'], base=key)
        with self.assertRaises(SnowLLMError):
            self.store.save(model)

    def test_reset_then_save_matches_direct_launch(self):
        model = local_recipes.blank('example', str(self.file))
        model['specs']['auto']['defaults'] = dict(mtp_adaptive=True, mtp_prompt_lookup=True, num_spec=2)
        presets = model['presets']
        presets['default'] = local_recipes.make_preset(model, [], base='default', reset=['mtp_adaptive'])
        flags = ['--num-spec', '0']
        presets['saved'] = local_recipes.make_preset(model, flags, base='default')
        self.store.save(model)
        with contextlib.redirect_stdout(io.StringIO()):
            direct = cli.prepare(['local/example', *flags])[1]
            saved = cli.prepare(['local/example:saved'])[1]
        self.assertTrue(direct.mtp_prompt_lookup)
        self.assertEqual(presets['saved']['engine_defaults'], ['mtp_adaptive'])
        for key in recipes.SETTABLE:
            self.assertEqual(getattr(direct, key), getattr(saved, key), key)

    def test_only_inherited_conflicts_need_an_engine_default(self):
        model = local_recipes.blank('example', str(self.file))
        model['presets']['default']['inference'] = dict(max_gpu_mem_util=.9)
        model['variants']['local']['defaults'] = dict(max_host_mem_util=.6)
        flags = ['--max-gpu-mem', '12GiB', '--max-host-mem', '4GiB']
        preset = local_recipes.make_preset(model, flags, base='default')
        self.assertEqual(preset['inference'], dict(max_gpu_mem_gib=12, max_host_mem_gib=4))
        self.assertEqual(preset['engine_defaults'], ['max_host_mem_util'])

    def test_explicit_settings_survive_indirect_overrides(self):
        model = local_recipes.blank('example', str(self.file))
        model['specs']['auto']['defaults'] = dict(mtp_adaptive=True, mtp_tool_draft=True, mtp_prompt_lookup=True)
        flags = ['--no-mtp-adaptive', '--mtp-prompt-lookup']
        model['presets']['saved'] = local_recipes.make_preset(model, flags, base='default')
        row = recipes.find('local/example:saved', local_recipes.entries(model))
        self.assertEqual(row.defaults, dict(mtp_adaptive=False, mtp_prompt_lookup=True))

    async def test_management_copy_save_and_delete(self):
        manager = DaemonManager(self.config)
        self.addAsyncCleanup(manager.client.aclose)
        app = create_app(manager)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            request = dict(source='b/qwen4-35b-a3b', base='ud-q4-k-m:mtp-adaptive', variant='ud-q4-k-m',
                           draft='none', vision='none', options=['--max-model-len', '8k'])
            response = await client.post('/daemon/local-recipes/draft', json=request)
            self.assertEqual(response.status_code, 200, response.text)
            draft = response.json()
            self.assertFalse(self.store.root.exists())
            model = draft['model']
            model['presets']['custom'] = draft['preset']
            local_recipes.set_default(model, 'custom')
            saved = await client.post('/daemon/local-recipes', json=dict(action='save', model=model))
            self.assertEqual(saved.status_code, 200, saved.text)
            again = await client.post('/daemon/local-recipes', json=dict(action='save', model=model))
            self.assertEqual(again.status_code, 400)
            catalog = (await client.get('/daemon/recipes?local=true')).json()
            current = next(row for row in catalog['recipes'] if row['recommended'])
            self.assertEqual(current['id'], 'local/qwen4-35b-a3b:custom')
            self.assertEqual(current['defaults'], {'num_spec': 0, 'max_model_len': 8192})
            ref = current['model_id']
            data = (await client.post('/daemon/local-recipes/draft', json={'source': ref})).json()
            result = await client.post('/daemon/local-recipes', json=dict(action='delete', model=data['model'], revision=data['revision']))
            self.assertEqual(result.status_code, 200, result.text)
            self.assertFalse(self.store.book())
