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

TEST_TAGS = ('cpu', 'unit')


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
        env = patch.dict(os.environ, SNOWLLM_CONFIG=str(self.config),
                         SNOWLLM_MODELS=str(self.root), SNOWLLM_MODEL_DIRS='',
                         SNOWLLM_RECIPES_URL=str(self.root / 'offline'))
        env.start()
        self.addCleanup(env.stop)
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

    def test_shortlist_precision_is_scoped_to_its_mtp_weights(self):
        model = self.store.copy('b/qwen4-35b-a3b')
        presets = model['presets']
        key = model['recommended']['preset']
        enable = '--mtp-head-shortlist'
        presets['fast'] = local_recipes.make_preset(
            model, [enable, '--mtp-head-shortlist-quant', 'q2'], base=key)
        self.assertEqual(presets['fast']['inference']['mtp_head_shortlist_quant'], 'q2')
        for args in ([enable], ['--no-mtp-head-shortlist'], ['--num-spec', '0']):
            result = local_recipes.make_preset(model, args, base='fast')
            self.assertNotIn('mtp_head_shortlist_quant', result['inference'])
        result = local_recipes.make_preset(model, [], base='fast', draft='none')
        self.assertNotIn('mtp_head_shortlist', result['inference'])
        self.assertNotIn('mtp_head_shortlist_quant', result['inference'])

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

    def test_selected_mtp_file_is_explicit_and_draft_overrides_clear_it(self):
        head = self.model / 'mtp-Q8.gguf'
        head.touch()
        model = local_recipes.blank('example', str(self.file))
        model['specs']['auto']['defaults'] = {'mtp_head': '@model/' + head.name}
        self.store.save(model)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.prepare(['local/example'])[1].mtp_head, str(head))
            self.assertIsNone(cli.prepare(['local/example', '--num-spec', '0'])[1].mtp_head)
            self.assertIsNone(cli.prepare(['local/example', '--dflash', 'draft.gguf'])[1].mtp_head)
        head.unlink()
        row = self.store.book('local/example')[0]
        self.assertIn(head.name, local_recipes.checkpoint_error(self.file, row))

    def test_mixed_downloads_and_launch_paths(self):
        from snowllm.hub.inventory import catalogue_rows

        model = local_recipes.blank('mixed')
        model['sources']['hub'] = dict(repo='org/main')
        variant = model['variants']['local'] = dict(
            source='hub', revision='main', dir='main', include=['model.gguf'], local_path=str(self.file),
            precision='Q4', modalities=['text'], default_vision_head='none', download_bytes=dict(auto=10, dspark=13),
            drafts=dict(auto={}, dspark=dict(include=['dspark/dspark.gguf'], defaults=dict(dflash='@model/dspark/dspark.gguf'))))
        head = dict(file='mmproj-BF16.gguf', bytes=2)
        model['vision_heads'] = {'hub': {'bf16': head}}
        model['presets']['default'].update(draft='dspark', vision_head='bf16')
        path = self.store.save(model)
        row = recipes.find('local/mixed', self.store.book())
        self.assertEqual(row.bytes, 5)
        self.assertEqual([s.include for s in row.sources], [['dspark/dspark.gguf'], ['mmproj-BF16.gguf']])
        self.assertIsNone(local_recipes.local_error(row))
        self.assertIsNone(recipes.installed(row, self.root))
        dest = row.path(self.root)
        self.assertEqual(dest.parent, self.root)
        self.assertNotEqual(dest, self.model)
        with self.assertRaises(SnowLLMError):
            recipes.pull(row, self.file)
        draft = dest / 'dspark/dspark.gguf'
        vision = dest / 'vision/mmproj-BF16.gguf'
        for resource in (draft, vision):
            resource.parent.mkdir(parents=True)
            resource.touch()
        with contextlib.redirect_stdout(io.StringIO()):
            _, args, main, _ = cli.prepare(['local/mixed'])
        self.assertEqual((main, args.dflash, args.vision_head), (str(self.file), str(draft), str(vision)))
        info = catalogue_rows([row], [self.root], '', bundle=False, local=True)[0]
        self.assertTrue(info['loadable'])
        self.assertEqual((info['repo'], info['bytes'], info['download_path']), ('org/main', 5, str(dest)))
        self.assertEqual(info['vision_options'][0]['bytes'], 3)
        vision.unlink()
        self.assertIsNone(recipes.installed(row, self.root))
        self.assertEqual(recipes.locate('local/mixed:default:vision=none')[0], self.file)

        draft_copy = self.root / 'dspark.gguf'
        draft_copy.touch()
        variant['drafts']['dspark']['local_path'] = str(draft_copy)
        head['local_path'] = str(vision)
        self.store.save(model, self.store.read(path.stem)[1])
        row = recipes.find('local/mixed', self.store.book())
        self.assertEqual((row.repo, row.bytes), ('TBD', 0))
        with self.assertRaisesRegex(SnowLLMError, 'missing auxiliary'):
            recipes.locate('local/mixed')
        vision.touch()
        self.assertEqual(recipes.locate('local/mixed')[0], self.file)
        del variant['local_path']
        row = recipes.find('local/mixed', local_recipes.entries(model))
        self.assertEqual([s.include for s in row.sources], [['model.gguf']])
        self.assertEqual((row.bytes, row.defaults['dflash'], row.raw['vision_file']), (10, str(draft_copy), str(vision)))
        row.path().mkdir()
        (row.path() / 'model.gguf').touch()
        self.assertEqual(recipes.installed(row, self.root), row.path())
        draft_copy.unlink()
        self.assertIsNone(recipes.installed(row, self.root))
        self.assertTrue(catalogue_rows([row], [self.root], '', bundle=False, local=True)[0]['local_unavailable'])
        self.assertEqual(list(self.model.iterdir()), [self.file])

    def test_local_checkpoint_with_separate_mtp_and_vision_repositories(self):
        model = local_recipes.blank('extra', str(self.file))
        model['sources']['aux'] = dict(repo='org/draft', revision='main', include=['mtp-a.gguf'], subdir='drafts/a')
        method = dict(sources=['aux'], defaults=dict(mtp_head='@model/drafts/a/mtp-a.gguf'))
        model['variants']['local'].update(drafts=dict(auto={}, mtp=method), download_bytes=dict(auto=0, mtp=4),
                                          default_vision_head='none')
        model['vision_heads'] = {'local': {'a': dict(repo='org/vision', revision='pinned', file='mmproj-a.gguf', bytes=5)}}
        model['presets']['default'].update(draft='mtp', vision_head='a')
        self.store.save(model)
        row = recipes.find('local/extra', self.store.book())
        self.assertEqual([(s.repo, s.revision) for s in row.sources], [('org/draft', 'main'), ('org/vision', 'pinned')])
        self.assertEqual(row.bytes, 9)
        copy = self.root / 'mtp-copy.gguf'
        copy.touch()
        method['local_path'] = str(copy)
        row = recipes.find('local/extra', local_recipes.entries(model))
        self.assertEqual((row.repo, row.bytes, row.defaults['mtp_head']), ('org/vision', 5, str(copy)))
        text = recipes.with_vision(row, 'none')
        self.assertEqual((text.repo, text.bytes, text.path()), ('TBD', 0, self.file))
        method['local_path'] = 'relative.gguf'
        with self.assertRaisesRegex(SnowLLMError, 'absolute'):
            local_recipes.entries(model)

    def test_changing_vision_choice_drops_previous_download(self):
        model = local_recipes.blank('vision')
        model['sources']['hub'] = {'repo': 'org/model'}
        model['variants']['local'] = dict(source='hub', revision='main', dir='vision', include=['main.gguf'],
                                          precision='Q4', modalities=['text'], specs=['auto'],
                                          default_vision_head='none', download_bytes={'auto': 10})
        model['vision_heads'] = {'hub': {name: dict(file=f'mmproj-{name}.gguf', bytes=i)
                                         for i, name in enumerate(['F16', 'BF16'], 1)}}
        model['presets']['default']['vision_head'] = 'F16'
        row, = local_recipes.entries(model)
        self.assertEqual(row.bytes, 11)
        disabled = recipes.with_vision(row, 'none')
        self.assertEqual(len(disabled.sources), 1)
        self.assertEqual(disabled.bytes, 10)
        other = recipes.with_vision(row, 'BF16')
        self.assertEqual([s.include for s in other.sources], [['main.gguf'], ['mmproj-BF16.gguf']])
        self.assertEqual(other.bytes, 12)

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

    async def test_creator_inspection_and_preset_settings_do_not_save(self):
        manager = DaemonManager(self.config)
        self.addAsyncCleanup(manager.client.aclose)
        transport = httpx.ASGITransport(app=create_app(manager))
        async with httpx.AsyncClient(transport=transport, base_url='http://testserver/daemon/local-recipes/') as client:
            local = await client.post('inspect', json=dict(source='local', value=str(self.file)))
            self.assertEqual(local.json()['format'], 'GGUF')
            invalid = await client.post('inspect', json=dict(source='huggingface', value='https://example.org/a/b'))
            self.assertEqual(invalid.status_code, 400)
            fresh = (await client.post('draft', json={})).json()
            self.assertEqual(fresh['model']['variants'], {})
            self.assertEqual(fresh['method_details'], {})
            self.assertEqual(fresh['model']['presets'], {})
            draft = (await client.post('draft', json=dict(path=str(self.file)))).json()
            model = draft['model']
            self.assertEqual(draft['methods']['local'], ['auto'])
            self.assertIn('auto', draft['method_details']['local'])
            self.assertEqual(model['presets'], {})
            self.assertNotIn('recommended', model)
            empty = await client.post('http://testserver/daemon/local-recipes', json=dict(action='save', model=model))
            self.assertEqual(empty.status_code, 400)
            model['presets']['first'] = dict(variant='local', draft='auto', draft_params={}, inference={})
            local_recipes.set_default(model, 'first')
            model['presets']['second'] = dict(model['presets']['first'], inference={'max_host_mem_gib': 8})
            data = dict(model=model, changes={
                'first': dict(options=['--max-model-len', '32k', '--max-gpu-mem', '0.97',
                                         '--max-host-mem', '10GiB', '--max-disk-offload', '128GiB']),
                'second': dict(options=['--kv-cache-dtype', 'int8'], reset=['max_host_mem_gib'])})
            response = await client.post('settings', json=data)
            self.assertEqual(response.status_code, 200, response.text)
            presets = response.json()['presets']
            self.assertEqual(presets['first']['inference'], dict(max_model_len=32768, max_gpu_mem_util=0.97,
                                                                   max_host_mem_gib=10, max_disk_mem_gib=128))
            self.assertEqual(presets['second']['inference'], dict(kv_cache_dtype='int8'))
            data['changes']['second']['options'] = ['--not-a-load-option']
            self.assertEqual((await client.post('settings', json=data)).status_code, 400)
            self.assertFalse(self.store.root.exists())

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
            self.assertEqual(draft['path_template'].replace('{id}', model['id']), saved.json()['path'])
            self.assertEqual(Path(saved.json()['path']), self.store.path(model['id']))
            self.assertTrue(Path(saved.json()['path']).is_file())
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
