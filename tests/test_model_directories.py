# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx

from snowllm import config
from snowllm.hub import recipes
from snowllm.daemon.api import create_app
from snowllm.daemon.manager import DaemonManager
from snowllm.daemon.worker import LoadModel, model_sources

TEST_TAGS = ('cpu', 'unit')


def example_recipe():
    return recipes.Recipe(dict(id='example', dir='Example', model='Example', precision='BF16',
        repo='example/model', revision='a' * 40, include=['*.gguf'], defaults={}))


class ModelDirectoryConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'config.json'
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_legacy_configuration_and_return_type(self):
        values = {'models_dir': 'models'}
        expected = self.root / 'models'
        self.assertEqual(config.models_directory(self.path, values), (expected, 'config'))
        self.assertEqual(config.models_directories(self.path, values), ([expected], 'config'))

    def test_order_relative_paths_and_duplicates(self):
        values = {'models_dir': 'legacy', 'models_dirs': ['fast', 'archive', './fast']}
        self.assertEqual(config.models_directories(self.path, values),
                         ([self.root / 'fast', self.root / 'archive'], 'config'))
        self.assertEqual(config.models_directory(self.path, values)[0], self.root / 'fast')

    def test_old_environment_stays_one_path_and_overrides_saved_list(self):
        path = self.root / 'models with spaces'
        os.environ['SNOWLLM_MODELS'] = str(path)
        self.assertEqual(config.models_directories(self.path, {'models_dirs': ['archive']}),
                         ([path], 'environment'))

    def test_environment_list_and_explicit_single_override(self):
        paths = [self.root / 'fast', self.root / 'archive']
        os.environ['SNOWLLM_MODEL_DIRS'] = json.dumps(list(map(str, paths)))
        self.assertEqual(config.models_directories(self.path, {}), (paths, 'environment'))
        self.assertEqual(config.models_directory(self.path, {}, str(self.root / 'override')),
                         (self.root / 'override', 'command-line'))

    def test_invalid_lists_and_environment_are_rejected(self):
        for value in [[], [''], ['ok', 1], None, 'one']:
            with self.subTest(value=value):
                self.path.write_text(json.dumps({'models_dirs': value}))
                with self.assertRaises(ValueError):
                    config.read_config(self.path)
        for value in ['not-json', '[]', '[1]', '"one"']:
            with self.subTest(value=value), patch.dict(os.environ, SNOWLLM_MODEL_DIRS=value):
                with self.assertRaises(ValueError):
                    config.models_directories(self.path, {})

    def test_symlinked_roots_are_deduplicated(self):
        actual = self.root / 'actual'
        actual.mkdir()
        alias = self.root / 'alias'
        alias.symlink_to(actual, target_is_directory=True)
        self.assertEqual(config.models_directories(self.path, {
            'models_dirs': [str(actual), str(alias)]})[0], [actual])


class ModelDirectoryLookupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.roots = [self.root / 'fast', self.root / 'archive']
        for path in self.roots:
            path.mkdir()
        self.recipe = example_recipe()

    def copy(self, root, partial=False):
        dest = self.recipe.path(root)
        dest.mkdir(exist_ok=True)
        (dest / ('model.gguf.snowllm-part' if partial else 'model.gguf')).write_bytes(b'data')
        return dest

    def test_reads_secondary_and_keeps_explicit_single_root_semantics(self):
        dest = self.copy(self.roots[1])
        self.assertEqual(recipes.installed(self.recipe, self.roots), dest)
        self.assertIsNone(recipes.installed(self.recipe, self.roots[0]))

    def test_offline_cli_uses_roots_from_command_line(self):
        dest = self.copy(self.roots[1])
        recipes.write_manifest(self.recipe, dest, [recipes.Blob('https://example/model.gguf', dest / 'model.gguf', 4)])
        with patch.dict(os.environ, {'SNOWLLM_MODEL_DIRS': json.dumps([str(self.root / 'empty')]),
                                     'XDG_CACHE_HOME': str(self.root / 'cache')}), \
             patch.object(recipes, '_fetch_json', side_effect=recipes.SnowLLMError('offline')):
            url = ['--catalogue', 'https://example/catalogue']
            with redirect_stdout(io.StringIO()) as listing:
                self.assertEqual(recipes.main('recipes', [*url, '--json', '--models-dirs', *map(str, self.roots)]), 0)
            self.assertEqual([row['id'] for row in json.loads(listing.getvalue())], [self.recipe.id])
            with redirect_stdout(io.StringIO()) as preview:
                self.assertEqual(recipes.main('pull', [self.recipe.id, *url, '--dry-run',
                                                       '--models-dir', str(self.roots[1])]), 0)
            self.assertIn('0 B to fetch', preview.getvalue())

    def test_first_usable_copy_wins_and_partial_does_not_shadow_it(self):
        archive = self.copy(self.roots[1])
        self.copy(self.roots[0], partial=True)
        self.assertEqual(recipes.installed(self.recipe, self.roots), archive)
        fast = self.copy(self.roots[0])
        (fast / 'model.gguf.snowllm-part').unlink()
        self.assertEqual(recipes.installed(self.recipe, self.roots), fast)

    def test_recipe_load_reads_archive_without_downloading(self):
        dest = self.copy(self.roots[1])
        with patch.object(recipes, 'models_roots', return_value=self.roots), \
             patch.object(recipes, 'catalogue', return_value=[self.recipe]), \
             patch.object(recipes, 'pull', side_effect=AssertionError('unexpected download')):
            self.assertEqual(recipes.locate(self.recipe.id)[0], dest)

    def test_recipe_is_not_loadable_without_its_draft_and_required_sidecar(self):
        self.recipe = recipes.Recipe({**self.recipe.raw, 'sources': [dict(
            repo='example/draft', subdir='draft', include=['draft.gguf', 'config.json'])]})
        dest = self.copy(self.roots[0])
        self.assertTrue(recipes.loadable(dest))
        self.assertFalse(recipes.loadable(dest, self.recipe))
        (dest / 'draft').mkdir()
        (dest / 'draft' / 'draft.gguf').write_bytes(b'draft')
        self.assertFalse(recipes.loadable(dest, self.recipe))
        (dest / 'draft' / 'config.json').write_text('{}')
        self.assertTrue(recipes.loadable(dest, self.recipe))

    def test_empty_unrelated_and_interrupted_downloads_have_distinct_states(self):
        dest = self.recipe.path(self.roots[0])
        dest.mkdir()
        for name in (None, 'notes.txt', 'notes.txt.snowllm-part'):
            if name:
                (dest / name).touch()
            self.assertEqual(recipes.local_copy(self.recipe, self.roots), (None, recipes.NOT_DOWNLOADED))
        (dest / 'model.gguf.snowllm-part').write_bytes(b'data')
        self.assertEqual(recipes.local_copy(self.recipe, self.roots), (dest, recipes.INCOMPLETE))

    def test_format_follows_weights_when_gguf_has_hf_metadata(self):
        from snowllm.checkpoint.tokenizer import is_gguf

        dest = self.recipe.path(self.roots[0])
        dest.mkdir()
        (dest / 'config.json').write_text('{}')
        self.assertFalse(recipes.loadable(dest))
        (dest / 'model.gguf').touch()
        self.assertTrue(recipes.loadable(dest))
        self.assertTrue(is_gguf(dest))
        single = dest / 'model.safetensors'
        single.touch()
        self.assertFalse(is_gguf(dest))
        single.unlink()
        (dest / 'model.safetensors.index.json').write_text(
            json.dumps({'weight_map': {'a': 'weights/part1.safetensors', 'b': 'weights/part2.safetensors'}}))
        (dest / 'weights').mkdir()
        for i in (1, 2):
            self.assertTrue(is_gguf(dest))
            self.assertTrue(recipes.loadable(dest))
            (dest / 'weights' / f'part{i}.safetensors').touch()
        self.assertFalse(is_gguf(dest))
        self.assertTrue(recipes.loadable(dest))

    def test_native_linked_snapshot_is_read_only(self):
        dest = self.roots[0]
        (dest / 'config.json').write_text('{}')
        blob = self.root / 'blob'
        blob.touch()
        index = self.root / 'index'
        index.write_text(json.dumps({'weight_map': {'a': 'part.safetensors'}}))
        (dest / 'model.safetensors.index.json').symlink_to(index)
        (dest / 'part.safetensors').symlink_to(blob)
        self.assertTrue(recipes.loadable(dest))
        with self.assertRaises(recipes.SnowLLMError):
            recipes.under(dest, 'part.safetensors')
        index.write_text(json.dumps({'weight_map': {'a': '../blob'}}))
        self.assertFalse(recipes.loadable(dest))

    def test_missing_safetensors_shard_does_not_shadow_complete_copy(self):
        recipe = recipes.Recipe({**self.recipe.raw, 'include': ['*.safetensors', 'config.json']})
        shard_map = {'weight_map': {'a': 'part1.safetensors', 'b': 'part2.safetensors'}}
        fast, archive = (recipe.path(root) for root in self.roots)
        for dest in (fast, archive):
            dest.mkdir()
            (dest / 'config.json').write_text('{}')
            (dest / 'model.safetensors.index.json').write_text(json.dumps(shard_map))
            (dest / 'part1.safetensors').touch()
        (archive / 'part2.safetensors').touch()
        self.assertFalse(recipes.loadable(fast))
        self.assertEqual(recipes.installed(recipe, self.roots), archive)
        (fast / 'part2.safetensors').touch()
        self.assertEqual(recipes.installed(recipe, self.roots), fast)
        (fast / 'model.safetensors.index.json').write_text('{')
        self.assertFalse(recipes.loadable(fast))

    def test_nested_gguf_requires_all_main_shards(self):
        dest = self.recipe.path(self.roots[0])
        quant = dest / 'Q4'
        quant.mkdir(parents=True)
        (dest / 'config.json').write_text('{}')
        (dest / 'mmproj-BF16.gguf').touch()
        (quant / 'model-00002-of-00003.gguf').touch()
        self.assertFalse(recipes.loadable(dest))
        (quant / 'model-00001-of-00003.gguf').touch()
        self.assertEqual(recipes.local_copy(self.recipe, self.roots), (dest, recipes.INCOMPLETE))
        (quant / 'model-00003-of-00003.gguf').touch()
        self.assertEqual(recipes.local_copy(self.recipe, self.roots), (dest, recipes.DOWNLOADED))

    def test_unindexed_safetensors_shards_do_not_shadow_complete_weights(self):
        from snowllm.checkpoint.tokenizer import is_gguf

        recipe = recipes.Recipe({**self.recipe.raw, 'include': ['*.safetensors', 'config.json']})
        fast, archive = (recipe.path(root) for root in self.roots)
        fast.mkdir()
        (fast / 'config.json').write_text('{}')
        (fast / 'model-00001-of-00002.safetensors').touch()
        self.assertEqual(recipes.local_copy(recipe, self.roots), (fast, recipes.INCOMPLETE))
        self.assertIsNone(recipes.installed(recipe, self.roots))

        archive.mkdir()
        (archive / 'config.json').write_text('{}')
        (archive / 'weights.safetensors').touch()
        self.assertEqual(recipes.installed(recipe, self.roots), archive)
        (fast / 'model-00002-of-00002.safetensors').touch()
        self.assertEqual(recipes.installed(recipe, self.roots), archive)
        (fast / 'model.gguf').touch()
        self.assertTrue(is_gguf(fast))
        (fast / 'model.safetensors').touch()
        self.assertFalse(is_gguf(fast))

    def test_shared_draft_directory_counts_for_reading_only(self):
        self.recipe = recipes.Recipe({**self.recipe.raw, 'sources': [
            dict(repo='example/draft', subdir='draft', include=['config.json', 'model.safetensors'])]})
        dest = self.copy(self.roots[0])
        draft = self.root / 'shared-draft'
        draft.mkdir()
        (dest / 'draft').symlink_to(draft, target_is_directory=True)
        (draft / 'config.json').write_text('{}')
        self.assertEqual(recipes.local_copy(self.recipe, self.roots), (dest, recipes.INCOMPLETE))
        (draft / 'model.safetensors').write_bytes(b'data')
        self.assertEqual(recipes.local_copy(self.recipe, self.roots), (dest, recipes.DOWNLOADED))
        blobs = [recipes.Blob('', dest / name, (dest / name).stat().st_size, None)
                 for name in ('model.gguf', 'draft/config.json', 'draft/model.safetensors')]
        recipes.write_manifest(self.recipe, dest, blobs)
        self.assertTrue(recipes.complete(self.recipe, dest))
        with self.assertRaises(recipes.SnowLLMError):
            recipes.under(dest, 'draft/model.safetensors')
        (draft / 'model.safetensors').write_bytes(b'x')
        self.assertEqual(recipes.local_copy(self.recipe, self.roots), (dest, recipes.INCOMPLETE))

    def test_pull_uses_first_root_even_when_an_archive_copy_exists(self):
        self.copy(self.roots[1])
        with patch.object(recipes, 'models_roots', return_value=self.roots), \
             patch.object(recipes, 'catalogue', return_value=[self.recipe]), \
             patch.object(recipes, 'pull') as pull:
            self.assertEqual(recipes.main('pull', [self.recipe.id]), 0)
        self.assertEqual(pull.call_args.args[1], self.recipe.path(self.roots[0]))

    def test_explicit_download_destination_still_overrides_roots(self):
        dest = self.root / 'explicit checkpoint'
        with patch.object(recipes, 'models_roots', return_value=self.roots), \
             patch.object(recipes, 'catalogue', return_value=[self.recipe]), \
             patch.object(recipes, 'pull') as pull:
            self.assertEqual(recipes.main('pull', [self.recipe.id, '--dir', str(dest)]), 0)
        self.assertEqual(pull.call_args.args[1], dest)

    def test_manifest_inventory_is_ordered_and_deduplicated(self):
        for root in self.roots:
            dest = self.copy(root)
            (dest / recipes.MANIFEST).write_text(json.dumps(self.recipe.raw))
        self.assertEqual([row.id for row in recipes.on_disk(self.roots)], [self.recipe.id])


class ModelDirectoryCliTests(unittest.TestCase):
    def test_config_sends_plural_paths_without_changing_legacy_payload(self):
        from snowllm.daemon import cli
        for flag, paths, payload in [
                ('--models-dir', ['C:/Models with spaces'], {'models_dir': 'C:/Models with spaces'}),
                ('--models-dirs', ['C:/Models with spaces', 'D:/Archive'],
                 {'models_dirs': ['C:/Models with spaces', 'D:/Archive']})]:
            with self.subTest(flag=flag), patch.object(cli.httpx, 'Client') as client, \
                 redirect_stdout(io.StringIO()):
                client.return_value.__enter__.return_value.request.return_value.json.return_value = {}
                self.assertEqual(cli.main(['webui', 'config', flag, *paths]), 0)
                request = client.return_value.__enter__.return_value.request
                self.assertEqual(request.call_args.kwargs['json'], payload)

    def test_worker_propagates_both_new_and_legacy_sources(self):
        paths = ['C:/Models with spaces', 'D:/Archive']
        sources = model_sources(LoadModel(model='example', models_dir=paths[0], models_dirs=paths))
        self.assertEqual(json.loads(sources['SNOWLLM_MODEL_DIRS']), paths)
        self.assertEqual(sources['SNOWLLM_MODELS'], paths[0])


class ModelDirectoryManagerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.roots = [self.root / 'fast', self.root / 'archive']
        for path in self.roots:
            path.mkdir()
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.manager = DaemonManager(self.root / 'config.json')
        self.addAsyncCleanup(self.manager.client.aclose)
        self.manager.configure(models_dirs=list(map(str, self.roots)))

    async def test_status_and_single_directory_setter_remain_compatible(self):
        status = self.manager.status()
        self.assertEqual(status['models_dir'], str(self.roots[0]))
        self.assertEqual(status['models_dirs'], list(map(str, self.roots)))
        self.assertEqual(config.read_config(self.manager.config_path)['models_dir'], str(self.roots[0]))
        self.manager.configure(str(self.roots[1]))
        self.assertEqual(self.manager.models_dirs, [str(self.roots[1])])
        self.assertNotIn('models_dirs', self.manager.config)

    async def test_only_download_root_needs_write_access(self):
        with patch('tempfile.TemporaryFile') as writable:
            self.manager.configure(models_dirs=list(map(str, self.roots)))
        writable.assert_called_once_with(dir=self.roots[0])

    async def test_absent_secondary_is_not_created(self):
        archive = self.root / 'unmounted archive'
        self.manager.configure(models_dirs=[str(self.roots[0]), str(archive)])
        self.assertFalse(archive.exists())
        self.assertEqual(self.manager.models_dirs[1], str(archive))

    async def test_invalid_configuration_preserves_saved_directories(self):
        old = self.manager.config_path.read_bytes()
        file = self.root / 'file'
        file.write_bytes(b'data')
        for directories in [[], [''], [str(self.roots[0]), str(file)]]:
            with self.subTest(directories=directories), self.assertRaises(ValueError):
                self.manager.configure(models_dirs=directories)
        self.assertEqual(self.manager.config_path.read_bytes(), old)
        self.assertEqual(self.manager.models_dirs, list(map(str, self.roots)))

    async def test_api_accepts_list_and_legacy_setter_clears_it(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url='http://127.0.0.1') as client:
            paths = list(map(str, reversed(self.roots)))
            response = await client.put('/daemon/config', json={'models_dirs': paths})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['models_dirs'], paths)
            for invalid in [[], [''], 'one', [1]]:
                response = await client.put('/daemon/config', json={'models_dirs': invalid})
                self.assertIn(response.status_code, (400, 422))
                self.assertEqual(self.manager.models_dirs, paths)
            response = await client.put('/daemon/config', json={'models_dir': paths[1]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['models_dirs'], [paths[1]])

    async def test_nested_roots_rejected_before_saving(self):
        parent = self.roots[0]
        alias = self.root / 'alias'
        alias.symlink_to(parent, target_is_directory=True)
        nested = alias / 'Tiny' / 'archive'
        previous = self.manager.config_path.read_bytes()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url='http://127.0.0.1') as client:
            for paths in ([parent, nested], [nested, parent]):
                response = await client.put('/daemon/config', json={'models_dirs': list(map(str, paths))})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()['paths'], [str(nested.resolve()), str(parent)])
                self.assertEqual(self.manager.config_path.read_bytes(), previous)
                self.assertFalse(nested.exists())
            siblings = [str(parent), str(parent) + '-backup']
            response = await client.put('/daemon/config', json={'models_dirs': siblings})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['models_dirs'], siblings)

    async def test_legacy_nested_root_blocks_only_ancestor_deletion(self):
        root = self.roots[0]
        target = root / 'Tiny'
        nested = target / 'archive'
        nested.mkdir(parents=True)
        (target / 'model.gguf').touch()
        kept = nested / 'weights.gguf'
        kept.write_bytes(b'weights')
        other = root / 'Other'
        other.mkdir()
        (other / 'model.gguf').touch()
        paths = [str(root), str(nested)]
        config.write_config(self.manager.config_path, {'models_dirs': paths})
        manager = DaemonManager(self.manager.config_path)
        self.addAsyncCleanup(manager.client.aclose)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(manager)),
                                     base_url='http://127.0.0.1') as client:
            self.assertEqual((await client.get('/daemon/status')).json()['models_dirs'], paths)
            response = await client.post('/daemon/models/delete', json={'path': str(target)})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()['paths'], [str(target), str(nested)])
            self.assertEqual(kept.read_bytes(), b'weights')
            response = await client.post('/daemon/models/delete', json={'path': str(other)})
            self.assertEqual(response.status_code, 200)
            nested.rename(self.roots[1] / 'archive')
            response = await client.put('/daemon/config', json={'models_dirs': list(map(str, self.roots))})
            self.assertEqual(response.status_code, 200)
            response = await client.post('/daemon/models/delete', json={'path': str(target)})
            self.assertEqual(response.status_code, 200)
            self.assertEqual((self.roots[1] / 'archive' / kept.name).read_bytes(), b'weights')

    async def test_override_preserves_saved_roots_and_their_ancestors(self):
        target = self.roots[0] / 'Tiny'
        archive = target / 'archive'
        archive.mkdir(parents=True)
        weights = target / 'model.gguf'
        weights.touch()
        for settings in ({'models_dir': 'fast/Tiny'}, {'models_dirs': ['archive', 'fast/Tiny/archive']}):
            config.write_config(self.manager.config_path, settings)
            for override in (str(self.roots[0]), None):
                with self.subTest(settings=settings, override=override), patch.dict(
                        os.environ, SNOWLLM_MODELS=str(self.roots[0])):
                    manager = DaemonManager(self.manager.config_path, models_dir=override)
                    self.addAsyncCleanup(manager.client.aclose)
                    with self.assertRaises(ValueError):
                        await manager.delete_model(str(target))
                    self.assertTrue(weights.exists())
                    self.assertTrue(archive.exists())

    async def test_configure_during_model_deletion(self):
        target = self.roots[0] / 'Tiny'
        target.mkdir()
        (target / 'model.gguf').touch()
        entered, resume = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        rmtree = shutil.rmtree

        def paused_delete(path):
            loop.call_soon_threadsafe(entered.set)
            if not resume.wait(5):
                raise TimeoutError('test did not release deletion')
            rmtree(path)

        with patch('snowllm.daemon.manager.shutil.rmtree', side_effect=paused_delete):
            deletion = asyncio.create_task(self.manager.delete_model(str(target)))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                previous = self.manager.config_path.read_bytes()
                with self.assertRaisesRegex(ValueError, 'deletion'):
                    self.manager.configure(str(target / 'new-root'))
                self.assertFalse((target / 'new-root').exists())
                self.assertEqual(self.manager.config_path.read_bytes(), previous)
            finally:
                resume.set()
                await deletion
        self.assertFalse(target.exists())
        self.manager.configure(str(self.roots[1]))

    async def test_spawn_propagates_roots_to_children(self):
        with patch('snowllm.daemon.manager.subprocess.Popen') as spawn:
            self.manager.spawn(['pull', 'example'], self.root / 'pull.log')
        env = spawn.call_args.kwargs['env']
        self.assertEqual(env['SNOWLLM_MODELS'], str(self.roots[0]))
        self.assertEqual(json.loads(env['SNOWLLM_MODEL_DIRS']), list(map(str, self.roots)))

    async def test_inventory_and_deletion_include_archive(self):
        recipe = example_recipe()
        dest = recipe.path(self.roots[1])
        dest.mkdir()
        (dest / 'model.gguf').write_bytes(b'data')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url='http://127.0.0.1') as client:
            response = await client.get('/daemon/local-models')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['models'][0]['path'], str(dest))
            with patch.object(recipes, 'catalogue', return_value=[recipe]):
                response = await client.get('/daemon/recipes')
            row = response.json()['recipes'][0]
            self.assertEqual(row['path'], str(dest))
            self.assertEqual(row['download_path'], str(recipe.path(self.roots[0])))
        await self.manager.delete_model(str(dest))
        self.assertFalse(dest.exists())

    async def test_root_and_symlink_deletion_stay_forbidden(self):
        dest = self.roots[1] / 'Example'
        dest.mkdir()
        (dest / 'model.gguf').write_bytes(b'data')
        alias = self.roots[0] / 'Alias'
        alias.symlink_to(dest, target_is_directory=True)
        for path in [self.roots[1], alias]:
            with self.assertRaises(ValueError):
                await self.manager.delete_model(str(path))
        self.assertTrue(dest.exists())

    async def test_legacy_worker_source_does_not_inherit_plural_override(self):
        with patch.dict(os.environ, SNOWLLM_MODEL_DIRS=json.dumps(list(map(str, self.roots)))):
            sources = model_sources(LoadModel(model='example', models_dir=str(self.roots[1])))
        self.assertEqual(sources['SNOWLLM_MODELS'], str(self.roots[1]))
        self.assertIsNone(sources['SNOWLLM_MODEL_DIRS'])


if __name__ == '__main__':
    unittest.main()
