# SPDX-License-Identifier: Apache-2.0
"""CPU-only supervision tests: python -m unittest discover -s tests -p test_daemon.py."""
import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx

from snowllm.daemon.api import create_app, create_inference_app
from snowllm.daemon.manager import DaemonManager
from snowllm.daemon.logging import PollingAccessFilter
from snowllm.updates import Release

# Real CPU child: proves readiness checks and process teardown without a GPU.

TEST_TAGS = ('cpu', 'unit')

WORKER = '''
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
'''


class ListenerTests(unittest.TestCase):
    def test_take_over_bound_sockets_without_rebinding(self):
        from types import SimpleNamespace
        from snowllm.daemon.listeners import bind_listeners

        sockets, handles, servers = [], [], []
        for _ in range(2):
            sock = socket.socket()
            self.addCleanup(sock.close)
            sock.bind(('127.0.0.1', 0))
            sock.set_inheritable(True)
            servers.append(SimpleNamespace(config=SimpleNamespace(host='127.0.0.1', port=sock.getsockname()[1])))
            handles.append(str(sock.detach()))
        with patch('snowllm.daemon.listeners.os.name', 'nt'), patch.dict(
                os.environ, SNOWLLM_SANDBOX_CHILD='1', SNOWLLM_LISTENER_HANDLES=','.join(handles)):
            try:
                bind_listeners(servers, sockets)
                self.assertNotIn('SNOWLLM_LISTENER_HANDLES', os.environ)
                self.assertEqual([str(sock.fileno()) for sock in sockets], handles)
                for sock in sockets:
                    self.assertFalse(sock.get_inheritable())
                    sock.listen()
            finally:
                for sock in sockets:
                    sock.close()


class AccessLogTests(unittest.TestCase):
    def test_polling_successes_are_quiet_and_failures_stay_visible(self):
        access_filter = PollingAccessFilter()
        benchmark = '/daemon/benchmarks/' + 'a1' * 16
        quiet = ('/daemon/status', '/daemon/resource-history?after=1', '/daemon/logs?download=false', '/daemon/metrics?format=json',
                 '/worker/status', '/health', '/metrics?format=json', '/daemon/benchmarks', benchmark)
        other = (benchmark + '/export?results_only=true', benchmark + '/cancel', '/daemon/benchmarks/invalid')
        for path in (*quiet, *other):
            for method, status in [('GET', 200), ('GET', 404), ('GET', 503), ('POST', 200)]:
                with self.subTest(path=path, method=method, status=status):
                    record = logging.LogRecord('uvicorn.access', logging.INFO, '', 0,
                        '%s - "%s %s HTTP/%s" %d', ('client', method, path, '1.1', status), None)
                    self.assertEqual(access_filter.filter(record), path not in quiet or method != 'GET' or status != 200)


class ManagerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = DaemonManager(Path(self.tmp.name) / "config.json", load_timeout=2)
        self.children = []

    async def asyncTearDown(self):
        await self.manager.close()
        self.tmp.cleanup()
        for child in self.children:
            self.assertIsNotNone(child.poll(), "owned child must be reaped")

    def spawn(self, args, log):
        port = args[args.index("--port") + 1]
        with log.open("wb") as output:
            child = subprocess.Popen([sys.executable, "-c", WORKER, port],
                                     stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=os.name != "nt")
        self.children.append(child)
        return child

    async def test_worker_failure_exposes_the_cause_and_retry_clears_it(self):
        errors = (
            ('snowllm: GPU residency check failed before weight loading. HIP status 719\n'
             'buffers=1 (8192 B) | commit=7.00/8.00 GiB | RAM available=1.00/4.00 GiB\n'
             'Docs: https://snowllm.dev/docs/guides/windows-pagefile\n'
             'Suspect a bug? Open an issue: https://github.com/SnowLLM/SnowLLM/issues/new', None),
            ('snowllm: the configured context/chunk/concurrency exceeds the GPU budget by 1024 bytes', 'capacity'),
            ('snowllm: GPU memory budget is short by 1.07 GiB', 'capacity'),
            ('torch.OutOfMemoryError: failed to allocate a tensor', 'capacity'),
            ('FileNotFoundError: model weights are missing', None),
            ('', None))
        for message, kind in errors:
            def failed(args, log):
                with log.open('wb') as output:
                    code = f'import sys; print("\\x1b[31m" + {message!r} + "\\x1b[0m", flush=True); sys.exit(2)'
                    child = subprocess.Popen([sys.executable, '-c', code], stdout=output,
                        stderr=subprocess.STDOUT, start_new_session=os.name != 'nt')
                self.children.append(child)
                return child
            with patch.object(self.manager, 'spawn', side_effect=failed):
                await self.manager.switch('failed', [])
                await self.manager.task
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                         base_url='http://127.0.0.1') as client:
                status = (await client.get('/daemon/status')).json()
                self.assertEqual(status['state'], 'failed')
                self.assertEqual(status['error_kind'], kind)
                self.assertIn(message or 'exited with code 2', status['error'])
                self.assertNotIn('\x1b', status['error'])
                logs = (await client.get('/daemon/logs')).json()['text']
                self.assertIn(message, logs.replace('\r\n', '\n'))
        with patch.object(self.manager, 'spawn', side_effect=self.spawn):
            await self.manager.switch('retry', [])
            await self.manager.task
        self.assertEqual(self.manager.state, 'ready')
        self.assertIsNone(self.manager.status()['error'])
        self.assertIsNone(self.manager.status()['error_kind'])
        child = self.manager.process
        child.terminate()
        await asyncio.to_thread(child.wait)
        inference = create_inference_app(self.manager, api_key="request-secret")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=inference),
                                     base_url="http://inference") as client:
            probe = await client.get("/health")
            self.assertEqual((probe.status_code, probe.json()), (503, {"status": "unavailable"}))
        self.assertEqual(self.manager.status()['state'], 'failed')
        self.assertIsNone(self.manager.status()['error_kind'])
        self.assertIn('exited with code', self.manager.error)

    def test_worker_error_preserves_only_the_latest_gpu_diagnostic(self):
        message = ('GPU launch failed during model execution. HIP status 719\n'
                   'commit=unavailable | RAM available=unavailable\n'
                   'Docs: https://snowllm.dev/docs/guides/windows-pagefile\n'
                   'Suspect a bug? Open an issue: https://github.com/SnowLLM/SnowLLM/issues/new')
        for prefix in ('', 'snowllm.errors.SnowLLMError: ', 'snowllm: ResidencyError: '):
            text = f'RuntimeError: previous failure\n\x1b[31m{prefix}{message}\x1b[0m\nshutting down\n'
            with self.subTest(prefix=prefix), patch.object(self.manager, 'read_log', return_value=text):
                self.assertEqual(self.manager.worker_error(), prefix + message)

        for line in ('snowllm: error: invalid argument', 'RuntimeError: ' + 'x' * 2100,
                     'GPU launch failed during model startup. HIP status 719'):
            text = f'{message}\n{line}\nunrelated logging\nDocs: unrelated\n'
            with self.subTest(line=line[:40]), patch.object(self.manager, 'read_log', return_value=text):
                self.assertEqual(self.manager.worker_error(), line[:2048])

    async def test_switch_readiness_drain_and_unload(self):
        with patch.object(self.manager, "spawn", side_effect=self.spawn):
            await self.manager.switch("first", [])
            await self.manager.task
            self.assertEqual(self.manager.state, "ready")
            first = self.manager.process
            self.manager.active = 1
            await self.manager.switch("second", [])
            await asyncio.sleep(.05)
            self.assertEqual(self.manager.state, "draining")
            self.assertIsNone(first.poll())
            queued = await self.manager.switch("third", [])
            self.assertEqual(queued['tasks'][-1]['state'], 'queued')
            await self.manager.jobs.cancel(queued['task_id'])
            self.manager.active = 0
            await self.manager.task
            self.assertEqual(self.manager.model, "second")
            self.assertEqual(self.manager.state, "ready")
            self.assertIsNotNone(first.poll())
            self.manager.active = 1
            await self.manager.switch(None, [], force=True)
            await self.manager.task
            self.assertEqual(self.manager.state, "idle")
            self.assertIsNone(self.manager.process)
            self.manager.active = 0

    async def test_running_switch_rejects_user_cancellation(self):
        with patch.object(self.manager, "spawn", side_effect=self.spawn):
            await self.manager.switch("first", [])
            await self.manager.task
            self.manager.active = 1
            try:
                await self.manager.switch("second", [])
                await asyncio.sleep(.01)
                with self.assertRaisesRegex(ValueError, 'cannot be cancelled'):
                    await self.manager.cancel_load()
                self.assertEqual(self.manager.state, 'draining')
            finally:
                self.manager.active = 0
            await self.manager.task
            self.assertEqual(self.manager.state, 'ready')
            self.assertEqual(self.manager.model, 'second')

    async def test_directory_picker_can_start_at_existing_parent_of_missing_storage(self):
        parent = Path(self.tmp.name).resolve()
        missing = parent / 'new storage' / 'models'
        transport = httpx.ASGITransport(app=create_app(self.manager))
        async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1') as client:
            response = await client.get('/daemon/directories', params={'path': str(missing), 'nearest': True})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['path'], str(parent))
            response = await client.get('/daemon/directories', params={'path': str(missing)})
            self.assertEqual(response.status_code, 400)
        self.assertFalse(missing.parent.exists())

    async def test_catalogue_default_tracks_the_version_and_explicit_pins_survive(self):
        from snowllm import settings
        path = self.manager.config_path
        self.assertEqual(json.loads(path.read_text()), {})
        with patch.dict(os.environ, SNOWLLM_RECIPES_URL='', SNOWLLM_MODELS='', SNOWLLM_MODEL_DIRS=''):
            for url in ('https://snowllm.dev/recipe-v2.json', settings.DEFAULT_RECIPES_URL):
                old = dict(models_dir=str(path.parent), library_path=None, recipes_url=url, port=8123)
                settings.write_config(path, old)
                migrated = DaemonManager(path)
                try:
                    state = migrated.status()
                    self.assertEqual(state['recipes_url_source'], 'default')
                    self.assertEqual(state['recipes_url'], settings.DEFAULT_RECIPES_URL)
                    self.assertIsNone(state['saved_recipes_url'])
                    self.assertEqual(json.loads(path.read_text()), dict(models_dir=str(path.parent), port=8123))
                    migrated.configure(recipes_url=url)
                    with patch.object(settings, 'DEFAULT_RECIPES_URL', 'https://example.org/new.json'):
                        self.assertEqual(settings.recipes_source(path), (url, 'config'))
                        self.assertEqual(migrated.configure(recipes_url=None)['recipes_url'], settings.DEFAULT_RECIPES_URL)
                        self.assertNotIn('recipes_url', json.loads(path.read_text()))
                finally:
                    await migrated.close()

    async def test_saving_settings_preserves_directories_saved_by_another_launcher(self):
        path = self.manager.config_path
        saved = str(path.parent / 'other')
        path.write_text(json.dumps({'models_dir': saved}))
        self.manager.configure(enable_profiler=True)
        self.assertEqual(json.loads(path.read_text()), {'models_dir': saved, 'enable_profiler': True})

    async def test_offline_creator_reads_only_staged_metadata(self):
        from snowllm.hub import recipes
        folder = self.manager.config_path.parent / ('a' * 32)
        folder.mkdir()
        endpoint = '/daemon/local-recipes/inspect-snapshot'
        body = dict(repo='org/model', snapshot=folder.name)
        sha = 'd' * 40
        def write(name, data):
            (folder / name).write_text(json.dumps(data))

        with patch.dict(os.environ, SNOWLLM_SANDBOX_CHILD='1',
                        SNOWLLM_RECIPES_URL=str(folder.parent / 'recipes.json')), patch.object(
                            recipes, 'open_http', side_effect=AssertionError('offline')):
            transport = httpx.ASGITransport(app=create_app(self.manager))
            async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
                reply = await client.post('/daemon/local-recipes/inspect', json=dict(source='huggingface', value='org/model'))
                self.assertEqual(reply.status_code, 400)
                self.assertEqual((await client.post(endpoint, json=dict(body, snapshot='../'))).status_code, 422)
                write('revision', {'sha': 'invalid'})
                self.assertEqual((await client.post(endpoint, json=body)).status_code, 400)
                write('revision', {'sha': sha})
                response = await client.post(endpoint, json=body)
                self.assertEqual((response.status_code, response.text), (202, sha))
                write('page-0', [dict(type='file', path='model-Q4_K_M.gguf', size=4)])
                self.assertEqual((await client.post(endpoint, json=body)).json()['weights'][0]['precision'], 'Q4_K_M')
                write('page-1', [dict(type='file', path=name, size=1)
                                 for name in ('a.safetensors', 'config.json', 'model.safetensors.index.json')])
                self.assertEqual((await client.post(endpoint, json=body)).text, 'index')
                write('config.json', {'architectures': ['Gemma4ForConditionalGeneration']})
                write('model.safetensors.index.json', {'weight_map': {'layer': 'a.safetensors'}})
                reply = (await client.post(endpoint, json=body)).json()
                self.assertTrue(reply['weights'][0]['supported'])
                self.assertEqual([row['format'] for row in reply['weights']], ['Safetensors', 'GGUF'])

    async def test_hf_endpoint_in_creator_and_downloads(self):
        from snowllm.hub import recipes
        path = self.manager.config_path
        base = 'https://mirror.example/hf'
        sha = 'a' * 40
        transport = httpx.ASGITransport(app=create_app(self.manager))
        with patch.dict(os.environ, HF_ENDPOINT='', HF_TOKEN='fixture', SNOWLLM_CONFIG=str(path)):
            async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
                for bad in ('file:///tmp', 'https://user:pw@host', 'http://host/?key=x', 'https://', 'invalid'):
                    self.assertEqual((await client.put('/daemon/config', json={'hf_endpoint': bad})).status_code, 400)
                response = await client.put('/daemon/config', json={'hf_endpoint': base + '/'})
                self.assertEqual(response.json()['hf_endpoint'], base)
                self.assertNotIn('Authorization', recipes.headers(base))
                self.assertEqual(recipes.headers('https://huggingface.co')['Authorization'], 'Bearer fixture')
                tree = [dict(path='q4.gguf', type='file', size=4)]
                with patch.object(recipes, '_fetch_json', side_effect=[({'sha': sha}, None), (tree, httpx.Response(200)),
                                                                       (tree, httpx.Response(200))]) as fetch:
                    with patch.dict(os.environ, SNOWLLM_CONFIG=str(path.with_name('unrelated.json'))):
                        reply = await client.post('/daemon/local-recipes/inspect',
                                                  json=dict(source='huggingface', value='org/model'))
                    self.assertEqual(reply.status_code, 200, reply.text)
                    recipe = recipes.Recipe(dict(id='tiny', repo='org/model', revision=sha))
                    blob, = recipes.resolve(recipe, path.parent)
                    self.assertEqual(blob.url, f'{base}/org/model/resolve/{sha}/q4.gguf')
                    self.assertTrue(all(c.args[0].startswith(base + '/api/models/') for c in fetch.call_args_list))
                with patch.dict(os.environ, HF_ENDPOINT='https://trusted.example/'):
                    self.assertEqual(self.manager.status()['hf_endpoint_source'], 'environment')
                    self.assertEqual(recipes.endpoint(), 'https://trusted.example')
                await client.put('/daemon/config', json={'hf_endpoint': None})
                self.assertEqual(recipes.endpoint(), 'https://huggingface.co')
                self.assertNotIn('hf_endpoint', json.loads(path.read_text()))

    async def test_mirror_token_is_write_only_and_bound_to_the_approved_endpoint(self):
        from snowllm import settings
        from snowllm.hub import recipes
        path = self.manager.config_path
        key = settings.hf_token_path(path)
        first, other = 'https://mirror.example/hf', 'https://another.example'
        secret = 'hf_synthetic_fixture'
        transport = httpx.ASGITransport(app=create_app(self.manager))
        with patch.dict(os.environ, SNOWLLM_CONFIG=str(path), HF_ENDPOINT='', HF_TOKEN='',
                        HUGGING_FACE_HUB_TOKEN='', HF_HOME=str(path.parent)):
            async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
                async def save(code=200, **fields):
                    reply = await client.put('/daemon/config', json=fields)
                    self.assertEqual(reply.status_code, code)
                    self.assertNotIn(secret, reply.text)
                    self.assertNotIn(secret, path.read_text())
                    return reply.json()

                await save(422, hf_token=[secret])
                await save(400, hf_token=secret + '\nextra')
                state = await save(hf_endpoint=first, hf_token=secret)
                self.assertTrue(state['hf_token_saved'])
                self.assertFalse(state['hf_send_token'])
                if os.name == 'posix':
                    self.assertEqual(key.stat().st_mode & 0o777, 0o600)
                self.assertNotIn('Authorization', recipes.headers(first + '/api/models'))
                self.assertEqual(recipes.headers('https://huggingface.co')['Authorization'], 'Bearer ' + secret)
                await save(400, hf_send_token=True)
                state = await save(hf_send_token=True, hf_token=secret)
                self.assertTrue(state['hf_send_token'])
                with patch.dict(os.environ, HF_TOKEN='host-only'):
                    self.assertEqual(recipes.headers(first + '/api/models')['Authorization'], 'Bearer ' + secret)
                    for url in (other, first + '2/api/models', first.replace('https:', 'http:') + '/x'):
                        self.assertNotIn('Authorization', recipes.headers(url))
                with patch.dict(os.environ, SNOWLLM_CONFIG=str(path.parent / 'other.json')):
                    self.assertEqual(recipes.headers(first + '/x', path)['Authorization'], 'Bearer ' + secret)
                self.assertNotIn(secret, (await client.get('/daemon/status')).text)
                await save(400, hf_endpoint=other, hf_send_token=True)
                self.assertFalse((await save(hf_endpoint=other))['hf_send_token'])
                await save(hf_endpoint=first)
                self.assertNotIn('Authorization', recipes.headers(first + '/api/models'))
                await save(hf_token=secret, hf_send_token=True)
                await save(hf_send_token=False)
                self.assertNotIn('Authorization', recipes.headers(first + '/api/models'))
                self.assertFalse((await save(hf_token=None))['hf_token_saved'])
                self.assertFalse(key.exists())

    async def test_recipe_sources(self):
        from snowllm.hub import recipes
        path = self.manager.config_path
        local = Path(__file__).resolve().parents[1] / 'recipes-v3/lfm2.5-8b-a1b.json'
        remote = 'https://example.org/recipe.json'
        sources = [str(local), remote]
        transport = httpx.ASGITransport(app=create_app(self.manager))
        with patch.dict(os.environ, SNOWLLM_RECIPES_URL='', XDG_CACHE_HOME=str(path.parent)), \
             patch.object(recipes, '_fetch_json', return_value=({'recipes': [dict(id='other', repo='org/new')]}, None)):
            async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
                for invalid in ([str(path)], [remote, remote], [recipes.CATALOGUE_URL],
                                [remote, dict(url=remote, name='Duplicate')], [dict(name='Missing URL')]):
                    reply = await client.put('/daemon/config', json={'recipe_sources': invalid})
                    self.assertEqual(reply.status_code, 400)
                self.assertEqual(json.loads(path.read_text()), {})
                for url, name in zip(sources, ('lfm2.5-8b-a1b', 'other')):
                    state = await client.put('/daemon/config', json=dict(recipe_sources=sources, recipes_url=url))
                    self.assertEqual(state.json()['recipe_sources'], sources)
                    self.assertEqual(state.json()['bundled_recipes_dir'], str(recipes.bundle_directory()))
                    self.assertEqual(state.json()['local_recipes_dir'], str(path.parent / 'recipes'))
                    rows = (await client.get('/daemon/recipes')).json()['recipes']
                    self.assertTrue(rows[0]['id'].startswith(name))
                with patch.object(recipes, 'catalogue', side_effect=AssertionError('rename must not reload')):
                    for label in ('  测试源  ', 'Mirror', '   '):
                        entries = [str(local), dict(url=remote, name=label)]
                        state = await client.put('/daemon/config', json=dict(recipe_sources=entries))
                        expected = [str(local), dict(url=remote, name=label.strip()) if label.strip() else remote]
                        self.assertEqual(state.json()['recipe_sources'], expected)
                        self.assertEqual(json.loads(path.read_text())['recipe_sources'], expected)
                        self.assertEqual(state.json()['recipes_url'], remote)
                reset = await client.put('/daemon/config', json=dict(recipe_sources=[], recipes_url=None))
                self.assertEqual(reset.json()['recipes_url'], recipes.CATALOGUE_URL)
                self.assertEqual(json.loads(path.read_text()), {})

    async def test_offload_directory_save_override_and_clear(self):
        from snowllm.checkpoint.expert_cache import ExpertDiskCache
        from snowllm.config import disk_offload_directory

        config = self.manager.config_path
        root = config.parent / 'cache SSD'
        transport = httpx.ASGITransport(app=create_app(self.manager))
        with patch.dict(os.environ, SNOWLLM_CONFIG=str(config), SNOWLLM_MOE_CACHE_DIRS=''):
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                resp = await client.put('/daemon/config', json={'disk_offload_dir': root.name})
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertEqual(resp.json()['disk_offload_dir'], str(root))
                self.assertEqual(disk_offload_directory(), root)
                cache = ExpertDiskCache.from_env()
                size = cache.plan(0, 'down', 256, 1, 'test')
                cache.publish(0, 'down', 0, bytes(size))
                shard = Path(os.fsdecode(cache.lookup(0, 'down', 0)[0][0]))
                self.assertTrue(shard.is_relative_to(root / 'experts'))
                with patch.dict(os.environ, SNOWLLM_MOE_CACHE_DIRS=str(config.parent / 'stripe')):
                    self.assertEqual(ExpertDiskCache.from_env().directories, (config.parent / 'stripe',))
                    self.assertEqual(self.manager.status()['moe_cache_dirs_override'], str(config.parent / 'stripe'))
                invalid = await client.put('/daemon/config', json={'disk_offload_dir': str(config)})
                self.assertEqual(invalid.status_code, 400)
                self.assertEqual(disk_offload_directory(), root)
                cleared = await client.put('/daemon/config', json={'disk_offload_dir': None})
                self.assertEqual(cleared.status_code, 200)
                self.assertIsNone(disk_offload_directory())
                self.assertIsNone(ExpertDiskCache.from_env())
                self.assertTrue(shard.exists())

    async def test_expert_cache_directories_reach_new_workers(self):
        from snowllm.config import read_config

        config = self.manager.config_path
        paths = [config.parent / name for name in ('first SSD', 'second SSD')]
        value = os.pathsep.join(str(path) for path in paths)
        transport = httpx.ASGITransport(app=create_app(self.manager))
        async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
            with patch.dict(os.environ, SNOWLLM_MOE_CACHE_DIRS=''), patch('subprocess.Popen') as popen:
                saved = await client.put('/daemon/config', json={'moe_cache_dirs': os.pathsep.join(p.name for p in paths)})
                self.assertEqual(saved.status_code, 200, saved.text)
                self.assertEqual(saved.json()['moe_cache_dirs'], value)
                self.assertEqual(read_config(config)['moe_cache_dirs'], value)
                self.assertTrue(all(p.is_dir() for p in paths))
                self.manager.spawn(['first'], self.manager.log_path)
                self.assertEqual(popen.call_args.kwargs['env']['SNOWLLM_MOE_CACHE_DIRS'], value)
                for invalid in (value + os.pathsep, value + os.pathsep + str(paths[0]), str(config)):
                    response = await client.put('/daemon/config', json={'moe_cache_dirs': invalid})
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(read_config(config)['moe_cache_dirs'], value)
                with patch.dict(os.environ, SNOWLLM_MOE_CACHE_DIRS=str(paths[1])):
                    self.manager.spawn(['second'], self.manager.log_path)
                    self.assertEqual(popen.call_args.kwargs['env']['SNOWLLM_MOE_CACHE_DIRS'], str(paths[1]))
                    self.assertEqual(self.manager.status()['moe_cache_dirs_override'], str(paths[1]))
                cleared = await client.put('/daemon/config', json={'moe_cache_dirs': None})
                self.assertEqual(cleared.status_code, 200)
                self.assertNotIn('moe_cache_dirs', read_config(config))
                self.manager.spawn(['third'], self.manager.log_path)
                self.assertFalse(popen.call_args.kwargs['env'].get('SNOWLLM_MOE_CACHE_DIRS'))

    async def test_model_storage_deletion_boundaries_and_active_files(self):
        root = Path(self.tmp.name) / "models"
        self.manager.configure(str(root))
        model = root / "Tiny"
        model.mkdir()
        (model / "config.json").write_text('{}')
        (model / "model.safetensors").write_bytes(b'1234')
        external = Path(self.tmp.name) / "external"
        external.mkdir()
        (external / "config.json").write_text('{}')
        (external / "model.safetensors").touch()
        linked = root / "linked"
        linked.symlink_to(external, target_is_directory=True)
        for path in (root, external, linked):
            with self.assertRaises(ValueError):
                await self.manager.delete_model(str(path))
        self.manager.model = "Tiny"
        self.manager.runtime_config = {"model_path": str(model)}
        with self.assertRaisesRegex(ValueError, "unload"):
            await self.manager.delete_model(str(model))
        self.manager.runtime_config = {"model_path": str(external), "dflash_path": str(model)}
        with self.assertRaisesRegex(ValueError, "unload"):
            await self.manager.delete_model(str(model))
        self.manager.model = None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            rows = (await client.get('/daemon/local-models')).json()['models']
            row = next(row for row in rows if row['name'] == 'Tiny')
            self.assertEqual(row['bytes'], sum(p.stat().st_blocks * 512 if hasattr(p.stat(), 'st_blocks') else p.stat().st_size for p in (model / 'config.json', model / 'model.safetensors')))
            self.assertTrue(row['deletable'])
            self.assertFalse(next(row for row in rows if row['name'] == 'linked')['deletable'])
            self.assertEqual((await client.post('/daemon/models/delete', json={'path': str(external)})).status_code, 409)
            self.assertEqual((await client.post('/daemon/models/delete', json={'path': str(model)})).status_code, 200)
        self.assertFalse(model.exists())
        self.assertTrue((external / 'config.json').exists())
        partial = root / 'partial'
        partial.mkdir()
        (partial / 'weights.snowllm-part').write_bytes(b'partial')
        await self.manager.delete_model(str(partial))
        self.assertFalse(partial.exists())

    async def test_timeout_and_shutdown_cleanup(self):
        def sleeping(*args, **kwargs):
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                     start_new_session=os.name != "nt")
            self.children.append(child)
            return child
        self.manager.load_timeout = .1
        with patch.object(self.manager, "spawn", side_effect=sleeping):
            await self.manager.switch("timeout", [])
            await self.manager.task
            self.assertEqual(self.manager.state, "failed")
            self.assertIn("timed out", self.manager.error)
            self.assertIsNotNone(self.children[-1].poll())
            self.manager.load_timeout = 60
            await self.manager.switch("shutdown", [])
            await asyncio.sleep(.05)
            await self.manager.close()
            self.assertIsNotNone(self.children[-1].poll())

    async def test_proxy_stream_status_and_management_validation(self):
        async def upstream(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(json.loads(request.content), {"stream": True})
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  stream=httpx.ByteStream(b'data: {"choices":[]}\n\ndata: [DONE]\n\n'))
        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            self.assertEqual((await client.get("/daemon/status")).status_code, 200)
            self.assertEqual((await client.post("/v1/chat/completions", json={})).status_code, 404)
            self.assertEqual((await client.post("/daemon/inference/chat/completions", json={})).status_code, 503)
            self.assertEqual((await client.post("/daemon/load", json={"model": "x", "options": ["--port=1"]})).status_code, 409)
            self.manager.state, self.manager.backend = "ready", "http://127.0.0.1:12345"
            response = await client.post("/daemon/inference/chat/completions", json={"stream": True})
            self.assertEqual(response.status_code, 200)
            self.assertIn("data: [DONE]", response.text)
            self.assertEqual(self.manager.active, 0)
            self.assertEqual(self.manager.task_snapshot()[-1]['id'], response.headers['X-SnowLLM-Task-ID'])
            self.assertEqual(self.manager.task_snapshot()[-1]['state'], 'completed')

    async def test_webui_static_assets_require_cache_revalidation(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            for path in ('/ui/app.js?v=2', '/ui/benchmark.js?v=2', '/ui/benchmark-results.js?v=2',
                         '/ui/style.css?v=2', '/ui/locales/zh_CN.json'):
                with self.subTest(path=path):
                    response = await client.get(path)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.headers['cache-control'], 'no-cache')
                    cached = await client.get(path, headers={'If-None-Match': response.headers['etag']})
                    self.assertEqual(cached.status_code, 304)
                    self.assertEqual(cached.headers['cache-control'], 'no-cache')

    async def test_defaults_only_skips_catalogue(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            normal = await client.get('/daemon/recipes?bundle=true')
            with patch('snowllm.hub.recipes.catalogue', side_effect=AssertionError('unexpected inventory')):
                light = await client.get('/daemon/recipes?bundle=true&defaults_only=true')
            self.assertEqual(light.json(), {'load_defaults': normal.json()['load_defaults']})

    async def test_telemetry_loads_between_samples(self):
        manager = self.manager
        def snapshot(*states):
            manager.accept_snapshot({'models': [dict(id=i, instance=i, state=s) for i, s in states]})
        snapshot(('a', 'loading'))
        snapshot(('a', 'ready'))
        snapshot(('a', 'draining'))
        snapshot(('a', 'ready'), ('b', 'ready'), ('c', 'failed'))
        snapshot(('a', 'ready'), ('b', 'ready'))
        snapshot()
        snapshot(('d', 'ready'))
        snapshot()
        app = create_inference_app(manager, api_key='secret')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            url = '/health?telemetry=true'
            self.assertNotIn('telemetry', (await client.get(url)).json())
            client.headers['Authorization'] = 'Bearer secret'
            with patch('snowllm.usage.enabled', return_value=True):
                self.assertEqual((await client.get(url)).json(), {'telemetry': {'load_count': 3}})
            with patch('snowllm.usage.enabled', return_value=False):
                self.assertEqual((await client.get(url)).json(), {})

    async def test_bundle_catalogue_references_survive_download_and_load(self):
        from snowllm.hub import recipes
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            with patch.object(recipes, '_fetch_json', side_effect=AssertionError('network')):
                response = await client.get('/daemon/recipes?bundle=true&refresh=true')
            self.assertEqual(response.status_code, 200, response.text)
            rows = response.json()['recipes']
            self.assertTrue(rows)
            self.assertTrue(all(row['id'].startswith('b/') for row in rows))
            ref = 'b/qwen3.8-flash-next:iq4-mtp-adaptive'
            iq4 = next(row for row in rows if row['id'] == ref)
            self.assertTrue(iq4['servable'])
            self.assertEqual(iq4['defaults']['num_spec'], 7)
            q3 = next(row for row in rows if row['id'] == 'b/qwen3.8-flash-next:q3-mtp-adaptive')
            for preset in (iq4, q3):
                methods = {r['spec'] for r in rows if r.get('model_id') == preset['model_id'] and r.get('variant') == preset['variant']}
                self.assertEqual(methods, {'mtp-adaptive', 'dflash2', 'dflash2-san-digital', 'dspark', 'none'})
            self.assertEqual(response.json()['load_defaults']['kv_cache_dtype'], 'bf16')
            self.assertEqual(iq4['vision_head'], 'BF16')
            head, = iq4['vision_options']
            ref = head['id']
            self.assertEqual(ref, iq4['id'] + ':vision=none')
            self.assertEqual(head['vision_file'], 'none')
            with patch.object(self.manager, 'pull', return_value={}) as pull:
                qualified = 'b/qwen3.8-flash-next:ud-q3-k-xl-ud3.1:DFlash2@san-digital'
                for name in (ref, qualified, qualified + ':vision=none'):
                    self.assertEqual((await client.post('/daemon/pull', json={'recipe': name})).status_code, 200)
                    pull.assert_called_with(name)
            with patch.object(self.manager, 'spawn', side_effect=self.spawn) as spawn:
                self.assertEqual((await client.post('/daemon/load', json={'model': ref})).status_code, 200)
                await self.manager.task
                self.assertEqual(spawn.call_args.args[0][0], ref)
            for invalid in ('b/../model', 'b/b/model', '../model', 'model::spec', 'model:../spec',
                            'model@other', 'model:variant@other', 'model:variant:spec@', 'model:v:s@../other'):
                self.assertEqual((await client.post('/daemon/pull', json={'recipe': invalid})).status_code, 422)

    async def test_recipe_picker_orders_an_older_official_catalogue(self):
        from snowllm.hub import recipes
        bundled = recipes.catalogue(bundle=True)
        remote = [{**recipe.raw, 'priority': 0} for recipe in reversed(bundled)]
        for row in remote:
            row.pop('type')
        remote.insert(0, {'id': 'server-only', 'repo': 'example/new', 'priority': -1})
        remote[-1]['summary'] = 'Latest server metadata'
        raw = {'schema': recipes.SCHEMA, 'recipes': remote}
        cache = Path(self.tmp.name) / 'catalogue-cache.json'
        custom = Path(self.tmp.name) / 'custom-catalogue.json'
        custom.write_text(json.dumps(raw))

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url='http://127.0.0.1') as client:
            with patch.dict(os.environ, {'SNOWLLM_RECIPES_URL': recipes.CATALOGUE_URL}), \
                 patch.object(recipes, 'cached_at', return_value=cache), \
                 patch.object(recipes, '_fetch_json', return_value=(raw, None)) as fetch:
                for _ in range(2):
                    response = await client.get('/daemon/recipes')
                    self.assertEqual(response.status_code, 200, response.text)
                    catalogue = response.json()
                    self.assertEqual(catalogue['recipe_types'], recipes.RECIPE_TYPES)
                    rows = catalogue['recipes']
                    self.assertEqual([row['id'] for row in rows], [r.id for r in bundled] + ['server-only'])
                    self.assertEqual([row['type'] for row in rows], [r.raw['type'] for r in bundled] + [None])
                    self.assertEqual(rows[0]['summary'], 'Latest server metadata')
                fetch.assert_called_once_with(recipes.CATALOGUE_URL)

            with patch.dict(os.environ, {'SNOWLLM_RECIPES_URL': str(custom)}):
                response = await client.get('/daemon/recipes')
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual([row['id'] for row in response.json()['recipes']], [r['id'] for r in remote])

    async def test_update_notes_are_exposed_only_on_the_management_listener(self):
        self.manager.update.latest = "100.0.0.dev1"
        self.manager.update.changelog = "# Changelog\n\n- Example / 示例。"
        self.manager.update.releases = [
            Release("99.0.0", "stable", 'python -m pip install --upgrade "snowllm==99.0.0"', "Stable notes"),
            Release("100.0.0.dev1", "dev", 'python -m pip install --upgrade "snowllm==100.0.0.dev1"',
                    self.manager.update.changelog),
        ]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            update = (await client.get("/daemon/status")).json()["update"]
            self.assertEqual(update["latest"], "100.0.0.dev1")
            self.assertEqual(update["changelog"], self.manager.update.changelog)
            self.assertEqual([(item["channel"], item["version"]) for item in update["releases"]],
                             [("stable", "99.0.0"), ("dev", "100.0.0.dev1")])
            self.assertEqual(update["releases"][0]["changelog"], "Stable notes")
            self.assertEqual(update["releases"][1]["command"], self.manager.update.releases[1].command)
            self.assertFalse(update["checking"])
            page = await client.get("/")
            self.assertIn('id="update-notice"', page.text)
            self.assertIn('id="update-releases"', page.text)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_inference_app(self.manager)),
                                     base_url="http://127.0.0.1") as client:
            self.assertEqual((await client.get("/daemon/status")).status_code, 404)

    async def test_public_inference_routes_are_isolated(self):
        seen = []
        async def upstream(request):
            seen.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  stream=httpx.ByteStream(b'data: [DONE]\n\n'))
        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.manager.state, self.manager.backend = "ready", "http://127.0.0.1:12345"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_inference_app(self.manager)),
                                     base_url="http://192.168.1.10:8000") as client:
            for path in ("/", "/daemon/status", "/daemon/directories", "/ui/app.js", "/start_profile", "/docs"):
                self.assertEqual((await client.get(path)).status_code, 404, path)
            self.assertEqual((await client.post("/daemon/load", json={"model": "x"})).status_code, 404)
            response = await client.post("/v1/messages?test=1", json={"model": "x", "stream": True},
                                         headers={"x-api-key": "test-key"})
            self.assertEqual(response.text, 'data: [DONE]\n\n')
            self.assertEqual(seen[-1].url.path, "/v1/messages")
            self.assertEqual(seen[-1].url.query, b"test=1")
            self.assertEqual(seen[-1].headers["x-api-key"], "test-key")
            self.assertEqual(self.manager.active, 0)

    async def test_request_and_management_keys_are_independent(self):
        def upstream(request):
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("x-api-key", request.headers)
            return httpx.Response(200, stream=httpx.ByteStream(b'{"upstream":true}'))

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.manager.state, self.manager.backend = "ready", "http://127.0.0.1:12345"
        inference = create_inference_app(self.manager, api_key="request-secret")
        admin = create_app(self.manager, admin_key="admin-secret")
        request_key = {"Authorization": "Bearer request-secret"}
        admin_key = {"Authorization": "Bearer admin-secret"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=inference),
                                     base_url="http://192.168.1.10:8000") as client:
            self.assertEqual((await client.get("/health")).json(), {"status": "ok"})
            self.assertEqual((await client.get("/health", headers=request_key)).json(), {"upstream": True})
            self.assertEqual((await client.get("/metrics")).status_code, 401)
            self.assertEqual((await client.get("/v1/models", headers=admin_key)).status_code, 401)
            self.assertEqual((await client.get("/v1/models", headers=request_key)).status_code, 200)
            self.assertEqual((await client.post("/v1/messages", headers={"x-api-key": "request-secret"})).status_code, 200)
            self.assertEqual((await client.get("/daemon/status", headers=admin_key)).status_code, 404)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=admin),
                                     base_url="http://models.example") as client:
            challenge = await client.get("/")
            self.assertEqual(challenge.status_code, 401)
            self.assertTrue(challenge.headers["WWW-Authenticate"].startswith("Basic "))
            self.assertEqual((await client.get("/", auth=("snowllm", "admin-secret"))).status_code, 200)
            self.assertEqual((await client.get("/daemon/status", headers=request_key)).status_code, 401)
            self.assertEqual((await client.get("/daemon/status", headers=admin_key)).status_code, 200)
            self.assertEqual((await client.post("/daemon/inference/chat/completions",
                headers={**admin_key, "Origin": "https://models.example"})).status_code, 200)
            self.assertEqual((await client.post("/daemon/inference/chat/completions",
                headers={"Origin": "https://other.example"})).status_code, 401)

    async def test_management_accepts_forwarded_host_and_browser_navigation(self):
        app = create_app(self.manager)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            for host in ("workstation:8001", "localhost:18001", "models.example"):
                with self.subTest(host=host):
                    headers = {"Host": host, "Origin": "https://portal.example", "Sec-Fetch-Site": "cross-site"}
                    self.assertEqual((await client.get("/", headers=headers)).status_code, 200)
                    response = await client.get("/daemon/status", headers=headers)
                    self.assertEqual(response.status_code, 200)
                    self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    async def test_worker_uses_current_python_and_configured_environment(self):
        with patch("subprocess.Popen") as popen:
            self.manager.spawn(["x"], self.manager.log_path)
            command = popen.call_args.args[0]
            self.assertEqual(command[-5:], [sys.executable, "-m", "snowllm.cli", "x", "--managed-worker"])
            wrapper = Path.home() / "withgpu" / "withgpu"
            if wrapper.is_file():
                self.assertEqual(command[0], str(wrapper))
            env = popen.call_args.kwargs["env"]
            self.assertEqual(env["SNOWLLM_CONFIG"], str(self.manager.config_path))
            self.assertEqual(env["SNOWLLM_MODELS"], self.manager.models_dir)
            self.assertEqual(env["SNOWLLM_NO_UPDATE_CHECK"], "1")

    async def test_first_model_load_selects_worker_profiling(self):
        for options, enabled in (
            ([], False),
            (['--profiler-dir=traces'], False),
            (['--enable-profiler'], True),
            (['--profile-dir=traces'], True),
        ):
            with self.subTest(options=options), \
                 patch.object(self.manager, 'spawn', side_effect=self.spawn) as spawn, \
                 patch.object(self.manager.client, 'post', return_value=httpx.Response(200, json={})):
                await self.manager.add_model('first', options)
                await self.manager.task
                self.assertEqual('--enable-profiler' in spawn.call_args.args[0], enabled)
                self.assertIsNone(self.manager.process)

    async def test_scheduling_level_is_applied_to_new_linux_workers(self):
        transport = httpx.ASGITransport(app=create_app(self.manager))
        async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1') as client:
            with patch.dict(os.environ), patch('subprocess.Popen') as popen:
                os.environ.pop('SNOWLLM_GRAPH_BACKEND', None)
                self.manager.native_linux = True
                for level in (True, -1, 3, '1', None):
                    response = await client.put('/daemon/config', json={'graph_backend': level})
                    self.assertEqual(response.status_code, 422)
                for level in (1, 2):
                    response = await client.put('/daemon/config', json={'graph_backend': level})
                    self.assertEqual(response.json()['graph_backend'], level)
                    self.assertEqual(json.loads(self.manager.config_path.read_text())['graph_backend'], level)
                    self.manager.spawn(['serve'], self.manager.log_path)
                    self.assertEqual(popen.call_args.kwargs['env']['SNOWLLM_GRAPH_BACKEND'], str(level))
                self.manager.spawn(['pull', 'recipe'], self.manager.log_path)
                self.assertNotIn('SNOWLLM_GRAPH_BACKEND', popen.call_args.kwargs['env'])
                with patch.dict(os.environ, SNOWLLM_GRAPH_BACKEND='off'):
                    self.assertEqual(self.manager.status()['graph_backend_override'], 'off')
                    self.manager.spawn(['serve'], self.manager.log_path)
                    self.assertEqual(popen.call_args.kwargs['env']['SNOWLLM_GRAPH_BACKEND'], 'off')
                self.manager.native_linux = False
                self.assertEqual(self.manager.status()['graph_backend'], 0)
                self.manager.spawn(['serve'], self.manager.log_path)
                self.assertNotIn('SNOWLLM_GRAPH_BACKEND', popen.call_args.kwargs['env'])
                for level in (1, 2):
                    response = await client.put('/daemon/config', json={'graph_backend': level})
                    self.assertEqual(response.status_code, 400)
                response = await client.put('/daemon/config', json={'graph_backend': 0})
                self.assertEqual(response.json()['graph_backend'], 0)
                self.assertNotIn('graph_backend', json.loads(self.manager.config_path.read_text()))

    async def test_saved_profiling_setting_only_configures_new_model_workers(self):
        transport = httpx.ASGITransport(app=create_app(self.manager))
        async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1') as client:
            with patch.dict(os.environ, HSA_TOOLS_DISABLE_REGISTER='1', SNOWLLM_TORCH_PROFILER_DIR=''), \
                 patch('subprocess.Popen') as popen:
                status = await client.get('/daemon/status')
                self.assertFalse(status.json()['enable_profiler'])
                response = await client.put('/daemon/config', json={'enable_profiler': 'true'})
                self.assertEqual(response.status_code, 422)
                self.manager.spawn(['first'], self.manager.log_path)
                old_env = popen.call_args.kwargs['env']
                response = await client.put('/daemon/config', json={'enable_profiler': True})
                self.assertTrue(response.json()['enable_profiler'])
                self.assertTrue(json.loads(self.manager.config_path.read_text())['enable_profiler'])
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(old_env['HSA_TOOLS_DISABLE_REGISTER'], '1')

                self.manager.spawn(['second'], self.manager.log_path)
                env = popen.call_args.kwargs['env']
                self.assertEqual(env['SNOWLLM_TORCH_PROFILER_DIR'], '~/.cache/snowllm/profiler')
                self.assertNotIn('HSA_TOOLS_DISABLE_REGISTER', env)
                self.manager.spawn(['pull', 'recipe'], self.manager.log_path)
                self.assertEqual(popen.call_args.kwargs['env']['SNOWLLM_TORCH_PROFILER_DIR'], '')

                response = await client.put('/daemon/config', json={'enable_profiler': False})
                self.assertFalse(response.json()['enable_profiler'])
                self.manager.spawn(['third'], self.manager.log_path)
                self.assertEqual(popen.call_args.kwargs['env']['HSA_TOOLS_DISABLE_REGISTER'], '1')

    async def test_resource_history_is_shared_and_retained_while_disabled(self):
        transport = httpx.ASGITransport(app=create_app(self.manager))
        base = 'http://127.0.0.1'
        async with httpx.AsyncClient(transport=transport, base_url=base) as first:
            self.assertFalse((await first.get('/daemon/resource-history')).json()['enabled'])
            response = await first.put('/daemon/config', json={'record_resource_history': True})
            self.assertEqual(response.status_code, 200)
            timestamp = time.monotonic()
            self.manager.resource_history.samples.append({'time': timestamp, 'ram_used_gib': 2.5})
        async with httpx.AsyncClient(transport=transport, base_url=base) as second:
            history = (await second.get('/daemon/resource-history')).json()
            self.assertTrue(history['enabled'])
            self.assertEqual(history['samples'][0]['ram_used_gib'], 2.5)
            params = {'instance': history['instance'], 'after': timestamp}
            self.assertEqual((await second.get('/daemon/resource-history', params=params)).json()['samples'], [])
            response = await second.put('/daemon/config', json={'record_resource_history': False})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(json.loads(self.manager.config_path.read_text())['record_resource_history'])
            paused = (await second.get('/daemon/resource-history')).json()
            self.assertFalse(paused['enabled'])
            self.assertEqual(paused['samples'], history['samples'])

    async def test_proxy_cleanup_before_stream_iteration(self):
        from starlette.requests import Request
        from starlette.requests import ClientDisconnect
        app = create_inference_app(self.manager)
        endpoint = app.routes[-1].endpoint
        self.manager.state, self.manager.backend = "ready", "http://127.0.0.1:12345"
        await self.manager.client.aclose()
        upstream = httpx.Response(200, stream=httpx.ByteStream(b"hello"))
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: upstream))
        scope = {"type": "http", "method": "GET", "path": "/v1/models", "headers": [],
                 "query_string": b"", "asgi": {"spec_version": "2.4"}}
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def disconnected_send(message):
            raise OSError("disconnected")
        response = await endpoint("v1/models", Request(scope, receive))
        self.assertEqual(self.manager.active, 1)
        with self.assertRaises(ClientDisconnect):
            await response(scope, receive, disconnected_send)
        self.assertEqual(self.manager.active, 0)
        self.assertTrue(upstream.is_closed)

    async def test_download_survives_model_unload_and_closes_with_daemon(self):
        def download(args, log):
            log.write_text("current download\n")
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                     start_new_session=os.name != "nt")
            self.children.append(child)
            return child
        with patch.object(self.manager, "spawn", side_effect=download):
            self.manager.pull("recipe")
            with self.assertRaises(ValueError):
                self.manager.pull("another")
            await self.manager.switch(None, [])
            await self.manager.task
            self.assertIsNone(self.manager.download.poll())
            self.assertEqual(self.manager.status()["download"]["recipe"], "recipe")
            self.assertEqual(self.manager.read_log(download=True).replace('\r\n', '\n'), "current download\n")
            await self.manager.close()
            self.assertIsNotNone(self.children[-1].poll())

class TerminalTests(unittest.TestCase):
    def test_real_daemon_and_terminal_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = str(sock.getsockname()[1])
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                inference_port = str(sock.getsockname()[1])
            config = Path(tmp) / "config.json"
            for name in ("inference", "download"):
                (config.parent / f"{name}.log").write_text(f"previous {name}\n")
            command = [sys.executable, "-m", "snowllm.cli"]
            env = os.environ.copy()
            # This real daemon test must never send usage data to production.
            env["SNOWLLM_NO_USAGE_STATS"] = "1"
            env["SNOWLLM_NO_UPDATE_CHECK"] = "1"
            env.pop("SNOWLLM_MODELS", None)
            marker = Path(tmp) / "browser-opened"
            browser = Path(tmp) / "fake-browser"
            browser.write_text(f'#!{sys.executable}\nimport sys, urllib.request\nfrom pathlib import Path\n'
                               f'Path({str(marker)!r}).write_text(str(urllib.request.urlopen(sys.argv[1]).status))\n')
            browser.chmod(0o755)
            env["BROWSER"] = f'"{sys.executable}" "{browser}" %s' if os.name == "nt" else str(browser)
            with (Path(tmp) / "daemon.log").open("wb") as output:
                proc = subprocess.Popen([*command, "webui", "--port", inference_port, "--admin-port", port,
                                         "--config", str(config)],
                                        stdout=output, stderr=output, env=env)
            def cli(*args):
                result = subprocess.run([*command, *args], env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout
            try:
                deadline = time.monotonic() + 10
                with httpx.Client(trust_env=False, timeout=.2) as client:
                    while time.monotonic() < deadline:
                        try:
                            if client.get(f"http://127.0.0.1:{port}/daemon/status").is_success:
                                break
                        except httpx.HTTPError:
                            pass
                        self.assertIsNone(proc.poll(), (Path(tmp) / "daemon.log").read_text())
                        time.sleep(.05)
                    else:
                        self.fail("daemon did not become ready")
                current = json.loads(cli("status", "--admin-port", port))
                self.assertEqual(current["state"], "idle")
                self.assertEqual(current["inference_url"], f"http://127.0.0.1:{inference_port}")
                with httpx.Client(trust_env=False) as client:
                    public = f"http://127.0.0.1:{inference_port}"
                    self.assertEqual(client.get(public + "/daemon/status").status_code, 404)
                    self.assertEqual(client.get(public + "/ui/app.js").status_code, 404)
                    self.assertEqual(client.get(public + "/").status_code, 404)
                    self.assertEqual(client.get(public + "/v1/models").status_code, 503)
                    self.assertEqual(client.get(f"http://127.0.0.1:{port}/v1/models").status_code, 404)
                    admin = f"http://127.0.0.1:{port}"
                    for download, name in (("false", "inference"), ("true", "download")):
                        response = client.get(admin + f"/daemon/logs?download={download}")
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.json(), {"text": ""})
                        self.assertEqual((config.parent / f"{name}.log").read_text(), f"previous {name}\n")
                    self.assertEqual(client.get(admin + "/daemon/metrics?format=json").status_code, 503)
                for _ in range(100):
                    if marker.exists():
                        break
                    time.sleep(.01)
                self.assertEqual(marker.read_text(), "200", "browser opens only after the UI is ready")
                directory = str((Path(tmp) / "model storage").resolve())
                result = json.loads(cli("webui", "config", "--port", port, "--models-dir", directory))
                self.assertEqual(result["models_dir"], directory)
                self.assertEqual(json.loads(config.read_text())["models_dir"], directory)
                self.assertIn("already running", cli("webui", "--port", inference_port, "--admin-port", port, "--no-browser"))
                cli("unload", "--port", port)
                self.assertEqual(json.loads(cli("status", "--port", port))["state"], "idle")
                self.assertEqual(cli("webui", "logs", "--port", port).strip(), "")
            finally:
                proc.send_signal(signal.SIGINT if os.name != "nt" else signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            logs = (Path(tmp) / "daemon.log").read_text()
            self.assertNotIn('"GET /daemon/status HTTP/1.1" 200', logs)
            self.assertNotIn('"GET /daemon/logs?download=false HTTP/1.1" 200', logs)
            self.assertIn('"GET /daemon/status HTTP/1.1" 404', logs)
            self.assertIn('"GET /daemon/metrics?format=json HTTP/1.1" 503', logs)
            self.assertIn('"GET /v1/models HTTP/1.1" 503', logs)
            self.assertIn('"PUT /daemon/config HTTP/1.1" 200', logs)


if __name__ == "__main__":
    unittest.main()
