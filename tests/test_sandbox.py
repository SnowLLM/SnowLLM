# SPDX-License-Identifier: Apache-2.0
import ast
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = """
import ctypes, getpass, http.server, json, os, socket, ssl, sys, threading
from pathlib import Path
args = sys.argv[1:]
assert getpass.getuser() == 'sandbox'
if os.name == 'nt':
    token = ctypes.c_void_p()
    app = ctypes.c_int()
    size = ctypes.c_int()
    advapi = ctypes.windll.advapi32
    assert advapi.OpenProcessToken(ctypes.c_void_p(-1), 8, ctypes.byref(token))
    assert advapi.GetTokenInformation(token, 29, ctypes.byref(app), 4, ctypes.byref(size))
    assert app.value == 1
if args == ['--version']:
    assert 'HF_TOKEN' not in os.environ and 'SNOWLLM_ADMIN_API_KEY' not in os.environ
    assert 'SNOWLLM_MODEL_DIRS' not in os.environ
    assert 'SNOWLLM_RECIPES_URL' not in os.environ
    assert 'SNOWLLM_CONFIG' not in os.environ
    from importlib.metadata import version
    print('snowllm', version('snowllm'))
    sys.exit(0)
assert 'HF_TOKEN' not in os.environ and 'SNOWLLM_ADMIN_API_KEY' not in os.environ
if args[0] not in ('webui', 'direct'):
    assert sys.stdin.buffer.read(1) == b''
    root = Path(json.loads(os.environ['SNOWLLM_MODEL_DIRS'])[0])
    assert (root / 'visible').read_text() == 'approved'
    try:
        (root.parent / 'hidden').read_bytes()
    except (FileNotFoundError, PermissionError):
        pass
    else:
        raise AssertionError('unmounted file readable')
    for directory in [root, Path(sys.prefix)]:
        try:
            (directory / 'write').touch()
        except OSError:
            pass
        else:
            raise AssertionError(directory)
    if sys.platform == 'linux':
        assert [name for _, name in socket.if_nameindex()] == ['lo']
    with socket.socket() as probe:
        probe.settimeout(1)
        assert probe.connect_ex(('127.0.0.1', int(args[1]))) != 0
    Path('scratch').touch()
    print(json.dumps(args))
    sys.exit(27)

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/daemon/recipes?bundle=true&defaults_only=true':
            value = {'load_defaults': {'size': 7}}
        elif self.path == '/exit':
            os._exit(0)
        elif self.path == '/daemon/status':
            value = {'inference_url': 'internal'}
        elif self.path == '/daemon/local-recipes/inspect-snapshot':
            params = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            folder = Path(os.environ['SNOWLLM_RECIPES_URL']).parent / params['snapshot']
            sha = json.loads((folder / 'revision').read_bytes())['sha']
            assert 'HF_TOKEN' not in os.environ and 'HF_ENDPOINT' not in os.environ
            try:
                (folder / 'revision').write_bytes(b'changed')
            except OSError:
                pass
            else:
                raise AssertionError('Writable metadata')
            if not (folder / 'page-0').exists():
                self.send_response(202)
                self.end_headers()
                self.wfile.write(sha.encode())
                return
            files = json.loads((folder / 'page-0').read_bytes())
            value = {'repo': 'org/model', 'weights': [{'files': [row['path'] for row in files]}]}
        elif self.path == '/daemon/config' and self.command == 'PUT':
            value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            Path(os.environ['SNOWLLM_CONFIG']).write_text(json.dumps(value))
        elif self.path == '/daemon/resource-history':
            value = {'enabled': json.loads(Path(os.environ['SNOWLLM_CONFIG']).read_text())['record_resource_history']}
        elif self.path == '/daemon/local-models':
            value = {'models': [{'deletable': True}]}
        elif self.path in ('/daemon/install', '/daemon/config'):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"detail":"unknown Runtime route"}')
            return
        elif self.path == '/daemon/models/load':
            value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        else:
            value = {'path': self.path, 'args': args}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())
    do_POST = do_PUT = do_GET
def serve(key):
    http.server.ThreadingHTTPServer(('127.0.0.1', int(args[args.index(key)+1])), Handler).serve_forever()
if args[0] == 'direct':
    serve('--port')
if os.name == 'nt':
    from types import SimpleNamespace
    from snowllm.daemon.listeners import bind_listeners
    servers = [http.server.ThreadingHTTPServer(('127.0.0.1', int(args[args.index(key)+1])), Handler,
                                               bind_and_activate=False) for key in ('--port', '--admin-port')]
    for server in servers:
        server.config = SimpleNamespace(host='127.0.0.1', port=server.server_address[1])
    sockets = []
    bind_listeners(servers, sockets)
    assert 'SNOWLLM_LISTENER_HANDLES' not in os.environ
    for server, sock in zip(servers, sockets, strict=True):
        assert not sock.get_inheritable()
        server.socket.close()
        server.socket = sock
        server.server_activate()
    threading.Thread(target=servers[0].serve_forever, daemon=True).start()
    servers[1].serve_forever()
threading.Thread(target=serve, args=('--port',), daemon=True).start()
serve('--admin-port')
"""


FIXTURE_VERSION = '0.9.1.dev12'


def fixture(folder, code=RUNTIME, version=FIXTURE_VERSION, abi=None):
    from snowllm_sandbox._version import SANDBOX_ABI
    abi = SANDBOX_ABI if abi is None else abi
    info = f'snowllm-{version}.dist-info/'
    files = {'snowllm/__init__.py': '', 'snowllm/cli.py': code,
             'snowllm/_version.py': f'SANDBOX_ABI = {abi}\n',
             'snowllm/daemon/listeners.py': (ROOT / 'src/snowllm/daemon/listeners.py').read_bytes(),
             info + 'METADATA': f'Metadata-Version: 2.1\nName: snowllm\nVersion: {version}\n',
             info + 'WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    files[info + 'RECORD'] = ''.join(name + ',,\n' for name in [*files, info + 'RECORD'])
    with zipfile.ZipFile(folder / f'snowllm-{version}-py3-none-any.whl', 'w') as wheel:
        for name, value in files.items():
            wheel.writestr(name, value)


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Sandbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = base = Path(temp.name).resolve()
        subprocess.run([sys.executable, '-c', 'import backend,sys;backend.build_sdist(sys.argv[1])', str(base)],
                       cwd=ROOT / 'sandbox', check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-build-isolation', '--no-index',
                        '--no-deps', *base.glob('*.tar.gz')], cwd=base, check=True, stdout=subprocess.DEVNULL)
        cls.wheel, = base.glob('*.whl')
        folder = str(base / 'unpacked')
        with zipfile.ZipFile(cls.wheel) as wheel:
            wheel.extractall(folder)
        sys.path.insert(0, folder)
        cls.addClassCleanup(sys.path.remove, folder)
        venv.EnvBuilder(with_pip=True).create(base / 'launcher')
        folder = base / 'launcher' / ('Scripts' if os.name == 'nt' else 'bin')
        subprocess.run([folder / 'python', '-m', 'pip', 'install', '--no-index', cls.wheel],
                       cwd=base, check=True, stdout=subprocess.DEVNULL)
        cls.exe = folder / ('snowllm-sandbox.exe' if os.name == 'nt' else 'snowllm-sandbox')
        cls.env = dict(os.environ, SNOWLLM_CONFIG=str(base / 'config.json'), SNOWLLM_MODELS=str(base / 'models'),
                       SNOWLLM_SANDBOX_HOME=str(base / 'state'), SNOWLLM_NO_USAGE_STATS='1', SNOWLLM_NO_UPDATE_CHECK='1',
                       SNOWLLM_SANDBOX_CPU='1', HF_TOKEN='private', SNOWLLM_ADMIN_API_KEY='admin')
        for key in ('SNOWLLM_RUNTIME', 'SNOWLLM_MODEL_DIRS', 'SNOWLLM_API_KEY', 'SNOWLLM_RECIPES_URL', 'HF_ENDPOINT',
                    'SNOWLLM_SANDBOX_MEMORY_MIB'):
            cls.env.pop(key, None)

    def cli(self, *args, code=0, env=None):
        result = subprocess.run([self.exe, *args], cwd=self.base, env=env or self.env,
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def test_wheel(self):
        with zipfile.ZipFile(self.wheel) as wheel:
            self.assertEqual(wheel.read('snowllm_sandbox/checkpoint/gguf/__init__.py'), b'')
            for module in ('config', 'limits', 'weight_map', 'hub/serving', 'hub/weight_sources',
                           'checkpoint/_cache_io', 'checkpoint/_file_io'):
                self.assertNotIn(f'snowllm_sandbox/{module}.py', wheel.namelist())
            for name in wheel.namelist():
                self.assertFalse(name.startswith('snowllm/'))
                if name.endswith('/METADATA'):
                    self.assertNotIn(b'Requires-Dist:', wheel.read(name))
                if name.endswith('.py'):
                    for node in ast.walk(ast.parse(wheel.read(name))):
                        if isinstance(node, ast.ImportFrom) and not node.level:
                            self.assertIn(node.module.split('.')[0], sys.stdlib_module_names | {'snowllm_sandbox'})
                        if isinstance(node, ast.Import):
                            for item in node.names:
                                self.assertIn(item.name.split('.')[0], sys.stdlib_module_names)
            common = ROOT / 'src/snowllm_common'
            for path in common.rglob('*.py'):
                name = path.relative_to(common).as_posix()
                if name == '_version.py':
                    self.assertRegex(wheel.read('snowllm_sandbox/_version.py').decode(), r'^SANDBOX_ABI = [1-9][0-9]*\s*$')
                    continue
                self.assertEqual(wheel.read(f'snowllm_sandbox/{name}'), path.read_bytes(), name)
            self.assertFalse(any(name.startswith('snowllm_common/') for name in wheel.namelist()))
        from snowllm_sandbox import __version__
        from snowllm_sandbox import runtime
        from importlib.metadata import version
        self.assertEqual(self.cli('--version').strip(), f'snowllm-sandbox {__version__}')
        self.assertEqual(__version__, version('snowllm-sandbox'))
        self.assertIn(f'Sandbox ABI {runtime.SANDBOX_ABI}', self.cli('--help'))
        self.assertTrue(json.loads(self.cli('recipes', '--bundle', '--json')))
        self.cli('webui', '--help')
        from unittest.mock import Mock, patch
        from snowllm_sandbox import management
        from snowllm_sandbox.common import SnowLLMError
        from snowllm_sandbox.hub import recipes
        self.assertFalse(hasattr(recipes, 'locate'))
        with self.assertRaises(SnowLLMError):
            recipes.Recipe(dict(id='bad', repo='a/b', defaults={'api_key_file': 'key'}))
        with self.assertRaises(SnowLLMError):
            recipes.under(self.base, '../outside')
        stop = Mock()
        stop.wait.return_value = True
        with patch.object(management.usage, 'enabled', return_value=True), \
             patch.object(management, 'request') as health, \
             patch.object(http.client, 'HTTPSConnection') as https:
            health.return_value.__enter__.return_value.read.return_value = json.dumps({
                'telemetry': {'model_class': 'private', 'gpu_arch': 'gfx1151', 'decode_tokens': 8,
                              'prefill_tokens': -5, 'prompt': 'private', 'load_count': 4}})
            management.report(Mock(), stop, 'test-key', FIXTURE_VERSION)
            self.assertEqual([call.kwargs['key'] for call in health.call_args_list], ['test-key'] * 2)
            https.assert_called_with('status.snowllm.dev', timeout=3)
            body = https.return_value.request.call_args.args[2]
            self.assertNotIn('private', body)
            self.assertEqual(json.loads(body)['load_count'], 4)
            self.assertEqual(json.loads(body)['decode_tokens'], 0)
            self.assertEqual(json.loads(body)['prefill_tokens'], 0)
        self.cli('webui', '--no-browser', code=1, env=dict(self.env, SNOWLLM_RUNTIME=str(self.base/'absent')))

    def test_telemetry_events_and_final_sample(self):
        from unittest.mock import Mock, patch
        from snowllm_sandbox import management
        stop = Mock()
        stop.wait.side_effect = [False, False, True]
        sample = dict(model_class='DeepSeekV41ForCausalLM', load_count=1, gpu_arch='gfx1151;gfx1151',
                      prefill_tokens=45, decode_tokens=7, prompt='private', model_id='private')
        events = [dict(sequence=1, load_count=0), dict(sample, sequence=2, prefill_tokens=0, decode_tokens=0)]
        with patch.object(management.usage, 'enabled', return_value=True), \
             patch.object(management, 'request') as health, \
             patch.object(http.client, 'HTTPSConnection') as https:
            reply = health.return_value.__enter__.return_value
            reply.read.side_effect = [TimeoutError(), json.dumps({'events': events}),
                                      json.dumps({'events': events}), json.dumps({'events': [sample]})]
            management.report(Mock(), stop, 'test-key', FIXTURE_VERSION)
            self.assertEqual(health.call_args.args[2], '/health?telemetry=true&after=2&final=1')
            payloads = [json.loads(call.args[2]) for call in https.return_value.request.call_args_list]
            self.assertEqual([row['load_count'] for row in payloads], [0, 1, 1])
            self.assertEqual(len({row['session_uuid'] for row in payloads}), 1)
            self.assertNotIn('private', json.dumps(payloads))
            for key in ('model_class', 'gpu_arch', 'prefill_tokens', 'decode_tokens'):
                self.assertEqual(payloads[-1][key], sample[key])
        with patch.object(management.usage, 'enabled', return_value=False), patch.object(management, 'request') as health:
            management.report(Mock(), stop, None, FIXTURE_VERSION)
            health.assert_not_called()

    def test_model_files(self):
        from snowllm_sandbox.checkpoint.gguf.files import split_parts
        from snowllm_sandbox.hub import recipes
        from snowllm_sandbox.safetensors_files import has_safetensors
        from unittest.mock import patch
        root = self.base / 'index'
        root.mkdir()
        (root / 'config.json').write_text('{}')
        (root / 'shard').touch()
        index = root / 'model.safetensors.index.json'
        for name, expected in [('shard', True), (str(root / 'shard'), False), ('../index/shard', False)]:
            index.write_text(json.dumps({'weight_map': {'x': name}}))
            self.assertEqual(has_safetensors(root), expected)
        with patch.object(Path, 'lstat', side_effect=AssertionError('unexpected filesystem lookup')):
            for name in ('/outside', 'nested/../file', r'\\server\share', 'C:/file', 'dir/file:stream'):
                with self.assertRaises(recipes.SnowLLMError):
                    recipes.under(root, name)
        with patch.object(Path, 'lstat', side_effect=AssertionError('unexpected shard lookup')):
            for name in ('test.gguf.part1-of-999999999', 'test-00001-of-00257.gguf'):
                with self.assertRaisesRegex(recipes.SnowLLMError, 'limit'):
                    split_parts(root / name)
        if os.name != 'nt':
            (root / 'part.safetensors').symlink_to(root / 'shard')
            index.write_text(json.dumps({'weight_map': {'x': 'part.safetensors'}}))
            self.assertFalse(has_safetensors(root))
            index.unlink()
            index.symlink_to(root / 'shard')
            (root / 'model.safetensors').touch()
            self.assertFalse(has_safetensors(root))
            for name in ('dir', '.snowllm-recipes'):
                (root / name).symlink_to(self.base, target_is_directory=True)
                with self.assertRaises(recipes.SnowLLMError):
                    recipes.under(root, name + '/data')
            with self.assertRaises(recipes.SnowLLMError):
                recipes.manifest(recipes.Recipe(dict(id='m', repo='sample/model')), root)

    def test_gguf_discovery_does_not_open_weights(self):
        from snowllm_sandbox.hub import recipes
        from unittest.mock import patch
        root = self.base / 'gguf'
        root.mkdir()
        (root / 'model.gguf.part01-of-02').touch()
        with patch.object(Path, 'open', side_effect=AssertionError('unexpected open')), \
             patch('builtins.open', side_effect=AssertionError('unexpected open')):
            self.assertFalse(recipes.loadable(root))
            (root / 'model.gguf.part02-of-02').touch()
            self.assertTrue(recipes.loadable(root))

    def test_memory_limit(self):
        from snowllm_sandbox.runtime import memory_limit
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(memory_limit())
            for value in ('', '0', '-1', '1.5', '1GiB', str(1 << 43)):
                os.environ['SNOWLLM_SANDBOX_MEMORY_MIB'] = value
                with self.assertRaisesRegex(ValueError, 'MEMORY_MIB'):
                    memory_limit()
            os.environ['SNOWLLM_SANDBOX_MEMORY_MIB'] = '256'
            self.assertEqual(memory_limit(), 256 << 20)

    @unittest.skipUnless(sys.platform == 'linux', 'requires Linux')
    def test_venv_interpreter_alias(self):
        from snowllm_sandbox import linux
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            binary = prefix / 'bin'
            binary.mkdir()
            exe = binary / 'python3.12'
            exe.touch()
            (binary / 'python').symlink_to(exe.name)
            (binary / 'python3').symlink_to('unrelated')
            with patch.object(sys, 'base_prefix', tmp), patch.object(sys, '_base_executable', str(exe)), \
                    patch.object(shutil, 'which', return_value='bwrap'), patch.object(subprocess, 'Popen') as popen:
                linux.spawn(prefix / 'guest', ['python'], {}, [], None, None, False, None, lambda path: None)
            args = popen.call_args.args[0]
            pos = args.index('--symlink')
            self.assertEqual(args[pos:pos+3], ['--symlink', str(exe), str(binary / 'python')])
            self.assertNotIn(str(binary / 'python3'), args)
            self.assertNotIn(str(binary), args)

    @unittest.skipUnless(sys.platform == 'linux', 'requires Linux')
    def test_memory_scope_requires_effective_limits(self):
        from snowllm_sandbox.linux import check_memory_limit
        from unittest.mock import patch
        for maximum, swap in [('max', '0'), ('512', '0'), ('256', 'max')]:
            with patch.object(Path, 'read_text', side_effect=['0::/test.scope\n', maximum, swap]), \
                 self.assertRaises(RuntimeError):
                check_memory_limit(256)
        with patch.object(Path, 'read_text', side_effect=['0::/test.scope\n', '256\n', '0\n']):
            check_memory_limit(256)

    def test_repeated_downloads(self):
        from snowllm_sandbox.hub import recipes
        entry = dict(path='part', size=2, url='https://mirror.invalid/a')
        recipe = recipes.Recipe(dict(id='test', files=[entry, dict(entry)]))
        self.assertEqual(len(recipes.resolve(recipe, self.base)), 1)
        for changed in [dict(size=3), dict(sha256='0' * 64), dict(url='https://mirror.invalid/b')]:
            recipe = recipes.Recipe(dict(id='test', files=[entry, dict(entry, **changed)]))
            with self.assertRaises(recipes.SnowLLMError):
                recipes.resolve(recipe, self.base)

    def test_offline_metadata_without_runtime(self):
        from unittest.mock import Mock, patch
        from snowllm_sandbox import runtime
        from snowllm_sandbox.hub import recipes

        path = self.base / 'external.json'
        source = recipes.bundled_models()[0]
        path.write_text(json.dumps(source))
        expected = [r.raw for r in recipes._catalogue(recipes._as_catalogue(source), str(path))]
        env = dict(self.env, SNOWLLM_RUNTIME=str(self.base / 'absent'))
        with patch.dict(os.environ, env, clear=True), patch.object(runtime, 'ensure', side_effect=AssertionError), \
             patch.object(recipes, 'expand', side_effect=AssertionError('host expanded model')), \
             patch.object(recipes, 'selected_files', side_effect=AssertionError('host parsed listing')):
            self.assertEqual([r.raw for r in recipes.catalogue(str(path), quiet=True)], expected)
            recipe = recipes.Recipe(dict(id='tiny', repo='org/model', include=['*.gguf'], exclude=['skip*']))
            sha = 'c' * 64
            listing = [dict(type='file', path='skip.gguf', size=4), dict(type='file', path='code.py', size=2),
                       dict(type='file', path='ok.gguf', size=7, lfs=dict(size=14, oid=sha))]
            with patch.object(recipes, 'fetch_metadata', return_value=(json.dumps(listing).encode(), Mock(headers={}))):
                blob, = recipes.resolve(recipe, self.base)
                self.assertEqual((blob.dest, blob.size, blob.sha256), (self.base / 'ok.gguf', 14, sha))
            with patch.object(runtime, 'launch', side_effect=RuntimeError('sandbox unavailable')):
                with self.assertRaisesRegex(RuntimeError, 'sandbox unavailable'):
                    recipes.catalogue(str(path), quiet=True)

    def test_metadata_results_rechecked_on_host(self):
        from unittest.mock import patch
        from snowllm_sandbox import metadata
        from snowllm_sandbox.hub import recipes
        recipe = recipes.Recipe(dict(id='tiny', repo='org/model'))
        for row in (('../bad', 1, None), ('test', -1, None), ('test', 1, 'bad')):
            with patch.object(metadata, 'files', return_value=[row]), self.assertRaises(recipes.SnowLLMError):
                recipes.resolve(recipe, self.base)
        with patch.object(metadata, 'catalogue', return_value=[dict(id='bad', repo='org/model', dir='..')]), \
             self.assertRaises(recipes.SnowLLMError):
            recipes._parse_catalogue(b'', 'fixture', False)

    def test_shared_storage_config(self):
        from unittest.mock import patch
        from snowllm_sandbox import settings
        from snowllm_sandbox.hub import recipes
        from snowllm_sandbox.management import Management
        folder = self.base / 'shared storage'
        folder.mkdir()
        config = folder / 'config.json'
        roots = [folder / 'models']
        roots[0].mkdir()
        override = folder / 'custom.json'
        override.write_text(json.dumps({'recipes': [dict(id='custom', repo='example/model')]}))
        cache = folder / 'cache.json'
        previous = dict(models_dir=str(roots[0]), library_path=None,
                        recipes_url='https://snowllm.dev/recipe-v2.json', port=8110)
        settings.write_config(config, previous)
        remote = {'recipes': [dict(id='official', repo='example/model')]}
        with patch.dict(os.environ, SNOWLLM_CONFIG=str(config), SNOWLLM_MODEL_DIRS='', SNOWLLM_MODELS='',
                        SNOWLLM_RECIPES_URL=''), patch.object(recipes, 'cached_at', return_value=cache), \
             patch.object(recipes, 'fetch_metadata', return_value=(json.dumps(remote).encode(), None)) as fetch:
            values = settings.read_config()
            settings.initialize_config(config, values)
            def start():
                values = settings.read_config()
                dirs, _ = settings.models_directories(values=values)
                return Management(dirs, folder, folder / 'guest/recipes.json', config=values)
            manager = start()
            fetch.assert_called_once_with(settings.DEFAULT_RECIPES_URL, None, recipes.read_metadata)
            self.assertEqual(manager.storage['recipes_url_source'], 'default')
            self.assertEqual(manager.storage['models_dir_source'], 'config')
            self.assertEqual(manager.storage['config_file'], str(config))
            self.assertEqual(manager.book[0].id, 'official')
            manager.configure({'recipe_sources': [str(override)], 'recipes_url': str(override)})
            self.assertEqual(manager.book[0].id, 'custom')
            manager.configure({'recipes_url': None})
            self.assertEqual(manager.storage['recipe_sources'], [str(override)])
            label = dict(url=str(override), name='Local test')
            manager.configure({'recipe_sources': [dict(url=override.name, name=' Local test ')]})
            self.assertEqual(manager.storage['recipe_sources'], [label])
            self.assertEqual(manager.book[0].id, 'official')
            manager.configure({'models_dirs': ['other', 'models']})
            self.assertTrue(manager.storage['models_restart_required'])
            self.assertEqual(manager.roots, roots)
            self.assertEqual(settings.read_config()['port'], 8110)
            again = start()
            self.assertEqual(again.storage['recipe_sources'], [label])
            self.assertEqual(again.roots, [folder / 'other', *roots])
            self.assertEqual(again.storage['models_dirs'], again.storage['saved_models_dirs'])
            self.assertNotIn('models_restart_required', again.storage)
            self.assertEqual(fetch.call_count, 1)
            fetch.side_effect = recipes.SnowLLMError('offline')
            os.utime(cache, (0, 0))
            self.assertEqual(start().book[0].id, 'official')
            cache.unlink()
            self.assertTrue(start().book)
            with self.assertRaises(recipes.SnowLLMError):
                manager.configure({'recipes_url': 'https://example.invalid/other.json'})
            self.assertNotIn('recipes_url', settings.read_config())

    def test_catalogue_boundary(self):
        from unittest.mock import patch
        from snowllm_sandbox.hub import recipes
        from snowllm_sandbox.management import Management
        folder = self.base / 'catalogues'
        folder.mkdir()
        url = 'https://example.invalid/model?signature=secret'
        entry = dict(id='model', files=[dict(path='a', url=url, size=1)])
        source = folder / 'source.json'
        source.write_text(json.dumps({'recipes': [entry]}))
        snapshot = folder / 'guest/recipes.json'
        from contextlib import redirect_stderr
        from io import StringIO
        with redirect_stderr(StringIO()) as log:
            manager = Management([folder], folder, snapshot, str(source))
        self.assertEqual(log.getvalue().count(recipes.BUNDLE_HELP), 1)
        self.assertNotIn('secret', snapshot.read_text())
        self.assertNotIn('secret', str(manager.inventory(False, False)))
        self.assertEqual(manager.book[0].files[0]['url'], url)
        offline, = recipes.catalogue(str(snapshot))
        self.assertEqual(recipes.source_digest(offline), recipes.source_digest(manager.book[0]))
        self.assertNotIn('url', offline.files[0])
        before = snapshot.read_bytes()
        def fail(*args, **kwargs):
            self.assertFalse(manager.lock.locked())
            raise recipes.SnowLLMError('invalid')
        with patch.object(recipes, 'catalogue', fail), self.assertRaises(recipes.SnowLLMError):
            manager.inventory(False, True)
        self.assertEqual(before, snapshot.read_bytes())
        with patch.object(recipes, 'cached_at', return_value=snapshot), \
             patch.object(recipes, 'fetch_metadata', return_value=(b'{"schema":99,"recipes":[]}', None)), \
             self.assertRaises(recipes.SnowLLMError):
            recipes.catalogue('https://example.invalid/catalogue', refresh=True)
        self.assertEqual(before, snapshot.read_bytes())

    def test_download_policy(self):
        import io
        import urllib.error
        from unittest.mock import Mock, patch
        from snowllm_sandbox.hub import download, recipes
        from snowllm_sandbox import model_files
        start = 'https://mirror.invalid/file'
        cdn = 'https://storage.invalid:8443/weights'
        with patch.object(download.urllib.request, 'build_opener') as build:
            send = build.return_value.open
            send.side_effect = [urllib.error.HTTPError(start, 302, '', {'Location': cdn}, None), Mock()]
            download.open_http(start, {'Authorization': 'test', 'Range': 'bytes=0-1'})
            original, redirected = (entry.args[0] for entry in send.call_args_list)
            self.assertEqual(original.get_header('Authorization'), 'test')
            self.assertIsNone(redirected.get_header('Authorization'))
            self.assertEqual(redirected.get_header('Range'), 'bytes=0-1')
            for target in ('file:///model', 'ftp://storage.invalid/file', 'https://user:pw@mirror.invalid/'):
                send.side_effect = urllib.error.HTTPError(start, 302, '', {'Location': target}, None)
                with self.assertRaises(download.DownloadError):
                    download.open_http(start, {})
            for target in (cdn, 'https://mirror.invalid/other'):
                send.side_effect = urllib.error.HTTPError(start, 302, '', {'Location': target}, None)
                with self.assertRaisesRegex(download.DownloadError, 'metadata redirect'):
                    download.open_http(start, {}, redirect_paths={'/file'})
            send.side_effect = [urllib.error.HTTPError(start, 302, '', {'Location': '/cache'}, None), Mock()]
            download.open_http(start, {}, redirect_paths={'/file', '/cache'})
        page = Mock(headers={'link': '<https://example.invalid/page>; rel="next"'})
        page.geturl.return_value = 'https://example.invalid/page'
        with patch.object(recipes, 'endpoint', return_value='https://example.invalid'), \
             patch.object(recipes, '_fetch_json', return_value=([], page)) as fetch, \
             self.assertRaises(recipes.SnowLLMError):
            recipes.tree('model', 'main')
        self.assertEqual(fetch.call_count, 2)
        with patch.object(model_files, 'MAX_JSON_BYTES', 2), self.assertRaises(ValueError):
            model_files.read_json_stream(io.BytesIO(b'[0]'))

    def test_inspection_limits_runtime_requests(self):
        import io
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from snowllm_sandbox import inspection
        from snowllm_sandbox.common import SnowLLMError

        folder = self.base / 'metadata'
        folder.mkdir()
        endpoint = 'https://mirror.invalid/hf'
        manager = SimpleNamespace(storage={'hf_endpoint': endpoint}, config_path=folder / 'config.json',
                                  catalogue=folder / 'recipes.json')
        sha = b'c' * 40
        lookup = {'value': 'org/model'}
        def control(value):
            response = io.BytesIO(value)
            response.status = 202
            return response

        page = Mock(headers={})
        page.geturl.return_value = endpoint + '/api/models/org/model/tree/' + sha.decode()
        with patch.object(inspection, 'request') as request, patch.object(
                inspection.recipes, 'fetch_metadata', return_value=(b'opaque', page)) as fetch:
            request.side_effect = [control(b'https://other.invalid'), control(sha), control(b'other.json')]
            for calls in (1, 2):
                with self.assertRaises(ValueError):
                    inspection.inspect_repository(manager, None, lookup)
                self.assertEqual(fetch.call_count, calls)
                self.assertEqual(list(folder.iterdir()), [])
                fetch.reset_mock()
            for link in ('https://other.invalid/api/models/org/model/tree/next', '/other'):
                page.headers['link'] = f'<{link}>; rel="next"'
                request.side_effect = [control(sha)]
                with self.assertRaisesRegex(SnowLLMError, 'pagination'):
                    inspection.inspect_repository(manager, None, lookup)
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual(list(folder.iterdir()), [])
                fetch.reset_mock()

    def test_mirror_redirects(self):
        from unittest.mock import patch
        from snowllm_sandbox.hub import download, recipes

        requests = []
        class Mirror(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append((self.server, self.path, self.headers.get('Authorization')))
                if self.path == '/no-head' and self.command == 'HEAD':
                    self.send_error(405)
                    return
                if self.server is mirror and self.path != '/no-head':
                    self.send_response(302)
                    self.send_header('Location', storage_url + ('/pages/one' if self.path.startswith('/api/') else '/file'))
                    self.end_headers()
                    return
                self.send_response(200)
                if self.path == '/pages/one':
                    self.send_header('Link', '<two>; rel="next"')
                self.end_headers()
                self.wfile.write(json.dumps([self.path]).encode())

            do_HEAD = do_GET

        def serve():
            server = ThreadingHTTPServer(('127.0.0.1', 0), Mirror)
            self.addCleanup(server.server_close)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            return server, f'http://127.0.0.1:{server.server_port}'

        mirror, endpoint = serve()
        storage, storage_url = serve()
        with patch.dict(os.environ, HF_ENDPOINT=endpoint, HF_TOKEN='fixture', NO_PROXY='*'):
            self.assertEqual(recipes.tree('model', 'main'), ['/pages/one', '/pages/two'])
            for name in ('file', 'no-head'):
                url = endpoint + '/' + name
                source = download.Source(url, recipes.headers(url))
                with download._get(source, 0, 1, True, False) as response:
                    self.assertEqual(json.load(response), ['/' + name])
        self.assertEqual([path for server, path, _ in requests if server is storage],
                         ['/pages/one', '/pages/two', '/file'])
        for server, path, token in requests:
            self.assertEqual(token, 'Bearer fixture' if server is mirror else None, path)
        requests.clear()
        config = self.base / 'mirror.json'
        config.write_text(json.dumps({'hf_endpoint': endpoint}))
        with patch.dict(os.environ, HF_ENDPOINT='', SNOWLLM_CONFIG=str(config), HF_TOKEN='fixture', NO_PROXY='*'):
            self.assertEqual(recipes.tree('model', 'main'), ['/pages/one', '/pages/two'])
            self.assertTrue(all(token is None for _, _, token in requests))
            from snowllm_sandbox import settings
            values = settings.read_config()
            change = settings.configure_storage(values, config, None, dict(hf_token='hf_demo', hf_send_token=True))
            settings.save_settings(config, values, change)
            requests.clear()
            self.assertEqual(recipes.tree('model', 'main'), ['/pages/one', '/pages/two'])
            for server, path, token in requests:
                self.assertEqual(token, 'Bearer hf_demo' if server is mirror else None, path)

    def test_long_path_warning(self):
        from io import StringIO
        from unittest.mock import MagicMock, patch
        from snowllm_sandbox import runtime
        self.addCleanup(runtime.warn_long_paths.cache_clear)
        for platform, value, expected in [
            ('win32', (1, 4), 0), ('win32', (0, 4), 1), ('win32', (1, 1), 1),
            ('win32', FileNotFoundError(), 1), ('win32', PermissionError(), 0), ('linux', (0, 4), 0),
        ]:
            with self.subTest(platform=platform, value=value):
                runtime.warn_long_paths.cache_clear()
                registry = MagicMock(REG_DWORD=4)
                registry.QueryValueEx.side_effect = [value]
                with patch.dict(sys.modules, winreg=registry), patch.object(sys, 'platform', platform), \
                        patch.object(sys, 'stderr', new_callable=StringIO) as stderr:
                    runtime.warn_long_paths()
                    runtime.warn_long_paths()
                self.assertEqual(registry.OpenKey.call_count, int(platform == 'win32'))
                self.assertEqual(stderr.getvalue().count('#long-paths'), expected)

    def test_launcher_status(self):
        env = dict(self.env, SNOWLLM_SANDBOX_HOME=str(self.base / 'no-runtime'))
        help_text = self.cli('--help', env=env)
        self.assertIn('snowllm-sandbox install | upgrade | uninstall', help_text)
        self.assertNotIn('not installed', help_text)
        result = self.cli(env=env)
        self.assertTrue(result.startswith(help_text))
        self.assertIn('Runtime is not installed. Run snowllm-sandbox install', result)
        self.assertFalse(Path(env['SNOWLLM_SANDBOX_HOME']).exists())
        external = dict(env, SNOWLLM_RUNTIME=str(self.base / 'missing'))
        self.assertIn('Check SNOWLLM_RUNTIME', self.cli(env=external))

    def test_gpu_targets(self):
        from snowllm_sandbox import gpu
        nodes = self.base / 'nodes'
        for index, (device, version, target) in enumerate([
            ('15bf', 110003, 'gfx1103'), ('150E', 110500, 'gfx1150'), ('1586', 110501, 'gfx1151'),
            ('1114', 110502, 'gfx1152'), ('1902', 110503, 'gfx1153'),
        ]):
            pci = rf'PCI\VEN_1002&DEV_{device}&SUBSYS_00000000&REV_00\0'
            self.assertEqual(gpu.windows_targets([pci, pci.lower()]), {target})
            self.assertFalse(gpu.windows_targets([pci.replace('1002', '8086')]))
            folder = nodes / str(index)
            folder.mkdir(parents=True)
            props = folder / 'properties'
            props.write_text(f'cpu_cores_count 0\ngfx_target_version {version}\n')
            self.assertEqual(gpu.linux_targets(nodes), {target})
            props.write_text('gfx_target_version 0\n')
        self.assertFalse(gpu.linux_targets(nodes))

    def test_target_selection(self):
        from unittest.mock import patch
        from snowllm_sandbox import gpu, runtime
        with patch.object(sys, 'platform', 'win32'), patch.object(gpu, 'windows_devices') as devices:
            devices.return_value = []
            with self.assertRaisesRegex(RuntimeError, 'install --target'):
                gpu.detect_target('snowllm-sandbox install')
            devices.return_value = [r'PCI\VEN_1002&DEV_1900&REV_01']
            self.assertEqual(gpu.detect_target('install'), 'gfx1103')
            devices.return_value.append(r'PCI\VEN_1002&DEV_1586&REV_00')
            with self.assertRaisesRegex(RuntimeError, 'gfx1103, gfx1151.*upgrade --target'):
                gpu.detect_target('snowllm-sandbox upgrade')
        with patch.dict(os.environ, self.env, clear=True), patch.object(runtime, 'provision') as provision, \
             patch.object(runtime.releases, 'latest', return_value='0.9.1') as latest, \
             patch.object(runtime, 'detect_target', return_value='gfx1150') as detect:
            runtime.install([])
            self.assertEqual(provision.call_args.args[2], 'gfx1150')
            runtime.install([], 'upgrade')
            self.assertEqual(provision.call_args.args[2], 'gfx1150')
            runtime.install(['--target', 'gfx1152'])
            self.assertEqual(provision.call_args.args[2], 'gfx1152')
            runtime.install(['--wheelhouse', 'wheels', '--runtime-version', '0.4.7'])
            self.assertEqual(latest.call_count, 3)
            self.assertEqual(detect.call_count, 2)

    @unittest.skipUnless(os.name == 'nt' or shutil.which('bwrap'), 'requires Bubblewrap or Windows')
    def test_update_notices(self):
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        from snowllm_sandbox import releases
        index = {str(releases.SANDBOX_ABI): {'stable': ['0.4.9'], 'dev': ['0.4.10.dev1']},
                 '999': {'stable': ['9.0.0']}}
        files = {v: [dict(filename=f'snowllm_sandbox-{v}-py3-none-any.whl', yanked=v == '0.1.2')]
                 for v in ['0.1.1', '0.1.2', '0.1.3.dev1', 'bad version']}
        def fetch(url, headers, **kwargs):
            self.assertEqual(headers, {})
            return io.BytesIO(json.dumps({releases.INDEX: index, releases.PYPI: {'releases': files}}[url]).encode())
        with patch.dict(os.environ, self.env, clear=True), patch.object(releases, '__version__', '0.1.0'), \
                patch.object(releases, 'open_http', fetch):
            manager = SimpleNamespace(update=None)
            releases.check_updates(manager, '0.4.8', Path('test dir'))
            runtime, launcher = manager.update['releases']
            self.assertEqual(runtime['version'], '0.4.9')
            self.assertIn('upgrade --runtime-dir', runtime['command'])
            self.assertEqual(launcher['version'], '0.1.1')
            self.assertIn('snowllm-sandbox==0.1.1', launcher['command'])
            manager.update = None
            index.clear()
            releases.check_updates(manager, '0.4.8', None)
            self.assertEqual(manager.update['releases'], [launcher])
            manager.update = None
            os.environ['SNOWLLM_RUNTIME'] = 'external'
            files.clear()
            releases.check_updates(manager, '0.4.8', None)
            self.assertIsNone(manager.update)

    def test_runtime_index(self):
        from unittest.mock import patch
        from snowllm_sandbox import releases
        abi = str(releases.SANDBOX_ABI)
        table = {abi: {'stable': ['0.4.10.post1', '0.4.9', '0.4.10.post2', '0.4.10'],
                       'dev': ['0.4.11.dev9', '0.4.11.dev10']},
                 '999': {'stable': ['9.0.0']}}
        self.assertEqual(releases.select(json.dumps(table), False), '0.4.10.post2')
        self.assertEqual(releases.select(json.dumps(table), True), '0.4.11.dev10')
        table[abi]['stable'] = ['0.4.11']
        self.assertEqual(releases.select(json.dumps(table), True), '0.4.11')
        for index in ({}, [], {abi: '0.4.7'}, {abi: {'stable': '0.4.7'}},
                      {abi: {'stable': ['0.4.7.dev1']}}, {abi: {'dev': ['0.4.7']}},
                      {abi: {'stable': [True]}}, {abi: {'stable': ['../bad']}}):
            with self.assertRaises(ValueError):
                releases.select(json.dumps(index), True)
        with patch.object(releases, '__version__', '0.1.0'), self.assertRaisesRegex(ValueError, '--pre'):
            releases.select(json.dumps({abi: {'dev': ['0.4.8.dev1']}}), False)
        with patch.object(releases, '__version__', '0.1.0.dev3'):
            self.assertEqual(releases.select(json.dumps({abi: {'dev': ['0.4.8.dev1']}}), False), '0.4.8.dev1')

    @unittest.skipUnless(os.name == 'nt' or shutil.which('bwrap'), 'requires Bubblewrap or Windows')
    def test_index_install(self):
        import io
        from unittest.mock import patch
        from snowllm_sandbox import releases, runtime
        from snowllm_sandbox.managed import active_version
        base = self.base / 'index-install'
        options = ['--target', 'gfx1103', '--runtime-dir', str(base)]
        group = {'stable': ['0.4.9', '0.4.10'], 'dev': ['0.4.11.dev1']}
        data = json.dumps({str(releases.SANDBOX_ABI): group, '999': {'stable': ['9.0.0']}}).encode()

        def download(root, directory, cache, target, version, check):
            fixture(directory, version=version, abi=999 if version == '0.4.12' else None)
            return directory

        with patch.dict(os.environ, self.env, clear=True), patch.object(runtime, 'download', download), \
             patch.object(releases, 'open_http', side_effect=lambda *a, **kw: io.BytesIO(data)) as fetch:
            runtime.install(options)
            self.assertEqual(active_version(base), '0.4.10')
            runtime.install([*options, '--pre'], 'upgrade')
            self.assertEqual(active_version(base), '0.4.11.dev1')
            self.assertEqual(self.cli('--runtime-dir', base, '--', '--version').strip(), 'snowllm 0.4.11.dev1')
            self.assertEqual(self.cli('--runtime-dir', base, '--runtime-version', '0.4.10', '--', '--version').strip(),
                             'snowllm 0.4.10')
            self.assertEqual(active_version(base), '0.4.11.dev1')
            with self.assertRaisesRegex(RuntimeError, 'downgrade'):
                runtime.install(options, 'upgrade')
            self.assertEqual(fetch.call_count, 3)
            fetch.side_effect = AssertionError('unexpected network request')
            with self.assertRaisesRegex(RuntimeError, 'Sandbox ABI 999'):
                runtime.install([*options, '--runtime-version', '0.4.12'])
            self.assertFalse((base / '0.4.12').exists())
            self.assertEqual(active_version(base), '0.4.11.dev1')
            runtime.install([*options, '--runtime-version', '0.4.10'])
            self.assertEqual(active_version(base), '0.4.10')
            runtime.uninstall(['--runtime-dir', str(base), '--runtime-version', '0.4.11.dev1', '--yes'])
            self.assertFalse((base / '0.4.11.dev1').exists())
            self.assertEqual(active_version(base), '0.4.10')
            (base / '.runtimes/active').write_text('../bad')
            with self.assertRaisesRegex(RuntimeError, 'Invalid active'):
                active_version(base)

    def test_uninstall(self):
        from unittest.mock import patch
        from snowllm_sandbox.managed import Environment, active_version
        base = self.base / 'remove runtime'
        base.mkdir()
        old, current = (Environment(base, version) for version in ('0.4.9', '0.4.10'))
        env = dict(self.env, SNOWLLM_SANDBOX_HOME=str(base))
        for item in old, current:
            with item.install('gfx1103', None):
                (item.root / 'wheel').touch()
        for name in ('pip-cache', 'webui', 'models'):
            (base / name).mkdir()
            (base / name / 'keep').touch()
        env['SNOWLLM_MODELS'] = str(base / 'models')
        self.cli('uninstall', '--help', env=env)
        with patch.object(sys, 'stdin') as stdin:
            stdin.readline.return_value = '\n'
            current.uninstall()
        result = subprocess.run([self.exe, 'uninstall'], env=env, input='yes\n', capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('--yes', result.stderr)
        self.cli('uninstall', '-y', code=2, env=dict(env, SNOWLLM_RUNTIME=str(current.root)))
        self.cli('uninstall', '-y', code=1, env=dict(env, SNOWLLM_MODELS=str(current.root / 'models')))
        self.cli('uninstall', '--runtime-version', '../webui', '--yes', code=2, env=env)
        with current.using():
            self.cli('uninstall', '--yes', code=1, env=env)
            self.cli('uninstall', '--runtime-dir', base, '--runtime-version', old.version, '-y')
        self.assertFalse(old.root.exists() or old.record.exists())
        self.assertEqual(active_version(base), current.version)
        self.assertTrue((current.root / 'wheel').is_file())
        self.cli('uninstall', '--yes', env=env)
        self.assertFalse(current.root.exists() or current.record.exists())
        self.assertIsNone(active_version(base))
        self.assertIn('No active Runtime', self.cli('uninstall', '--yes', env=env))
        for name in ('pip-cache', 'webui', 'models'):
            self.assertTrue((base / name / 'keep').is_file())

    def test_uninstall_refuses_unmanaged_and_linked_paths(self):
        from snowllm_sandbox.managed import Environment
        base = self.base / 'uninstall-unmanaged'
        item = Environment(base, '1.2.3')
        item.state.mkdir(parents=True)
        item.root.mkdir()
        (item.root / 'keep').touch()
        with self.assertRaisesRegex(RuntimeError, 'unmanaged'):
            item.uninstall(yes=True)
        self.assertTrue((item.root / 'keep').exists())
        item.root.rename(item.backup)
        with self.assertRaisesRegex(RuntimeError, 'Backup'):
            item.uninstall(yes=True)
        target = item.root.with_name('saved')
        item.backup.rename(target)
        try:
            item.root.symlink_to(target, target_is_directory=True)
        except OSError:
            return
        with self.assertRaisesRegex(RuntimeError, 'linked'):
            item.uninstall(yes=True)
        self.assertTrue((target / 'keep').exists())

    def test_runtime_prompt(self):
        from contextlib import ExitStack
        from unittest.mock import Mock, patch
        from snowllm_sandbox import runtime
        base = self.base / 'prompt state'
        selection = runtime.options().parse_args(['--runtime-version', '0.4.7', '--runtime-dir', str(base)])
        check = Mock()
        with ExitStack() as leases, patch.object(runtime, 'detect_target', return_value='gfx1103') as detect, \
             patch.object(runtime, 'provision') as install, \
             patch.object(sys, 'stdin') as stdin, patch.object(sys, 'stderr') as stderr:
            stdin.isatty.return_value = stderr.isatty.return_value = True
            for answer in ('\n', 'no\n', ''):
                stdin.readline.return_value = answer
                with self.assertRaisesRegex(RuntimeError, 'snowllm-sandbox install'):
                    runtime.ensure(check, selection, leases)
            install.assert_not_called()
            self.assertFalse(base.exists())
            stdin.readline.return_value = 'y\n'
            base.mkdir()
            (base / 'active').write_text('0.4.7-abcdef')
            (base / '0.4.7-abcdef').mkdir()
            env = runtime.Environment(base, '0.4.7')

            def create(*args, **kwargs):
                with env.install('gfx1103', None, **kwargs):
                    pass

            install.side_effect = create
            with patch.object(runtime, 'installed_version', return_value='0.4.7') as probe:
                self.assertEqual(runtime.ensure(check, selection, leases), env.root)
                probe.assert_called_once_with(env.root, check)
                install.assert_called_once_with(base, '0.4.7', 'gfx1103', check, activate=False)
                detect.reset_mock()
                self.assertEqual(runtime.ensure(check, selection, leases), env.root)
                detect.assert_not_called()
            with patch.object(runtime, 'installed_version', return_value='0.4.6'):
                with self.assertRaisesRegex(RuntimeError, '0.4.6.*--force'):
                    runtime.ensure(check, selection, leases)
            self.assertEqual(install.call_count, 1)
            self.assertEqual((base / 'active').read_text(), '0.4.7-abcdef')

    def test_runtime_selection(self):
        from unittest.mock import patch
        from snowllm_sandbox import runtime
        base = self.base / 'empty runtime'
        args = ['--runtime-dir', str(base), '--runtime-version', '0.4.7']
        for command in (['webui', *args], ['model', *args], [*args, '--', '--help']):
            result = subprocess.run([self.exe, *command], cwd=self.base, env=self.env, input='yes\n',
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn('snowllm-sandbox install --runtime-version 0.4.7', result.stderr)
            self.assertIn(str(base), result.stderr)
            self.assertFalse(base.exists())
        for invalid in ('../other', '0.4.7.*', '0.4.7;extra', 'latest', '0.4.8.dev1\n'):
            self.cli('install', '--runtime-version', invalid, code=2)

    @unittest.skipUnless(sys.platform == 'win32', 'requires Windows')
    def test_windows_runtime_permissions(self):
        from contextlib import ExitStack, redirect_stderr
        import io
        from unittest.mock import patch
        from snowllm_sandbox import windows

        base = self.base / 'permission test'
        python, root, models, recipes = [base / name for name in ('python', 'runtime', 'models', 'recipes')]
        for path in (python, root, models, recipes):
            path.mkdir(parents=True)
            (path / 'file').touch()

        def launch(first):
            output = io.StringIO()
            with ExitStack() as stack, patch.object(sys, 'base_prefix', str(python)), redirect_stderr(output):
                _, sid = windows.create_profile(stack)
                principal = windows.sid_text(sid)
                grants = windows.grant_access(stack, stack, principal, root, [models], recipes / 'file',
                                              None, lambda path: None, {})
                self.assertEqual(output.getvalue().count('first launch'), int(first))
                key = principal[1:].encode()
                for path in (models, recipes):
                    self.assertIn(key + b':(CI)(X)', windows.icacls(path))
                    lines = windows.icacls(path / 'file').splitlines()
                    self.assertEqual([line.split(key)[1] for line in lines if key in line], [b':(I)(R)'])
                runtime, interpreter = map(windows.sid_text, grants)
            for path in (models, recipes):
                self.assertNotIn(key, windows.icacls(path / 'file'))
            for path, principal in ((root, runtime), (python, interpreter)):
                self.assertIn(principal[1:].encode() + b':(I)(RX)', windows.icacls(path / 'file'))
            return runtime

        original = launch(True)
        self.assertEqual(launch(False), original)
        windows.icacls(root, '/remove:g', original)
        self.assertEqual(launch(True), original)
        root.rename(base / 'backup')
        root.mkdir()
        (root / 'file').touch()
        self.assertNotEqual(launch(True), original)

    def test_windows_offline_bootstrap(self):
        from unittest.mock import patch
        from snowllm_sandbox import runtime
        root = self.base / 'new runtime'
        check = runtime.access_check({})
        with patch.object(sys, 'platform', 'win32'), patch.object(runtime, 'run', return_value=0) as run:
            runtime.create_environment(root, check)
        create, install = run.call_args_list
        self.assertIn('--without-pip', create.args[1])
        self.assertIn('--no-index', install.args[1][-1])
        for call, bootstrap in [(create, True), (install, False)]:
            self.assertEqual(call.args[0], root)
            self.assertIs(call.kwargs['check_access'], check)
            self.assertEqual(call.kwargs['install'], runtime.Install(write=(root,), bootstrap=bootstrap))

    @unittest.skipUnless(sys.platform == 'win32', 'requires Windows')
    def test_windows_pip_download(self):
        from snowllm_sandbox import gpu, runtime
        self.assertIsInstance(gpu.windows_targets(gpu.windows_devices()), set)
        output = self.base / 'download stage' / 'sources'
        output.mkdir(parents=True)
        fixture(output)
        wheel, = output.glob('*.whl')
        dest = output / 'deps'
        args = ['-m', 'pip', '--isolated', '--disable-pip-version-check', 'download', '--no-index',
                '--no-cache-dir', '--no-deps', '--dest', str(dest), str(wheel)]
        runtime.stage(self.base / 'launcher', args, runtime.Install(write=(output,), online=True),
                      runtime.access_check({}), 'Local wheel download')
        self.assertEqual((dest / wheel.name).read_bytes(), wheel.read_bytes())

    def test_install_failure(self):
        from unittest.mock import patch
        from snowllm_sandbox import runtime
        with patch.object(runtime, 'run', side_effect=[7, OSError('access denied')]):
            for reason in ('exit code 7', 'access denied'):
                with self.assertRaisesRegex(RuntimeError, f'ROCm source download.*{reason}'):
                    runtime.stage(self.base, [], runtime.Install(online=True), None, 'ROCm source download')

    def test_runtime_interruption(self):
        from snowllm_sandbox.managed import Environment
        script = """
import os, sys
from pathlib import Path
from snowllm_sandbox.managed import Environment
env = Environment(Path(sys.argv[1]), '0.4.7')
with env.install('gfx1151', None, force=True):
    (env.root / 'partial').touch()
    os._exit(23)
"""
        python = self.exe.parent / ('python.exe' if os.name == 'nt' else 'python')
        for previous in (False, True):
            base = self.base / f'interrupted-{previous}'
            base.mkdir()
            env = Environment(base, '0.4.7')
            if previous:
                with env.install('gfx1103', None):
                    (env.root / 'original').touch()
            result = subprocess.run([python, '-I', '-c', script, base], timeout=15)
            self.assertEqual(result.returncode, 23)
            for action in (env.using(), env.install(None, None), env.install(None, None, force=True)):
                with self.assertRaisesRegex(RuntimeError, 'Incomplete|Backup') as error:
                    with action:
                        self.fail('accepted an interrupted installation')
                self.assertIn('0.4.7.partial', str(error.exception))
                self.assertEqual('0.4.7.bak' in str(error.exception), previous)
            self.assertTrue((env.root / 'partial').exists())
            self.assertEqual((env.backup / 'original').exists(), previous)

    def test_force_cancel(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from snowllm_sandbox.managed import Environment
        base = self.base / "user's runtime"
        base.mkdir()
        env = Environment(base, '0.4.7')
        with env.install('gfx1103', None):
            (env.root / 'original').touch()
        with redirect_stderr(StringIO()) as log, self.assertRaises(KeyboardInterrupt):
            with env.install('gfx1103', None, force=True):
                (env.root / 'partial').touch()
                raise KeyboardInterrupt
        self.assertIn('Rename-Item' if os.name == 'nt' else 'mv ', log.getvalue())
        self.assertIn('0.4.7.partial', log.getvalue())
        self.assertIn('0.4.7.bak', log.getvalue())
        self.assertTrue((env.root / 'partial').is_file())
        self.assertTrue((env.backup / 'original').is_file())

    def test_rollback_failure(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from snowllm_sandbox.managed import Environment
        base = self.base / 'rollback'
        base.mkdir()
        env = Environment(base, '0.4.7')
        with env.install(None, None):
            (env.root / 'original').touch()
        with patch.object(shutil, 'rmtree', side_effect=PermissionError('busy')), redirect_stderr(StringIO()) as log:
            with self.assertRaisesRegex(RuntimeError, 'install failed'):
                with env.install(None, None, force=True):
                    raise RuntimeError('install failed')
        self.assertIn('Rollback failed: busy', log.getvalue())
        self.assertIn('0.4.7.bak', log.getvalue())
        self.assertTrue((env.backup / 'original').is_file())

    def test_lock_io_error(self):
        from unittest.mock import patch
        from snowllm_sandbox import managed
        with patch.object(managed, 'locked', side_effect=OSError('storage error')):
            with self.assertRaisesRegex(OSError, 'storage error'):
                with managed._lock(self.base / 'io-error.lock', True):
                    self.fail('lock failed')

    def test_runtime_lock(self):
        from snowllm_sandbox.managed import Environment
        base = self.base / 'runtime-lock'
        base.mkdir()
        env = Environment(base, '0.4.7')
        with env.install('gfx1103', None):
            (env.root / 'original').touch()
        with env.using():
            with env.install('gfx1103', None) as fresh:
                self.assertFalse(fresh)
            with self.assertRaisesRegex(RuntimeError, 'in use'):
                with env.install('gfx1103', None, force=True):
                    self.fail('replaced a running Runtime')
            with Environment(base, '0.4.8.dev5').install('gfx1103', None):
                pass
        with env.install('gfx1151', None, force=True):
            self.assertTrue((env.backup / 'original').exists())
        self.assertEqual(env.read()['target'], 'gfx1151')
        self.assertFalse(env.backup.exists())
        self.assertFalse((base / 'active').exists())
        data = dict(env.read(), version=env.version, phase='ready')
        env.record.write_text(json.dumps(data))
        self.assertEqual(env.read()['target'], 'gfx1151')
        for invalid in (dict(data, phase='installing'), {'target': 'gfx1151'}):
            env.record.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(RuntimeError, 'Invalid Runtime metadata'):
                env.read()

    def test_unmanaged_directories(self):
        from snowllm_sandbox.managed import Environment
        base = self.base / 'unmanaged'
        base.mkdir()
        for index in range(2):
            env = Environment(base, f'0.4.{index}')
            path = (env.root, env.backup)[index]
            path.mkdir()
            (path / 'keep').touch()
            with self.assertRaisesRegex(RuntimeError, 'unmanaged|Backup'):
                with env.install(None, None, force=True):
                    self.fail('overwrote unrelated files')
            self.assertTrue((path / 'keep').exists())

    def test_runtime_commit_failure(self):
        from unittest.mock import patch
        from snowllm_sandbox import managed
        base = self.base / 'failed commit'
        base.mkdir()
        env = managed.Environment(base, '0.4.7')
        with env.install('gfx1103', None):
            (env.root / 'original').touch()
        with patch.object(managed, 'atomic_write', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                with env.install('gfx1151', None, force=True):
                    pass
        self.assertTrue((env.root / 'original').is_file())
        self.assertEqual(env.read()['target'], 'gfx1103')

    def test_mixed_target_wheelhouse(self):
        from unittest.mock import patch
        from snowllm_sandbox import runtime
        wheels = self.base / 'mixed wheels'
        wheels.mkdir()
        for target in ('gfx1103', 'gfx1151'):
            (wheels / f'rocm_sdk_device_{target}-7.14.0-py3-none-any.whl').touch()
        with patch.object(runtime, 'create_environment', side_effect=AssertionError('unexpected install')):
            with self.assertRaisesRegex(ValueError, 'single matching GPU'):
                runtime.provision(self.base / 'mixed state', '0.4.7', 'gfx1103', runtime.access_check({}), wheels)

    def test_install_stages(self):
        from unittest.mock import patch
        from snowllm_sandbox import runtime
        base = self.base / 'download'
        wheels, cache = base / 'wheels', base / 'pip-cache'
        wheels.mkdir(parents=True)
        config = base / 'pip.conf'
        config.write_text('[global]\ntimeout = 40\n')
        def simulate(root, args, *, install, check_access):
            if install.target:
                (install.write[0] / 'rocm-7.14.0-py3-none-any.whl').touch()
            elif 'download' in args:
                dest = Path(args[args.index('--dest') + 1])
                self.assertIn(dest.parent, install.write)
                dest.mkdir(exist_ok=True)
                if install.read:
                    shutil.copyfile(args[args.index(runtime.AMD) + 1], dest / 'rocm-7.14.0-py3-none-any.whl')
            return 0

        with patch.dict(os.environ, PIP_CONFIG_FILE=str(config)), patch.object(runtime, 'run', side_effect=simulate) as run:
            files = runtime.download(base / 'root', wheels, cache, 'gfx1150', '0.4.7', runtime.access_check({}))
        self.assertEqual(files, wheels / 'files')
        calls = [(call.args[1], call.kwargs['install']) for call in run.call_args_list]
        self.assertEqual(len(calls), 5)
        for args, permissions in calls:
            if 'download' in args:
                self.assertTrue(permissions.online)
                self.assertIn('--only-binary=:all:', args)
                self.assertEqual(args[args.index('--cache-dir') + 1], str(cache))
                self.assertIn(cache, permissions.write)
        build, access = calls[2]
        if sys.platform == 'win32':
            self.assertIn(runtime.ROCM_SHA256, build)
            self.assertIn(str(base / 'sources' / 'deps'), build)
        else:
            self.assertIn('wheel', build)
            self.assertIn('--no-index', build)
        self.assertFalse(access.online)
        self.assertEqual(access.target, 'gfx1150')
        self.assertEqual(access.write, (base / 'built',))
        self.assertEqual(calls[-2][1].read, access.write)
        self.assertTrue(all(access.config is None for _, access in calls[:-1]))
        self.assertEqual(calls[-1][1].config, config)
        self.assertIn('torch[device-gfx1150]==2.12.0+rocm7.14.0', calls[-2][0])
        self.assertIn(runtime.AMD, calls[-2][0])
        self.assertEqual(calls[-1][0][-1], 'snowllm==0.4.7')

    @unittest.skipUnless(sys.platform == 'linux' and shutil.which('bwrap'), 'requires Bubblewrap')
    def test_install_isolation(self):
        from snowllm_sandbox import runtime
        base = self.base / 'install stages'
        root, output, cache = base / 'clean', base / 'output', base / 'pip-cache'
        for folder in (root, output, cache):
            folder.mkdir(parents=True)
        config = base / 'pip.conf'
        config.write_text('[global]\ntimeout = 47\n')
        check = runtime.access_check({})
        runtime.stage(root, ['-S', '-m', 'venv', str(root)], runtime.Install(write=(root,), bootstrap=True),
                      check, 'Test bootstrap')
        online = runtime.Install(write=(output, cache), online=True, config=config)
        runtime.stage(root, ['-c', """
import os, subprocess, sys
from pathlib import Path
config = Path(os.environ['PIP_CONFIG_FILE'])
assert 'timeout = 47' in config.read_text()
settings = subprocess.check_output([sys.executable, '-I', '-m', 'pip', '--isolated', 'config', 'list'])
assert b"global.timeout='47'" in settings
try:
    config.write_text('changed')
except OSError:
    pass
else:
    raise AssertionError('writable pip configuration')
Path(sys.argv[1], 'entry').touch()
""", str(cache)], online, check, 'Test download')
        self.assertTrue((cache / 'entry').exists())
        self.assertIn('timeout = 47', config.read_text())
        offline = runtime.Install(write=(output,))
        runtime.stage(root, ['-c', """
import os, socket, sys
from pathlib import Path
assert [name for _, name in socket.if_nameindex()] == ['lo']
assert os.environ['PIP_CONFIG_FILE'] == os.devnull
assert not any(Path(name).exists() for name in sys.argv[1:])
assert not Path('/tmp/pip.conf').exists()
assert not Path('/dev/kfd').exists()
try:
    Path(sys.prefix, 'write').touch()
except OSError:
    pass
else:
    raise AssertionError('writable installer environment')
""", str(cache), str(config)], offline, check, 'Test offline build')

    def test_guest_args(self):
        from snowllm_sandbox.cli import guest_args, parse_launch
        direct = ['model', '--port=9090', '--', '--flag']
        _, opts, forwarded = parse_launch(direct)
        self.assertEqual(guest_args(direct, forwarded, opts, (9090, 8001), None), direct)
        rewritten = guest_args(direct, forwarded, opts, (50001, 50002), 'guest.key')
        self.assertEqual(rewritten, ['model', '--api-key-file', 'guest.key', '--port', '50001', '--', '--flag'])
        webui = ['webui', '--host', '0.0.0.0', '--port', '9000', '--admin-host=::1', '--admin-port=9001']
        _, opts, forwarded = parse_launch(webui)
        args = guest_args(webui, forwarded, opts, (50003, 50004), None)
        self.assertEqual(args[-8:], ['--host', '127.0.0.1', '--port', '50003',
                                     '--admin-host', '127.0.0.1', '--admin-port', '50004'])

    def test_inventory_scans_once_per_request(self):
        from unittest.mock import patch
        from snowllm_sandbox.hub import recipes
        from snowllm_sandbox.management import Management
        folder = self.base / 'inventory'
        model = folder / 'shared'
        model.mkdir(parents=True)
        source = folder / 'source.json'
        source.write_text(json.dumps({'recipes': [dict(id=name, dir='shared', repo='example/model')
                                                  for name in ('one', 'two')]}))
        manager = Management([folder], folder, folder / 'guest/recipes.json', str(source))
        with patch.object(recipes, '_bundled_entries', side_effect=AssertionError('bundle reloaded')), \
             patch.object(recipes, 'directory_files', wraps=recipes.directory_files) as scan:
            self.assertFalse(any(r['loadable'] for r in manager.inventory(False, False)['recipes']))
            scan.assert_called_once_with(model)
            (model / 'model.gguf').touch()
            self.assertTrue(all(r['loadable'] for r in manager.inventory(False, False)['recipes']))
            self.assertEqual(scan.call_count, 2)

    def test_remote_admin_auth(self):
        from contextlib import ExitStack, redirect_stderr
        from io import StringIO
        from snowllm_sandbox.cli import listener
        from snowllm_sandbox.router import Admin
        for host, key in [('0.0.0.0', None), ('0.0.0.0', 'admin'), ('127.0.0.1', None)]:
            with self.subTest(host=host, key=key), ExitStack() as stack, redirect_stderr(StringIO()) as log:
                server = listener(stack, ThreadingHTTPServer, Admin, host, 0, key)
                self.assertEqual(server.server_address[0], host)
                if host == '0.0.0.0' and not key:
                    self.assertIn('without authentication', log.getvalue())
                    self.assertIn('--enable-webui-auth', log.getvalue())
                else:
                    self.assertEqual(log.getvalue(), '')

    def test_private_paths(self):
        from snowllm_sandbox import runtime
        from unittest.mock import patch
        base = self.base / 'private'
        base.mkdir()
        config = base / 'config.json'
        explicit = base / 'cli/admin.key'
        with patch.dict(os.environ, dict(SNOWLLM_CONFIG=str(config), HF_HOME=str(base / 'hf'))):
            check = runtime.access_check({'admin_api_key_file': 'configured/admin.key'},
                                         explicit, str(base / 'source/book.json'))
            for directory, label in [('keys', 'management key'), ('configured', 'management key'),
                                     ('cli', 'management key'), ('hf', 'Hugging Face'),
                                     ('source', 'host catalogue')]:
                with self.assertRaisesRegex(ValueError, label):
                    check(base / directory)
            check(base / 'cli-other')
            check(base / 'guest')
            if os.name != 'nt':
                (base / 'real').mkdir()
                (base / 'alias').symlink_to(base / 'real', target_is_directory=True)
                with self.assertRaisesRegex(ValueError, 'management key'):
                    runtime.access_check({}, base / 'alias/key')(base / 'real')
                (base / 'private.key').touch()
                (base / 'real/duplicate').hardlink_to(base / 'private.key')
                with self.assertRaisesRegex(ValueError, 'hard-linked management key'):
                    runtime.access_check({}, base / 'private.key')
            with patch.dict(os.environ, dict(SNOWLLM_CONFIG=str(base / 'host/config.json'))):
                with self.assertRaisesRegex(ValueError, 'host configuration'):
                    runtime.access_check({})(base / 'host/config.json')

    def test_refuse_shared_key_before_generation(self):
        from unittest.mock import patch
        from snowllm_sandbox import cli, runtime
        base = self.base / 'key-check'
        key = base / 'secondary/admin.key'
        with patch.dict(os.environ, self.env), patch.object(runtime, 'ensure', return_value=base / 'runtime'), \
             patch.object(runtime, 'launch', side_effect=AssertionError('unexpected launch')):
            with self.assertRaisesRegex(ValueError, 'management key'):
                cli.serve(['webui', '--enable-auth', '--admin-api-key-file', str(key),
                           '--models-dirs', str(base / 'primary'), str(key.parent)])
            self.assertFalse(key.exists())
            with self.assertRaisesRegex(ValueError, 'management key'):
                cli.serve(['webui', '--admin-api-key-file', str(base / 'runtime/admin.key')])
            with patch.dict(os.environ, HF_HOME=str(base / 'models/hf'),
                            SNOWLLM_MODEL_DIRS=json.dumps([str(base / 'models')])):
                with self.assertRaisesRegex(ValueError, 'Hugging Face'):
                    cli.serve(['--', 'future-command'])

    def test_runtime_state_separation(self):
        from snowllm_sandbox import runtime
        base = self.base / 'persistent'
        state, root = base / 'webui', base / 'venv'
        check = runtime.access_check({})
        with self.assertRaisesRegex(ValueError, 'management key'):
            runtime.state_directory(base, root, [], runtime.access_check({}, state / 'admin.key'))
        for path in (base, state, state / 'models'):
            with self.assertRaisesRegex(ValueError, 'separate'):
                runtime.state_directory(base, root, [path], check)
        self.assertFalse(state.exists())
        self.assertEqual(runtime.state_directory(base, root, [], check), state)
        if os.name != 'nt':
            linked = base / 'linked'
            linked.mkdir()
            (linked / 'webui').symlink_to(state, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'link'):
                runtime.state_directory(linked, root, [], check)

    @unittest.skipUnless(sys.platform == 'linux' or os.name == 'nt', 'requires sandbox backend')
    def test_pipe_write_timeout(self):
        from unittest.mock import patch
        from snowllm_sandbox import bridge, runtime
        backend = 'windows' if os.name == 'nt' else 'linux'

        def paused(*args):
            return subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(10)'],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        with patch(f'snowllm_sandbox.{backend}.spawn', paused), patch.object(bridge, '_WRITE_TIMEOUT', .2), \
             runtime.launch(self.base, [], pipes=True, check_access=runtime.access_check({})) as process:
            stopped = threading.Event()
            sender = bridge.Bridge(process.stdout, process.stdin, on_timeout=stopped.set)
            relay, peer = socket.socketpair()
            with peer:
                peer.settimeout(2)
                sender.channels[1] = relay

                def fill():
                    try:
                        while True:
                            sender.send(1, b'a' * 65536)
                    except OSError:
                        pass

                threads = [bridge.background(fill) for _ in range(2)]
                self.assertTrue(stopped.wait(3))
                self.assertTrue(sender.timed_out)
                self.assertEqual(peer.recv(1), b'')
                with self.assertRaises(BrokenPipeError):
                    sender.connect(1)
                for thread in threads:
                    thread.join(1)
                    self.assertFalse(thread.is_alive())
        self.assertIsNotNone(process.poll())

    def test_slow_bridge_channel(self):
        import io
        from snowllm_sandbox.bridge import Bridge
        frames = io.BytesIO()
        sender = Bridge(None, frames)
        self.addCleanup(sender.shutdown)
        for _ in range(32):
            sender.send(1, b'a' * 65536)
        sender.send(2, b'status')
        frames.seek(0)
        bridge = Bridge(frames, io.BytesIO())
        slow, blocked = socket.socketpair()
        fast, client = socket.socketpair()
        with blocked, client:
            slow.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            slow.settimeout(.1)
            bridge.channels.update({1: slow, 2: fast})
            bridge.read()
            self.assertEqual(client.recv(16), b'status')

    def test_admin_ready(self):
        from unittest.mock import Mock, patch
        from snowllm_sandbox import cli, management
        process = Mock()
        process.poll.return_value = None
        bridge = Mock(timed_out=False)
        with patch.object(management, 'request') as get, patch.object(cli.time, 'sleep') as sleep:
            reply = get.return_value.__enter__.return_value
            for status in (401, 500):
                reply.status = status
                with self.assertRaisesRegex(RuntimeError, f'HTTP {status}'):
                    cli.wait_for_admin(process, bridge)
            sleep.assert_not_called()
            reply.status = 200
            reply.read.return_value = b'{}'
            with self.assertRaisesRegex(RuntimeError, 'Invalid Runtime'):
                cli.wait_for_admin(process, bridge)
            reply.read.return_value = b'{"load_defaults": {"size": 7}}'
            get.side_effect = [ConnectionRefusedError(), TimeoutError(), get.return_value]
            self.assertEqual(cli.wait_for_admin(process, bridge), {'size': 7})
            self.assertEqual(sleep.call_count, 2)
            self.assertTrue(all(call.args[2].endswith('defaults_only=true') for call in get.call_args_list))

    def test_terminal_output(self):
        import io
        from snowllm_sandbox.bridge import output
        from unittest.mock import patch
        for no_color in ('', '1'):
            sink = io.StringIO()
            sink.isatty = lambda: True
            with patch.dict(os.environ, NO_COLOR=no_color, TERM='xterm'):
                write = output(sink)
                for b in '雪\x1b[31mred\x1b[0m\x1b[2K\x1b[2J\x1b[?25l\x07\x9b\n'.encode():
                    write(bytes([b]))
                self.assertEqual(sink.getvalue(), '雪red\n' if no_color else '雪\x1b[31mred\x1b[0m\n')

    def test_installer_terminal_output(self):
        import io
        from unittest.mock import patch
        from snowllm_sandbox.bridge import output

        for no_color in ('', '1'):
            sink = io.StringIO()
            sink.isatty = lambda: True
            with patch.dict(os.environ, NO_COLOR=no_color, TERM='xterm'):
                write = output(sink, progress=True)
                data = '\x1b[?25l\x1b[1;32m━\x1b[0m\r\x1b[2K50%\x1b[?25h\x1b[2J\x1b[1A\x1b[8m\x07\n'
                for byte in data.encode():
                    write(bytes([byte]))
                bar = '━' if no_color else '\x1b[1;32m━\x1b[0m'
                self.assertEqual(sink.getvalue(), bar + '\r\x1b[2K50%\n')

    @unittest.skipUnless(os.name == 'nt' or shutil.which('bwrap'), 'requires Bubblewrap or Windows')
    def test_pinned_runtime_and_isolated_version_check(self):
        base = self.base / 'custom state'
        wheels = self.base / 'pinned wheels'
        wheels.mkdir()
        fixture(wheels, version='0.4.7')
        select = ['--runtime-dir', str(base), '--runtime-version', '0.4.7']
        custom = dict(self.env, SNOWLLM_RUNTIME=str(self.base / 'absent'))
        self.cli('install', *select, '--wheelhouse', wheels, env=custom)
        root = base / '0.4.7'
        external = dict(self.env, SNOWLLM_RUNTIME=str(root))
        self.assertEqual(self.cli(*select, '--', '--version', env=custom).strip(), 'snowllm 0.4.7')
        self.assertEqual(self.cli('--runtime-dir', base, '--', '--version').strip(), 'snowllm 0.4.7')
        self.assertEqual(self.cli('--', '--version', env=external).strip(), 'snowllm 0.4.7')
        self.assertEqual(self.cli('--runtime-version', '0.4.7', '--', '--version', env=external).strip(),
                         'snowllm 0.4.7')
        wrong = ['--runtime-version', '0.4.8.dev1']
        for opts, env, message in [(['--runtime-dir', str(base)], self.env, 'snowllm-sandbox install'),
                                   ([], external, 'externally managed')]:
            result = subprocess.run([self.exe, 'webui', *opts, *wrong], env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIn(message, result.stderr)
            if env is external:
                self.assertIn('0.4.7', result.stderr)
            self.assertIn('0.4.8.dev1', result.stderr)
        self.cli('upgrade', '--runtime-dir', base, *wrong, '--wheelhouse', wheels, code=1)
        self.assertFalse((base / '0.4.8.dev1').exists())
        self.assertEqual(self.cli(*select, '--', '--version').strip(), 'snowllm 0.4.7')
        module, = root.glob('**/site-packages/snowllm/cli.py')
        module.write_text("import sys\nprint('snowllm 0.4.7')\nprint('unexpected output')\n"
                          "print('private diagnostic', file=sys.stderr)\n")
        result = subprocess.run([self.exe, *select, '--', '--version'], env=self.env, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 1)
        self.assertIn('Cannot verify', result.stderr)
        self.assertEqual(result.stdout, '')
        self.assertNotIn('private diagnostic', result.stderr)

    @unittest.skipUnless(os.name == 'nt' or shutil.which('bwrap'), 'requires Bubblewrap or Windows')
    def test_runtime(self):
        from snowllm_sandbox import __version__, runtime
        base = self.base
        wheels = base / 'wheels'
        wheels.mkdir()
        fixture(wheels)
        manifest = base / 'checksums'
        wheel, = wheels.glob('*.whl')
        manifest.write_text(f'wrong  {wheel.name}')
        self.cli('install', '--wheelhouse', wheels, '--sha256', manifest, code=2)
        manifest.write_text(f'{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}')
        self.cli('install', '--wheelhouse', wheels, '--sha256', manifest)
        self.assertIn(f'Runtime {FIXTURE_VERSION} is installed', self.cli())
        root = base / 'state' / FIXTURE_VERSION
        marker = root / 'original'
        marker.touch()
        fixture(wheels, 'raise SystemExit(17)')
        self.cli('install', '--wheelhouse', wheels)
        self.cli('upgrade', '--wheelhouse', wheels)
        self.assertTrue(marker.exists())
        self.cli('install', '--target', 'gfx1103', '--wheelhouse', wheels, code=1)
        self.cli('install', '--force', '--wheelhouse', wheels, code=1)
        self.assertTrue(marker.exists())
        self.assertFalse(root.with_name(root.name + '.bak').exists())
        self.assertEqual((base / 'state/.runtimes/active').read_text().strip(), FIXTURE_VERSION)
        fixture(wheels)
        self.cli('install', '--force', '--wheelhouse', wheels)
        self.assertFalse(marker.exists())
        (base / 'hidden').write_text('secret')
        (base / 'models').mkdir()
        (base / 'models/visible').write_text('approved')

        data = b'sandbox download'
        mirror_requests = []
        pause = threading.Event()
        self.addCleanup(pause.set)
        blocked = threading.Event()
        class Source(BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()

            def do_GET(self):
                if self.path.startswith('/hf/'):
                    mirror_requests.append((self.path, self.headers.get('Authorization')))
                    if self.path.startswith('/hf/api/models/'):
                        self.send_response(200)
                        self.end_headers()
                        rows = [dict(type='file', path='tiny.gguf', size=len(data))]
                        if '/revision/' in self.path:
                            rows = {'sha': 'a' * 40}
                        self.wfile.write(json.dumps(rows).encode())
                        return
                self.do_HEAD()
                if self.path == '/slow':
                    blocked.set()
                    pause.wait(10)
                else:
                    self.wfile.write(data)

        source = ThreadingHTTPServer(('127.0.0.1', 0), Source)
        self.addCleanup(source.server_close)
        threading.Thread(target=source.serve_forever, daemon=True).start()
        self.addCleanup(source.shutdown)
        args = ['future-command', str(source.server_port), '--port', str(port()), '--flag=value', 'two words']
        raw = [*args, '--runtime-version', 'passthrough']
        self.assertEqual(json.loads(self.cli('--', *raw, code=27)), raw)
        limited = dict(self.env, SNOWLLM_SANDBOX_MEMORY_MIB='256')
        if os.name == 'nt' or os.getenv('SNOWLLM_TEST_SYSTEMD_SCOPE') == '1':
            self.assertEqual(json.loads(self.cli('--', *args, code=27, env=limited)), args)
        forwarded = json.loads(self.cli(*args, code=27))
        if sys.platform == 'linux':
            self.assertEqual(forwarded, args)
            self.assertIn('Bubblewrap', subprocess.run([self.exe, *args], env=dict(self.env, PATH=''),
                          capture_output=True, text=True).stderr)
        else:
            self.assertEqual(forwarded[:-2], args[:2] + args[4:])
            self.assertEqual(forwarded[-2], '--port')
            self.assertNotEqual(forwarded[-1], args[3])
        self.cli('webui', '--admin-port=8000', code=2)
        self.cli('webui', '--host=', code=2)
        self.cli('status', '--admin-port=65536', code=2)
        url = f'http://127.0.0.1:{source.server_port}/config.json'
        catalogue = base / 'catalogue.json'
        catalogue.write_text(json.dumps({'recipes': [dict(id=name, files=[
            dict(path='config.json', size=len(data), url=target, sha256=hashlib.sha256(data).hexdigest())])
            for name, target in [('tiny', url + '?signature=private'), ('slow', url.replace('config.json', 'slow'))]]}))
        api, admin = port(), port()
        api_host, admin_host = '127.0.0.2', '127.0.0.3'
        log = base / 'webui.log'
        with log.open('wb') as output:
            process = subprocess.Popen([self.exe, 'webui', '--no-browser', '--catalogue', catalogue,
                                        '--host', api_host, '--port', str(api),
                                        '--admin-host=' + admin_host, f'--admin-port={admin}'],
                                       cwd=base, env=self.env, stdout=output, stderr=subprocess.STDOUT)
        def shutdown():
            if process.poll() is None:
                try:
                    request('/exit', target=api)
                except (http.client.HTTPException, OSError):
                    pass
                try:
                    process.wait(8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self.addCleanup(shutdown)

        def request(path, payload=None, code=200, target=admin, method=None, **headers):
            conn = http.client.HTTPConnection(api_host if target == api else admin_host, target, timeout=5)
            try:
                conn.request(method or ('GET' if payload is None else 'POST'), path,
                             None if payload is None else json.dumps(payload),
                             {'Content-Type': 'application/json', 'Authorization': 'Bearer admin', **headers})
                with conn.getresponse() as response:
                    body = response.read()
                    self.assertEqual(response.status, code, body[:120])
                    return json.loads(body) if path != '/' else body
            finally:
                conn.close()
        for _ in range(150):
            self.assertIsNone(process.poll())
            try:
                self.assertIn(b'<!doctype html>', request('/'))
                break
            except ConnectionRefusedError:
                time.sleep(.1)
        status = request('/daemon/status', Origin=f'http://{admin_host}:{admin}')
        self.assertTrue(status['sandbox'])
        self.cli('install', '--force', '--wheelhouse', wheels, code=1)
        self.assertEqual(status['recipes_url'], str(catalogue))
        self.assertEqual(status['recipes_url_source'], 'command-line')
        self.assertEqual(status['config_file'], str(base / 'config.json'))
        self.assertEqual(status['local_recipes_dir'], str(base / 'state/webui/recipes'))
        self.assertTrue(Path(status['bundled_recipes_dir']).is_dir())
        self.assertEqual(status['models_dirs'], [str(base / 'models')])
        self.assertEqual(status['inference_url'], f'http://{api_host}:{api}')
        self.assertEqual(json.loads(self.cli('webui', '--admin-host', admin_host,
                                            '--admin-port', str(admin), 'status')), status)
        self.assertEqual(json.loads(self.cli('status', '--admin-host', admin_host, '--port', str(admin))), status)

        def check_api(mode):
            response = request('/health', target=api)
            self.assertEqual(response['path'], '/health')
            args = response['args']
            self.assertEqual(args[0], mode)
            listeners = {'--port': api}
            if mode == 'webui':
                listeners['--admin-port'] = admin
            else:
                self.assertNotIn('--admin-port', args)
            for flag, outer in listeners.items():
                host = flag.replace('port', 'host')
                self.assertEqual(args.count(host), 1)
                self.assertEqual(args[args.index(host) + 1], '127.0.0.1')
                self.assertEqual(args.count(flag), 1)
                inner = int(args[args.index(flag) + 1])
                if os.name == 'nt':
                    self.assertNotIn(inner, listeners.values())
                else:
                    self.assertEqual(inner, outer)

        check_api('webui')
        forwarded = {'Host': 'localhost:18001', 'Origin': 'https://portal.example', 'Sec-Fetch-Site': 'cross-site'}
        request('/', Host='workstation:8001', **{'Sec-Fetch-Site': 'same-site'})
        request('/daemon/status', **forwarded)
        request('/daemon/status', code=401, Authorization='Bearer wrong', **forwarded)
        request('/daemon/config', {}, 404)
        request('/daemon/install', {}, 404)
        for route in ('directories', 'directories?path=%2Fmnt&nearest=true&gguf=true', 'recipes?local=true'):
            path = '/daemon/' + route
            self.assertEqual(request(path)['path'], path)
        for route in ('local-recipes/draft', 'local-recipes/inspect', 'models/delete', 'pull'):
            path = '/daemon/' + route
            self.assertEqual(request(path, {'recipe': 'local/example'})['path'], path)
        self.assertTrue(request('/daemon/local-models')['models'][0]['deletable'])
        for enabled in (True, False):
            settings = {'record_resource_history': enabled}
            self.assertEqual(request('/daemon/config', settings, method='PUT'), settings)
            self.assertEqual(request('/daemon/resource-history')['enabled'], enabled)
            self.assertEqual(json.loads((base / 'state/webui/config.json').read_text()), settings)
        self.assertEqual(json.loads((base / 'config.json').read_text()), {})
        extra = base / 'extra.json'
        extra.write_text(json.dumps({'recipes': [dict(id='frommirror', repo='org/model')]}))
        updates = dict(hf_endpoint=f'http://127.0.0.1:{source.server_port}/hf', recipe_sources=[str(extra)])
        response = request('/daemon/config', updates, method='PUT')
        self.assertEqual({k: response[k] for k in updates}, updates)
        self.assertEqual(json.loads((base / 'config.json').read_text()), updates)
        self.assertNotIn('hf_endpoint', json.loads((base / 'state/webui/config.json').read_text()))
        inspect = '/daemon/local-recipes/inspect'
        self.assertEqual(request(inspect, dict(source='local', value='local-path'))['path'], inspect)
        request(inspect, dict(source='huggingface', value='https://other.invalid/org/model'), 400)
        request(inspect, dict(source='huggingface', value=123), 400)
        lookup = request(inspect, dict(source='huggingface', value='https://huggingface.co/org/model/tree/v1'))
        self.assertEqual(lookup['weights'][0]['files'], ['tiny.gguf'])
        self.assertEqual(mirror_requests, [('/hf/api/models/org/model/revision/v1', None),
                                           ('/hf/api/models/org/model/tree/' + 'a' * 40 + '?recursive=1', None)])
        self.cli('pull', 'frommirror', '--catalogue', extra)
        self.assertEqual((base / 'models/frommirror/tiny.gguf').read_bytes(), data)
        self.assertIn(('/hf/org/model/resolve/main/tiny.gguf', None), mirror_requests)
        self.assertTrue(all(token is None for _, token in mirror_requests))
        mirror_requests.clear()
        result = request('/daemon/config', dict(hf_token='hf_browser_fixture', hf_send_token=True), method='PUT')
        self.assertTrue(result['hf_send_token'] and result['hf_token_saved'])
        self.assertNotIn('hf_browser_fixture', json.dumps(result))
        self.assertNotIn('hf_browser_fixture', (base / 'config.json').read_text())
        self.assertNotIn('hf_browser_fixture', (base / 'state/webui/config.json').read_text())
        lookup = request(inspect, dict(source='huggingface', value=updates['hf_endpoint'] + '/org/model'))
        self.assertEqual(lookup['repo'], 'org/model')
        self.assertEqual(mirror_requests, [('/hf/api/models/org/model/revision/main', 'Bearer hf_browser_fixture'),
                                           ('/hf/api/models/org/model/tree/' + 'a' * 40 + '?recursive=1', 'Bearer hf_browser_fixture')])
        self.cli('pull', 'frommirror', '--force', '--catalogue', extra)
        self.assertIn(('/hf/org/model/resolve/main/tiny.gguf', 'Bearer hf_browser_fixture'), mirror_requests)
        request('/daemon/config', dict(hf_token=None), method='PUT')
        request('/daemon/config', {'hf_endpoint': None, 'recipe_sources': []}, method='PUT')
        changed = request('/daemon/config', {'models_dir': str(base / 'next')}, method='PUT')
        self.assertEqual(changed['models_dir'], str(base / 'models'))
        self.assertEqual(changed['saved_models_dir'], str(base / 'next'))
        self.assertEqual(json.loads((base / 'config.json').read_text())['models_dir'], str(base / 'next'))
        self.assertEqual(request('/daemon/config', {'recipes_url': None}, method='PUT')['recipes_url'], str(catalogue))
        request('/daemon/config', {'models_dir': str(base / 'models')}, method='PUT')
        request('/daemon/pull', {'recipe': 'tiny', 'dir': '/tmp'}, 400)
        request('/daemon/pull', {'recipe': '../hidden'}, 400)
        inventory = request('/daemon/recipes')
        self.assertEqual(inventory['recipes'][0]['id'], 'tiny')
        self.assertNotIn('files', inventory['recipes'][0])
        self.assertNotIn('signature', json.dumps(inventory))
        request('/ui/../index.html', code=403)
        request('/ui//index.html', code=403)
        request('/daemon/pull', {'recipe': 'slow'})
        self.assertTrue(blocked.wait(5))
        request('/daemon/pull', {'recipe': 'tiny'}, 400)
        self.assertNotEqual(request('/daemon/download/cancel', {})['download']['exit_code'], 0)
        pause.set()
        self.cli('webui', 'pull', 'tiny', '--admin-host', admin_host, '--admin-port', str(admin))
        for _ in range(80):
            status = request('/daemon/status')['download']
            if status['exit_code'] is not None:
                break
            time.sleep(.1)
        self.assertEqual(status['exit_code'], 0, request('/daemon/logs?download=true'))
        self.assertEqual((base / 'models/tiny/config.json').read_bytes(), data)
        result = self.cli('load', '--admin-host', admin_host, '--admin-port', str(admin),
                          'gpu:tiny', '--', '--flag', 'a b')
        self.assertEqual(json.loads(result)['models'], [dict(model='tiny', target='gpu', options=['--flag', 'a b'])])
        shutdown()
        lines = log.read_text().splitlines()
        self.assertEqual(lines[:2], [
            f'SnowLLM Sandbox {__version__} | SnowLLM Runtime {FIXTURE_VERSION}',
            f'Runtime directory: {root}',
        ])
        api = port()
        process = subprocess.Popen([self.exe, 'direct', '--host=' + api_host, f'--port={api}'], cwd=base, env=self.env)
        for _ in range(150):
            self.assertIsNone(process.poll())
            try:
                check_api('direct')
                break
            except (OSError, http.client.HTTPException):
                time.sleep(.1)
        else:
            self.fail('direct inference listener did not start')


if __name__ == '__main__':
    unittest.main()
