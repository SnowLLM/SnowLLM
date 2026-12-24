# SPDX-License-Identifier: Apache-2.0
"""Command discovery must work without torch or the native GPU library."""
from pathlib import Path
import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from _test_tags import tags

TEST_TAGS = ('cpu', 'unit')


class CLITests(unittest.TestCase):
    def test_webui_generates_missing_keys_and_reuses_them_on_request(self):
        import httpx
        from snowllm.daemon import cli
        env = {name: value for name, value in os.environ.items()
               if name not in ("SNOWLLM_API_KEY", "SNOWLLM_ADMIN_API_KEY")}
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", env, clear=True), \
             patch.object(cli.httpx, "Client") as client, \
             patch("snowllm.daemon.manager.DaemonManager"), \
             patch("snowllm.daemon.server.serve", new_callable=AsyncMock) as serve, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            client.return_value.__enter__.return_value.get.return_value = httpx.Response(503)
            args = ["webui", "--no-browser", "--config", str(Path(folder) / "config.json")]
            self.assertEqual(cli.main([*args, "--enable-auth"]), 0)
            inf = Path(folder) / "keys" / "inference.key"
            admin = Path(folder) / "keys" / "admin.key"
            inference_key, management_key = (path.read_text().strip() for path in (inf, admin))
            self.assertIn(f"Inference API key: {inference_key}\n", output.getvalue())
            self.assertIn(f"WebUI Basic Auth username: snowllm\nManagement API key: {management_key}\n",
                          output.getvalue())
            self.assertIn("Use --no-show-keys to hide API keys.\n", output.getvalue())
            self.assertNotEqual(inference_key, management_key)
            if os.name == "posix":
                self.assertEqual(inf.stat().st_mode & 0o777, 0o600)
                self.assertEqual(admin.stat().st_mode & 0o777, 0o600)
            with patch.dict("os.environ", {"SNOWLLM_API_KEY": "custom-inference"}):
                self.assertEqual(cli.main([*args, "--enable-auth", "--show-keys"]), 0)
            self.assertIn("Inference API key: custom-inference\n", output.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as hidden:
                self.assertEqual(cli.main([*args, "--enable-auth", "--no-show-keys"]), 0)
            self.assertIn(f"Inference key file: {inf}\n", hidden.getvalue())
            self.assertIn(f"Management key file: {admin}\n", hidden.getvalue())
            self.assertIn("WebUI Basic Auth username: snowllm\n", hidden.getvalue())
            self.assertNotIn(inference_key, hidden.getvalue())
            self.assertNotIn(management_key, hidden.getvalue())
            self.assertNotIn("--no-show-keys", hidden.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as unauthenticated:
                self.assertEqual(cli.main(args), 0)
            self.assertNotIn("WebUI Basic Auth username:", unauthenticated.getvalue())
            self.assertNotIn("--no-show-keys", unauthenticated.getvalue())
            calls = [call.kwargs for call in serve.await_args_list]
            self.assertEqual([call["api_key"] for call in calls], [inference_key, "custom-inference", inference_key, None])
            self.assertEqual([call["admin_key"] for call in calls], [management_key] * 3 + [None])

    def test_webui_config_supplies_startup_options_and_key_paths(self):
        import httpx
        from snowllm.daemon import cli
        env = {key: value for key, value in os.environ.items() if key != "SNOWLLM_ADMIN_API_KEY"}
        env["SNOWLLM_API_KEY"] = "inference-from-environment"
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", env, clear=True), \
             patch.object(cli.httpx, "Client") as client, patch("snowllm.daemon.manager.DaemonManager") as manager, \
             patch("snowllm.daemon.server.serve", new_callable=AsyncMock) as serve, \
             contextlib.redirect_stdout(io.StringIO()):
            client.return_value.__enter__.return_value.get.return_value = httpx.Response(503)
            folder = Path(tmp)
            config = folder / "site.json"
            config.write_text(json.dumps({
                "host": "0.0.0.0", "port": 9000, "admin_host": "::", "admin_port": 9001,
                "admin_url": "https://models.example:443", "load_timeout": 42, "no_browser": True,
                "enable_auth": True, "enable_api_auth": False,
                "api_key_file": "auth/inference.key", "admin_api_key_file": "auth/admin.key",
            }))
            admin_file = folder / "auth" / "admin.key"
            admin_file.parent.mkdir()
            admin_file.write_text(" \n")
            args = ["webui", "--config", str(config)]
            self.assertEqual(cli.main([*args, "--admin-port", "9002"]), 0)
            management_key = admin_file.read_text().strip()
            self.assertTrue(management_key)
            self.assertEqual(manager.call_args.args, (config.resolve(), 42, None))
            self.assertEqual(serve.await_args.kwargs, {
                "host": "0.0.0.0", "port": 9000, "admin_host": "::", "admin_port": 9002,
                "admin_url": "https://models.example", "api_key": None, "admin_key": management_key,
                "browser": None,
            })
            configured_api_file = folder / "auth" / "inference.key"
            self.assertEqual(cli.main([*args, "--enable-api-auth", "--no-enable-webui-auth", "--browser"]), 0)
            latest = serve.await_args.kwargs
            self.assertEqual(latest["api_key"], env["SNOWLLM_API_KEY"])
            self.assertIsNone(latest["admin_key"])
            self.assertIs(latest["browser"], cli.open_browser)
            self.assertFalse(configured_api_file.exists())
            with patch.dict("os.environ"):
                del os.environ["SNOWLLM_API_KEY"]
                self.assertEqual(cli.main([*args, "--enable-api-auth"]), 0)
            self.assertEqual(serve.await_args.kwargs["api_key"], configured_api_file.read_text().strip())
            override = folder / "explicit.key"
            self.assertEqual(cli.main([*args, "--enable-auth", "--api-key-file", str(override)]), 0)
            self.assertEqual(serve.await_args.kwargs["api_key"], override.read_text().strip())
            self.assertEqual(serve.await_args.kwargs["admin_key"], management_key)

    def test_webui_rejects_identical_request_and_management_keys(self):
        from snowllm.daemon import cli
        env = {"SNOWLLM_API_KEY": "shared", "SNOWLLM_ADMIN_API_KEY": "shared"}
        with patch.dict("os.environ", env), patch.object(cli.httpx, "Client") as client, \
             contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            cli.main(["webui", "--admin-host", "0.0.0.0", "--no-browser"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("must be different", stderr.getvalue())
        client.assert_not_called()

    def test_model_management_cli_routes_selection_force_and_service_address(self):
        from snowllm.daemon import cli
        import httpx
        cases = (
            (['unload', 'main'], 'models/unload', {'id': 'main', 'force': False}, None),
            (['unload', 'main', '--force'], 'models/unload', {'id': 'main', 'force': True}, None),
            (['unload'], 'unload', None, {'force': 'false'}),
            (['unload', '--all'], 'unload', None, {'force': 'false', 'all_models': 'true'}),
            (['unload', '--all', '--force'], 'unload', None, {'force': 'true', 'all_models': 'true'}),
            (['default', 'main'], 'models/default', {'id': 'main'}, None),
        )
        for prefix in ([], ['webui']):
            for args, endpoint, payload, params in cases:
                with self.subTest(prefix=prefix, args=args):
                    def request(method, url, **kwargs):
                        self.assertEqual(method, 'POST')
                        self.assertEqual(url, 'http://[::1]:9001/daemon/' + endpoint)
                        self.assertEqual(kwargs['json'], payload)
                        self.assertEqual(kwargs['params'], params)
                        return httpx.Response(200, json={}, request=httpx.Request(method, url))
                    with patch.object(cli.httpx.Client, 'request', side_effect=request) as send, \
                         contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(cli.main([*prefix, *args, '--admin-host', '::1', '--admin-port', '9001']), 0)
                    send.assert_called_once()

    def test_load_cli_accepts_management_options_after_models_and_preserves_inference_options(self):
        from snowllm.daemon import cli
        import httpx
        for prefix in ([], ['webui']):
            for separator in ([], ['--']):
                with self.subTest(prefix=prefix, separator=separator):
                    def request(method, url, **kwargs):
                        self.assertEqual(url, 'http://127.0.0.1:9001/daemon/models/load')
                        self.assertEqual(kwargs['json']['models'], [dict(model='/models/Large', id='main',
                            target='gpu', options=['--max-model-len', '32k', '--served-model-name', 'alias'])])
                        return httpx.Response(200, json={}, request=httpx.Request(method, url))
                    with patch.object(cli.httpx.Client, 'request', side_effect=request), \
                         contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(cli.main([*prefix, 'load', '/models/Large', '--id', 'main',
                            '--admin-port', '9001', *separator, '--max-model-len', '32k',
                            '--served-model-name', 'alias']), 0)

    def test_model_management_cli_rejects_ambiguous_or_invalid_selection_before_http(self):
        from snowllm.daemon import cli
        cases = (
            ['unload', 'main', '--all'], ['unload', 'main', 'other'],
            ['unload', '--unknown'], ['default'], ['default', 'main', '--force'],
            ['load', 'a', 'b', '--id', 'main'], ['load', 'a', '--id', 'main', '--force'],
            ['load', 'a', '--id', '  '], ['load', 'a', '--id', 'bad=id'],
        )
        for args in cases:
            with self.subTest(args=args), patch.object(cli.httpx.Client, 'request') as send, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(args)
            self.assertEqual(error.exception.code, 2)
            send.assert_not_called()

    def test_batch_load_cli_preserves_options_and_target_prefixes(self):
        from snowllm.daemon import cli
        import httpx
        captured = []
        def request(method, url, **kwargs):
            captured.append((url, kwargs['json']))
            return httpx.Response(200, json={'state': 'loading'}, request=httpx.Request(method, url))
        with patch.object(cli.httpx.Client, 'request', side_effect=request), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['load', 'gpu:/models/Large', 'npu:/models/Small', '--', '--max-model-len', '32k']), 0)
        self.assertTrue(captured[0][0].endswith('/daemon/models/load'))
        models = captured[0][1]['models']
        self.assertEqual([item['target'] for item in models], ['gpu', 'npu'])
        self.assertEqual([item['model'] for item in models], ['/models/Large', '/models/Small'])
        self.assertEqual(models[0]['options'], ['--max-model-len', '32k'])
        self.assertEqual(models[1]['options'], models[0]['options'])

    def test_cli_prints_loading_advice_only_when_the_server_marks_it_new(self):
        from snowllm.daemon import cli
        import httpx
        notice = dict(message='Load models together.', url='https://snowllm.dev/docs/webui#loading-multiple-models')
        responses = [dict(state='loading', load_advice=notice, load_advice_new=notice),
                     dict(state='loading', load_advice=notice)]
        def request(method, url, **kwargs):
            return httpx.Response(200, json=responses.pop(0), request=httpx.Request(method, url))
        output, error = io.StringIO(), io.StringIO()
        with patch.object(cli.httpx.Client, 'request', side_effect=request), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            self.assertEqual(cli.main(['load', 'a']), 0)
            self.assertEqual(cli.main(['load', 'b']), 0)
        self.assertEqual(error.getvalue().count(notice['url']), 1)
        self.assertNotIn('load_advice', output.getvalue())

    def test_target_defaults_to_gpu_and_rejects_unconfigured_npu_without_gpu_imports(self):
        from snowllm.cli import parser
        self.assertEqual(parser().parse_args(['MODEL']).target, 'gpu')
        self.assertEqual(parser().parse_args(['MODEL', '--target', 'NPU']).target, 'npu')
        result = self.run_cli('MODEL', '--target', 'npu')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('dedicated runtime', result.stderr)
        self.assertNotIn('CLI loaded GPU code', result.stderr)

    def test_context_capacity_alias_reaches_build(self):
        args, _ = self.launch_options(('--max-ctx-len', '2M'))
        self.assertEqual(args[2], 2 << 20)

    @patch.dict('os.environ', {'SNOWLLM_TORCH_PROFILER_DIR': ''})
    def test_profiler_is_opt_in_and_has_a_default_directory(self):
        _, options = self.launch_options()
        self.assertIsNone(options['profile_dir'])
        _, options = self.launch_options(('--enable-profiler',))
        self.assertEqual(options['profile_dir'], '~/.cache/snowllm/profiler')
        _, options = self.launch_options(('--profiler-dir', '/tmp/custom-traces'))
        self.assertIsNone(options['profile_dir'])
        _, options = self.launch_options(('--enable-profiler', '--profiler-dir', '/tmp/custom-traces'))
        self.assertEqual(options['profile_dir'], '/tmp/custom-traces')

    @patch.dict('os.environ', {'SNOWLLM_TORCH_PROFILER_DIR': '/tmp/env-traces'})
    def test_profiler_environment_and_legacy_directory_remain_compatible(self):
        _, options = self.launch_options()
        self.assertEqual(options['profile_dir'], '/tmp/env-traces')
        for flag in ('--profiler-dir', '--profile-dir'):
            _, options = self.launch_options((flag, '/tmp/custom-traces'))
            self.assertEqual(options['profile_dir'], '/tmp/custom-traces')
        with patch.dict('os.environ', {'SNOWLLM_TORCH_PROFILER_DIR': ''}):
            _, options = self.launch_options(('--profile-dir', '/tmp/legacy-traces'))
            self.assertEqual(options['profile_dir'], '/tmp/legacy-traces')

    def launch_options(self, extra=(), recipe=None, failure=None):
        from snowllm import cli
        from snowllm.errors import SnowLLMError
        from snowllm.hub import recipes
        with tempfile.TemporaryDirectory() as root:
            # Model contents belong to build(), not to CLI default selection.
            (Path(root)/'model.gguf').write_bytes(b'GGUF')
            native = SimpleNamespace(SnowLLMError=SnowLLMError)
            modules = {'snowllm._capi': native, 'uvicorn': SimpleNamespace(run=Mock()), 'torch': None,
                       'snowllm.serve.api': SimpleNamespace(app=object()),
                       'snowllm.serve.state': SimpleNamespace(install=Mock())}
            with patch.dict(sys.modules,modules), patch.object(recipes,'locate',return_value=(Path(root),recipe)), \
                 patch.object(cli,'build',side_effect=failure) as build, patch.object(sys,'argv',['snowllm',root,*extra]):
                cli.main()
            return build.call_args

    def test_gpu_mismatch_exits_before_model_build_or_worker_start(self):
        from snowllm.daemon import worker
        message = 'PyTorch GPU architecture mismatch. GPU requires gfx1103.'
        for managed in (False, True):
            with self.subTest(managed=managed), patch('snowllm._rocm.torch_device_error', return_value=message), \
                 patch.dict(sys.modules, {'snowllm.serve.api': SimpleNamespace(app=object())}), \
                 contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as result:
                if managed:
                    worker.main([])
                else:
                    self.launch_options()
            self.assertEqual(result.exception.code, 2)
            self.assertEqual(error.getvalue(), f'snowllm: {message}\n')

    def test_nvfp4_kv_reaches_server_build(self):
        _, kw = self.launch_options(('--kv-cache-dtype', 'nvfp4'))
        self.assertEqual(kw['kv_cache_dtype'], 'nvfp4')
        self.assertFalse(kw['kv_int8'])

    def test_bare_path_uses_shared_defaults(self):
        from snowllm.cli import parser
        defaults=parser().parse_args(['MODEL'])
        args,kw=self.launch_options()
        self.assertEqual(args[1:3],(defaults.max_num_seqs,defaults.max_model_len))
        self.assertEqual(kw['max_gpu_mem_util'],defaults.max_gpu_mem_util)
        self.assertEqual(kw['prefix_memory_ratio'],defaults.prefix_memory_ratio)
        self.assertEqual(kw['device_map'],defaults.device_map)

    @patch('snowllm.cli.sys.platform', 'linux')
    def test_recipe_prints_equivalent_command_with_effective_options(self):
        from snowllm.cli import parser
        recipe = SimpleNamespace(id='local-flash', serve_as='Flash Next', defaults=dict(
            max_model_len=409600, max_num_seqs=4, max_gpu_mem_util=.95,
            dflash='@model/dflash2', dflash_block=4, dspark_adaptive=True))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            args, kw = self.launch_options(('--max-model-len', '32K', '--max-num-seqs', '2',
                '--max-gpu-mem', '.92', '--no-dspark-adaptive', '--dflash-block', '8',
                '--port', '9123', '--seed', '0', '--profile-dir', "/tmp/profile's directory",
                '--served-model-name', 'custom name=2', '--served-model-name', 'second'), recipe)
        command = shlex.split(output.getvalue().split('[snowllm] run ', 1)[1])
        parsed = parser().parse_args(command[1:])
        self.assertEqual(command[0], 'snowllm')
        self.assertEqual(parsed.model, args[0])
        self.assertEqual((parsed.max_model_len, parsed.max_num_seqs), (args[2], args[1]))
        self.assertEqual(parsed.max_gpu_mem_util, kw['max_gpu_mem_util'])
        self.assertEqual(parsed.max_num_batched_tokens, kw['prefill_chunk'])
        self.assertEqual(parsed.prefix_memory_ratio, kw['prefix_memory_ratio'])
        self.assertEqual(parsed.kv_cache_dtype, 'bf16')
        self.assertEqual(parsed.dflash, str(Path(args[0]) / 'dflash2'))
        self.assertEqual(parsed.dflash_block, kw['dflash_block'])
        self.assertEqual(parsed.dspark_adaptive, kw['dspark_adaptive'])
        self.assertIn('--no-dspark-adaptive', command)
        self.assertEqual(parsed.served_model_name, ['custom name=2', 'second'])
        self.assertEqual(parsed.profile_dir, kw['profile_dir'])
        self.assertEqual((parsed.port, parsed.seed), (9123, 0))

    @patch('snowllm.cli.sys.platform', 'linux')
    def test_equivalent_command_preserves_capacity_bytes_and_recipe_alias(self):
        from snowllm.capacity import MemoryBudget
        from snowllm.cli import parser
        recipe = SimpleNamespace(id='local', serve_as='Model name', defaults=dict(
            num_spec=0, max_gpu_mem_gib=16, max_disk_mem_gib=8))
        for value, expected in (('1B', 1), ('12.5GiB', 25 << 29), ('20GB', 20_000_000_000),
                                ('10G', 10 << 30), ('10 GB', 10_000_000_000), ('1.5 g', 3 << 29)):
            with self.subTest(value=value):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.launch_options(('--max-gpu-mem', value, '--max-host-mem', value,
                                         '--max-disk-offload', value), recipe)
                command = shlex.split(output.getvalue().split('[snowllm] run ', 1)[1])
                parsed = parser().parse_args(command[1:])
                budget = MemoryBudget(**{k: v for k, v in vars(parsed).items()
                                          if k.startswith('max_') and '_mem_' in k})
                self.assertEqual(budget.gpu_limit(32 << 30), expected)
                self.assertEqual(budget.host_limit(32 << 30), expected)
                self.assertEqual(budget.disk_limit(), expected)
                self.assertEqual(parsed.served_model_name, ['Model name'])
                self.assertEqual(parsed.num_spec, 0)

    def test_webui_load_accepts_memory_unit_shorthand(self):
        from snowllm.cli import prepare
        from snowllm.hub.recipes import catalogue, find
        ref = 'b/qwen4-35b-a3b:ud-q4-k-m'
        recipe = find(ref, catalogue(bundle=True))
        with patch('snowllm.hub.recipes.locate', return_value=(Path('/example'), recipe)), \
             contextlib.redirect_stdout(io.StringIO()):
            _, args, _, _ = prepare([ref, '--max-gpu-mem', '10G', '--max-host-mem', '10 GB',
                                     '--max-disk-offload', '16G'], managed=True)
        self.assertEqual(args.max_gpu_mem_gib, 10)
        self.assertEqual(args.max_host_mem_gib * (1 << 30), 10_000_000_000)
        self.assertEqual(args.max_disk_mem_gib, 16)

    @patch('snowllm.cli.sys.platform', 'linux')
    def test_recipe_without_defaults_prints_equivalent_command(self):
        from snowllm.cli import parser
        recipe = SimpleNamespace(id='local', serve_as='Model', defaults={})
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.launch_options(recipe=recipe)
        command = shlex.split(output.getvalue().split('[snowllm] run ', 1)[1])
        parsed = parser().parse_args(command[1:])
        self.assertEqual(parsed.max_gpu_mem_util, .9)
        self.assertEqual((parsed.max_model_len, parsed.max_num_seqs, parsed.max_num_batched_tokens),
                         (409600, 4, 8192))

    def test_runtime_buffers_need_no_mode_flag(self):
        from snowllm.cli import parser
        self.assertNotIn('--static-runtime', parser().format_help())
        _, kw = self.launch_options()
        self.assertNotIn('static_runtime', kw)
        self.assertFalse(kw['enforce_eager'])

    def test_mineru_equivalent_command_preserves_bundle_runtime(self):
        from snowllm.cli import _equivalent_command, parser
        recipe = SimpleNamespace(id='mineru', bundle=True, runtime='mineru',
                                 serve_as='MinerU', defaults={})
        command = shlex.split(_equivalent_command(parser(), parser().parse_args(['b/mineru']),
                                                  '/models/MinerU-4.1', recipe))
        self.assertEqual(command[:2], ['snowllm', 'b/mineru'])

    def test_32g_recipe_applies_its_profile_and_allows_explicit_capacity_overrides(self):
        import json
        from snowllm.hub.recipes import Recipe
        raw = json.loads((Path(__file__).parents[1] / 'recipes' /
            'minicpm-v4.7-35b-a3b-mix-q3gud-im-dspark-32g.json').read_text())
        recipe = Recipe(raw)
        args, kw = self.launch_options(recipe=recipe)
        self.assertEqual(args[1:3], (1, 135168))
        self.assertEqual((kw['prefill_chunk'], kw['kv_int8']), (4096, False))
        self.assertEqual((kw['max_gpu_mem_util'], kw['max_host_mem_gib']), (.94, 7))
        self.assertIsNone(kw['host_offload'])
        self.assertEqual(kw['mtp_window'], 2048)
        self.assertFalse(kw['host_alloc'])
        self.assertEqual((kw['enforce_eager'], kw['limit_mm_per_prompt']), (False, 1))
        self.assertEqual((kw['dflash_block'], kw['prefix_memory_ratio']), (8, 0))
        self.assertEqual(Path(kw['dflash']), Path(args[0]) / 'dspark')
        args, kw = self.launch_options(('--max-model-len', '8192', '--max-host-mem', '8GiB',
                                        '--limit-mm-per-prompt', '2', '--enforce-eager'), recipe)
        self.assertEqual(args[2], 8192)
        self.assertEqual((kw['max_host_mem_gib'], kw['limit_mm_per_prompt']), (8, 2))
        self.assertTrue(kw['enforce_eager'])

    def test_startup_errors_show_the_cause_and_actionable_capacity_options(self):
        from snowllm.capacity import memory_shortage
        from snowllm.errors import MEMORY_GUIDE_URL, SnowLLMError, is_capacity_error
        oom = type('OutOfMemoryError', (RuntimeError,), {})
        for error, expected, forbidden in (
            (memory_shortage(1024), '--max-model-len, --max-num-seqs or --max-num-batched-tokens',
             '--max-model-len 4096'),
            (memory_shortage(1149259259), 'GPU memory budget is short by 1.07 GiB', '1149259259 bytes'),
            (memory_shortage(369434297), 'GPU memory budget is short by 352.32 MiB', '369434297 bytes'),
            (SnowLLMError('GPU memory budget exceeds physical device memory'),
             'Lower --max-gpu-mem or --max-host-mem', 'Try smaller workload'),
            (MemoryError('allocation failed'), 'Out of memory: allocation failed', 'Traceback'),
            (oom('tensor allocation failed'), 'Out of memory: tensor allocation failed', 'Traceback'),
            (SnowLLMError('missing Engram table'), 'missing Engram table', 'Try smaller workload')):
            with self.subTest(error=error):
                output = io.StringIO()
                with contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as raised:
                    self.launch_options(('--max-model-len', '8192', '--max-num-batched-tokens', '64'),
                                        failure=error)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(expected, output.getvalue())
                self.assertNotIn(forbidden, output.getvalue())
                self.assertEqual(MEMORY_GUIDE_URL in output.getvalue(),
                                 is_capacity_error(f'{type(error).__name__}: {error}'))
        with self.assertRaisesRegex(RuntimeError, 'kernel contract mismatch'):
            self.launch_options(failure=RuntimeError('kernel contract mismatch'))

    def test_capacity_options_follow_recipe_and_explicit_flags(self):
        recipe=SimpleNamespace(id='local-glm',serve_as='GLM-5.3-Flash',defaults=dict(
            max_num_seqs=1,max_model_len=8192,max_gpu_mem_util=.95,
            prefix_memory_ratio=0.,device_map='auto'))
        args,kw=self.launch_options(('--max-num-seqs','2','--prefix-memory-ratio','0.1'),recipe)
        self.assertEqual(args[1:3],(2,8192))
        self.assertEqual(kw['max_gpu_mem_util'],.95)
        self.assertEqual(kw['device_map'],'auto')
        self.assertEqual(kw['prefix_memory_ratio'],.1)
        _, kw = self.launch_options(('--offload-ratio', '.2'), recipe)
        self.assertEqual((kw['device_map'], kw['offload_ratio']), ('auto', .2))

    def test_moe_cache_capacity_reaches_loader_options(self):
        recipe = SimpleNamespace(id='local-dsv4', serve_as='DeepSeek V4 Flash',
                                 defaults=dict(moe_cache_experts=64))
        _, kw = self.launch_options(recipe=recipe)
        self.assertEqual(kw['moe_cache_experts'], 64)
        self.assertIsNone(kw['dsv41_expert_cache_ratio'])
        _, kw = self.launch_options(('--dsv41-expert-cache-ratio', '1.3'), recipe)
        self.assertEqual(kw['dsv41_expert_cache_ratio'], 1.3)
        _, kw = self.launch_options(('--disk-offload-gpu-cache-experts', '222',
                                     '--dsv41-expert-cache-ratio', '1'), recipe)
        self.assertEqual((kw['moe_cache_experts'], kw['dsv41_expert_cache_ratio']), (222, 1.0))
        _, kw = self.launch_options(('--moe-cache-mode', 'down'), recipe)
        self.assertEqual((kw['moe_cache_experts'], kw['moe_cache_mode']), (64, 'down'))
        _, kw = self.launch_options(('--moe-cache-experts', '12'), recipe)
        self.assertEqual(kw['moe_cache_experts'], 12)
        _, kw = self.launch_options(('--moe-cache-experts', '106', '--moe-cache-mode', 'down'), recipe)
        self.assertEqual(kw['moe_cache_mode'], 'down')
        self.assertEqual(kw['moe_cache_experts'], 106)
        _, kw = self.launch_options(('--moe-cache-experts', '250', '--moe-cache-mode', 'auto'), recipe)
        self.assertEqual((kw['moe_cache_mode'], kw['moe_cache_experts']), ('auto', 250))

    def test_disk_ceiling_and_expert_count_override_each_other(self):
        from snowllm.hub.recipes import Recipe
        from snowllm.errors import SnowLLMError
        _, kw = self.launch_options(('--max-disk-offload', '20GiB', '--moe-cache-mode', 'auto'))
        self.assertEqual((kw['max_disk_mem_gib'], kw['moe_cache_experts'], kw['moe_cache_mode']), (20, 0, 'auto'))
        self.assertNotIn('disk_offload', kw)
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(max_disk_mem_gib=8)))
        _, kw = self.launch_options(recipe=recipe)
        self.assertEqual(kw['max_disk_mem_gib'], 8)
        _, kw = self.launch_options(('--moe-cache-experts', '64'), recipe)
        self.assertEqual((kw['moe_cache_experts'], kw['max_disk_mem_gib']), (64, 8))
        _, kw = self.launch_options(('--max-disk-offload', '0'), recipe)
        self.assertEqual(kw['max_disk_mem_gib'], 0)
        recipe = SimpleNamespace(id='local', serve_as='model', defaults=dict(moe_cache_experts=64))
        _, kw = self.launch_options(('--max-disk-offload', '20GiB'), recipe)
        self.assertEqual((kw['moe_cache_experts'], kw['max_disk_mem_gib']), (0, 20))
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(
            max_disk_mem_gib=8, disk_offload_gpu_cache_experts=64, device_map='*=gpu,experts=disk')))
        _, kw = self.launch_options(recipe=recipe)
        self.assertEqual((kw['moe_cache_experts'], kw['max_disk_mem_gib']), (64, 8))
        with self.assertRaises(SnowLLMError):
            Recipe(dict(id='local', repo='a/b', defaults=dict(disk_offload='8GiB')))

    def test_device_map_and_gpu_cache_slots_with_three_limits(self):
        rule = '*=gpu,experts[2]=host,experts[3-5]=disk'
        flags = ('--device-map', rule, '--max-gpu-mem', '64GiB', '--max-host-mem', '4GiB',
                 '--max-disk-offload', '20GiB', '--disk-offload-gpu-cache-experts', '316')
        _, opts = self.launch_options(flags)
        self.assertEqual((opts['device_map'], opts['moe_cache_experts'], opts['max_disk_mem_gib']),
                         (rule, 316, 20))
        _, opts = self.launch_options(('--host-offload', '0', '--max-disk-offload', '20GiB'))
        self.assertEqual((opts['host_offload'], opts['max_disk_mem_gib']), (0, 20))

    def test_disk_ceiling_errors_do_not_import_gpu_code(self):
        for options in (('--max-disk-offload', '-1GiB'), ('--max-disk-offload', '0.1B'),
                        ('--device-map', 'head=disk'),
                        ('--disk-offload', '8GiB'), ('--max-disk-mem', '8GiB')):
            with self.subTest(options=options):
                result = self.run_cli('MODEL', *options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn('CLI loaded GPU code', result.stderr)

    def test_host_and_disk_budgets_are_independent(self):
        from snowllm.hub.recipes import Recipe
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(
            max_host_mem_gib=8, max_disk_mem_gib=20)))
        _, kw = self.launch_options(recipe=recipe)
        self.assertEqual((kw['max_host_mem_gib'], kw['max_disk_mem_gib']), (8, 20))
        _, kw = self.launch_options(('--max-host-mem', '.5', '--max-disk-offload', '12GiB'), recipe)
        self.assertEqual((kw['max_host_mem_util'], kw['max_disk_mem_gib']), (.5, 12))
        _, kw = self.launch_options(('--host-offload', '4GiB'), SimpleNamespace(
            id='local', serve_as='model', defaults=dict(device_map='experts:2', offload_ratio=.1)))
        self.assertEqual((kw['device_map'], kw['offload_ratio']), ('', None))

    def test_host_amount_errors_do_not_import_gpu_code(self):
        for options in (('--host-offload', '-1GiB'), ('--host-offload', '0.1B'),
                        ('--host-offload', '8GiB', '--offload-ratio', '.1'),
                        ('--host-offload', '8GiB', '--device-map', 'experts:2')):
            with self.subTest(options=options):
                result = self.run_cli('MODEL', *options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('--host-offload', result.stderr)
                self.assertNotIn('CLI loaded GPU code', result.stderr)

    def test_host_allocator_is_independent_of_offload_defaults(self):
        from snowllm.hub.recipes import Recipe
        from snowllm.errors import SnowLLMError
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(host_alloc=True)))
        _, kw = self.launch_options(recipe=recipe)
        self.assertTrue(kw['host_alloc'])
        _, kw = self.launch_options(('--no-host-alloc',), recipe)
        self.assertFalse(kw['host_alloc'])
        _, kw = self.launch_options(('--max-disk-offload', '4GiB'), recipe)
        self.assertFalse(kw['host_alloc'])
        recipe = SimpleNamespace(id='local', serve_as='model', defaults=dict(
            device_map='auto', host_offload='4GiB', max_disk_mem_gib=8, moe_cache_mode='auto'))
        _, kw = self.launch_options(('--host-alloc',), recipe)
        self.assertTrue(kw['host_alloc'])
        self.assertEqual((kw['device_map'], kw['host_offload'], kw['max_disk_mem_gib'], kw['moe_cache_mode']),
                         ('', None, None, 'all'))
        for defaults in (dict(host_alloc=True, host_offload=0), dict(host_alloc=True, max_disk_mem_gib=8),
                         dict(host_alloc=True, device_map='auto'), dict(host_alloc='true')):
            with self.subTest(defaults=defaults), self.assertRaises(SnowLLMError):
                Recipe(dict(id='local', repo='a/b', defaults=defaults))

    def test_host_allocator_conflicts_fail_without_gpu_imports(self):
        for options in (('--host-offload', '0'), ('--max-disk-offload', '8GiB'), ('--device-map', 'auto'),
                        ('--offload-ratio', '0'), ('--moe-cache-experts', '12'),
                        ('--moe-cache-mode', 'auto')):
            with self.subTest(options=options):
                result = self.run_cli('MODEL', '--host-alloc', *options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('--host-alloc', result.stderr)
                self.assertNotIn('CLI loaded GPU code', result.stderr)

    def test_invalid_build_does_not_change_the_active_memory_budget(self):
        from snowllm import capacity, cli
        from snowllm.errors import SnowLLMError
        previous = capacity.budget
        self.addCleanup(capacity.configure, previous)
        with self.assertRaises(SnowLLMError):
            cli.build('MODEL', 1, 128, None, None, 0, None,
                      max_gpu_mem_util=.5, host_alloc=True, host_offload=0)
        self.assertIs(capacity.budget, previous)

    def test_deepseek_400k_recipe_and_adaptive_override(self):
        import json
        from snowllm.hub.recipes import Recipe
        recipe = Recipe(json.loads((Path(__file__).parents[1] / 'recipes' /
                         'deepseek-v4-flash-iq2-xxs-400k.json').read_text()))
        args, kw = self.launch_options(recipe=recipe)
        self.assertEqual(args[1:3], (1, 409600))
        self.assertEqual(kw['prefill_chunk'], 8192)
        self.assertEqual(kw['device_map'], 'auto')
        self.assertEqual(kw['max_gpu_mem_util'], .95)
        self.assertEqual(kw['prefix_memory_ratio'], 0.)
        self.assertTrue(kw['dspark_adaptive'])
        _, kw = self.launch_options(('--no-dspark-adaptive',), recipe)
        self.assertFalse(kw['dspark_adaptive'])

    def test_dflash_adaptive_reaches_model_build(self):
        _, kw = self.launch_options(('--dflash', '/tmp/dflash', '--dflash-adaptive'))
        self.assertTrue(kw['dflash_adaptive'])
        self.assertFalse(kw['dspark_adaptive'])

    def test_adaptive_recipe_and_explicit_fixed_depth(self):
        from snowllm.hub.recipes import catalogue
        by_id = {entry.id: entry for entry in catalogue(bundle=True)}
        for quant in ('q3-k-xl', 'iq4-xs'):
            fixed = by_id[f'qwen3.8-flash-next-{quant}-ud3.1']
            adaptive = by_id[f'qwen3.8-flash-next-{quant}-mtp-adaptive-ud3.1']
            for recipe, flags, expected in ((fixed, (), (2, None)), (adaptive, (), (7, True)),
                    (adaptive, ('--num-spec', '0'), (0, None)),
                    (adaptive, ('--no-mtp-adaptive', '--num-spec', '2'), (2, False))):
                _, options = self.launch_options(flags, recipe)
                self.assertEqual((options['num_spec'], options['mtp_adaptive']), expected)
                self.assertFalse(options['mtp_prompt_lookup'])
                self.assertFalse(options['mtp_tool_draft'])
                self.assertFalse(options['dflash_adaptive'])
        _, options = self.launch_options(('--no-mtp-prompt-lookup', '--no-mtp-tool-draft'), adaptive)
        self.assertTrue(options['mtp_adaptive'])
        self.assertFalse(options['mtp_prompt_lookup'])
        self.assertFalse(options['mtp_tool_draft'])

    def test_mtp_startup_tip_names_only_disabled_helpers(self):
        from snowllm import cli

        for adaptive, lookup, tool, expected in (
                (False, False, False, ()), (True, True, True, ()),
                (True, False, False, ('--mtp-prompt-lookup', '--mtp-tool-draft')),
                (True, True, False, ('--mtp-tool-draft',)), (True, False, True, ('--mtp-prompt-lookup',))):
            with self.subTest(adaptive=adaptive, lookup=lookup, tool=tool), patch.object(cli, '_log') as log:
                cli._log_mtp_tip(SimpleNamespace(mtp_adaptive=adaptive, mtp_prompt_lookup=lookup, mtp_tool_draft=tool))
                if expected:
                    log.assert_called_once()
                    self.assertEqual(tuple(word for word in log.call_args.args[0].split() if word.startswith('--')), expected)
                else:
                    log.assert_not_called()

    def test_direct_launch_leaves_spec_helpers_off(self):
        for flags in ((), ('--mtp-adaptive', '--num-spec', '8'), ('--dflash', '/tmp/draft')):
            with self.subTest(flags=flags):
                _, options = self.launch_options(flags)
                self.assertFalse(options['mtp_prompt_lookup'])
                self.assertFalse(options['mtp_tool_draft'])

    @tags('hip_shim')
    def test_legacy_positional_dflash_arguments(self):
        from inspect import signature
        from snowllm import cli
        from snowllm.engine import Engine
        for method, key in ((cli.build, 'dflash'), (Engine.__init__, 'dflash_path')):
            bound = signature(method).bind_partial(*([None] * 12), 'draft.gguf', 8)
            bound.apply_defaults()
            self.assertEqual(bound.arguments[key], 'draft.gguf')
            self.assertEqual(bound.arguments['dflash_block'], 8)
            self.assertFalse(bound.arguments['mtp_adaptive'])

    def test_mtp_shortlist_modes_and_legacy_preset(self):
        from snowllm.hub.recipes import catalogue
        recipe = next(r for r in catalogue(bundle=True)
                      if r.id == 'qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive-shortlist')
        enable = '--mtp-head-shortlist'
        quant = '--mtp-head-shortlist-quant'
        for preset, flags, enabled, precision in (
            (None, (), False, None), (None, (enable,), True, None),
            (None, (enable, quant, 'q2'), True, 'q2'), (recipe, (), True, None),
            (recipe, (quant, 'q2'), True, 'q2'), (recipe, ('--no-mtp-head-shortlist',), False, None),
            (recipe, ('--num-spec', '0'), False, None),
        ):
            with self.subTest(flags=flags, preset=bool(preset)):
                _, options = self.launch_options(flags, preset)
                self.assertEqual(options['mtp_head_shortlist'], enabled)
                self.assertEqual(options['mtp_head_shortlist_quant'], precision)
        for flags in ((quant, 'q2'), (enable, '--num-spec', '0'), (enable, '--dflash', 'draft')):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.launch_options(flags)

    def test_mtp_prompt_lookup_reaches_model_build(self):
        _, kw = self.launch_options(('--num-spec', '7', '--mtp-prompt-lookup', '--mtp-head', 'heads/mtp.gguf'))
        self.assertEqual(kw['mtp_head'], 'heads/mtp.gguf')
        self.assertEqual(kw['num_spec'], 7)
        self.assertTrue(kw['mtp_prompt_lookup'])

    def test_mtp_tool_draft_reaches_model_build(self):
        _, kw = self.launch_options(('--num-spec', '7', '--mtp-tool-draft'))
        self.assertEqual(kw['num_spec'], 7)
        self.assertTrue(kw['mtp_tool_draft'])

    def test_generic_tool_draft_flag_and_legacy_alias_override_each_other(self):
        from snowllm.cli import parser
        p = parser()
        for disabled, enabled in (('--no-spec-tool-draft', '--mtp-tool-draft'),
                                  ('--no-mtp-tool-draft', '--spec-tool-draft')):
            self.assertFalse(p.parse_args(['MODEL', enabled, disabled]).mtp_tool_draft)
            self.assertTrue(p.parse_args(['MODEL', disabled, enabled]).mtp_tool_draft)

    def test_budgets_do_not_change_context_or_chunk(self):
        args, kw = self.launch_options(('--max-model-len', '32K', '--max-num-batched-tokens', '512',
                                        '--max-gpu-mem', '.4', '--max-host-mem', '.5'))
        self.assertEqual(args[2], 32768)
        self.assertEqual((kw['prefill_chunk'], kw['max_gpu_mem_util'], kw['max_host_mem_util']),
                         (512, .4, .5))
        self.assertNotIn('capacity_given', kw)
        args, kw = self.launch_options(('--max-host-mem', '12.5GiB'))
        self.assertEqual((args[2], kw['prefill_chunk']), (409600, 8192))
        self.assertEqual(kw['max_host_mem_gib'], 12.5)
        self.assertIsNone(kw['max_host_mem_util'])

    def test_host_budget_cli_overrides_either_recipe_budget(self):
        from snowllm.hub.recipes import Recipe
        from snowllm.errors import SnowLLMError
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(max_host_mem_util=.7)))
        _, kw = self.launch_options(('--max-host-mem', '16GiB'), recipe)
        self.assertEqual((kw['max_host_mem_gib'], kw['max_host_mem_util']), (16., None))
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(max_host_mem_gib=12.5)))
        _, kw = self.launch_options(recipe=recipe)
        self.assertEqual(kw['max_host_mem_gib'], 12.5)
        _, kw = self.launch_options(('--max-host-mem', '.6'), recipe)
        self.assertEqual((kw['max_host_mem_gib'], kw['max_host_mem_util']), (None, .6))
        for defaults in (dict(max_host_mem_util=.7, max_host_mem_gib=16),
                         dict(max_host_mem_gib=0), dict(max_gpu_mem_util=float('nan'))):
            with self.subTest(defaults=defaults), self.assertRaises(SnowLLMError):
                Recipe(dict(id='local', repo='a/b', defaults=defaults))

    def test_gpu_budget_cli_overrides_either_recipe_budget(self):
        from snowllm.hub.recipes import Recipe
        from snowllm.errors import SnowLLMError
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(max_gpu_mem_util=.7)))
        _, kw = self.launch_options(('--max-gpu-mem', '16GiB'), recipe)
        self.assertEqual((kw['max_gpu_mem_gib'], kw['max_gpu_mem_util']), (16., None))
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(max_gpu_mem_gib=12.5)))
        _, kw = self.launch_options(recipe=recipe)
        self.assertEqual(kw['max_gpu_mem_gib'], 12.5)
        _, kw = self.launch_options(('--max-gpu-mem', '.6'), recipe)
        self.assertEqual((kw['max_gpu_mem_gib'], kw['max_gpu_mem_util']), (None, .6))
        args, kw = self.launch_options(('--max-gpu-mem', '12.5GiB', '--max-host-mem', '16GiB'))
        self.assertEqual((args[2], kw['prefill_chunk']), (409600, 8192))
        self.assertEqual((kw['max_gpu_mem_gib'], kw['max_host_mem_gib']), (12.5, 16))
        with self.assertRaises(SnowLLMError):
            Recipe(dict(id='local', repo='a/b', defaults=dict(max_gpu_mem_util=.7, max_gpu_mem_gib=16)))

    def test_disk_max_is_a_budget_and_overrides_fixed_recipe_cache(self):
        from snowllm.hub.recipes import Recipe
        from snowllm.errors import SnowLLMError
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(moe_cache_experts=64)))
        _, kw = self.launch_options(('--max-disk-offload', '12GiB'), recipe)
        self.assertEqual(kw['max_disk_mem_gib'], 12)
        self.assertEqual(kw['moe_cache_experts'], 0)
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(max_disk_mem_gib=12)))
        _, kw = self.launch_options(('--moe-cache-experts', '32'), recipe)
        self.assertEqual(kw['max_disk_mem_gib'], 12)
        self.assertEqual(kw['moe_cache_experts'], 32)
        _, kw = self.launch_options(('--host-alloc',), recipe)
        self.assertIsNone(kw['max_disk_mem_gib'])
        with self.assertRaises(SnowLLMError):
            Recipe(dict(id='local', repo='a/b', defaults=dict(max_disk_mem_gib=12, host_alloc=True)))

    def test_memory_budget_errors_do_not_import_gpu_code(self):
        for pool in ('gpu', 'host', 'disk'):
            for suffix in ('util', 'gib'):
                result = self.run_cli('MODEL', f'--max-{pool}-mem-{suffix}', '.9')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn('CLI loaded GPU code', result.stderr)
        result = self.run_cli('MODEL', '--gpu-memory-utilization', 'nan')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertNotIn('CLI loaded GPU code', result.stderr)

    def test_legacy_gpu_util_alias_preserves_recipe_overrides(self):
        from snowllm.hub.recipes import Recipe
        for defaults in (dict(max_gpu_mem_gib=16), dict(max_gpu_mem_util=.9)):
            recipe = Recipe(dict(id='local', repo='a/b', defaults=defaults))
            _, canonical = self.launch_options(('--max-gpu-mem', '.6'), recipe)
            _, legacy = self.launch_options(('--gpu-memory-utilization', '.6'), recipe)
            self.assertEqual(legacy, canonical)
            self.assertEqual(legacy['max_gpu_mem_util'], .6)
            self.assertIsNone(legacy['max_gpu_mem_gib'])

    def test_unified_memory_limits_reach_the_correct_budget_in_bytes(self):
        from snowllm.capacity import MemoryBudget
        for value, expected in (('20GB', 20_000_000_000), ('20GiB', 20 << 30),
                                ('12.5GB', 12_500_000_000), ('1B', 1)):
            with self.subTest(value=value):
                _, kw = self.launch_options(('--max-gpu-mem', value, '--max-host-mem', value,
                                              '--max-disk-offload', value))
                budget = MemoryBudget(**{k: v for k, v in kw.items() if k.startswith('max_')
                                          and '_mem_' in k})
                self.assertEqual(budget.gpu_limit(32 << 30), expected)
                self.assertEqual(budget.host_limit(32 << 30), expected)
                self.assertEqual(budget.disk_limit(), expected)
        _, kw = self.launch_options(('--max-gpu-mem', '.9', '--max-host-mem', '1'))
        self.assertEqual((kw['max_gpu_mem_util'], kw['max_host_mem_util']), (.9, 1.))
        self.assertIsNone(kw['max_gpu_mem_gib'])
        self.assertIsNone(kw['max_host_mem_gib'])

    def test_unified_memory_limits_replace_either_recipe_budget(self):
        from snowllm.hub.recipes import Recipe
        for pool in ('gpu', 'host'):
            for defaults in ({f'max_{pool}_mem_util': .7}, {f'max_{pool}_mem_gib': 16}):
                recipe = Recipe(dict(id='local', repo='a/b', defaults=defaults))
                _, kw = self.launch_options((f'--max-{pool}-mem', '20GiB'), recipe)
                self.assertEqual((kw[f'max_{pool}_mem_util'], kw[f'max_{pool}_mem_gib']), (None, 20))
                _, kw = self.launch_options((f'--max-{pool}-mem', '.6'), recipe)
                self.assertEqual((kw[f'max_{pool}_mem_util'], kw[f'max_{pool}_mem_gib']), (.6, None))
        recipe = Recipe(dict(id='local', repo='a/b', defaults=dict(moe_cache_experts=64)))
        _, kw = self.launch_options(('--max-disk-offload', '20GiB'), recipe)
        self.assertEqual(kw['max_disk_mem_gib'], 20)
        self.assertEqual(kw['moe_cache_experts'], 0)

    def test_unified_memory_limit_errors_do_not_import_gpu_code(self):
        for options in (('--max-gpu-mem', '20'), ('--max-host-mem', 'nan'),
                        ('--max-host-mem', '0GB'), ('--max-gpu-mem', '-1'),
                        ('--max-gpu-mem', '20G'), ('--max-disk-offload', '.9'),
                        ('--max-disk-offload', '20'), ('--max-disk-offload', 'NaN'),
                        ('--max-gpu-mem', '.9', '--gpu-memory-utilization', '.8'),
                        ('--device-map', 'experts=disk,experts.down=host'),
                        ('--max-disk-offload', '20GB', '--host-alloc')):
            with self.subTest(options=options):
                result = self.run_cli('MODEL', *options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn('CLI loaded GPU code', result.stderr)

    def run_cli(self, *args):
        code = '''
import importlib.abc
import sys
class NoGPU(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith(("snowllm.engine", "snowllm.ops", "snowllm._capi")):
            raise AssertionError("CLI loaded GPU code: " + fullname)
sys.meta_path.insert(0, NoGPU())
from snowllm.cli import main
sys.argv = ["snowllm", *sys.argv[1:]]
main()
'''
        return subprocess.run([sys.executable, '-c', code, *args],
                              cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, timeout=15)

    def test_discovery_without_gpu(self):
        for args in ((), ('--help',), ('webui', '--help'), ('--managed-worker', '--help')):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, '')
                self.assertIn('webui', result.stdout)
                if args != ('webui', '--help'):
                    self.assertIn('--max-gpu-mem ', result.stdout)
                    self.assertNotIn('--gpu-memory-utilization', result.stdout)
                    self.assertIn('--dflash', result.stdout)

    def test_management_help_without_gpu(self):
        for command in ('load', 'unload', 'default'):
            with self.subTest(command=command):
                result = self.run_cli(command, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, '')
                self.assertIn('MODEL_ID', result.stdout)

    def test_bundle_flag_and_prefix_resolve_without_gpu_or_server_catalogue(self):
        from snowllm.hub import recipes
        with contextlib.redirect_stderr(io.StringIO()):
            entry = next(r for r in recipes.catalogue(bundle=True) if r.servable)
        with tempfile.TemporaryDirectory() as root, patch.dict('os.environ', {
                'SNOWLLM_MODELS': root, 'SNOWLLM_RECIPES_URL': str(Path(root) / 'missing.json')}):
            for args in (('--bundle', entry.id), (entry.ref,)):
                with self.subTest(args=args):
                    result = self.run_cli(*args)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(recipes.BUNDLE_HELP, result.stderr.splitlines()[0])
                    self.assertIn(f'snowllm pull {entry.ref}', result.stderr)

    def test_model_help_without_gpu(self):
        result = self.run_cli('MODEL', '--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertIn('--max-gpu-mem ', result.stdout)
        self.assertIn('--max-host-mem ', result.stdout)
        self.assertIn('--max-disk-offload ', result.stdout)
        for pool in ('gpu', 'host', 'disk'):
            self.assertNotIn(f'--max-{pool}-mem-gib', result.stdout)
            self.assertNotIn(f'--max-{pool}-mem-util', result.stdout)
        self.assertNotIn('--gpu-memory-utilization', result.stdout)
        self.assertNotIn('--gpu-mem-max-util', result.stdout)
        self.assertNotIn('--cpu-mem-max-', result.stdout)
        self.assertIn('--dflash', result.stdout)

    def test_version_without_gpu(self):
        from snowllm._version import __version__
        result = self.run_cli('--version')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertEqual(result.stdout, f'snowllm {__version__}\n')

    def test_invalid_options_without_gpu(self):
        result = self.run_cli('--unknown')
        self.assertEqual(result.returncode, 2)
        self.assertIn('unrecognized arguments', result.stderr)

    def test_webui_arguments(self):
        from snowllm.daemon.cli import parser
        args = parser().parse_args(['webui', '--no-browser'])
        self.assertIsNone(args.action)
        self.assertTrue(args.no_browser)
        args = parser().parse_args(['webui', 'logs', '--admin-port', '9001'])
        self.assertEqual(args.action, 'logs')
        self.assertEqual(args.admin_port, 9001)


if __name__ == '__main__':
    unittest.main()
