# SPDX-License-Identifier: Apache-2.0
import argparse
from contextlib import ExitStack, closing
import http.client
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlencode
import webbrowser

from . import __version__
from .bridge import Bridge, background, output
from .control import advertised_url, arguments, local_host, management_request
from .access import auth_enabled, is_loopback, read_key, startup_key


def client(args, defaults=None):
    command, *rest = args
    parser = argparse.ArgumentParser(prog='snowllm-sandbox ' + command, allow_abbrev=False)
    parser.add_argument('--admin-host', default='127.0.0.1')
    parser.add_argument('--admin-port', '--port', type=int, default=8001)
    parser.add_argument('--admin-api-key-file', type=Path)
    if defaults:
        parser.set_defaults(admin_host=defaults.admin_host, admin_port=defaults.admin_port,
                            admin_api_key_file=defaults.admin_api_key_file)
    arguments(parser, command)
    trailing = []
    if command == 'load' and '--' in rest:
        index = rest.index('--')
        rest, trailing = rest[:index], rest[index + 1:]
    opts, extra = parser.parse_known_args(rest)
    if not 0 < opts.admin_port <= 65535 or not opts.admin_host.strip():
        parser.error('invalid management address or port')
    if extra and command != 'load':
        parser.error('unexpected arguments: ' + ' '.join(extra))
    method, path, body, params = management_request(parser, command, opts, extra + trailing)
    if params:
        path += '?' + urlencode(params)
    headers = {'Content-Type': 'application/json'}
    if key := read_key(parser, opts.admin_api_key_file, admin=True):
        headers['Authorization'] = 'Bearer ' + key
    with closing(http.client.HTTPConnection(local_host(opts.admin_host), opts.admin_port, timeout=15)) as conn:
        conn.request(method, '/daemon/' + path,
                     json.dumps(body) if body is not None else None, headers)
        with conn.getresponse() as response:
            data = response.read().decode()
            if command == 'logs' and response.status == 200:
                data = json.loads(data)['text']
            output(sys.stdout)((data + '\n').encode())
            return int(response.status >= 400)


def listener(stack, server, handler, host, port, key):
    class Listener(server):
        address_family = socket.AF_INET6 if ':' in host else socket.AF_INET
        allow_reuse_address = os.name != 'nt'
        daemon_threads = True
        slots = threading.BoundedSemaphore(32)

        def process_request(self, request, address):
            if not self.slots.acquire(blocking=False):
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, address)
            except BaseException:
                self.slots.release()
                raise

        def process_request_thread(self, request, address):
            try:
                super().process_request_thread(request, address)
            finally:
                self.slots.release()

    instance = stack.enter_context(Listener((host, port), handler, bind_and_activate=False))
    instance.server_bind()
    instance.host = host
    if not key and not is_loopback(instance.server_address[0]):
        name, option = (('Web UI and management API', '--enable-webui-auth') if server is ThreadingHTTPServer
                        else ('Inference API', '--enable-api-auth'))
        print(f'Warning: {name} listening on {host}:{port} without authentication. '
              f'Use {option} to require a key.', file=sys.stderr)
    return instance


def parse_launch(argv):
    from . import runtime
    webui = argv[0] == 'webui'
    parser = argparse.ArgumentParser(prog='snowllm-sandbox webui' if webui else 'snowllm-sandbox',
                                     allow_abbrev=False, add_help=webui, parents=[runtime.options()] if webui else [])
    parser.add_argument('--host', help='host address for the inference API (default 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8000, help='inference API port (default 8000)')
    parser.add_argument('--api-key-file', type=Path)
    parser.add_argument('--enable-api-auth', action=argparse.BooleanOptionalAction)
    if webui:
        parser.add_argument('--admin-host', default='127.0.0.1', help='Web UI address (default 127.0.0.1)')
        parser.add_argument('--admin-port', type=int, default=8001, help='Web UI port (default 8001)')
        parser.add_argument('--admin-api-key-file', type=Path)
        parser.add_argument('--enable-auth', action='store_true')
        parser.add_argument('--enable-webui-auth', action=argparse.BooleanOptionalAction)
        parser.add_argument('--no-browser', action='store_true')
        storage = parser.add_mutually_exclusive_group()
        storage.add_argument('--models-dir')
        storage.add_argument('--models-dirs', nargs='+')
        parser.add_argument('--catalogue')
        parser.add_argument('--load-timeout', type=float, default=600)
        parser.add_argument('action', nargs=argparse.REMAINDER)
        opts = parser.parse_args(argv[1:])
        if opts.action and opts.action[0] not in ('load', 'unload', 'status', 'default', 'logs', 'pull'):
            parser.error('unknown Web UI command: ' + opts.action[0])
        if opts.enable_auth:
            opts.enable_api_auth = opts.enable_webui_auth = True
        forwarded = ['webui', '--no-browser', '--no-show-keys', '--load-timeout', str(opts.load_timeout)]
    else:
        parser.set_defaults(admin_port=8001, admin_host='127.0.0.1', models_dirs=None, models_dir=None, catalogue=None)
        opts, forwarded = parser.parse_known_args([] if argv[0] == '--' else argv)
    if webui and not opts.action and opts.admin_port == opts.port:
        parser.error('management and inference ports must be different')
    if (opts.host is not None and not opts.host.strip()) or not opts.admin_host.strip():
        parser.error('empty listener address')
    if not 0 < opts.port <= 65535 or not 0 < opts.admin_port <= 65535:
        parser.error('invalid port')
    return parser, opts, forwarded


def guest_ports(api, admin):
    if sys.platform != 'win32':
        return api, admin
    with socket.socket() as first, socket.socket() as second:
        first.bind(('127.0.0.1', 0))
        second.bind(('127.0.0.1', 0))
        return first.getsockname()[1], second.getsockname()[1]


def guest_args(argv, forwarded, opts, ports, key_file):
    webui = argv[0] == 'webui'
    flags = ['--api-key-file', str(key_file)] if key_file else []
    # Preserve native argument ordering when no address or key path needs rewriting.
    if webui or opts.host or ports[0] != opts.port or opts.api_key_file:
        argv = forwarded
        if webui or opts.host:
            flags += ['--host', '127.0.0.1']
        flags += ['--port', str(ports[0])]
        if webui:
            flags += ['--admin-host', '127.0.0.1', '--admin-port', str(ports[1])]
    index = argv.index('--') if '--' in argv else len(argv)
    return [*argv[:index], *flags, *argv[index:]]


def start_listener(stack, server, bridge):
    server.bridge = bridge
    server.server_activate()
    background(server.serve_forever, .1)
    stack.callback(server.shutdown)


def wait_for_admin(process, bridge):
    from .management import request

    for _ in range(300):
        if bridge.timed_out:
            raise TimeoutError('IPC bridge write timed out')
        if process.poll() is not None:
            raise RuntimeError('Runtime exited during startup')
        try:
            with request(bridge, 'GET', '/daemon/status', timeout=2) as response:
                if response.status == 200:
                    break
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(.1)
    else:
        raise RuntimeError('Runtime failed to start')
    with request(bridge, 'GET', '/daemon/recipes?bundle=true') as response:
        return json.loads(response.read(4 << 20)).get('load_defaults', {})


def serve(argv):
    from . import runtime, usage
    from .management import Management, report
    from .router import Admin, Inference
    from .settings import default_config_path, models_directories, read_config, recipes_source

    if argv[0] != 'webui':
        selection, argv = runtime.options().parse_known_args(argv)
        if not argv:
            raise ValueError('specify webui, a model, or -- followed by a Runtime command')
    else:
        selection = None
    raw, webui = argv[0] == '--', argv[0] == 'webui'
    parser, opts, forwarded = parse_launch(argv)
    if webui and opts.action:
        return client(opts.action, opts)
    if raw:
        argv = argv[1:]

    config = read_config()
    source, source_type = recipes_source(values=config, override=opts.catalogue)
    check_access = runtime.access_check(config, opts.admin_api_key_file if webui else None, source)
    selection = selection or opts
    root = runtime.ensure(check_access, selection)
    if webui:
        print(f'SnowLLM Sandbox {__version__} | SnowLLM Runtime {selection.runtime_version}')
        print('Runtime directory:', root, flush=True)
    if argv == ['--version']:
        print('snowllm', selection.runtime_version)
        return 0
    if not webui and (not argv or argv[0] == '--version' or '--help' in argv or '-h' in argv):
        return runtime.run(root, ['-m', 'snowllm.cli', *argv], check_access=check_access)

    def key(file, active, admin=False):
        enabled = auth_enabled(parser, active, config, admin=admin)
        value, path = startup_key(parser, file, default_config_path(), config, enabled=enabled, admin=admin)
        if path:
            print('Key file:', path, flush=True)
        return value

    roots, _ = models_directories(values=config, override=opts.models_dirs or opts.models_dir)
    check_access(root)
    for directory in roots:
        if directory in (Path.home(), Path(directory.anchor)) or directory in root.parents or root == directory:
            parser.error(f'choose a dedicated models directory: {directory}')
        check_access(directory)
        directory.mkdir(parents=True, exist_ok=True)

    state = runtime.state_directory(selection.runtime_dir, root, roots, check_access)
    with ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        catalogue = folder / 'catalogue/recipes.json'
        if any(folder.resolve().is_relative_to(directory) for directory in [root, *roots]):
            raise ValueError('Keep the launcher temporary directory outside shared paths')
        manager = Management(roots, folder, catalogue, None if source_type == 'default' else source)
        stack.callback(manager.cancel)
        if raw or argv[0] in ('bench', '--managed-worker'):
            return runtime.run(root, ['-m', 'snowllm.cli', *argv], check_access=check_access,
                               models=roots, catalogue=catalogue, state=state)
        host = opts.host or '127.0.0.1'
        api_key = key(opts.api_key_file, opts.enable_api_auth)
        key_file = None
        if api_key:
            key_file = catalogue.parent / 'inference.key'
            key_file.write_text(api_key, encoding='ascii')
        api = listener(stack, socketserver.ThreadingTCPServer, Inference, host, opts.port, api_key)
        if webui:
            admin_key = key(opts.admin_api_key_file, opts.enable_webui_auth, True)
            if admin_key and admin_key == api_key:
                parser.error('management and inference keys must be different')
            admin = listener(stack, ThreadingHTTPServer, Admin, opts.admin_host, opts.admin_port, admin_key)
            admin.manager, admin.key = manager, admin_key
            admin.api_url = advertised_url(host, opts.port)

        ports = guest_ports(opts.port, opts.admin_port)
        args = guest_args(argv, forwarded, opts, ports, key_file)
        script = Path(__file__).with_name('bridge.py').read_text(encoding='utf-8')
        process = stack.enter_context(runtime.launch(root, ['-S', '-c', script, *map(str, ports), *args],
                                                      check_access=check_access, models=roots,
                                                      catalogue=catalogue, state=state, pipes=True))
        bridge = Bridge(process.stdout, process.stdin)
        stack.callback(bridge.shutdown)
        reader = background(bridge.read)
        start_listener(stack, api, bridge)
        if webui:
            admin.defaults = wait_for_admin(process, bridge)
            start_listener(stack, admin, bridge)
            url = advertised_url(opts.admin_host, opts.admin_port)
            print('SnowLLM Sandbox API:', admin.api_url + '/v1')
            print('SnowLLM Sandbox Web UI:', url, flush=True)
            if not opts.no_browser:
                background(webbrowser.open, url)
        else:
            print('SnowLLM Sandbox API:', advertised_url(host, opts.port) + '/v1', file=sys.stderr, flush=True)
        if usage.enabled():
            stop = threading.Event()
            stack.callback(stop.set)
            background(report, bridge, stop, api_key, selection.runtime_version)
        while process.poll() is None:
            if bridge.timed_out:
                raise TimeoutError('IPC bridge write timed out')
            if not reader.is_alive():
                return process.wait(timeout=2)
            time.sleep(.1)
        reader.join(timeout=2)
        return process.returncode


def main():
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    args = sys.argv[1:]
    try:
        if args[:1] in (['install'], ['upgrade']):
            from . import runtime
            return runtime.install(args[1:], args[0])
        if args[:1] in (['recipes'], ['pull']):
            from .hub import recipes
            return recipes.main(args[0], args[1:])
        if args == ['--version']:
            print('snowllm-sandbox', __version__)
            return 0
        if not args or args in (['-h'], ['--help']):
            from . import runtime
            print('snowllm-sandbox install | upgrade | recipes | pull | webui | status | load | unload | default')
            print('Install or launch with --runtime-version VERSION and --runtime-dir DIR.')
            print(f'Default SnowLLM Runtime: {runtime.__version__}')
            print('Other commands run as snowllm inside the offline sandbox.')
            print('Use -- for raw CLI passthrough without port forwarding.')
            return 0
        if args[0] in ('status', 'load', 'unload', 'default'):
            return client(args)
        return serve(args)
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, http.client.HTTPException) as exc:
        print(f'snowllm-sandbox: {exc}', file=sys.stderr)
        return 1
