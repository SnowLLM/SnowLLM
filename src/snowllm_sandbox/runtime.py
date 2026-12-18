# SPDX-License-Identifier: Apache-2.0
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
import venv

from . import usage
from .bridge import background, output
from ._version import __version__

TARGETS = ('gfx1103', 'gfx1150', 'gfx1151', 'gfx1152', 'gfx1153')
AMD = 'https://repo.amd.com/rocm/whl-multi-arch/'


def home():
    if path := os.getenv('SNOWLLM_SANDBOX_HOME'):
        return Path(path).expanduser().resolve()
    if os.name == 'nt':
        return Path(os.environ['LOCALAPPDATA']) / 'SnowLLM' / 'sandbox'
    return Path(os.getenv('XDG_DATA_HOME', Path.home() / '.local/share')) / 'snowllm/sandbox'


def interpreter(root):
    return root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def active():
    if custom := os.getenv('SNOWLLM_RUNTIME'):
        root = Path(custom).expanduser().resolve()
    else:
        pointer = home() / 'active'
        name = pointer.read_text().strip() if pointer.exists() else ''
        if not name or Path(name).name != name or name in ('.', '..'):
            return None
        root = home() / name
    if not (root / 'pyvenv.cfg').is_file() or not interpreter(root).is_file():
        raise RuntimeError(f'invalid Runtime venv: {root}')
    return root


def ensure(check_access):
    if not (root := active()):
        install([], check_access=check_access)
        root = active()
    return root


def access_check(config, admin_file=None, source=None):
    from .hub import recipes
    from .settings import default_config_path

    path = default_config_path()
    admin = [path.parent / 'keys/admin.key']
    configured = config.get('admin_api_key_file')
    if isinstance(configured, str) and configured.strip():
        admin.append(path.parent / Path(configured).expanduser())
    if admin_file:
        admin.append(admin_file.expanduser())
    tokens = {recipes.token_path(), Path.home() / '.cache/huggingface/token'}
    if hf_path := os.getenv('HF_TOKEN_PATH'):
        tokens.add(Path(hf_path).expanduser())
    tokens.update(p.with_name('stored_tokens') for p in list(tokens))
    protected = {'management key': admin, 'Hugging Face credentials': tokens}
    for label, paths in protected.items():
        for file in paths:
            try:
                info = file.stat()
            except FileNotFoundError:
                continue
            # Path resolution cannot locate the other names of a hard-linked key.
            if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                raise ValueError(f'Refusing hard-linked {label}. Use a private credential file.')
    protected['host configuration'] = [path]
    if source:
        protected['host catalogue'] = [recipes.cached_at(source) if source.startswith(('http://', 'https://'))
                                       else Path(source)]
    files = [(label, file.resolve()) for label, paths in protected.items() for file in paths]

    def check(directory):
        shared = Path(directory).resolve()
        for label, file in files:
            if file.is_relative_to(shared):
                raise ValueError(f'Refusing to expose {label} to the Runtime. Keep it outside shared paths.')

    return check


def memory_limit():
    value = os.getenv('SNOWLLM_SANDBOX_MEMORY_MIB')
    if value is None:
        return None
    maximum = sys.maxsize >> 20
    if not (value.isascii() and value.isdecimal() and len(value) <= len(str(maximum)) and 0 < int(value) <= maximum):
        raise ValueError(f'SNOWLLM_SANDBOX_MEMORY_MIB must be an integer from 1 to {maximum}')
    return int(value) << 20


@contextmanager
def launch(root, args, *, check_access, models=(), catalogue=None, install=None, pipes=False):
    env = dict(USER='sandbox', PYTHONIOENCODING='utf-8', SNOWLLM_NO_UPDATE_CHECK='1',
               SNOWLLM_SANDBOX_CHILD='1', SNOWLLM_TELEMETRY_CHILD='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    if not usage.enabled():
        env['SNOWLLM_NO_USAGE_STATS'] = '1'
    if catalogue:
        env['SNOWLLM_RECIPES_URL'] = str(catalogue)
    if models:
        env['SNOWLLM_MODEL_DIRS'] = json.dumps(list(map(str, models)))
    if sys.platform == 'linux':
        from .linux import spawn
    elif sys.platform == 'win32':
        from .windows import spawn
    else:
        raise RuntimeError('SnowLLM Sandbox requires Linux or Windows')
    process = spawn(root, [str(interpreter(root)), '-I', *args], env, models, catalogue, install, pipes,
                    memory_limit(), check_access)
    consoles = []
    try:
        if process.stderr:
            consoles.append(background(copy_console, process.stderr, sys.stderr))
        if not pipes and process.stdout:
            consoles.append(background(copy_console, process.stdout, sys.stdout))
        yield process
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if pipes:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            process.stdout.close()
        for thread in consoles:
            thread.join(timeout=2)


def copy_console(source, stream):
    write = output(stream)
    with source:
        while data := source.read1(65536):
            write(data)
            stream.flush()


def run(root, args, **kwargs):
    with launch(root, args, **kwargs) as process:
        return process.wait()


def download(directory, target):
    pip = [sys.executable, '-I', '-m', 'pip', '--isolated', 'download', '--only-binary=:all:',
           '--dest', str(directory)]
    torch = f'torch[device-{target}]==2.12.0+rocm7.14.0'
    vision = 'torchvision==0.27.0+rocm7.14.0'
    subprocess.run([*pip, '--index-url', AMD, torch, vision], check=True)
    # Preserve AMD's resolved wheels when adding the remaining PyPI dependencies.
    resolved = sorted(map(str, directory.glob('*.whl')))
    subprocess.run([*pip, *resolved, f'snowllm=={__version__}'], check=True)


def install(argv, action='install', *, check_access=None):
    parser = argparse.ArgumentParser(prog='snowllm-sandbox ' + action)
    parser.add_argument('--target', choices=TARGETS, default='gfx1151')
    parser.add_argument('--wheelhouse', type=Path, help='install an already resolved local wheel set offline')
    parser.add_argument('--sha256', type=Path, help='trusted sha256sum manifest for every wheel')
    args = parser.parse_args(argv)
    if check_access is None:
        from .settings import read_config, recipes_source
        config = read_config()
        check_access = access_check(config, source=recipes_source(values=config)[0])
    if os.getenv('SNOWLLM_RUNTIME'):
        parser.error('unset SNOWLLM_RUNTIME to manage a private environment')
    if sys.platform == 'linux' and not shutil.which('bwrap'):
        raise RuntimeError('Bubblewrap (bwrap) is required before installing a Runtime')
    if sys.platform not in ('linux', 'win32'):
        raise RuntimeError('SnowLLM Sandbox requires Linux or Windows')
    base = home()
    base.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        wheels = Path(tmp) / 'wheels'
        wheels.mkdir()
        if args.wheelhouse:
            for src in args.wheelhouse.glob('*.whl'):
                if not src.is_symlink():
                    shutil.copyfile(src, wheels / src.name)
        else:
            print(f'Downloading SnowLLM {__version__} and {args.target} wheels...', flush=True)
            download(wheels, args.target)
        paths = sorted(wheels.glob('*.whl'))
        if not paths:
            parser.error('the wheel directory is empty')
        if args.sha256:
            hashes = {name: digest for digest, name in
                      (row.split(maxsplit=1) for row in args.sha256.read_text().splitlines() if row.strip())}
            from .hub.download import digest
            for path in paths:
                if digest(path) != hashes.get(path.name):
                    parser.error(f'missing or incorrect hash for {path.name}')
        root = base / f'{__version__}-{uuid.uuid4().hex}'
        print(f'Installing offline into {root} ...', flush=True)
        try:
            venv.EnvBuilder(with_pip=True).create(root)
            # Never run the populated environment outside the sandbox.
            pip = ['-m', 'pip', '--isolated', '--disable-pip-version-check', 'install',
                   '--no-index', '--no-deps', '--no-cache-dir', '--only-binary=:all:']
            manifest = wheels / 'install.txt'
            manifest.write_text(''.join(path.as_uri() + '\n' for path in paths), encoding='utf-8')
            if run(root, [*pip, '-r', str(manifest)], install=wheels, check_access=check_access):
                raise RuntimeError('offline wheel installation failed')
            if (run(root, ['-m', 'pip', '--isolated', 'check'], check_access=check_access) or
                    run(root, ['-m', 'snowllm.cli', '--version'], check_access=check_access)):
                raise RuntimeError('Runtime validation failed')
            pointer = Path(tmp) / 'active'
            pointer.write_text(root.name)
            pointer.replace(base / 'active')
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        print('Runtime ready.')
    return 0
