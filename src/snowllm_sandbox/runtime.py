# SPDX-License-Identifier: Apache-2.0
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid

from . import usage
from .bridge import background, output
from ._version import __version__

TARGETS = ('gfx1103', 'gfx1150', 'gfx1151', 'gfx1152', 'gfx1153')
AMD = 'https://repo.amd.com/rocm/whl-multi-arch/'
ROCM = '7.14.0'
ROCM_SHA256 = '77c622d8eef7bf7fa1af70d410a05a621abbd2baaf53e52ab268dc6d140e15b2'
DEFAULT_TARGET = 'gfx1151'
VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:\.(?:dev|post)[0-9]+)?')


def exact_version(value):
    if len(value) > 64 or not VERSION.fullmatch(value):
        raise argparse.ArgumentTypeError('expected an exact SnowLLM version, e.g. 0.4.8.dev4')
    return value


def options():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--runtime-version', type=exact_version, default=__version__, metavar='VERSION',
                        help=f'exact SnowLLM version (default {__version__})')
    parser.add_argument('--runtime-dir', type=Path, metavar='DIR',
                        help='directory for managed Runtime environments and their active selection')
    return parser


def home():
    if path := os.getenv('SNOWLLM_SANDBOX_HOME'):
        return Path(path).expanduser().resolve()
    if os.name == 'nt':
        return Path(os.environ['LOCALAPPDATA']) / 'SnowLLM' / 'sandbox'
    return Path(os.getenv('XDG_DATA_HOME', Path.home() / '.local/share')) / 'snowllm/sandbox'


def interpreter(root):
    return root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def managed_dir(directory):
    return (directory or home()).expanduser().resolve()


def state_directory(directory, root, models, check_access):
    from .model_files import linked
    state = managed_dir(directory) / 'webui'
    if linked(state):
        raise ValueError('Sandbox state must be a private directory, not a link')
    check_access(state)
    for other in (root, *models):
        if state.is_relative_to(other) or other.is_relative_to(state):
            raise ValueError('Keep sandbox state separate from the Runtime and model directories')
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    return state


def active(base):
    pointer = base / 'active'
    if not pointer.exists():
        return None
    name = pointer.read_text().strip()
    if not name or Path(name).name != name or name in ('.', '..') or (base / name).resolve().parent != base:
        raise RuntimeError(f'invalid Runtime selection in {pointer}')
    return base / name


def installed_version(root, check_access):
    check_access(root)
    if not (root / 'pyvenv.cfg').is_file() or not interpreter(root).is_file():
        return None
    # Even a version query executes code from the untrusted venv.
    with launch(root, ['-m', 'snowllm.cli', '--version'], check_access=check_access, probe=True) as process:
        try:
            if process.wait(timeout=15):
                return None
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Runtime version check timed out inside the sandbox') from exc
        result = process.stdout.read(128)
    if result.isascii() and result.startswith(b'snowllm '):
        value = result.decode('ascii').removeprefix('snowllm ').removesuffix('\n').removesuffix('\r')
        if len(value) <= 64 and VERSION.fullmatch(value):
            return value
    return None


def ensure(check_access, opts):
    version = opts.runtime_version
    external = os.getenv('SNOWLLM_RUNTIME') if opts.runtime_dir is None else None
    if external:
        root = Path(external).expanduser().resolve()
    else:
        base = managed_dir(opts.runtime_dir)
        root = active(base)
    current = installed_version(root, check_access) if root else None
    if current == version:
        return root
    if current:
        reason = f'Found SnowLLM {current} in {root}. Requested {version}.'
    elif root:
        reason = f'Cannot verify SnowLLM in {root} inside the sandbox.'
    else:
        reason = 'No managed SnowLLM Runtime is installed.'
    if external:
        raise RuntimeError(f'{reason} SNOWLLM_RUNTIME is externally managed. Select a matching venv built '
                           'with the same base Python or use --runtime-dir for a managed installation.')
    action = 'upgrade' if root else 'install'
    command = ['snowllm-sandbox', action, '--runtime-version', version, '--runtime-dir', str(base),
               '--target', DEFAULT_TARGET]
    example = subprocess.list2cmdline(command) if os.name == 'nt' else shlex.join(command)
    print(reason, file=sys.stderr)
    if sys.stdin and sys.stdin.isatty() and sys.stderr.isatty():
        print(f'Install SnowLLM {version} for {DEFAULT_TARGET} in a new environment under {base} '
              'and continue? [y/N] ', end='', file=sys.stderr, flush=True)
        if sys.stdin.readline().strip().lower() in ('y', 'yes'):
            return provision(base, version, DEFAULT_TARGET, check_access)
    raise RuntimeError(f'Runtime unchanged. To {action}, run {example}')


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


@dataclass(frozen=True)
class Install:
    read: tuple = ()
    write: tuple = ()
    bootstrap: bool = False
    online: bool = False
    config: Path | None = None
    target: str | None = None


@contextmanager
def launch(root, args, *, check_access, models=(), catalogue=None, state=None, install=None, pipes=False, probe=False):
    env = dict(USER='sandbox', PYTHONIOENCODING='utf-8', SNOWLLM_NO_UPDATE_CHECK='1',
               SNOWLLM_SANDBOX_CHILD='1', SNOWLLM_TELEMETRY_CHILD='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    if not usage.enabled():
        env['SNOWLLM_NO_USAGE_STATS'] = '1'
    if catalogue:
        env['SNOWLLM_RECIPES_URL'] = str(catalogue)
    if state:
        env['SNOWLLM_CONFIG'] = str(state / 'config.json')
    if models:
        env['SNOWLLM_MODEL_DIRS'] = json.dumps(list(map(str, models)))
    executable = interpreter(root)
    progress = bool(install and args[:2] == ['-m', 'pip'] and sys.stdout.isatty() and sys.stderr.isatty()
                    and os.getenv('TERM') not in ('dumb', 'unknown'))
    if install:
        env['PIP_CONFIG_FILE'] = os.devnull
        if progress:
            # pip's Rich renderer sees a pipe, even when the launcher has a terminal.
            columns = shutil.get_terminal_size().columns
            env.update(TERM='xterm', FORCE_COLOR='1', COLUMNS=str(min(columns, 512)))
        if install.bootstrap:
            executable = Path(sys._base_executable)
        if install.target:
            env['ROCM_SDK_TARGET_FAMILY'] = install.target
    if sys.platform == 'linux':
        from .linux import spawn
    elif sys.platform == 'win32':
        from .windows import spawn
    else:
        raise RuntimeError('SnowLLM Sandbox requires Linux or Windows')
    process = spawn(root, [str(executable), '-I', *args], env, models, catalogue, install, pipes,
                    memory_limit(), check_access, probe)
    consoles = []
    try:
        if process.stderr:
            consoles.append(background(copy_console, process.stderr, sys.stderr, progress))
        if not pipes and not probe and process.stdout:
            consoles.append(background(copy_console, process.stdout, sys.stdout, progress))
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
        if pipes or probe:
            process.stdout.close()
        for thread in consoles:
            thread.join(timeout=2)


def copy_console(source, stream, progress=False):
    write = output(stream, progress=progress)
    with source:
        while data := source.read1(65536):
            write(data)
            stream.flush()


def run(root, args, **kwargs):
    with launch(root, args, **kwargs) as process:
        return process.wait()


def pip_config():
    if path := os.getenv('PIP_CONFIG_FILE'):
        if path == os.devnull:
            return None
        config = Path(path).expanduser().resolve()
        if not config.is_file():
            raise ValueError('PIP_CONFIG_FILE must point to a regular file')
        return config
    user = Path.home()
    if os.name == 'nt':
        paths = [Path(sys.prefix) / 'pip.ini', Path(os.environ['APPDATA']) / 'pip/pip.ini',
                 user / 'pip/pip.ini', Path(os.environ['PROGRAMDATA']) / 'pip/pip.ini']
    else:
        paths = [Path(sys.prefix) / 'pip.conf', Path(os.getenv('XDG_CONFIG_HOME', user / '.config')) / 'pip/pip.conf',
                 user / '.pip/pip.conf', Path('/etc/pip.conf')]
    return next((path.resolve() for path in paths if path.is_file()), None)


def wheel_files(folder):
    from .model_files import linked
    paths = sorted(folder.glob('*.whl'))
    if not paths or any(linked(path) or not path.is_file() for path in paths):
        raise ValueError('expected regular wheel files')
    return paths


def stage(root, args, permissions, check_access, label):
    if run(root, args, install=permissions, check_access=check_access):
        raise RuntimeError(f'{label} failed in the installation sandbox')


# Avoid the nested ensurepip process tree on the AppContainer's private desktop.
_INSTALL_BUNDLED_PIP = """
import ensurepip, pathlib, runpy, sys
wheel, = pathlib.Path(ensurepip.__file__).with_name('_bundled').glob('pip-*.whl')
sys.path.insert(0, str(wheel))
sys.argv[1:] = ['--isolated', '--disable-pip-version-check', 'install', '--ignore-installed',
                '--no-index', '--no-deps', '--no-cache-dir', str(wheel)]
runpy.run_module('pip', run_name='__main__', alter_sys=True)
"""


def create_environment(root, check_access):
    args = ['-S', '-m', 'venv']
    if sys.platform == 'win32':
        args.append('--without-pip')
    stage(root, [*args, str(root)], Install(write=(root,), bootstrap=True), check_access, 'Runtime creation')
    if sys.platform == 'win32':
        stage(root, ['-c', _INSTALL_BUNDLED_PIP], Install(write=(root,)), check_access, 'Offline pip installation')


# Fetching the archive directly avoids running its metadata hook in a networked process.
_FETCH_ROCM = """
import hashlib, pathlib, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=60) as response:
    data = response.read(1 << 20)
if hashlib.sha256(data).hexdigest() != sys.argv[2]:
    sys.exit('Unexpected ROCm source archive checksum')
pathlib.Path(sys.argv[3]).write_bytes(data)
"""


def download(root, directory, cache, target, version, check_access):
    from .model_files import linked
    cache.mkdir(mode=0o700, exist_ok=True)
    if linked(cache) or not cache.is_dir():
        raise ValueError('the sandbox pip cache must be a dedicated directory')
    config = pip_config()
    if config:
        check_access(config)
        if config.is_relative_to(cache):
            raise ValueError('keep pip configuration outside the writable sandbox pip cache')
    sources = directory.parent / 'sources'
    sources.mkdir()
    built = directory.parent / 'built'
    built.mkdir()
    archive = sources / f'rocm-{ROCM}.tar.gz'
    pip = ['-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-input']
    fetch = [*pip, '--cache-dir', str(cache), 'download', '--only-binary=:all:']
    stage(root, ['-c', _FETCH_ROCM, AMD + archive.name, ROCM_SHA256, str(archive)],
          Install(write=(sources,), online=True), check_access, 'ROCm source download')
    stage(root, [*fetch, '--dest', str(sources), '--index-url', AMD, 'setuptools>=70.2,<82'],
          Install(write=(sources, cache), online=True), check_access, 'Build dependency download')
    stage(root, [*pip, 'wheel', '--no-cache-dir', '--no-deps', '--no-index', '--find-links', str(sources),
                 '--wheel-dir', str(built), str(archive)],
          Install(read=(sources,), write=(built,), target=target), check_access, 'Offline ROCm build')
    output = wheel_files(built)
    if len(output) != 1 or not output[0].name.startswith(f'rocm-{ROCM}-'):
        raise RuntimeError('unexpected ROCm wheel')
    torch = f'torch[device-{target}]==2.12.0+rocm{ROCM}'
    vision = f'torchvision==0.27.0+rocm{ROCM}'
    fetch += ['--dest', str(directory)]
    stage(root, [*fetch, '--index-url', AMD, str(output[0]), torch, vision],
          Install(read=(built,), write=(directory, cache), online=True), check_access, 'AMD wheel download')
    resolved = [str(path) for path in wheel_files(directory)]
    stage(root, [*fetch, *resolved, f'snowllm=={version}'],
          Install(write=(directory, cache), online=True, config=config), check_access, 'SnowLLM wheel download')


def install(argv, action='install'):
    from .settings import read_config, recipes_source
    parser = argparse.ArgumentParser(prog='snowllm-sandbox ' + action, parents=[options()], allow_abbrev=False)
    parser.add_argument('--target', choices=TARGETS, default=DEFAULT_TARGET)
    parser.add_argument('--wheelhouse', type=Path, help='install an already resolved local wheel set offline')
    parser.add_argument('--sha256', type=Path, help='trusted sha256sum manifest for every wheel')
    args = parser.parse_args(argv)
    config = read_config()
    check_access = access_check(config, source=recipes_source(values=config)[0])
    if os.getenv('SNOWLLM_RUNTIME') and args.runtime_dir is None:
        parser.error('unset SNOWLLM_RUNTIME or specify --runtime-dir to manage a private environment')
    try:
        provision(managed_dir(args.runtime_dir), args.runtime_version, args.target, check_access,
                  args.wheelhouse, args.sha256)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


def provision(base, version, target, check_access, wheelhouse=None, sha256=None):
    if sys.platform == 'linux' and not shutil.which('bwrap'):
        raise RuntimeError('Bubblewrap (bwrap) is required before installing a Runtime')
    if sys.platform not in ('linux', 'win32'):
        raise RuntimeError('SnowLLM Sandbox requires Linux or Windows')
    base.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        wheels = Path(tmp) / 'wheels'
        wheels.mkdir()
        root = base / f'{version}-{uuid.uuid4().hex}'
        root.mkdir(mode=0o700)
        try:
            create_environment(root, check_access)
            if wheelhouse:
                for src in wheel_files(wheelhouse):
                    shutil.copyfile(src, wheels / src.name)
            else:
                print(f'Preparing SnowLLM {version} and {target} wheels...', flush=True)
                download(root, wheels, base / 'pip-cache', target, version, check_access)
            paths = wheel_files(wheels)
            if sha256:
                hashes = {name: digest for digest, name in
                          (row.split(maxsplit=1) for row in sha256.read_text().splitlines() if row.strip())}
                from .hub.download import digest
                for path in paths:
                    if digest(path) != hashes.get(path.name):
                        raise ValueError(f'missing or incorrect hash for {path.name}')
            print(f'Installing offline into {root} ...', flush=True)
            pip = ['-m', 'pip', '--isolated', '--disable-pip-version-check', 'install',
                   '--no-index', '--no-deps', '--no-cache-dir', '--only-binary=:all:']
            manifest = wheels / 'install.txt'
            with manifest.open('x', encoding='utf-8') as out:
                out.writelines(path.as_uri() + '\n' for path in paths)
            stage(root, [*pip, '-r', str(manifest)], Install(read=(wheels,), write=(root,)),
                  check_access, 'Offline wheel installation')
            if run(root, ['-m', 'pip', '--isolated', 'check'], check_access=check_access):
                raise RuntimeError('Runtime validation failed')
            actual = installed_version(root, check_access)
            if actual != version:
                raise RuntimeError(f'Expected SnowLLM {version}, found {actual or "no verifiable version"}')
            pointer = Path(tmp) / 'active'
            pointer.write_text(root.name)
            pointer.replace(base / 'active')
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        print(f'SnowLLM {version} Runtime ready.', file=sys.stderr)
    return root
