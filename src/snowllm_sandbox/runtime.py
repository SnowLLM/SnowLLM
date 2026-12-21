# SPDX-License-Identifier: Apache-2.0
import argparse
from contextlib import contextmanager, ExitStack, suppress
from dataclasses import dataclass
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

from . import releases, usage
from .bridge import background, output
from .gpu import TARGETS, detect_target
from .managed import Environment, active_version
from .model_files import linked
from .term import shell_command
from ._version import SANDBOX_ABI

AMD = 'https://repo.amd.com/rocm/whl-multi-arch/'
ROCM = '7.14.0'
ROCM_SHA256 = '77c622d8eef7bf7fa1af70d410a05a621abbd2baaf53e52ab268dc6d140e15b2'


@cache
def warn_long_paths():
    if sys.platform != 'win32':
        return
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\FileSystem') as key:
            value, kind = winreg.QueryValueEx(key, 'LongPathsEnabled')
            if kind == winreg.REG_DWORD and value == 1:
                return
    except FileNotFoundError:
        pass
    except OSError:
        return
    print('Warning: Windows long paths are disabled. Long ROCm file paths may cause installation or startup to fail. '
          'See https://snowllm.dev/docs/guides/windows-pagefile#long-paths', file=sys.stderr, flush=True)


def options():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--runtime-version', type=releases.exact_version, metavar='VERSION',
                        help='select an exact SnowLLM version')
    parser.add_argument('--runtime-dir', type=Path, metavar='DIR',
                        help='directory for managed Runtime environments')
    return parser


def managed_dir(directory=None):
    if path := directory or os.getenv('SNOWLLM_SANDBOX_HOME'):
        return Path(path).expanduser().resolve()
    if os.name == 'nt':
        return (Path(os.environ['LOCALAPPDATA']) / 'SnowLLM/sandbox').resolve()
    path = Path(os.getenv('XDG_DATA_HOME', Path.home() / '.local/share')) / 'snowllm/sandbox'
    return path.expanduser().resolve()


def interpreter(root):
    return root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def state_directory(directory, root, models, check_access):
    state = managed_dir(directory) / 'webui'
    if linked(state):
        raise ValueError('Sandbox state must be a private directory, not a link')
    check_access(state)
    for other in (root, *models):
        if state.is_relative_to(other) or other.is_relative_to(state):
            raise ValueError('Keep sandbox state separate from the Runtime and model directories')
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    return state


def installed_version(root, check_access):
    check_access(root)
    if not (root / 'pyvenv.cfg').is_file() or not interpreter(root).is_file():
        return None
    # Even a version query executes code from the untrusted venv.
    probe = ("from snowllm import _version; print(getattr(_version, 'SANDBOX_ABI', 0)); "
             "import runpy; runpy.run_module('snowllm.cli', run_name='__main__')")
    with launch(root, ['-c', probe, '--version'], check_access=check_access, probe=True) as process:
        if process.wait(timeout=15):
            return None
        result = process.stdout.read(128)
    match = re.fullmatch(rb'([0-9]{1,9})\r?\nsnowllm ([0-9a-z.]{1,64})\r?\n?', result)
    if match and releases.valid(version := match[2].decode('ascii')):
        abi = int(match[1])
        if abi != SANDBOX_ABI:
            raise RuntimeError(f'SnowLLM {version} reports Sandbox ABI {abi or "unknown"}, '
                               f'expected {SANDBOX_ABI}. Run snowllm-sandbox install to select a compatible Runtime.')
        return version


def ensure(check_access=None, opts=None, leases=None, *, status=False):
    pinned = None if status else opts.runtime_version
    directory = None if status else opts.runtime_dir
    external = directory is None and os.getenv('SNOWLLM_RUNTIME')
    base = managed_dir(directory)
    version = pinned or (None if external else active_version(base))
    interactive = not status and sys.stdin and sys.stdin.isatty() and sys.stderr.isatty()
    if not external and not version:
        if not interactive:
            message = 'SnowLLM Runtime is not installed. Run ' + shell_command(
                ['snowllm-sandbox', 'install'] + (['--runtime-dir', str(base)] if directory else []))
            if status:
                return message
            raise RuntimeError(message)
        version = releases.latest()
    root = Path(external).expanduser().resolve() if external else base / version
    env = Environment(root.parent, root.name) if releases.valid(root.name) else None
    managed = env and (env.record.is_file() if external else env.present())
    with ExitStack() as probe:
        if managed:
            probe.enter_context(env.using())
        current = installed_version(root, check_access or access_check()) if managed or external else None
        if current and (not version or current == version):
            if status:
                return f'SnowLLM Runtime {current} is installed. Run snowllm-sandbox webui.'
            opts.runtime_version = current
            leases.enter_context(probe.pop_all())
            return root

    reason = f'Found SnowLLM {current}. Requested {version}.' if current else f'Cannot verify SnowLLM in {root}.'
    if external:
        message = f'{reason} Check SNOWLLM_RUNTIME (externally managed) or use --runtime-dir.'
    else:
        if not managed:
            reason = 'SnowLLM Runtime is not installed.'
        command = ['snowllm-sandbox', 'install'] + (['--force'] if managed else [])
        if not status:
            command.extend(['--runtime-version', version, '--runtime-dir', str(root.parent)])
        example = shell_command(command)
        message = f'{reason} Run {example}.'
    if status:
        return message
    if external or managed or not interactive:
        raise RuntimeError(message)
    warn_long_paths()
    target = detect_target(example)
    print(f'{reason}\nInstall SnowLLM {version} for {target} under {root.parent} and continue? [y/N] ',
          end='', file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() not in ('y', 'yes'):
        raise RuntimeError(f'Runtime unchanged. Run {example}')
    provision(root.parent, version, target, check_access, activate=not pinned)
    receipt = leases.enter_context(env.using())
    if receipt['target'] != target or installed_version(root, check_access) != version:
        raise RuntimeError('Runtime changed during startup. Please retry.')
    opts.runtime_version = version
    return root


def access_check(config=None, admin_file=None, source=None):
    from .hub import recipes
    from .settings import default_config_path, hf_token_path, read_config, recipes_source

    if config is None:
        config = read_config()
        source = recipes_source(values=config)[0]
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
    tokens.add(hf_token_path(path))
    files = [('host configuration', path.resolve())]
    if source:
        catalogue = recipes.cached_at(source) if source.startswith(('http://', 'https://')) else Path(source)
        files.append(('host catalogue', catalogue.resolve()))
    for label, paths in [('management key', admin), ('Hugging Face credentials', tokens)]:
        for file in paths:
            files.append((label, file.resolve()))
            with suppress(FileNotFoundError):
                info = file.stat()
                # Path resolution cannot locate the other names of a hard-linked key.
                if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                    raise ValueError(f'Refusing hard-linked {label}. Use a private credential file.')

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
def launch(root, args, *, check_access, models=(), catalogue=None, state=None, install=None, pipes=False, probe=False,
           launcher=False):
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
    executable = sys._base_executable if launcher or (install and install.bootstrap) else interpreter(root)
    pip = install and args[:2] == ['-m', 'pip']
    terminal = sys.stdout.isatty() and sys.stderr.isatty() and os.getenv('TERM') not in ('dumb', 'unknown')
    progress = pip and terminal
    if terminal and not install and not probe and not os.getenv('NO_COLOR'):
        env['FORCE_COLOR'] = '1'
    if install:
        env['PIP_CONFIG_FILE'] = os.devnull
        if progress:
            # pip's Rich renderer sees a pipe, even when the launcher has a terminal.
            columns = shutil.get_terminal_size().columns
            env.update(TERM='xterm', FORCE_COLOR='1', COLUMNS=str(min(columns, 512)))
        if install.target:
            env['ROCM_SDK_TARGET_FAMILY'] = install.target
    if sys.platform == 'linux':
        from .linux import spawn
    elif sys.platform == 'win32':
        from .windows import spawn
        if pip:
            args = ['-c', _WINDOWS_TEMP + _RUN_PIP, *args[2:]]
    else:
        raise RuntimeError('SnowLLM Sandbox requires Linux or Windows')
    process = spawn(root, [str(executable), '-I', *args], env, models, catalogue, install, pipes,
                    memory_limit(), check_access, probe)
    consoles = []
    try:
        for stream, console in [(process.stderr, sys.stderr), (None if pipes or probe else process.stdout, sys.stdout)]:
            if stream:
                consoles.append(background(copy_console, stream, console, progress))
        yield process
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if pipes:
            with suppress(OSError):
                process.stdin.close()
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
    paths = sorted(folder.glob('*.whl'))
    if not paths or any(linked(path) or not path.is_file() for path in paths):
        raise ValueError('expected regular wheel files')
    return paths


def stage(root, args, permissions, check_access, label):
    if permissions.online:
        print(f'{label}...', flush=True)
    try:
        code = run(root, args, install=permissions, check_access=check_access)
    except OSError as exc:
        raise RuntimeError(f'{label} failed in the installation sandbox: {exc}') from exc
    if code:
        raise RuntimeError(f'{label} failed in the installation sandbox (exit code {code})')


# On Windows mkdir(0o700) replaces the inherited AppContainer ACL, locking pip out of its own temp dirs.
_WINDOWS_TEMP = """
import os, pathlib, sys
_temp = pathlib.Path(os.environ['TEMP'])
_mkdir = os.mkdir
def mkdir(path, mode=0o777, *, dir_fd=None):
    if mode == 0o700 and pathlib.Path(os.fsdecode(path)).is_relative_to(_temp):
        mode = 0o777
    return _mkdir(path, mode, dir_fd=dir_fd)
os.mkdir = mkdir
"""

_RUN_PIP = """
import runpy
runpy.run_module('pip', run_name='__main__', alter_sys=True)
"""

_INSTALL_BUNDLED_PIP = _WINDOWS_TEMP + """
import ensurepip
wheel, = pathlib.Path(ensurepip.__file__).with_name('_bundled').glob('pip-*.whl')
sys.path.insert(0, str(wheel))
sys.argv[1:] = ['--isolated', '--disable-pip-version-check', 'install', '--ignore-installed',
                '--no-index', '--no-deps', '--no-cache-dir', str(wheel)]
""" + _RUN_PIP

# Run the pinned archive's PEP 517 backend in the offline AppContainer without nested pip processes.
_WINDOWS_ROCM_BUILD = _WINDOWS_TEMP + """
import contextlib, hashlib, io, shutil, tarfile, zipfile
archive, digest, deps, dest = sys.argv[1:]
with open(archive, 'rb') as f:
    data = f.read(1 << 20)
if hashlib.sha256(data).hexdigest() != digest:
    sys.exit('Unexpected ROCm source archive checksum')
# Each build already runs in a fresh, private AppContainer working directory.
wheel, = pathlib.Path(deps).glob('setuptools-*.whl')
with zipfile.ZipFile(wheel) as package:
    package.extractall(_temp)
with tarfile.open(fileobj=io.BytesIO(data)) as source:
    source.extractall(_temp, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
sys.path.insert(0, str(_temp))
from setuptools.build_meta import build_wheel
os.chdir(_temp / pathlib.Path(archive).name.removesuffix('.tar.gz'))
output = _temp / 'dist'
with contextlib.redirect_stdout(io.StringIO()):
    name = build_wheel(str(output))
shutil.copyfile(output / name, pathlib.Path(dest) / name)
print('Built', name)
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
    cache.mkdir(mode=0o700, exist_ok=True)
    if linked(cache) or not cache.is_dir():
        raise ValueError('the sandbox pip cache must be a dedicated directory')
    config = pip_config()
    if config:
        check_access(config)
        if config.is_relative_to(cache):
            raise ValueError('keep pip configuration outside the writable sandbox pip cache')
    sources, built = directory.parent / 'sources', directory.parent / 'built'
    sources.mkdir()
    built.mkdir()
    archive = sources / f'rocm-{ROCM}.tar.gz'
    pip = ['-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-input']
    fetch = [*pip, '--cache-dir', str(cache), 'download', '--only-binary=:all:']
    stage(root, ['-c', _FETCH_ROCM, AMD + archive.name, ROCM_SHA256, str(archive)],
          Install(write=(sources,), online=True), check_access, 'ROCm source download')
    # pip checks the parent of --dest even when the directory already exists.
    deps = sources / 'deps'
    stage(root, [*fetch, '--dest', str(deps), '--index-url', AMD, 'setuptools>=70.2,<82'],
          Install(write=(sources, cache), online=True), check_access, 'Build dependency download')
    if sys.platform == 'win32':
        build = ['-c', _WINDOWS_ROCM_BUILD, str(archive), ROCM_SHA256, str(deps), str(built)]
    else:
        build = [*pip, 'wheel', '--no-cache-dir', '--no-deps', '--no-index', '--find-links', str(deps),
                 '--wheel-dir', str(built), str(archive)]
    stage(root, build, Install(read=(sources,), write=(built,), target=target), check_access, 'Offline ROCm build')
    output = wheel_files(built)
    if len(output) != 1 or not output[0].name.startswith(f'rocm-{ROCM}-'):
        raise RuntimeError('unexpected ROCm wheel')
    torch = f'torch[device-{target}]==2.12.0+rocm{ROCM}'
    vision = f'torchvision==0.27.0+rocm{ROCM}'
    files = directory / 'files'
    fetch += ['--dest', str(files)]
    stage(root, [*fetch, '--index-url', AMD, str(output[0]), torch, vision],
          Install(read=(built,), write=(directory, cache), online=True), check_access, 'AMD wheel download')
    resolved = [str(path) for path in wheel_files(files)]
    stage(root, [*fetch, *resolved, f'snowllm=={version}'],
          Install(write=(directory, cache), online=True, config=config), check_access, 'SnowLLM wheel download')
    return files


def uninstall(argv):
    from .settings import models_directories

    parser = argparse.ArgumentParser(prog='snowllm-sandbox uninstall', parents=[options()], allow_abbrev=False,
                                     description='Remove one managed Runtime. Defaults to the active version.')
    parser.add_argument('-y', '--yes', action='store_true', help='skip confirmation')
    args = parser.parse_args(argv)
    if os.getenv('SNOWLLM_RUNTIME') and args.runtime_dir is None:
        parser.error('SNOWLLM_RUNTIME is externally managed. Specify --runtime-dir to select a managed installation.')
    base = managed_dir(args.runtime_dir)
    version = args.runtime_version or active_version(base)
    if not version:
        print('No active Runtime. Use --runtime-version VERSION to remove a specific installation.')
        return 0
    env = Environment(base, version)
    access_check()(env.root)
    if any(path.is_relative_to(env.root) for path in models_directories()[0]):
        raise RuntimeError('Move the configured model directory outside the Runtime before uninstalling.')
    env.uninstall(yes=args.yes)
    return 0


def install(argv, action='install'):
    parser = argparse.ArgumentParser(prog='snowllm-sandbox ' + action, parents=[options()], allow_abbrev=False)
    parser.add_argument('--pre', action='store_true', help='include development releases in index selection')
    parser.add_argument('--target', choices=TARGETS, help='GPU target (default: auto-detect)')
    parser.add_argument('--force', action='store_true', help='reinstall this version even if already installed')
    parser.add_argument('--wheelhouse', type=Path, help='install an already resolved local wheel set offline')
    parser.add_argument('--sha256', type=Path, help='trusted sha256sum manifest for every wheel')
    args = parser.parse_args(argv)
    check_access = access_check()
    if os.getenv('SNOWLLM_RUNTIME') and args.runtime_dir is None:
        parser.error('unset SNOWLLM_RUNTIME or specify --runtime-dir to manage a private environment')
    warn_long_paths()
    try:
        if args.pre and (args.runtime_version or args.wheelhouse):
            parser.error('--pre applies only to index selection')
        base = managed_dir(args.runtime_dir)
        version = args.runtime_version
        if not version and args.wheelhouse:
            matches = [path.name.split('-')[1] for path in wheel_files(args.wheelhouse)
                       if path.name.startswith('snowllm-')]
            if len(matches) != 1 or not releases.valid(matches[0]):
                raise ValueError('Provide exactly one SnowLLM Runtime wheel.')
            version = matches[0]
        if not version:
            current = active_version(base)
            version = current if args.force and current else releases.latest(args.pre)
            if current and releases.rank(current) > releases.rank(version):
                raise RuntimeError(f'Active Runtime {current} is newer than {version}. '
                                   'Use --runtime-version for an explicit downgrade.')
        target = args.target
        if not args.wheelhouse and not target:
            target = detect_target(parser.prog)
            print(f'Detected GPU target: {target}', flush=True)
        provision(base, version, target, check_access,
                  args.wheelhouse, args.sha256, force=args.force)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


def validate(root, version, check_access):
    actual = installed_version(root, check_access)
    if actual != version:
        found = actual or 'no verifiable version'
        raise RuntimeError(f'Expected SnowLLM {version}, found {found}. Use --force to reinstall.')
    if run(root, ['-m', 'pip', '--isolated', 'check'], check_access=check_access):
        raise RuntimeError('Runtime dependency check failed. Use --force to reinstall.')


def provision(base, version, target, check_access, wheelhouse=None, sha256=None, *, force=False, activate=True):
    from .hub.download import digest
    base.mkdir(parents=True, mode=0o700, exist_ok=True)
    env = Environment(base, version)
    check_access(env.root)
    check_access(env.backup)
    sources = wheel_files(wheelhouse) if wheelhouse else []
    if sources:
        devices = {name for path in sources for name in TARGETS
                   if path.name.lower().startswith(('rocm_sdk_device_' + name + '-', 'amd_torch_device_' + name + '-'))}
        if len(devices) > 1 or (devices and target and target not in devices):
            raise ValueError('Provide wheels for a single matching GPU target.')
        target = next(iter(devices), target)
    checksums = sha256.read_bytes() if sha256 else None
    manifest_hash = hashlib.sha256(checksums).hexdigest() if checksums is not None else None
    root = env.root
    with env.install(target, manifest_hash, force=force, activate=activate) as fresh:
        if not fresh:
            validate(root, version, check_access)
            print(f'SnowLLM {version} is already installed. Using {root}.', file=sys.stderr)
            return root
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            wheels = Path(tmp) / 'wheels'
            wheels.mkdir()
            create_environment(root, check_access)
            if sources:
                for src in sources:
                    shutil.copyfile(src, wheels / src.name)
            else:
                print(f'Preparing SnowLLM {version} and {target} wheels...', flush=True)
                wheels = download(root, wheels, base / 'pip-cache', target, version, check_access)
            paths = wheel_files(wheels)
            if checksums is not None:
                hashes = {name: value for value, name in
                          (row.split(maxsplit=1) for row in checksums.decode().splitlines() if row.strip())}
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
            validate(root, version, check_access)
    print(f'SnowLLM {version} Runtime ready.', file=sys.stderr)
    return root
