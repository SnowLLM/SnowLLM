# SPDX-License-Identifier: Apache-2.0
import argparse
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from email.parser import BytesParser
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
import zipfile

from . import releases, usage
from .bridge import background, output
from .gpu import TARGETS, detect_target
from .managed import Environment, external_lease
from .model_files import linked
from ._version import __version__

AMD = 'https://repo.amd.com/rocm/whl-multi-arch/'
ROCM = '7.14.0'
TORCH = f'2.12.0+rocm{ROCM}'
VISION = f'0.27.0+rocm{ROCM}'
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


def options(command=None):
    parser = argparse.ArgumentParser(prog=f'snowllm-sandbox {command}' if command else None,
                                     add_help=bool(command), allow_abbrev=False)
    parser.add_argument('--runtime-dir', type=Path, metavar='DIR', help='override the managed Runtime directory')
    return parser


def managed_dir(directory=None):
    if path := directory or os.getenv('SNOWLLM_SANDBOX_HOME'):
        path = Path(path).expanduser().absolute()
        if linked(path):
            raise ValueError('Runtime directory must not be a link')
        return path.resolve()
    return Path(__file__).resolve().parents[1] / '.snowllm'


def data_dir(directory=None):
    if directory or os.getenv('SNOWLLM_SANDBOX_HOME'):
        return managed_dir(directory)
    if os.name == 'nt':
        return (Path(os.environ['LOCALAPPDATA']) / 'SnowLLM/sandbox').resolve()
    path = Path(os.getenv('XDG_DATA_HOME', Path.home() / '.local/share')) / 'snowllm/sandbox'
    return path.expanduser().resolve()


def interpreter(root):
    return root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def state_directory(directory, root, models, check_access):
    state = data_dir(directory) / 'webui'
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
    with launch(root, ['-m', 'snowllm.cli', '--version'], check_access=check_access, probe=True) as process:
        if process.wait(timeout=15):
            return None
        result = process.stdout.read(128)
    match = re.fullmatch(rb'snowllm ([0-9a-z.]{1,64})\r?\n?', result)
    if match and releases.valid(version := match[1].decode('ascii')):
        return version


def verify_external(root, check):
    actual = installed_version(root, check)
    if actual != __version__:
        raise RuntimeError(f'SNOWLLM_RUNTIME requires SnowLLM {__version__}, found {actual or "no verified version"} '
                           f'in {root}. Update the external environment or unset SNOWLLM_RUNTIME.')
    return actual


def external_root(directory):
    if not directory and (path := os.getenv('SNOWLLM_RUNTIME')):
        return Path(path).expanduser().resolve()


def check_ready(record, root):
    if not record or record['phase'] != 'ready' or not interpreter(root).is_file():
        raise RuntimeError('Runtime is incomplete. Run snowllm-sandbox install --force to rebuild.')
    if record.get('python') != sys.implementation.cache_tag:
        raise RuntimeError('Python ABI changed. Run snowllm-sandbox install --force to rebuild.')


def ensure(check_access, directory, leases):
    if root := external_root(directory):
        leases.enter_context(external_lease(root))
        verify_external(root, check_access)
        return root
    env = Environment(managed_dir(directory))
    current = env.read()
    if not current or current['version'] != __version__:
        provision(env, None, check_access, data_dir(directory))
    record = leases.enter_context(env.using())
    check_ready(record, env.root)
    if record['version'] != __version__ or installed_version(env.root, check_access) != __version__:
        raise RuntimeError('Cannot verify Runtime. Run snowllm-sandbox install --force to rebuild.')
    return env.root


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
    tokens |= {p.with_name('stored_tokens') for p in tokens}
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
    progress = pip and terminal and not probe
    if progress:
        # pip's Rich renderer sees a pipe, even when the launcher has a terminal.
        env.update(TERM='xterm', FORCE_COLOR='1', COLUMNS=str(min(shutil.get_terminal_size().columns, 512)))
    elif terminal and not install and not probe and not os.getenv('NO_COLOR'):
        env['FORCE_COLOR'] = '1'
    if install:
        env['PIP_CONFIG_FILE'] = os.devnull
        if install.target:
            env['ROCM_SDK_TARGET_FAMILY'] = install.target
    if sys.platform == 'linux':
        from .linux import spawn
    elif sys.platform == 'win32':
        from .windows import spawn
        if pip:
            setup = _WINDOWS_TEMP + (_WINDOWS_PIP_PROGRESS if progress else '')
            args = ['-c', setup + _RUN_PIP, *args[2:]]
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

_WINDOWS_PIP_PROGRESS = """
from contextlib import suppress
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding='utf-8')
# Rich must emit standard ANSI to the launcher pipe instead of calling Win32 console APIs on it.
with suppress(ImportError):
    from pip._vendor.rich import console
    console.WINDOWS = False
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


def download_config(cache, check_access):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if linked(cache) or not cache.is_dir():
        raise ValueError('the sandbox pip cache must be a dedicated directory')
    config = pip_config()
    if config:
        check_access(config)
        if config.is_relative_to(cache):
            raise ValueError('keep pip configuration outside the writable sandbox pip cache')
    return config


_PIP = ['-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-input']


def download_args(cache):
    return [*_PIP, '--cache-dir', str(cache), 'download', '--only-binary=:all:']


def _legacy_bundle(bundle):
    # Older wheels use PyTorch but did not list it in Requires-Dist.
    with zipfile.ZipFile(bundle) as archive:
        return 'snowllm/tensor/__init__.py' not in archive.namelist()


def _legacy_rocm(root, directory, cache, target, check_access):
    if not target:
        raise RuntimeError('Unknown GPU target. Run snowllm-sandbox install --force --target GFX.')
    sources, built = directory.parent / 'sources', directory.parent / 'built'
    sources.mkdir()
    built.mkdir()
    archive = sources / f'rocm-{ROCM}.tar.gz'
    fetch = download_args(cache)
    stage(root, ['-c', _FETCH_ROCM, AMD + archive.name, ROCM_SHA256, str(archive)],
          Install(write=(sources,), online=True), check_access, 'ROCm source download')
    # pip checks the parent of --dest even when the directory already exists.
    deps = sources / 'deps'
    stage(root, [*fetch, '--dest', str(deps), '--index-url', AMD, 'setuptools>=70.2,<82'],
          Install(write=(sources, cache), online=True), check_access, 'Build dependency download')
    if sys.platform == 'win32':
        build = ['-c', _WINDOWS_ROCM_BUILD, str(archive), ROCM_SHA256, str(deps), str(built)]
    else:
        build = [*_PIP, 'wheel', '--no-cache-dir', '--no-deps', '--no-index', '--find-links', str(deps),
                 '--wheel-dir', str(built), str(archive)]
    stage(root, build, Install(read=(sources,), write=(built,), target=target), check_access, 'Offline ROCm build')
    output = wheel_files(built)
    if len(output) != 1 or not output[0].name.startswith(f'rocm-{ROCM}-'):
        raise RuntimeError('unexpected ROCm wheel')
    return output[0]


def download(root, directory, cache, target, bundle, check_access):
    config = download_config(cache, check_access)
    if _legacy_bundle(bundle):
        wheel = _legacy_rocm(root, directory, cache, target, check_access)
        packages = [str(wheel), f'torch[device-{target}]=={TORCH}', f'torchvision=={VISION}']
        read = (wheel.parent,)
    else:
        packages = [f'rocm-sdk-core=={ROCM}']
        read = ()
    files = directory / 'files'
    fetch = [*download_args(cache), '--dest', str(files)]
    stage(root, [*fetch, '--index-url', AMD, *packages],
          Install(read=read, write=(directory, cache), online=True), check_access, 'AMD wheel download')
    shutil.copyfile(bundle, files / bundle.name)
    stage(root, [*fetch, *map(str, wheel_files(files))],
          Install(write=(directory, cache), online=True, config=config), check_access, 'SnowLLM wheel download')
    return files


def validate(root, check):
    if installed_version(root, check) != __version__:
        raise RuntimeError(f'Cannot verify SnowLLM {__version__}. Use --force to reinstall.')
    if run(root, ['-m', 'pip', '--isolated', 'check'], check_access=check):
        raise RuntimeError('Runtime dependency check failed. Use --force to reinstall.')


_RUNTIME_VERSIONS = {'rocm-sdk-core': ROCM}
_LEGACY_VERSIONS = {'torch': TORCH, 'torchvision': VISION, 'rocm': ROCM}
_INSPECT = """
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
import sys

def installed(name):
    with suppress(PackageNotFoundError):
        return version(name)

print(sys.version.split()[0])
for name in sys.argv[1].split(','):
    print(installed(name) or '-')
if specs := sys.argv[2:]:
    from packaging.requirements import Requirement
    for req in map(Requirement, specs):
        if req.marker and not req.marker.evaluate(dict(extra='')):
            print(0)
            continue
        current = installed(req.name)
        print(int(not current or not req.specifier.contains(current, prereleases=True)))
"""


def inspect_packages(root, check, bundle=None):
    specs = []
    if bundle:
        with zipfile.ZipFile(bundle) as archive:
            metadata = archive.read(f'snowllm-{__version__}.dist-info/METADATA')
        specs = BytesParser().parsebytes(metadata, headersonly=True).get_all('Requires-Dist', [])
    packages = _LEGACY_VERSIONS if _legacy_bundle(bundle or bundled_wheel()) else _RUNTIME_VERSIONS
    names = ('Python', *packages, 'snowllm-kernels')
    args = ['-c', _INSPECT, ','.join(names[1:]), *specs]
    with launch(root, args, check_access=check, probe=True) as process:
        if process.wait(timeout=30):
            raise RuntimeError('Cannot inspect Runtime packages. Run snowllm-sandbox install --force.')
        rows = process.stdout.read(1024 + 3 * len(specs)).splitlines()
    versions, flags = rows[:len(names)], rows[len(names):]
    if len(versions) != len(names) or not all(re.fullmatch(rb'[a-zA-Z0-9.+_-]{1,80}', v) for v in versions):
        raise RuntimeError('Invalid Runtime package versions.')
    # Only the trusted launcher supplies requirement strings to the online downloader.
    if len(flags) != len(specs) or any(flag not in (b'0', b'1') for flag in flags):
        raise RuntimeError('Invalid dependency check response.')
    missing = [spec for spec, flag in zip(specs, flags) if flag == b'1']
    return dict(zip(names, (v.decode('ascii') for v in versions))), missing


def info(directory):
    print(f'SnowLLM Sandbox {__version__}')
    external = external_root(directory)
    env = None if external else Environment(managed_dir(directory))
    root = external or env.root
    print('Runtime path:', root)
    lease = external_lease(root) if external else env.using()
    with lease as record:
        if external:
            print('Externally managed via SNOWLLM_RUNTIME')
        elif not record:
            print('Runtime is not installed. Run snowllm-sandbox install or snowllm webui.')
            return 0
        else:
            print('GPU target:', record['target'] or 'unknown')
            print('Disk usage:', env.size())
            try:
                check_ready(record, root)
            except RuntimeError as exc:
                print('Status:', exc)
                return 1
        check = access_check()
        actual = verify_external(root, check) if external else installed_version(root, check)
        if not actual:
            raise RuntimeError('Cannot verify Runtime. Run snowllm-sandbox install --force.')
        print('Runtime:', actual)
        print('Status:', 'ready' if actual == __version__ else f'update needed to {__version__}')
        packages, _ = inspect_packages(root, check)
        for name, value in packages.items():
            print(f'{name}: {value}')
    return 0


def manage(command, argv):
    parser = options(command)
    if command == 'info':
        return info(parser.parse_args(argv).runtime_dir)
    if command == 'uninstall':
        parser.add_argument('-y', '--yes', action='store_true', help='skip confirmation')
    else:
        parser.add_argument('--target', choices=TARGETS, help='GPU target (default: reuse or auto-detect)')
        parser.add_argument('--force', action='store_true', help='rebuild the Runtime from scratch')
        parser.add_argument('--wheelhouse', type=Path, help='install local wheels offline')
        parser.add_argument('--sha256', type=Path, help='trusted sha256sum manifest for the local wheels')
    args = parser.parse_args(argv)
    if external_root(args.runtime_dir):
        parser.error('SNOWLLM_RUNTIME is externally managed. Unset it or specify --runtime-dir.')
    env = Environment(managed_dir(args.runtime_dir))
    if command == 'uninstall':
        env.uninstall(access_check(), yes=args.yes)
        return 0
    if args.sha256 and not args.wheelhouse:
        parser.error('--sha256 requires --wheelhouse')
    try:
        provision(env, args.target, access_check(), data_dir(args.runtime_dir),
                  args.wheelhouse, args.sha256, force=args.force)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


def bundled_wheel():
    path = Path(__file__).with_name('bundle') / f'snowllm-{__version__}-py3-none-any.whl'
    if linked(path) or not path.is_file():
        raise RuntimeError('Missing bundled Runtime wheel. Reinstall snowllm-sandbox.')
    return path


def local_wheels(source, folder, target, manifest):
    from .hub.download import digest
    files = [shutil.copyfile(path, folder / path.name) for path in wheel_files(source)]
    devices = {name for path in files for name in TARGETS
               if path.name.lower().startswith(('rocm_sdk_device_' + name + '-', 'amd_torch_device_' + name + '-'))}
    if len(devices) > 1 or (devices and target and target not in devices):
        raise ValueError('Provide wheels for a single matching GPU target.')
    bundle = bundled_wheel()
    runtime = [path.name for path in files if path.name.lower().startswith('snowllm-')]
    if runtime and runtime != [bundle.name]:
        raise ValueError(f'Expected a single SnowLLM {__version__} wheel.')
    if manifest is not None:
        hashes = {name: value for value, name in (row.split(maxsplit=1) for row in manifest.decode().splitlines()
                                                  if row.strip())}
        for path in files:
            if digest(path) != hashes.get(path.name):
                raise ValueError(f'missing or incorrect hash for {path.name}')
    if not runtime:
        shutil.copyfile(bundle, folder / bundle.name)
    return next(iter(devices), target)


_PIP_INSTALL = [*_PIP, 'install', '--no-index', '--no-cache-dir', '--only-binary=:all:']


def incremental(root, directory, cache, target, check):
    bundle = bundled_wheel()
    packages, missing = inspect_packages(root, check, bundle)
    versions = _LEGACY_VERSIONS if _legacy_bundle(bundle) else _RUNTIME_VERSIONS
    runtime_changed = any(packages[name] != want for name, want in versions.items())
    if runtime_changed or missing:
        downloader = directory.parent / 'downloader'
        downloader.mkdir()
        create_environment(downloader, check)
    if runtime_changed:
        return download(downloader, directory, cache, target, bundle, check), None

    files = directory / 'files'
    files.mkdir()
    local = shutil.copyfile(bundle, files / bundle.name)
    args = [*_PIP_INSTALL, '--find-links', str(files), str(local)]
    if missing:
        fetch = [*download_args(cache), '--dest', str(files)]
        permissions = Install(write=(directory, cache), online=True, config=download_config(cache, check))
        stage(downloader, [*fetch, '--no-deps', *missing], permissions, check, 'Runtime dependency download')
        with launch(root, [*args, '--dry-run', '--quiet'], install=Install(read=(files,)),
                    check_access=check, probe=True) as probe:
            transitive = probe.wait(timeout=60)
        if transitive:
            stage(downloader, [*fetch, *missing], permissions, check, 'Transitive dependency download')
    return files, args


def provision(env, target, check, data, wheelhouse=None, sha256=None, *, force=False):
    warn_long_paths()
    root = env.root
    check(root)
    manifest = sha256.read_bytes() if sha256 else None
    checksum = hashlib.sha256(manifest).hexdigest() if manifest is not None else None
    with env.using(exclusive=True) as old, tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp).resolve() / 'wheels'
        directory.mkdir()
        fresh = not old or force
        target = target or (old and old['target'])
        if wheelhouse:
            target = local_wheels(wheelhouse, directory, target, manifest)
        elif not target and fresh:
            target = detect_target('snowllm-sandbox install')
        if not fresh:
            check_ready(old, root)
            if target and target != old['target']:
                raise RuntimeError('GPU target mismatch. Use --force to rebuild.')
            if old['version'] == __version__:
                if checksum and checksum != old.get('manifest'):
                    raise RuntimeError('Different wheel manifest. Use --force to replace it.')
                validate(root, check)
                print(f'SnowLLM {__version__} is already installed. Using {root}.', file=sys.stderr)
                return
        cache = data / 'pip-cache'
        receipt = dict(target=target, manifest=checksum, version=__version__, python=sys.implementation.cache_tag)
        print(f'Preparing SnowLLM {__version__} for {target or "offline installation"}...', flush=True)
        args = None
        if not fresh and not wheelhouse:
            directory, args = incremental(root, directory, cache, target, check)
        if old and force:
            env.check_removal(check)
        env.write(receipt, 'installing')
        try:
            if fresh:
                if old and root.exists():
                    shutil.rmtree(root)
                root.mkdir(mode=0o700)
                create_environment(root, check)
                if not wheelhouse:
                    directory = download(root, directory, cache, target, bundled_wheel(), check)
            if not args:
                requirements = directory / 'install.txt'
                with requirements.open('x', encoding='utf-8') as out:
                    out.writelines(path.as_uri() + '\n' for path in wheel_files(directory))
                args = [*_PIP_INSTALL, '--no-deps', '-r', str(requirements)]
            print(f'Installing offline into {root} ...', flush=True)
            stage(root, args, Install(read=(directory,), write=(root,)), check, 'Offline wheel installation')
            validate(root, check)
            env.write(receipt, 'ready')
        except BaseException:
            print('Runtime installation incomplete. Run snowllm-sandbox install --force.', file=sys.stderr)
            raise
    print(f'SnowLLM {__version__} Runtime ready.', file=sys.stderr)
