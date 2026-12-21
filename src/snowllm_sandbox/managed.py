# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager, ExitStack
import errno
import json
import shutil
import sys

from .locking import locked
from .model_files import linked
from .releases import valid
from .settings import atomic_write
from .term import shell_command


def _plain(path):
    if linked(path):
        raise RuntimeError(f'Refusing linked Runtime path: {path}')
    return path


def active_version(base):
    path = _plain(_plain(base / '.runtimes') / 'active')
    if not path.exists():
        return None
    value = path.read_text(encoding='utf-8').strip()
    if not valid(value):
        raise RuntimeError(f'Invalid active Runtime version in {path}. Use install --runtime-version VERSION.')
    return value


@contextmanager
def _lock(path, exclusive):
    with _plain(path).open('a+b') as stream, ExitStack() as stack:
        try:
            stack.enter_context(locked(stream.fileno(), exclusive, wait=False))
        except OSError as exc:
            if exc.errno != errno.EAGAIN and getattr(exc, 'winerror', None) != 33:
                raise
            raise RuntimeError('Runtime is in use. Stop the running service or wait for installation to finish.') from exc
        yield


class Environment:
    def __init__(self, base, version):
        self.version = version
        self.root = base / version
        self.backup = base / (version + '.bak')
        self.state = _plain(base / '.runtimes')
        self.record = self.state / (version + '.json')
        self.lock = self.state / (version + '.lock')

    def present(self):
        return any(_plain(path).exists() for path in (self.root, self.backup, self.record))

    def manual_steps(self):
        def move(src, dst):
            if sys.platform == 'win32':
                path = str(src).replace("'", "''")
                return f"Rename-Item -LiteralPath '{path}' -NewName '{dst.name}'"
            return shell_command(['mv', '-nT', '--', str(src), str(dst)])

        steps = ['Inspect the paths before moving the incomplete Runtime or restoring a backup.']
        if self.root.exists():
            steps.append(move(self.root, self.root.with_name(self.version + '.partial')))
        if self.backup.exists():
            steps.append(move(self.backup, self.root))
        return '\n'.join(steps)

    def read(self):
        if _plain(self.backup).exists():
            raise RuntimeError(f'Backup already exists at {self.backup}.\n{self.manual_steps()}')
        if not _plain(self.root).is_dir() or not _plain(self.record).is_file():
            raise RuntimeError(f'Incomplete or unmanaged Runtime at {self.root}. Check {self.record}.\n{self.manual_steps()}')
        data = json.loads(self.record.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or not {'target', 'manifest'} <= data.keys()
                or data.get('phase', 'ready') != 'ready'):
            raise RuntimeError(f'Invalid Runtime metadata: {self.record}')
        return data

    @contextmanager
    def using(self):
        # Keep the shared lock from the version probe through process exit.
        if not self.state.is_dir():
            raise RuntimeError(f'Unmanaged Runtime directory at {self.root}.')
        with _lock(self.lock, False):
            yield self.read()

    def uninstall(self, *, yes=False):
        if not self.state.is_dir() or not self.present():
            raise RuntimeError(f'No managed Runtime at {self.root}.')
        with _lock(self.state / 'install.lock', True), _lock(self.lock, True):
            self.read()
            active = active_version(self.root.parent) == self.version
            print(f'SnowLLM Runtime {self.version} at {self.root}', flush=True)
            if not yes:
                if not sys.stdin or not sys.stdin.isatty():
                    raise RuntimeError('Uninstall requires confirmation. Use --yes to proceed non-interactively.')
                print('Delete this Runtime directory and all its contents? [y/N] ', end='', file=sys.stderr, flush=True)
                if sys.stdin.readline().strip().lower() not in ('y', 'yes'):
                    print('Runtime unchanged.')
                    return
            shutil.rmtree(_plain(self.root))
            self.record.unlink()
            if active:
                (self.state / 'active').unlink()
            print(f'Uninstalled SnowLLM Runtime {self.version}.')

    @contextmanager
    def install(self, target, manifest, *, force=False, activate=True):
        self.state.mkdir(mode=0o700, exist_ok=True)
        with _lock(self.state / 'install.lock', True):
            with self._install(target, manifest, force) as fresh:
                yield fresh
            if activate:
                atomic_write(_plain(self.state / 'active'), self.version + '\n', sync=True)

    @contextmanager
    def _install(self, target, manifest, force):
        old = self.read() if self.present() else None
        if old and not force:
            if target and target != old['target']:
                raise RuntimeError(f'GPU target mismatch ({old["target"] or "unknown"} vs {target}). Use --force.')
            if manifest and manifest != old['manifest']:
                raise RuntimeError('Different wheel manifest. Use --force to replace it.')
            yield False
            return

        with _lock(self.lock, True):
            if old:
                self.root.rename(self.backup)
            created = False
            try:
                self.root.mkdir(mode=0o700)
                created = True
                yield True
                atomic_write(self.record, json.dumps(dict(target=target, manifest=manifest)), sync=True)
            except KeyboardInterrupt:
                print(self.manual_steps(), file=sys.stderr)
                raise
            except Exception:
                try:
                    if created and _plain(self.root).exists():
                        shutil.rmtree(self.root)
                    if old:
                        self.backup.rename(self.root)
                except OSError as exc:
                    print(f'Rollback failed: {exc}\n{self.manual_steps()}', file=sys.stderr)
                raise
            if old:
                shutil.rmtree(self.backup)
