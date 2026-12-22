# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager, ExitStack
import errno
import json
import os
from pathlib import Path
import shutil
import sys

from .gpu import TARGETS
from .locking import locked
from .model_files import linked
from .releases import valid
from .settings import atomic_write, models_directories


def _plain(path):
    if linked(path):
        raise RuntimeError(f'Refusing linked Runtime path: {path}')
    return path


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
    def __init__(self, base):
        self.base = _plain(base)
        self.root = base / 'venv'
        self.record = base / 'runtime.json'
        self.lock = base / 'runtime.lock'

    def read(self):
        _plain(self.base)
        exists = _plain(self.root).exists()
        if not _plain(self.record).is_file():
            if exists:
                raise RuntimeError(f'Refusing unmanaged Runtime at {self.root}.')
            return None
        data = json.loads(self.record.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or not valid(data.get('version')) or data.get('format') != 1
                or data.get('phase') not in ('installing', 'ready') or 'target' not in data
                or (data['target'] is not None and data['target'] not in TARGETS)):
            raise RuntimeError(f'Invalid Runtime metadata: {self.record}')
        return data

    @contextmanager
    def using(self, *, exclusive=False):
        if exclusive:
            self.base.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif not self.base.is_dir():
            yield None
            return
        with _lock(self.lock, exclusive):
            yield self.read()

    def write(self, data, phase):
        atomic_write(_plain(self.record), json.dumps(dict(data, phase=phase, format=1)), sync=True)

    def check_removal(self, check_access):
        check_access(_plain(self.root))
        if any(path.is_relative_to(self.root) for path in models_directories()[0]):
            raise RuntimeError('Move the configured model directory outside the Runtime before removing it.')
        if Path(sys.prefix).resolve().is_relative_to(self.root):
            raise RuntimeError('Refusing to remove the launcher environment.')

    def uninstall(self, check_access, *, yes=False):
        if not self.base.is_dir():
            print('Runtime is not installed.')
            return
        with self.using(exclusive=True) as current:
            if not current:
                print('Runtime is not installed.')
                return
            self.check_removal(check_access)
            print(f'SnowLLM Runtime {current["version"]} at {self.root} ({self.size()})', flush=True)
            if not yes:
                if not sys.stdin or not sys.stdin.isatty():
                    raise RuntimeError('Uninstall requires confirmation. Use --yes to proceed non-interactively.')
                print('Delete this Runtime directory and all its contents? [y/N] ', end='', file=sys.stderr, flush=True)
                if sys.stdin.readline().strip().lower() not in ('y', 'yes'):
                    print('Runtime unchanged.')
                    return
            if _plain(self.root).exists():
                shutil.rmtree(self.root)
            self.record.unlink()
            print('Uninstalled SnowLLM Runtime.')

    def size(self):
        total = 0
        for folder, dirs, files in os.walk(_plain(self.root)):
            dirs[:] = [d for d in dirs if not linked(Path(folder) / d)]
            total += sum((Path(folder) / name).lstat().st_size for name in files)
        return f'{total / (1 << 30):.2f} GiB' if total >= 1 << 30 else f'{total / (1 << 20):.1f} MiB'


@contextmanager
def external_lease(root):
    # An explicit SNOWLLM_RUNTIME can still point to another launcher's managed environment.
    if root == root.parent / 'venv' and (root.parent / 'runtime.json').is_file():
        with Environment(root.parent).using() as record:
            if not record or record['phase'] != 'ready':
                raise RuntimeError(f'Incomplete Runtime at {root}.')
            yield
    else:
        yield
