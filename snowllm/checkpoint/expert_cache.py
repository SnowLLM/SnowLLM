# SPDX-License-Identifier: Apache-2.0
import contextlib
import hashlib
import json
import os
import shutil
from pathlib import Path

from ..config import disk_offload_directory
from ..errors import SnowLLMError
from . import _cache_io


ALIGN = 4096
LAYOUT_VERSION = 2


def align(size):
    return -(-size // ALIGN) * ALIGN


def expert_cache_directories():
    value = os.environ.get('SNOWLLM_MOE_CACHE_DIRS')
    if value:
        paths = value.split(os.pathsep)
        if any(not p.strip() for p in paths):
            raise SnowLLMError('SNOWLLM_MOE_CACHE_DIRS contains an empty directory')
        return tuple(Path(p).expanduser().resolve() for p in paths)
    root = disk_offload_directory()
    return (root / 'experts',) if root else ()


class ExpertDiskCache:
    def __init__(self, directories):
        self.directories = tuple(Path(p).expanduser().resolve() for p in directories)
        if not self.directories or len(set(self.directories)) != len(self.directories):
            raise SnowLLMError('SNOWLLM_MOE_CACHE_DIRS must contain distinct, nonempty directories')
        self.bundles = {}
        self.hits = self.misses = self.writes = self.read_bytes = self.write_bytes = 0

    @classmethod
    def from_env(cls):
        directories = expert_cache_directories()
        return cls(directories) if directories else None

    def plan(self, layer, role, size, experts, identity):
        record = align(size)
        pages, count = record // ALIGN, len(self.directories)
        stripes, at = [], 0
        for index, root in enumerate(self.directories):
            length = (pages // count + int(index < pages % count)) * ALIGN
            if length:
                stripes.append((root, index, at, length))
                at += length
        metadata = dict(version=LAYOUT_VERSION, layer=layer, role=role, size=size,
                        experts=experts, directories=[str(p) for p in self.directories],
                        identity=identity)
        encoded = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()
        key = hashlib.sha256(encoded).hexdigest()
        folder = f'snowllm-moe-v{LAYOUT_VERSION}/{key}'
        shards = tuple((root / folder / f'layer-{layer:03d}-{role}-{i:02d}.bin', at, length)
                       for root, i, at, length in stripes)
        index = self.directories[0] / folder / 'ready'
        self.bundles[layer, role] = dict(size=size, record=record, experts=experts,
                                        shards=shards, index=index, metadata=encoded)
        return record

    @contextlib.contextmanager
    def _locked(self, bundle, create):
        path = bundle['index']
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_RDWR | getattr(os, 'O_BINARY', 0) |
                         (os.O_CREAT if create else 0), 0o600)
        except FileNotFoundError:
            yield None
            return
        try:
            with _cache_io.locked(fd, create):
                yield fd
        finally:
            os.close(fd)

    def _intact(self, bundle, fd, expert):
        if os.fstat(fd).st_size != bundle['experts'] or _cache_io.pread(fd, 1, expert) != b'\1':
            return False
        try:
            return all(path.stat().st_size == length * bundle['experts']
                       for path, _, length in bundle['shards'])
        except FileNotFoundError:
            return False

    def lookup(self, layer, role, expert):
        bundle = self.bundles[layer, role]
        if not 0 <= expert < bundle['experts']:
            raise ValueError('invalid disk-cache expert')
        with self._locked(bundle, False) as fd:
            if fd is None or not self._intact(bundle, fd, expert):
                self.misses += 1
                return None
        self.hits += 1
        return tuple((os.fsencode(path), expert * length, length, at)
                     for path, at, length in bundle['shards'])

    def publish(self, layer, role, expert, data):
        bundle = self.bundles[layer, role]
        if not 0 <= expert < bundle['experts'] or len(data) != bundle['record']:
            raise ValueError('invalid prepacked expert record')
        with self._locked(bundle, True) as index:
            if self._intact(bundle, index, expert):
                return
            damaged = os.fstat(index).st_size != bundle['experts']
            for path, _, length in bundle['shards']:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists() or path.stat().st_size != length * bundle['experts']:
                    damaged = True
            if damaged:
                os.ftruncate(index, 0)
                _cache_io.write_all(index, bytes(bundle['experts']), 0)
                os.fsync(index)
            for path, at, length in bundle['shards']:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
                try:
                    if not os.fstat(fd).st_size:
                        _cache_io.prepare(fd)
                    os.ftruncate(fd, length * bundle['experts'])
                    _cache_io.write_all(fd, data[at:at + length], expert * length)
                    os.fsync(fd)
                finally:
                    os.close(fd)
            manifest = bundle['index'].with_name('manifest.json')
            if not manifest.exists():
                manifest.write_bytes(bundle['metadata'])
            _cache_io.write_all(index, b'\1', expert)
            os.fsync(index)
        self.writes += 1
        self.write_bytes += bundle['record']


class IQDiskCache:
    def __init__(self):
        self.layers = {}
        self.ready = self.reused = self.capacity = 0

    def plan(self, directory, layer, experts, size, identity):
        if not 0 < experts < ALIGN:
            raise SnowLLMError('invalid IQ expert count')
        key = hashlib.sha256(json.dumps([layer, experts, size, identity]).encode()).hexdigest()
        path = directory / 'snowllm-iq-v1' / f'layer-{layer:03d}-{key}.bin'
        self.layers[layer] = path, experts, size
        self.capacity += ALIGN + experts * size

    @staticmethod
    def _state(file, path, experts, size):
        length = os.fstat(file.fileno()).st_size
        if not length:
            return bytes(experts)
        # Byte zero is locked. Only 3 is ready, including in caches with legacy miss counts.
        state = _cache_io.pread(file.fileno(), experts, 1)
        if (len(state) != experts or max(state) > 3 or length > ALIGN + size * experts
                or length < ALIGN + (state.rfind(b'\x03') + 1) * size):
            raise SnowLLMError(f'invalid or truncated IQ expert cache: {path}')
        return state

    @staticmethod
    def _add(pending, path, need):
        root = path.parent
        while not root.exists():
            root = root.parent
        device = root.stat().st_dev
        pending[device] = root, pending.get(device, (root, 0))[1] + need

    @staticmethod
    def _check(root, total):
        free = shutil.disk_usage(root).free
        if total > free:
            raise SnowLLMError(f'IQ expert cache: insufficient disk space on {root}, '
                               f'need {total} additional bytes, only {free} available')

    def check_space(self):
        pending = {}
        for path, experts, size in self.layers.values():
            try:
                with path.open('rb', buffering=0) as file:
                    state = self._state(file, path, experts, size)
                    need = (experts - state.count(3)) * size
                    if not os.fstat(file.fileno()).st_size:
                        need += ALIGN
            except FileNotFoundError:
                need = ALIGN + experts * size
            self._add(pending, path, need)
        for root, total in pending.values():
            self._check(root, total)

    def open(self, layer, resources):
        path, experts, size = self.layers[layer]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
            file = resources.enter_context(os.fdopen(fd, 'r+b', buffering=0))
            resources.enter_context(_cache_io.locked(fd, True, wait=False))
            if not os.fstat(fd).st_size:
                _cache_io.prepare(fd)
                _cache_io.write_all(fd, bytes(ALIGN), 0)
                os.fsync(fd)
            state = self._state(file, path, experts, size)
            ready = state.count(3)
            self._check(path.parent, (experts - ready) * size)
            self.reused += ready
            self.ready += ready
            return file, state
        except OSError as exc:
            raise SnowLLMError(f'cannot open or lock IQ expert cache {path}: {exc}') from exc

    def complete(self, layer, file, state, pack):
        path, experts, size = self.layers[layer]
        missing = [i for i, flag in enumerate(state) if flag != 3]
        if not missing:
            return
        fd = file.fileno()
        try:
            with contextlib.closing(pack(missing)) as records:
                for expert, data in zip(missing, records, strict=True):
                    if len(data) != size:
                        raise SnowLLMError(f'invalid packed IQ expert size for {path}')
                    _cache_io.write_all(fd, data, ALIGN + expert * size)
            # A partial layer must never advertise a record before its payload is durable.
            os.fsync(fd)
            _cache_io.write_all(fd, bytes([3]) * experts, 1)
            os.fsync(fd)
        except OSError as exc:
            raise SnowLLMError(f'cannot build IQ expert cache {path}: {exc}') from exc
        self.ready += len(missing)
        _cache_io.drop_pages(fd)
