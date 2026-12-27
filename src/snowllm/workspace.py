# SPDX-License-Identifier: Apache-2.0
import contextlib
from contextvars import ContextVar
import weakref


_current = ContextVar('snowllm_workspace', default=None)


def current_workspace():
    return _current.get()


class SharedWorkspace:
    def __init__(self, target):
        self.target = target
        self.buffer = None
        self.nbytes = 0
        self.generation = 0
        self.allocation = target.upper()
        self.before_resize = None
        self.arenas = weakref.WeakSet()

    @contextlib.contextmanager
    def scope(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)

    @staticmethod
    def _attach(arena, buffer):
        arena.buf = buffer
        if arena.planner.buf is not None:
            arena.planner.buf = buffer

    def reserve(self, nbytes, allocate, *, validate=None):
        grow = self.buffer is None or nbytes > self.nbytes
        if grow:
            if self.arenas and self.before_resize is not None:
                self.before_resize()
            self.release_unused()
        buffer = allocate(nbytes) if grow else self.buffer
        # A successful allocation can still fail its first GPU access.
        if validate is not None:
            validate(buffer)
        if not grow:
            return buffer
        self.buffer, self.nbytes = buffer, nbytes
        self.generation += 1
        for arena in self.arenas:
            self._attach(arena, buffer)
        return buffer

    def bind(self, arena, nbytes, allocate, *, validate=None):
        buffer = self.reserve(nbytes, allocate, validate=validate)
        self.arenas.add(arena)
        self._attach(arena, buffer)
        return buffer

    def release(self, arena):
        if arena in self.arenas:
            self.arenas.discard(arena)
            self._attach(arena, None)
            self.release_unused()

    def release_unused(self):
        if not self.arenas:
            self.buffer, self.nbytes = None, 0

    def snapshot(self):
        return dict(bytes=self.nbytes, generation=self.generation)

    def close(self):
        for arena in self.arenas:
            self._attach(arena, None)
        self.arenas.clear()
        self.release_unused()
