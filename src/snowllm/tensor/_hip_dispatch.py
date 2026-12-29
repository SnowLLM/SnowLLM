# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
import weakref

from ..errors import SnowLLMError
from . import cuda, scheduling
from .cuda import AcceleratorError, P, check_graph


class HipEventWait:
    def __init__(self):
        lib = scheduling.library()
        try:
            create = lib.snowllm_wait_create
            destroy = lib.snowllm_wait_destroy
            self.wait = lib.snowllm_wait_stream
        except AttributeError as exc:
            raise AcceleratorError('Install the matching snowllm-kernels wheel for Windows event waiting') from exc
        create.argtypes, create.restype = [], P
        destroy.argtypes, destroy.restype = [P], None
        self.wait.argtypes, self.wait.restype = [P, P], ct.c_char_p
        self.handle = create()
        if not self.handle:
            raise AcceleratorError('Cannot create Windows completion event and high-resolution timer')
        self.close = weakref.finalize(self, destroy, self.handle)
        self.close.atexit = False

    def __call__(self, stream):
        if not self.close.alive:
            raise AcceleratorError('Windows completion event is closed')
        return self.wait(self.handle, stream)


class HipDispatch:
    backend = 'hip'

    def __init__(self, graphs, selector):
        self.graphs = tuple(graphs)
        self.selector = selector.numpy()[:1]
        self.wait_policy = cuda.hip_wait_policy()
        self.event_wait = HipEventWait() if self.wait_policy == 'event+blocking' else None
        self.launches = 0
        self.completed = 0
        self.stream = None
        self.failed = False

    def reset(self):
        if self.stream is not None:
            raise SnowLLMError("cannot reset a pending HIP decode")
        for graph in self.graphs:
            graph.reset()
        self.graphs = ()
        if self.event_wait is not None:
            self.event_wait.close()

    def _submit(self, index):
        if index == -1:
            self.stream = None
            return
        if not 0 <= index < len(self.graphs) or self.completed >= self.limit:
            raise SnowLLMError(f"invalid HIP decode transition {index} after {self.completed} graphs")
        self.graphs[index].replay()
        self.launches += 1

    def start(self, limit):
        if self.stream is not None or not self.graphs or self.failed or not 1 <= limit <= 0xffffffff:
            raise SnowLLMError("invalid HIP decode start")
        self.limit = limit
        self.completed = 0
        self.stream = cuda.current_stream()
        try:
            # The engine seeds the first selector on the host before entering this plan.
            self._submit(int(self.selector[0]))
        except BaseException:
            self.failed = True
            raise

    def wait_progress(self, after):
        if self.failed:
            raise SnowLLMError("HIP decode failed, cannot resume")
        while self.stream is not None and self.completed <= after:
            try:
                if cuda.current_stream() is not self.stream:
                    raise SnowLLMError("HIP decode stream changed")
                if self.event_wait is None:
                    self.stream.synchronize()
                else:
                    check_graph(self.event_wait(self.stream.cuda_stream))
                index = int(self.selector[0])
                self.completed += 1
                # Queue the next graph before publishing the immutable output prefix.
                self._submit(index)
            except BaseException:
                self.failed = True
                raise
        return self.completed, self.stream is None

    def replay(self, limit):
        self.start(limit)
        self.wait_progress(limit)
