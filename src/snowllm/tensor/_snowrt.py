# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from functools import cache
from importlib.util import find_spec
import os
import sys

from . import scheduling
from .cuda import AcceleratorError, P, PP, U, check_graph as check


class GraphInfo(ct.Structure):
    _fields_ = [('packet_count', ct.c_uint64), ('host_template_bytes', ct.c_uint64),
                ('kernarg_bytes', ct.c_uint64), ('kernarg_placement', ct.c_uint32)]


@cache
def bridge():
    if sys.platform != 'linux':
        raise AcceleratorError('SnowRT graph replay requires Linux')
    if not os.environ.get('SNOWLLM_SNOWRT_LIB') and find_spec('snowrt') is not None:
        import snowrt
        os.environ['SNOWLLM_SNOWRT_LIB'] = snowrt.get_library_path()
    lib = scheduling.library()
    capture = [P, P, ct.POINTER(GraphInfo), PP]
    for name, params in (('capture_device', capture), ('capture_host', capture), ('replay', [P, P]), ('destroy', [P]),
                         ('dispatch_create', [PP, U, P, PP]), ('dispatch_create_host', [PP, U, P, PP]),
                         ('dispatch_replay', [P, P, U]), ('dispatch_destroy', [P]),
                         ('dispatch_start', [P, P, U]),
                         ('dispatch_wait_progress', [P, U, ct.POINTER(U), ct.POINTER(U)])):
        fn = getattr(lib, 'snowllm_snowrt_' + name, None)
        if fn is None:
            raise AcceleratorError(f'Missing snowllm_snowrt_{name}. Install the matching Linux snowllm-kernels wheel.')
        fn.argtypes, fn.restype = params, ct.c_char_p
    return lib


class Executable:
    def __init__(self, graph, stream, *, host):
        self.lib = bridge()
        self.handle = P()
        self.info = GraphInfo()
        capture = self.lib.snowllm_snowrt_capture_host if host else self.lib.snowllm_snowrt_capture_device
        check(capture(graph, stream, self.info, self.handle))

    def replay(self, stream):
        check(self.lib.snowllm_snowrt_replay(self.handle, stream))

    def destroy(self):
        check(self.lib.snowllm_snowrt_destroy(self.handle))
        self.handle = P()


class Dispatch:
    def __init__(self, executables, selector, *, host):
        self.host = host
        self.launches = self._base = 0
        self.failed = False
        self.lib = bridge()
        self.handle = P()
        branches = (P * len(executables))(*(e.handle for e in executables))
        create = self.lib.snowllm_snowrt_dispatch_create_host if host else self.lib.snowllm_snowrt_dispatch_create
        check(create(branches, len(branches), selector, self.handle))

    def replay(self, stream, steps):
        if self.host:
            self.start(stream, steps)
            self.wait_progress(0xffffffff)
        else:
            check(self.lib.snowllm_snowrt_dispatch_replay(self.handle, stream, steps))

    def start(self, stream, steps):
        check(self.lib.snowllm_snowrt_dispatch_start(self.handle, stream, steps))
        if self.host:
            self._base = self.launches
            self.launches += 1

    def wait_progress(self, after):
        completed, finished = U(), U()
        error = self.lib.snowllm_snowrt_dispatch_wait_progress(self.handle, after, completed, finished)
        if error:
            self.failed = self.host
            check(error)
        if self.host:
            self.launches = self._base + completed.value + int(not finished.value)
        return completed.value, bool(finished.value)

    def destroy(self):
        check(self.lib.snowllm_snowrt_dispatch_destroy(self.handle))
        self.handle = P()
