# SPDX-License-Identifier: Apache-2.0
import ctypes as ct

from ..errors import SnowLLMError
from . import cuda
from .cuda import I, N, P, U

check = cuda.check_graph


def dispatch(graphs, control):
    if not graphs or any(graph.backend != graphs[0].backend for graph in graphs):
        raise ValueError('expected one or more graphs from the same backend')
    backend = graphs[0].backend
    if backend == 'hip':
        from ._hip_dispatch import HipDispatch
        return HipDispatch(graphs, control.host)
    selector = control.host if backend == 'snowrt_host' else control.device
    return cuda.GraphDispatch(graphs, selector[:1])


def library():
    from .._capi import lib
    return lib


def _bind(name, *args, optional=False):
    fn = getattr(library(), name, None)
    if fn is None:
        if optional:
            return None
        raise SnowLLMError(f'Missing {name}. Install the matching snowllm-kernels wheel.')
    fn.argtypes = [*args, P]  # All scheduling kernels take the HIP stream last.
    fn.restype = ct.c_char_p
    return fn


def decode():
    penalty = _bind('snowllm_snowrt_decode_penalty', P, P, P, U, P, P)
    advance = _bind('snowllm_snowrt_decode_advance', *([P] * 9), U, U)
    return penalty, advance


def commit_rows():
    return _bind('snowllm_scheduling_commit_rows', P, P, P, P, P, U, U)


def mtp_step(step):
    return _bind('snowllm_snowrt_mtp_step', ct.POINTER(step), N, N, I, P)


def draft_step(step):
    return _bind('snowllm_snowrt_draft_step', ct.POINTER(step), N, N, N, I, P, P, optional=True)


def draft_sampling(stage):
    return (_bind('snowllm_scheduling_draft_stage', ct.POINTER(stage), N),
            _bind('snowllm_scheduling_draft_resolve', P, P, P, P, I, I))


def verify_inputs():
    return _bind('snowllm_snowrt_verify_inputs', *([P] * 10), U, U)


def ple_rows(*, mtp):
    if mtp:
        return _bind('snowllm_snowrt_ple_mtp_rows', P, P, P, P, P, P, ct.c_int64, U)
    return _bind('snowllm_snowrt_ple_rows_v2', P, P, P, P)


def dsv4_draft():
    return _bind('snowllm_snowrt_dsv4_draft', *([P] * 10), I, I, I, I, I)


def dsv4_target(step):
    return _bind('snowllm_scheduling_dsv4_target', ct.POINTER(step), N, N, I)
