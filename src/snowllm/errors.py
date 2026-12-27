# SPDX-License-Identifier: Apache-2.0
"""Errors shared by CPU management commands and the inference runtime."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from snowllm_common.common import SnowLLMError
else:
    from .common import SnowLLMError

NPU_UNAVAILABLE = 'NPU backend is not configured; NPU requires a dedicated runtime and device-specific weights, not generic GGUF checkpoints'
MEMORY_GUIDE_URL = 'https://snowllm.dev/docs/guides/memory-management#startup-memory-error'


class CapacityError(SnowLLMError):
    def __init__(self, message, *, gpu_shortfall=0):
        super().__init__(message)
        self.gpu_shortfall = gpu_shortfall


def is_launch_failure(message):
    text = message.casefold()
    return any(part in text for part in (
        'hiperrorlaunchfailure',
        'unspecified launch failure', 'hip status 719', 'hip error 719', 'hip error: 719'))


def is_fatal_gpu_error(message):
    text = message.casefold()
    return is_launch_failure(text) or any(part in text for part in (
        'illegal memory', 'device-side assert', 'device lost', 'hiperrorillegaladdress',
        'hiperrorassert', 'memory access fault'))


def exception_chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def fatal_gpu_message(exc):
    # Capture teardown can raise a second error while unwinding a launch failure.
    for cause in exception_chain(exc):
        if is_fatal_gpu_error(str(cause)):
            return f'{type(cause).__name__}: {cause}'
    return None


def is_capacity_error(message):
    text = message.casefold()
    return any(part in text for part in (
        'memory budget', 'gpu budget', 'out of memory', 'outofmemory', 'memoryerror',
        'kv pool cannot carry', 'persistent state and workspace need',
        'cannot allocate memory', 'not enough gpu memory'))
