# SPDX-License-Identifier: Apache-2.0
"""Errors shared by CPU management commands and the inference runtime."""

from .common import SnowLLMError

NPU_UNAVAILABLE = 'NPU backend is not configured; NPU requires a dedicated runtime and device-specific weights, not generic GGUF checkpoints'
MEMORY_GUIDE_URL = 'https://snowllm.dev/docs/guides/memory-management#startup-memory-error'


class CapacityError(SnowLLMError):
    def __init__(self, message, *, gpu_shortfall=0):
        super().__init__(message)
        self.gpu_shortfall = gpu_shortfall


def is_fatal_gpu_error(message):
    text = message.casefold()
    return any(part in text for part in (
        'illegal memory', 'device-side assert', 'device lost', 'hiperrorillegaladdress',
        'hiperrorassert', 'memory access fault', 'hiperrorlaunchfailure',
        'unspecified launch failure', 'hip status 719', 'hip error 719', 'hip error: 719'))


def is_capacity_error(message):
    text = message.casefold()
    return any(part in text for part in (
        'memory budget', 'gpu budget', 'out of memory', 'outofmemory', 'memoryerror',
        'kv pool cannot carry', 'persistent state and workspace need',
        'cannot allocate memory', 'not enough gpu memory'))
