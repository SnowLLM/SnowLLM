# SPDX-License-Identifier: Apache-2.0
import os

LAUNCHER = __package__ == "snowllm_sandbox"
COMMAND = "snowllm-sandbox" if LAUNCHER or os.getenv("SNOWLLM_SANDBOX_CHILD") == "1" else "snowllm"
DEFAULT_MAX_NUM_SEQS = 4
DEFAULT_CONTEXT_TARGET = 409600


class SnowLLMError(RuntimeError):
    pass
