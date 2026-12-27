# SPDX-License-Identifier: Apache-2.0
"""CPU-only defaults shared by command parsing and the inference engine."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from snowllm_common.common import DEFAULT_CONTEXT_TARGET, DEFAULT_MAX_NUM_SEQS
else:
    from .common import DEFAULT_CONTEXT_TARGET, DEFAULT_MAX_NUM_SEQS

DEFAULT_GPU_UTIL = 0.9
DEFAULT_PREFILL_CHUNK = 8192
MAX_NUM_SEQS = 256
SPEC_MAX_STEP_ROWS = 256
DEFAULT_DSPARK_P_MIN = 0.0
CKPT_EVERY = 512
DEFAULT_PREFIX_MEMORY_RATIO = 0.08
DEFAULT_PROFILER_DIR = "~/.cache/snowllm/profiler"
