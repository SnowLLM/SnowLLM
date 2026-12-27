# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .model import Qwen3_5DecoderLayer, Qwen3_5Model, Qwen3_5MoeForCausalLM
from .mtp import Qwen3_5MoeMTP
from .weights import load_weights, validate_config

supports_mtp_head_shortlist = True
supports_mtp_head_q2 = True

__all__ = [
    "Qwen3_5DecoderLayer",
    "Qwen3_5Model",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeMTP",
    "load_weights",
    "validate_config",
]
