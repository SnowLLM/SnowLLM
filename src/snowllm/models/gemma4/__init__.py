# SPDX-License-Identifier: Apache-2.0
from .model import Gemma4TextModel
from .weights import load_gguf_weights, validate_config

supports_mtp_head_shortlist = True
supports_mtp_head_q2 = True

__all__ = ["Gemma4TextModel", "load_gguf_weights", "validate_config"]
