# SPDX-License-Identifier: Apache-2.0
from ..lfm2.model import Lfm2MoeForCausalLM


class MiniCPM5MoEForCausalLM(Lfm2MoeForCausalLM):
    retain_prefix_pages = True
    thinking_required = False
