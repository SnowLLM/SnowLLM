# SPDX-License-Identifier: Apache-2.0
from .qwen_runner import QwenRunner


class MiniCPM5Runner(QwenRunner):
    tunable_rope = False

    def finish_pools(self, graph_bytes=0):
        blocks = super().finish_pools(graph_bytes)
        if self.prefix_memory_ratio:
            # All target and draft KV pages can be retained without recurrent checkpoints.
            self.prefix_slots = max(1, int(blocks * self.prefix_memory_ratio))
        return blocks
