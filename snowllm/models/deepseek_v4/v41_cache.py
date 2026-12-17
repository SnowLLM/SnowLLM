# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
import math

from ...capacity import largest_fitting
from ...errors import SnowLLMError


@dataclass(frozen=True)
class V41ExpertCache:
    cut: int
    window: int
    ratio: float = 1.2

    def __post_init__(self):
        if not math.isfinite(self.ratio) or self.ratio <= 0:
            raise SnowLLMError('--dsv41-expert-cache-ratio must be positive and finite')

    def capacities(self, layers, count, topk, experts, batch_limit, fits):
        uniform = dict.fromkeys(layers, count)
        if (batch_limit <= self.window or self.ratio == 1 or not topk < count < experts - 1
                or not min(layers) < self.cut <= max(layers)):
            return uniform

        reverse = self.ratio < 1
        ratio = 1 / self.ratio if reverse else self.ratio

        def layout(large, small):
            return {i: large if (i < self.cut) != reverse else small for i in layers}

        def desired(n):
            return round(min(experts - 1, n * ratio))

        def fits_ratio(n):
            return fits(layout(desired(n), n))

        small = largest_fitting(fits_ratio, count) if fits_ratio(topk) else topk
        if small == count:
            return uniform
        # A single rounding step on many layers can free dozens of slots on a lone layer.
        limit = min(experts - 1, desired(small) + 1)
        if limit <= count or not fits(layout(count + 1, small)):
            return uniform
        large = largest_fitting(lambda n: fits(layout(n, small)), limit)
        return layout(large, small)
