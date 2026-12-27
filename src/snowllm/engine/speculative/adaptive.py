# SPDX-License-Identifier: Apache-2.0
import weakref
from collections import deque


class MtpDepth:
    def __init__(self):
        self.samples = weakref.WeakKeyDictionary()

    def observe(self, batch, k, accepted):
        if k:
            for request, count in zip(batch, accepted):
                history = self.samples.get(request)
                if history is None:
                    self.samples[request] = history = deque(maxlen=8)
                history.append((k, count - 1))

    @staticmethod
    def extend(k, kept, history, gap, cap):
        if kept < 2 or not gap >= 3.:
            return min(2, cap)
        if gap >= 6. and ((k >= 4 and kept == k) or
                          any(width >= 4 and accepted == width for width, accepted in history[-4:])):
            return cap
        return min(4, cap)

    def select(self, batch, k, cap):
        if len(batch) == 1 and batch[0].params.temperature > 0:
            request = batch[0]
            remaining = request.params.max_new_tokens - len(request.out)
            depth = self._sampled(self.samples.get(request, ()), k, cap, remaining)
            if k == 2 and depth > 2 and not self._repeated_prefix(request, depth):
                return 2
            return depth
        if k < 1:
            return min(2, cap)
        k = min(k, cap)
        limit = min(k + 1, cap)
        tried, accepted = [0] * (limit + 1), [0] * (limit + 1)
        for request in batch:
            for width, kept in self.samples.get(request, ()):
                for depth in range(1, min(width, limit) + 1):
                    tried[depth] += 1
                    accepted[depth] += kept >= depth
        if not k or tried[k] < (5 if k == 2 else 3) * len(batch):
            return k
        survival = [1.] + [hit / n if n else 0. for hit, n in zip(accepted[1:], tried[1:])]
        # The UD3.1 decode sweep measured about four extra-draft steps per base step.
        target_cost = 4
        mean = 1.
        scores = []
        for depth in range(1, k + 1):
            mean += survival[depth]
            scores.append(mean / (target_cost + depth))
        best = max(range(k), key=scores.__getitem__) + 1
        if scores[best - 1] > 1.05 * scores[k - 1]:
            return best
        required = (5 if k == 2 or survival[k] < 1. else 3) * len(batch)
        if k == limit or tried[k] < required or not survival[k - 1]:
            return k
        # Use a recent observation of the next position when one is available.
        predicted = survival[k] * min(1., survival[k] / survival[k - 1])
        if tried[k + 1] >= 3 * len(batch):
            predicted = min(predicted, survival[k + 1])
        if (mean + predicted) / (target_cost + k + 1) > 1.025 * scores[k - 1]:
            return k + 1
        return k

    @staticmethod
    def _repeated_prefix(request, depth):
        matched = 3 * depth
        if len(request.out) < matched or len(request.drafts) < 2:
            return False
        prefix = request.out[-matched:] + request.drafts[:2]
        return (MtpDepth._matches_passage(request.prompt, len(request.prompt), 4096, prefix, depth - 2)
                or MtpDepth._matches_passage(request.out, len(request.out) - matched, 1024, prefix, depth - 2))

    @staticmethod
    def _matches_passage(tokens, end, window, prefix, tail):
        return next(MtpDepth._passage_ends(tokens, end, window, prefix, tail), None) is not None

    @staticmethod
    def _passage_ends(tokens, end, window, prefix, tail):
        start = max(0, end - window) + len(prefix) - 1
        end -= tail
        while start < end:
            try:
                last = tokens.index(prefix[-1], start, end)
            except ValueError:
                break
            if tokens[last - len(prefix) + 1:last + 1] == prefix:
                yield last + 1
            start = last + 1

    @staticmethod
    def _sampled(history, k, cap, remaining):
        if cap <= 2 or k < 2:
            return min(2, cap)
        if k > cap:
            return cap
        recent = []
        for width, kept in reversed(history):
            if width != k:
                break
            recent.append(kept)
        if k == 2:
            if (remaining >= 2 * (cap + 1) and len(recent) >= 6
                    and recent[:2] == [2, 2] and recent[:6].count(2) >= 5):
                return cap
            return 2
        # History trails the current verification by one round so stable widths can replay their graph.
        if recent and recent[0] < 2:
            return 2
        if len(recent) < 2:
            return k
        recent = recent[:4]
        base = sum(1 + min(2, kept) for kept in recent)
        extra = sum(max(0, kept - 2) for kept in recent)
        # Compare extra accepted tokens to the marginal cost above a K=2 round (four base + two draft units).
        if 6 * extra <= (k - 2) * base:
            return 2
        if recent[:3] == [k, k, k] and remaining >= k + 1 + 2 * (cap + 1):
            return cap
        return k
