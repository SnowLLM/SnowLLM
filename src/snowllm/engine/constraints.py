# SPDX-License-Identifier: Apache-2.0
from copy import copy


class TokenConstraint:
    def __init__(self, matcher, eos):
        self.matcher = matcher
        self.eos = eos
        self.reasoning_end = None

    def advance(self, token):
        if self.reasoning_end is not None:
            if token in self.eos:
                return False
            if token == self.reasoning_end:
                self.reasoning_end = None
            return True
        return self.matcher.consume_token(token) and not self.matcher.is_error()

    def masks(self, drafts):
        # Speculative rows condition on draft prefixes. Only sampler.append commits tokens.
        cursor = self
        if drafts:
            cursor = copy(self)
            cursor.matcher = self.matcher.deep_copy()
        for i in range(len(drafts) + 1):
            if cursor.reasoning_end is not None:
                yield None
            else:
                mask = cursor.matcher.compute_logit_bias()
                if cursor.matcher.is_error():
                    return
                yield mask
            if i < len(drafts) and not cursor.advance(drafts[i]):
                break

    def complete(self):
        return self.reasoning_end is None and self.matcher.is_accepting()

    def new_state(self):
        return _ConstraintDraft(self)


class _ConstraintDraft:
    def __init__(self, constraint):
        self.constraint = constraint
        self.forced = None

    def advance(self, tokens):
        # The sampler already committed these tokens. Scheduling can query the same prefix repeatedly.
        if tokens:
            self.forced = None

    def propose(self, limit):
        if limit < 2 or self.constraint.reasoning_end is not None:
            return []
        if self.forced is None:
            matcher = self.constraint.matcher
            self.forced = [] if matcher.is_accepting() or matcher.is_error() else matcher.compute_ff_tokens()
        return self.forced[:limit]
