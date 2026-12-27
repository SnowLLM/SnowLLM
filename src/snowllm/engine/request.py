# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from snowllm import tensor as st

from .. import ops, snow
from ..metrics import RequestTiming

if TYPE_CHECKING:
    from .constraints import TokenConstraint
    from .mtp_tool import MtpToolFormat, ToolDraft, ToolHeaders
    from .prefix_cache import Entry


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    max_new_tokens: int = 32
    stop_token_ids: tuple[int, ...] = ()

    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    constraint: "TokenConstraint | None" = field(default=None, repr=False)

    def penalized(self) -> bool:
        return bool(self.presence_penalty or self.frequency_penalty
                    or self.repetition_penalty != 1.0)

    def kernel_top_k(self) -> int:
        if self.temperature <= 0.0:
            return 1
        return self.top_k if 0 < self.top_k <= ops.SAMPLING_MAX_K else ops.SAMPLING_MAX_K

    def kernel_temperature(self) -> float:
        return self.temperature if self.temperature > 0.0 else 1.0


@dataclass(eq=False)
class Request:
    prompt: list[int]
    params: SamplingParams
    out: list[int] = field(default_factory=list)
    timing: RequestTiming = field(default_factory=RequestTiming)

    blocks: list[int] = field(default_factory=list)
    draft_blocks: list[int] = field(default_factory=list)
    draft_start: int = 0
    slot: int = -1
    state_head: int = -1

    num_prefilled: int = 0
    cached_tokens: int = 0
    prefill_start: int = field(default=-1, init=False)
    system_prefix_len: int = 0
    system_entry: "Entry | None" = field(default=None, repr=False)
    prefix_entry: "Entry | None" = field(default=None, repr=False)
    replay: int = 0
    done: bool = False
    finish_reason: str | None = None
    stop_sequence: str | None = None

    out_counts: st.Tensor | None = None
    prompt_seen: st.Tensor | None = None

    drafts: list[int] = field(default_factory=list)
    n_accepted: int = 1

    rope_factor: float = 1.0

    mrope: st.Tensor | None = None
    pos_delta: int = 0
    embeds: st.Tensor | None = None
    embed_rows: list[int] = field(default_factory=list)
    whole_image_ranges: tuple[tuple[int, int], ...] = ()
    tool_draft: "MtpToolFormat | ToolHeaders | TokenConstraint | None" = field(default=None, repr=False)
    tool_state: "ToolDraft | None" = field(default=None, init=False, repr=False)
    lookup_passages: tuple[list[int], ...] = field(default=(), repr=False)

    @property
    def cacheable_prefix(self) -> bool:
        return self.embeds is None and self.mrope is None and self.pos_delta == 0

    @property
    def prefill_len(self) -> int:
        return self.replay or len(self.prompt)

    @property
    def prefill_src(self) -> list[int]:
        return self.tokens[:self.replay] if self.replay else self.prompt

    @property
    def prefilled(self) -> bool:
        return self.num_prefilled >= self.prefill_len

    @property
    def num_cached(self) -> int:
        return len(self.prompt) + len(self.out) - 1 if self.out else 0

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.out

    @property
    def last(self) -> int:
        return self.out[-1] if self.out else self.prompt[-1]

    def tail(self, n: int) -> list[int]:
        k = len(self.out)
        if n <= k:
            return self.out[k - n:]
        return self.prompt[max(0, len(self.prompt) - (n - k)):] + self.out

    def prefill_positions(self, lo: int, hi: int) -> st.Tensor:
        if self.mrope is None:
            n = len(self.prompt)
            offset = self.pos_delta if lo >= n else 0
            positions = snow.arange(lo + offset, hi + offset, dtype=st.int64)
            if self.pos_delta and lo < n < hi:
                snow.arange(n + self.pos_delta, hi + self.pos_delta, out=positions[n - lo:])
            return positions.view(1, -1).expand(3, -1)
        n = self.mrope.shape[1]
        if hi <= n:
            return self.mrope[:, lo:hi]
        tail = snow.arange(max(lo, n) + self.pos_delta, hi + self.pos_delta,
                           dtype=st.int64, device=self.mrope.device).view(1, -1).expand(3, -1)
        return snow.cat((self.mrope[:, lo:n], tail), dim=1) if lo < n else tail
