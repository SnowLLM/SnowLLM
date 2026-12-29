# SPDX-License-Identifier: Apache-2.0
from typing import TYPE_CHECKING

from ... import snow, tensor as st
from ..forward_context import Batch
from ..host_io import HostArena
from ..request import Request

if TYPE_CHECKING:
    from ..runner import Runner


class MtpState:
    shared_kv = False
    live_only = False
    adaptive_sources = False
    probe_margin = False
    graph_presence: float | None = None
    max_native_depth: int | None = None
    proposal_graphs = False
    first_step_offset = 0

    def __init__(self, runner: "Runner", messages: HostArena, window: int) -> None:
        self.runner, self.messages = runner, messages
        self.reserve(window)

    def reserve(self, window: int) -> None:
        r = self.runner
        self.dummy = snow.full((r.max_num_seqs * r.T,), r.dummy_slot, dtype=st.int32, device="cuda")

    @property
    def target_hidden(self) -> st.Tensor:
        hidden = self.runner.last_hidden
        assert hidden is not None
        return hidden

    def gather_hidden(self, rows: list[int]) -> st.Tensor:
        raise NotImplementedError

    def resume(self) -> tuple[st.Tensor, st.Tensor]:
        raise NotImplementedError

    def slots(self, requests: list[Request]) -> st.Tensor:
        return self.messages.tensor("slots", [r.slot for r in requests], st.int32)

    def prepare(self, requests: list[Request], batch: Batch, accepted: st.Tensor) -> st.Tensor:
        batch.state_indices = self.dummy[:batch.num_tokens]
        return self.target_hidden

    def scratch(self, requests: list[Request], batch: Batch | None = None) -> st.Tensor:
        return self.dummy[:len(requests)]

    def prefill(self, request: Request, batch: Batch) -> None:
        batch.greedy_draft = True
