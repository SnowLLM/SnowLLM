# SPDX-License-Identifier: Apache-2.0
import contextlib
from collections.abc import Generator
from typing import TYPE_CHECKING, NamedTuple

from .. import tensor as st
from .forward_context import Batch, DecodeShape, ForwardContext
from .graphs import GraphCase, GraphInputKey, GraphInputs
from .resources import ActivationReservation
from .speculative.state import MtpState

if TYPE_CHECKING:
    from .prefix_cache import Residue
    from .runner import Runner


class ForwardResult(NamedTuple):
    output: st.Tensor | None
    hidden: st.Tensor | None


class ModelRuntime:
    mtp_state: type[MtpState] = MtpState
    uniform_verification = False
    qsa = False
    cache_in_tokens = False
    limit_prefill = True
    reserve_head = True
    defer_model_end = False
    plan_query_tiles = True
    auto_yarn = False
    GRAPH_FIELDS = ("input_ids", "positions", "slot_mapping", "block_tables", "seq_lens",
                    "state_indices", "num_accepted", "cu_seqlens", "last_row")

    def supports_device_decode(self, runner: "Runner") -> bool:
        return False

    def device_draft_target(self, runner: "Runner", messages):
        raise NotImplementedError

    def configure(self, runner: "Runner") -> None:
        raise NotImplementedError

    def setup_resources(self, runner: "Runner") -> None:
        raise NotImplementedError

    def _activation_scope(self, runner: "Runner", rows: int) -> contextlib.AbstractContextManager[ActivationReservation]:
        raise NotImplementedError

    def context(self, runner: "Runner", batch: Batch, *, draft: bool = False) -> ForwardContext:
        raise NotImplementedError

    def forward(self, runner: "Runner", ctx: ForwardContext) -> ForwardResult:
        raise NotImplementedError

    def draft(self, runner: "Runner", ctx: ForwardContext, hidden: st.Tensor,
              next_ids: st.Tensor) -> tuple[st.Tensor | None, st.Tensor]:
        raise NotImplementedError

    def linear_advance(self, runner: "Runner", state_indices: st.Tensor, num_accepted: st.Tensor,
                       B: int, T: int, cu_seqlens: st.Tensor | None = None) -> None:
        raise NotImplementedError

    def batch_scope(self, runner: "Runner", batch: Batch):
        return runner._input_scope()

    def _prepare_batch(self, runner: "Runner", batch: Batch, /) -> tuple[Batch, tuple | None]:
        return batch, self._graph_key(runner, batch)

    def _graph_key(self, runner: "Runner", batch: Batch, draft: bool = False) -> tuple | None:
        raise NotImplementedError

    def _graph_cases(self, runner: "Runner", shape: DecodeShape) -> Generator[GraphCase, None, None]:
        raise NotImplementedError

    def _graph_values(self, runner: "Runner", batch: Batch) -> dict[GraphInputKey, st.Tensor]:
        return GraphInputs.batch_values(batch, self.GRAPH_FIELDS)

    def reserve_graph_inputs(self, runner: "Runner", shapes) -> None:
        pass

    def prefix_residue(self, runner: "Runner") -> "Residue":
        from .prefix_cache import NoResidue
        return NoResidue()

    def reserve_inputs(self, runner: "Runner", rows: int) -> None:
        pass

    def prepare_prefill(self, runner: "Runner", batch: Batch, spans) -> None:
        pass
