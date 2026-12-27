# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar, cast

from snowllm import tensor as st
from snowllm.tensor import nn

from .. import ops
from ..engine.forward_context import ForwardContext
from ..ops.disk_moe import expert_workspace_bytes
from ..ops.inference import hc_moe_input, inference_moe, inference_moe_norm

if TYPE_CHECKING:
    from typing_extensions import Self

    from ..ops.disk_moe import OffloadMoE
    from ..ops.expert_cache import CachedExperts

    ExpertCache = OffloadMoE | CachedExperts

SharedWeight = st.Tensor | ops.KQuantExpertWeight
ExpertWeight = SharedWeight | ops.LowBitExpertWeight
MLPNorm = tuple[st.Tensor, st.Tensor, st.Tensor] | tuple[()]


class ResidentMoE:
    def __init__(self, gate: ExpertWeight, down: ExpertWeight, gate_scale: st.Tensor | None = None,
                 down_scale: st.Tensor | None = None) -> None:
        self.gate, self.down = gate, down
        self.gate_scale, self.down_scale = gate_scale, down_scale

    workspace_bytes = staticmethod(expert_workspace_bytes)

    def forward(self, x: st.Tensor | ops.HcActivation, router: st.Tensor, shared_gate: SharedWeight | None,
                shared_down: SharedWeight | None, out: st.Tensor | None = None,
                workspace: st.Tensor | None = None, token_ids: st.Tensor | None = None,
                tid2eid: st.Tensor | None = None, *, arena: ops.Arena | None = None) -> st.Tensor:
        return inference_moe(x, router, self.gate, self.down, shared_gate, shared_down, out, workspace,
                             self.gate_scale, self.down_scale, token_ids=token_ids, tid2eid=tid2eid, arena=arena)

    def forward_norm(self, x: st.Tensor | ops.HcActivation, residual: st.Tensor, gamma: st.Tensor,
                     hidden_row: st.Tensor, eps: float, router: st.Tensor, shared_gate: SharedWeight | None,
                     shared_down: SharedWeight | None, out: st.Tensor | None = None,
                     workspace: st.Tensor | None = None, *, residual_out: st.Tensor | None = None,
                     arena: ops.Arena | None = None) -> st.Tensor:
        return inference_moe_norm(x, residual, gamma, eps, hidden_row, router, self.gate, self.down,
                                  shared_gate, shared_down, out, workspace, self.gate_scale, self.down_scale,
                                  residual_out=residual_out, arena=arena)


_Cache = TypeVar("_Cache", bound="OffloadMoE | CachedExperts")


class StandardMoE(nn.Module, Generic[_Cache]):
    def __init__(self, router: st.Tensor, gate: ExpertWeight, down: ExpertWeight,
                 shared_gate: SharedWeight | None, shared_down: SharedWeight | None,
                 gate_scale: st.Tensor | None = None, down_scale: st.Tensor | None = None) -> None:
        super().__init__()
        self.router_w = router
        self.shared_gate_up, self.shared_down = shared_gate, shared_down
        self.backend: ResidentMoE | _Cache = ResidentMoE(gate, down, gate_scale, down_scale)

    @property
    def cache(self) -> _Cache | None:
        return None if isinstance(self.backend, ResidentMoE) else self.backend

    @property
    def gate_up(self) -> ExpertWeight:
        if hasattr(self.backend, "gate_up"):
            return cast("CachedExperts", self.backend).gate_up
        return cast("ResidentMoE | OffloadMoE", self.backend).gate

    @property
    def down(self) -> ExpertWeight:
        return self.backend.down

    def hc_input(self, activation: ops.HcActivation, rows: int) -> st.Tensor | ops.HcActivation:
        if not isinstance(self.backend, ResidentMoE):
            return activation.storage[:rows]
        return hc_moe_input(activation, rows, self.gate_up, self.down, self.shared_gate_up,
                            self.shared_down, self.backend.gate_scale, self.backend.down_scale)

    def bind_disk(self, layer: int | None) -> Self:
        from ..ops.disk_moe import bind_standard
        return bind_standard(self, layer)


class FusedMoE(StandardMoE["OffloadMoE"]):
    def __init__(self, router_w: st.Tensor, gate_up_w: ExpertWeight, down_w: ExpertWeight,
                 gate_up_scale: st.Tensor | None = None,
                 down_scale: st.Tensor | None = None,
                 shared_gate_up_w: SharedWeight | None = None,
                 shared_down_w: SharedWeight | None = None) -> None:
        super().__init__(router_w, gate_up_w, down_w, shared_gate_up_w, shared_down_w,
                         gate_up_scale, down_scale)

    gate_up_w = StandardMoE.gate_up
    down_w = StandardMoE.down

    @property
    def shared_gate_up_w(self) -> SharedWeight | None:
        return self.shared_gate_up

    @property
    def shared_down_w(self) -> SharedWeight | None:
        return self.shared_down

    @property
    def gate_up_scale(self) -> st.Tensor | None:
        return self.backend.gate_scale

    @property
    def down_scale(self) -> st.Tensor | None:
        return self.backend.down_scale

    def forward(self, ctx: ForwardContext, x: st.Tensor | ops.HcActivation, out: st.Tensor | None = None,
                norm: MLPNorm = (), *, residual_out: st.Tensor | None = None) -> st.Tensor:
        if out is None:
            source = x.storage if isinstance(x, ops.HcActivation) else x
            out = ctx.arena.new(ctx.M, source.shape[-1])
        with ctx.arena.frame():
            ws = ctx.arena.flat(self.backend.workspace_bytes(ctx.M), st.uint8)
            if norm:
                self.backend.forward_norm(x, *norm, ctx.eps, self.router_w, self.shared_gate_up,
                                          self.shared_down, out, ws, residual_out=residual_out)
            else:
                self.backend.forward(x, self.router_w, self.shared_gate_up, self.shared_down, out, ws)
        return out
