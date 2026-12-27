# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ...errors import SnowLLMError
from ...ops import empty_shaped
from ...ops.inkling import (
    expert_linear,
    kquant_expert_linear,
    pack_compact,
    pack_kquant_experts,
)
from ..placement import place

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFReader
    from ...ops.disk_moe import OffloadInklingMoE
    from ..placement import DeviceMap
    from .model import InklingConfig

    ConvPlan = tuple[st.Tensor, st.Tensor, st.Tensor | None, st.Tensor]


def pack_nvfp4(weight: st.Tensor, experts: int, n: int, k: int) -> st.Tensor:
    blocks = k // 64
    rows = weight.view(experts, n // 16, 16, blocks, 36)
    # Each 16x16 panel has 16 source scales followed by 8 packed bytes per row.
    panels = empty_shaped((experts, n // 16, blocks, 4, 144), weight.dtype)
    panels[..., :16].copy_(rows[..., :4].permute(0, 1, 3, 4, 2))
    data = rows[..., 4:].view(experts, n // 16, 16, blocks, 4, 8)
    panels[..., 16:].view(experts, n // 16, blocks, 4, 16, 8).copy_(data.permute(0, 1, 3, 4, 2, 5))
    return panels


@dataclass
class ExpertProjection:
    weight: st.Tensor
    scale: st.Tensor | None
    meta: st.Tensor | None = None
    fmt: int = 0
    compact: tuple[st.Tensor, st.Tensor] | None = None
    slots: int | None = None

    @classmethod
    def load(cls, rd: GGUFReader, stem: str, experts: int, n: int, k: int,
             compact: bool = False) -> ExpertProjection:
        tensor = rd.gguf[stem + ".weight"]
        if tensor.shape != (experts, n, k):
            raise SnowLLMError(f"{tensor.name}: expected {(experts, n, k)}, got {tensor.shape}")
        if tensor.quant.name == "NVFP4":
            scale = rd.gguf[stem + ".scale"]
            if n % 16 or k % 64 or scale.shape != (experts,) or scale.quant.name != "F32":
                raise SnowLLMError(f"{tensor.name}: invalid NVFP4 row or expert scale")
            return cls(pack_nvfp4(rd.raw(tensor.name), experts, n, k),
                       rd.tensor(scale.name, st.float32))
        if tensor.quant.name in ("Q5_K", "Q8_0") and stem + ".scale" not in rd.gguf:
            from ...checkpoint.gguf.source import KQUANT_ID
            fmt = KQUANT_ID[tensor.quant.name]
            weight, meta = pack_kquant_experts(rd.raw(tensor.name), fmt, experts, n, k)
            return cls(weight, None, meta, fmt)
        if tensor.quant.name == "BF16" and stem + ".scale" not in rd.gguf:
            weight = empty_shaped(tensor.shape, st.bfloat16)
            rd.raw(tensor.name, out=weight.view(st.uint8).reshape(-1))
            return cls(weight, None, compact=pack_compact(weight, n, k, experts) if compact else None)
        raise SnowLLMError(f"{tensor.name}: unsupported Inkling expert format {tensor.quant.name}")

    def __call__(self, x: st.Tensor, ids: st.Tensor, prefill: bool = False,
                 plan: st.Tensor | None = None) -> st.Tensor:
        if self.meta is not None:
            return kquant_expert_linear(x, self.weight, self.meta, self.fmt, ids, plan, slots=self.slots)
        return expert_linear(x, self.weight, self.scale, ids, prefill, plan, self.compact,
                             plan_experts=128 if self.slots else None)


def pack_router(reader: GGUFReader, name: str, weight: st.Tensor) -> st.Tensor | None:
    from ...ops.gemm import gemm_bf16_shuffle_b

    experts, hidden = weight.shape
    if experts % 128 or hidden % 32 or not reader.gguf.is_bf16_exact(name):
        return None
    return gemm_bf16_shuffle_b(weight.bfloat16(), experts, hidden)


class ResidentInklingMoE:
    @staticmethod
    def project(module: InklingMoE, x: st.Tensor, ids: st.Tensor, prefill: bool) -> st.Tensor:
        if module.adaptive_layout:
            from ...ops.disk_moe import OffloadInklingMoE
            return OffloadInklingMoE.project_chunks(module, x, ids, prefill)
        activated, plan = module.activate(x, ids, prefill)
        return module.down(activated, ids, prefill, plan=plan)


class InklingMoE:
    adaptive_layout: bool

    def __init__(self, rd: GGUFReader, cfg: InklingConfig, layer: int, device_map: DeviceMap | None = None,
                 compact: bool = False) -> None:
        prefix = f"blk.{layer}."
        hidden, inter = cfg["hidden_size"], cfg["moe_intermediate_size"]
        self.intermediate = inter
        experts = cfg["num_experts"]
        self.topk, self.scale = cfg["num_experts_per_tok"], cfg["route_scale"]
        self.gate_cap, self.up_cap = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]
        router_name = prefix + "ffn_gate_inp.weight"
        self.router = rd.tensor(router_name, st.float32)
        self.packed_router = pack_router(rd, router_name, self.router)
        bias = prefix + "exp_probs_b.bias"
        self.bias = rd.tensor(bias, st.float32) if bias in rd.gguf else None
        with place(device_map, "experts.gate_up", layer):
            self.gate_up = ExpertProjection.load(rd, prefix + "ffn_gate_up_exps", experts, 2 * inter, hidden, compact)
        with place(device_map, "experts.down", layer):
            self.down = ExpertProjection.load(rd, prefix + "ffn_down_exps", experts, hidden, inter, compact)

        from ...ops.disk_moe import bind_inkling
        self.backend = bind_inkling(self, layer) or ResidentInklingMoE()

    @property
    def cache(self) -> OffloadInklingMoE | None:
        return None if isinstance(self.backend, ResidentInklingMoE) else self.backend

    def __call__(self, x: st.Tensor, prefill: bool = False, *,
                 post_conv: tuple[st.Tensor, st.Tensor, ConvPlan, st.Tensor, st.Tensor | None] | None = None) -> st.Tensor:
        from ...ops.inkling import combine, route, short_conv
        ids, weights = route(x, self.router, self.bias, self.topk, self.scale, prefill, packed=self.packed_router)
        states = self.backend.project(self, x, ids, prefill)
        if post_conv is None:
            return combine(states, weights, prefill)
        kernel, history, plan, residual, out = post_conv
        return short_conv(states, kernel, None, history, *plan, residual=residual, out_dtype=st.bfloat16,
                          expert_weights=weights, prefill=prefill, out=out)

    def plan(self, ids: st.Tensor, prefill: bool, packed: bool) -> st.Tensor | None:
        from ...ops.inkling import expert_plan
        experts, hidden = self.router.shape
        return expert_plan(ids, experts, hidden, self.intermediate, prefill, packed=packed)

    def activate(self, x: st.Tensor, ids: st.Tensor, prefill: bool,
                 gate_up: ExpertProjection | None = None) -> tuple[st.Tensor, st.Tensor | None]:
        from ...ops.inkling import softcapped_swiglu
        projection = self.gate_up if gate_up is None else gate_up
        plan = self.plan(ids, prefill, projection.scale is not None or self.down.scale is not None)
        projected = projection(x[:, None, :], ids, prefill, plan=plan)
        return softcapped_swiglu(projected, self.gate_cap, self.up_cap, prefill), plan
