# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from .operation import operator
from .allocation import empty
import torch

from .._capi import build_geometry, check, lib, SnowLLMError
from ._common import empty_bytes, empty_shaped, empty_shaped_like, _chk, _p, _passthru, _stream


@operator
def topk_scaled(logits, scale, topk):
    rows, experts = logits.shape
    _chk(logits, "router logits", torch.float32)
    _chk(scale, "expert scales", torch.float32, experts)
    ids = empty(rows, topk, device=logits.device, dtype=torch.int32)
    weights = empty(rows, topk, device=logits.device, dtype=logits.dtype)
    if not logits.is_meta:
        if scale.device != logits.device:
            raise SnowLLMError("expert scales must share the router device")
        check(lib.snowllm_moe_topk_scaled(_p(logits), _p(scale), _p(weights), _p(ids),
                                          rows, experts, topk, _stream()), "moe_topk_scaled")
    return ids, weights


@operator
def moe_shuffle_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    ne, I, H = gate.shape
    _chk(gate, "moe gate", torch.bfloat16, ne, I, H)
    _chk(up, "moe up", torch.bfloat16, ne, I, H)
    out = empty_shaped((ne, 2 * I, H), torch.bfloat16)
    check(lib.snowllm_moe_shuffle_gate_up(_p(gate), _p(up), _p(out), ne, _stream()),
          "moe_shuffle_gate_up")
    return out


@operator
def moe_shuffle_gate_up_fused(gate_up: torch.Tensor) -> torch.Tensor:
    ne = gate_up.shape[0]
    _chk(gate_up, "moe gate_up", torch.bfloat16)
    out = empty_shaped_like(gate_up)
    check(lib.snowllm_moe_shuffle_gate_up_fused(_p(gate_up), _p(out), ne, _stream()),
          "moe_shuffle_gate_up_fused")
    return out


@operator
def moe_scale_shuffle_gate_up_fp8(gate_s: torch.Tensor, up_s: torch.Tensor) -> torch.Tensor:
    ne = gate_s.shape[0]
    out = empty_shaped((2 * (gate_s.numel() + up_s.numel()),), torch.bfloat16)
    check(lib.snowllm_moe_scale_shuffle_gate_up_fp8(_p(gate_s), _p(up_s), _p(out), ne, _stream()),
          "moe_scale_shuffle_gate_up_fp8")
    return out


@operator
def moe_scale_shuffle_down_fp8(down_s: torch.Tensor) -> torch.Tensor:
    out = empty_shaped_like(down_s)
    check(lib.snowllm_moe_scale_shuffle_down_fp8(_p(down_s), _p(out), down_s.shape[0], _stream()),
          "moe_scale_shuffle_down_fp8")
    return out


@operator
def moe_shuffle_down(down: torch.Tensor) -> torch.Tensor:
    ne = down.shape[0]
    _chk(down, "moe down", torch.bfloat16)
    out = empty_shaped_like(down)
    check(lib.snowllm_moe_shuffle_down(_p(down), _p(out), ne, _stream()), "moe_shuffle_down")
    return out


@operator
def moe_shuffle_gate_up_fp8(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    ne, I, H = gate.shape
    _chk(gate, "moe gate fp8", torch.uint8, ne, I, H)
    _chk(up, "moe up fp8", torch.uint8, ne, I, H)
    out = empty_shaped((ne, 2 * I, H), torch.uint8)
    check(lib.snowllm_moe_shuffle_gate_up_fp8(_p(gate), _p(up), _p(out), ne, _stream()),
          "moe_shuffle_gate_up_fp8")
    return out


@operator
def moe_shuffle_down_fp8(down: torch.Tensor) -> torch.Tensor:
    ne = down.shape[0]
    _chk(down, "moe down fp8", torch.uint8)
    out = empty_shaped_like(down)
    check(lib.snowllm_moe_shuffle_down_fp8(_p(down), _p(out), ne, _stream()),
          "moe_shuffle_down_fp8")
    return out


@operator
def moe_shuffle_router(router: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    _chk(router, "moe router", torch.bfloat16)
    out = empty_bytes(lib.snowllm_moe_shuffle_router_bytes())
    check(lib.snowllm_moe_shuffle_router(_p(router), _p(bias), _p(out), _stream()),
          "moe_shuffle_router")
    return out


moe_workspace_bytes = _passthru("moe_workspace_bytes")


@operator
def moe_variant_force(index: int) -> None:
    lib.snowllm_moe_variant_force(index)


@operator
def moe_variant_name(index: int) -> str:
    return lib.snowllm_moe_variant_name(index).decode()


@operator
def fused_moe(hidden: torch.Tensor, router_w: torch.Tensor, gate_up_w: torch.Tensor,
              down_w: torch.Tensor, out: torch.Tensor, workspace: torch.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(out, "out", torch.bfloat16, M, hidden.shape[1])
    check(lib.snowllm_fused_moe(_p(hidden), _p(router_w), _p(gate_up_w), _p(down_w), _p(out),
                                _p(workspace), M, _stream()), "fused_moe")


@operator
def fused_moe_fp8(hidden: torch.Tensor, router_w: torch.Tensor, gate_up_w: torch.Tensor,
                  down_w: torch.Tensor, gate_up_scale: torch.Tensor, down_scale: torch.Tensor,
                  out: torch.Tensor, workspace: torch.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(out, "out", torch.bfloat16, M, hidden.shape[1])
    check(lib.snowllm_fused_moe_fp8(_p(hidden), _p(router_w), _p(gate_up_w), _p(down_w),
                                    _p(gate_up_scale), _p(down_scale), _p(out), _p(workspace), M,
                                    _stream()), "fused_moe_fp8")


class KQuantExpertWeight:
    def __init__(self, quant: torch.Tensor, meta: torch.Tensor, fmt: int) -> None:
        self.quant, self.meta, self.fmt = quant, meta, fmt


SharedWeight = torch.Tensor | KQuantExpertWeight


@operator
def kquant_gguf_bytes(fmt: int, rows: int, k: int) -> int:
    return lib.snowllm_kquant_gguf_bytes(fmt, rows, k)


@operator
def moe_kquant_shuffle_gate_up(gate: torch.Tensor, up: torch.Tensor, fmt: int,
                               num_experts: int) -> KQuantExpertWeight:
    from .disk_moe import packed_buffer
    quant = packed_buffer('gate_up', 'quant', num_experts, lib.snowllm_moe_kquant_gate_up_quant_bytes(fmt, num_experts))
    meta = packed_buffer('gate_up', 'meta', num_experts, lib.snowllm_moe_kquant_gate_up_meta_bytes(fmt, num_experts))
    check(lib.snowllm_moe_kquant_shuffle_gate_up(fmt, _p(gate), _p(up), _p(quant), _p(meta),
                                                 num_experts, _stream()),
          "moe_kquant_shuffle_gate_up")
    return KQuantExpertWeight(quant, meta, fmt)


@operator
def moe_kquant_shuffle_down(down: torch.Tensor, fmt: int,
                            num_experts: int) -> KQuantExpertWeight:
    from .disk_moe import packed_buffer
    if fmt in (21, 23):
        g = build_geometry()
        want = kquant_gguf_bytes(fmt, g.hidden, g.moe_inter) * num_experts
        if down.numel() != want:
            raise SnowLLMError(f'quantized MoE down needs {want} GGUF source bytes at K={g.moe_inter}')
    quant = packed_buffer('down', 'quant', num_experts, lib.snowllm_moe_kquant_down_quant_bytes(fmt, num_experts))
    meta = packed_buffer('down', 'meta', num_experts, lib.snowllm_moe_kquant_down_meta_bytes(fmt, num_experts))
    check(lib.snowllm_moe_kquant_shuffle_down(fmt, _p(down), _p(quant), _p(meta), num_experts,
                                              _stream()), "moe_kquant_shuffle_down")
    return KQuantExpertWeight(quant, meta, fmt)


def _shared_slab(w: SharedWeight) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    return (w.quant, w.meta, w.fmt) if isinstance(w, KQuantExpertWeight) else (w, None, 0)


@operator
def fused_moe_kquant_split(hidden: torch.Tensor, router_w: torch.Tensor,
                           gate_up: KQuantExpertWeight, down: KQuantExpertWeight,
                           shared_gate_up: SharedWeight, shared_down: SharedWeight,
                           out: torch.Tensor, workspace: torch.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(out, "out", torch.bfloat16, M, hidden.shape[1])
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_fused_moe_kquant_split(gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden),
                                             _p(router_w), _p(gate_up.quant), _p(gate_up.meta),
                                             _p(down.quant), _p(down.meta), _p(sgu), _p(sgu_m),
                                             _p(sdn), _p(sdn_m), _p(out), _p(workspace), M,
                                             _stream()), "fused_moe_kquant_split")


IQ2_XXS, IQ3_XXS, MXFP4, IQ2_S, IQ3_S, IQ1_S, IQ2_XS = range(7)

LOWBIT_FORMATS = {"IQ2_XXS": IQ2_XXS, "IQ3_XXS": IQ3_XXS, "MXFP4": MXFP4, "IQ2_S": IQ2_S,
                  "IQ3_S": IQ3_S, "IQ1_S": IQ1_S, "IQ2_XS": IQ2_XS}

KQUANT_FORMATS = {"Q2_K": 2, "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8,
                  "IQ4_NL": 20, "IQ4_XS": 23, "IQ3_S": 21, "Q5_0": 50, "Q5_1": 51, "Q2_0": 52}


def _check_compact_iq(fmt, count, *weights, fused=False, down=False):
    if fmt not in (IQ1_S, IQ2_XS):
        return
    role_query = getattr(lib, 'snowllm_moe_compact_iq_role_bytes', None)
    if role_query:
        size = role_query(fmt, count, down)
    else:
        query = getattr(lib, 'snowllm_moe_compact_iq_bytes', None)
        size = query(fmt, count) if query else 0
    if not size:
        raise SnowLLMError("IQ1_S and IQ2_XS experts require a compatible SnowLLM-Kernels build and model")
    if any(w.dtype != torch.uint8 or w.numel() != size * (2 if fused else 1) or not w.is_contiguous()
           for w in weights):
        raise SnowLLMError("invalid compact IQ expert tensor")


class LowBitExpertWeight:
    def __init__(self, p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor | None, stride: int,
                 fmt: int) -> None:
        self.p0, self.p1, self.p2, self.stride, self.fmt = p0, p1, p2, stride, fmt


@operator
def moe_lowbit_shuffle_gate_up(gate_up: torch.Tensor, fmt: int,
                               num_experts: int) -> LowBitExpertWeight:
    _check_compact_iq(fmt, num_experts, gate_up, fused=True)
    from .disk_moe import packed_buffer
    p0 = packed_buffer('gate_up', 'p0', num_experts, lib.snowllm_moe_lowbit_gate_up_p0_bytes(fmt, num_experts))
    p1 = packed_buffer('gate_up', 'p1', num_experts, lib.snowllm_moe_lowbit_gate_up_p1_bytes(fmt, num_experts))
    n2 = lib.snowllm_moe_lowbit_gate_up_p2_bytes(fmt, num_experts)
    p2 = packed_buffer('gate_up', 'p2', num_experts, n2) if n2 else None
    check(lib.snowllm_moe_lowbit_shuffle_gate_up_fused(fmt, _p(gate_up), _p(p0), _p(p1), _p(p2),
                                                       num_experts, _stream()),
          "moe_lowbit_shuffle_gate_up")
    return LowBitExpertWeight(p0, p1, p2, lib.snowllm_moe_lowbit_gate_up_stride(num_experts), fmt)


@operator
def moe_lowbit_shuffle_gate_up_split(gate: torch.Tensor, up: torch.Tensor, fmt: int,
                                     num_experts: int) -> LowBitExpertWeight:
    _check_compact_iq(fmt, num_experts, gate, up)
    from .disk_moe import packed_buffer
    p0 = packed_buffer('gate_up', 'p0', num_experts, lib.snowllm_moe_lowbit_gate_up_p0_bytes(fmt, num_experts))
    p1 = packed_buffer('gate_up', 'p1', num_experts, lib.snowllm_moe_lowbit_gate_up_p1_bytes(fmt, num_experts))
    n2 = lib.snowllm_moe_lowbit_gate_up_p2_bytes(fmt, num_experts)
    p2 = packed_buffer('gate_up', 'p2', num_experts, n2) if n2 else None
    check(lib.snowllm_moe_lowbit_shuffle_gate_up(fmt, _p(gate), _p(up), _p(p0), _p(p1), _p(p2),
                                                 num_experts, _stream()),
          "moe_lowbit_shuffle_gate_up_split")
    return LowBitExpertWeight(p0, p1, p2, lib.snowllm_moe_lowbit_gate_up_stride(num_experts), fmt)


@operator
def moe_lowbit_shuffle_down(down: torch.Tensor, fmt: int,
                            num_experts: int) -> LowBitExpertWeight:
    _check_compact_iq(fmt, num_experts, down, down=True)
    from .disk_moe import packed_buffer
    if fmt == IQ3_S:
        g = build_geometry()
        want = kquant_gguf_bytes(21, g.hidden, g.moe_inter) * num_experts
        if down.numel() != want:
            raise SnowLLMError(f'IQ3_S MoE down needs {want} GGUF source bytes at K={g.moe_inter}')
    p0 = packed_buffer('down', 'p0', num_experts, lib.snowllm_moe_lowbit_down_p0_bytes(fmt, num_experts))
    p1 = packed_buffer('down', 'p1', num_experts, lib.snowllm_moe_lowbit_down_p1_bytes(fmt, num_experts))
    n2 = lib.snowllm_moe_lowbit_down_p2_bytes(fmt, num_experts)
    p2 = packed_buffer('down', 'p2', num_experts, n2) if n2 else None
    check(lib.snowllm_moe_lowbit_shuffle_down(fmt, _p(down), _p(p0), _p(p1), _p(p2), num_experts,
                                              _stream()), "moe_lowbit_shuffle_down")
    return LowBitExpertWeight(p0, p1, p2, lib.snowllm_moe_lowbit_down_stride(num_experts), fmt)


@operator
def fused_moe_lowbit_split(hidden: torch.Tensor, router_w: torch.Tensor,
                           gate_up: LowBitExpertWeight, down: LowBitExpertWeight,
                           shared_gate_up: SharedWeight, shared_down: SharedWeight,
                           out: torch.Tensor, workspace: torch.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(out, "out", torch.bfloat16, M, hidden.shape[1])
    if gate_up.stride != down.stride and gate_up.p0.shape == down.p0.shape:
        raise ValueError("gate_up and down planes were shuffled at different expert counts")
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_fused_moe_lowbit_split(gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden),
                                             _p(router_w), _p(gate_up.p0), _p(gate_up.p1),
                                             _p(gate_up.p2), _p(down.p0), _p(down.p1), _p(down.p2),
                                             _p(sgu), _p(sgu_m), _p(sdn), _p(sdn_m), _p(out),
                                             _p(workspace), M, _stream()),
          "fused_moe_lowbit_split")


@operator
def fused_moe_lowbit_kquant_down_split(hidden: torch.Tensor, router_w: torch.Tensor,
                                       gate_up: LowBitExpertWeight, down: KQuantExpertWeight,
                                       shared_gate_up: SharedWeight, shared_down: SharedWeight,
                                       out: torch.Tensor, workspace: torch.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(out, "out", torch.bfloat16, M, hidden.shape[1])
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_fused_moe_lowbit_kquant_down_split(
        gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden), _p(router_w), _p(gate_up.p0),
        _p(gate_up.p1), _p(gate_up.p2), _p(down.quant), _p(down.meta), _p(sgu), _p(sgu_m), _p(sdn),
        _p(sdn_m), _p(out), _p(workspace), M, _stream()),
          "fused_moe_lowbit_kquant_down_split")


moe_router_shuffle_bytes = _passthru("moe_router_shuffle_bytes")


@operator
def moe_router_tid2eid(hidden: torch.Tensor, router_w: torch.Tensor, token_ids: torch.Tensor,
                       tid2eid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, all_ = hidden.shape[0], build_geometry().moe_topk_all
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(token_ids, "token_ids", torch.int64, M)
    _chk(tid2eid, "tid2eid", torch.int32, tid2eid.shape[0], tid2eid.shape[1])
    w = empty(M, all_, dtype=torch.float32, device="cuda")
    ids = empty(M, all_, dtype=torch.int32, device="cuda")
    shuf = empty_bytes(moe_router_shuffle_bytes(M))
    check(lib.snowllm_moe_router_tid2eid(_p(hidden), _p(router_w), _p(token_ids), _p(tid2eid),
                                         _p(w), _p(ids), _p(shuf), M, _stream()),
          "moe_router_tid2eid")
    return w, ids


@operator
def moe_experts_lowbit_split_tid2eid(hidden: torch.Tensor, router_w: torch.Tensor,
                                     token_ids: torch.Tensor, tid2eid: torch.Tensor,
                                     gate_up: LowBitExpertWeight, down: LowBitExpertWeight,
                                     shared_gate_up: SharedWeight, shared_down: SharedWeight,
                                     out: torch.Tensor, workspace: torch.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", torch.bfloat16, M, hidden.shape[1])
    _chk(out, "out", torch.bfloat16, M, hidden.shape[1])
    _chk(token_ids, "token_ids", torch.int64, M)
    _chk(tid2eid, "tid2eid", torch.int32, tid2eid.shape[0], tid2eid.shape[1])
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_moe_experts_lowbit_split_tid2eid(
        gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden), _p(router_w), _p(token_ids),
        _p(tid2eid), _p(gate_up.p0), _p(gate_up.p1), _p(gate_up.p2), _p(down.p0), _p(down.p1),
        _p(down.p2), _p(sgu), _p(sgu_m), _p(sdn), _p(sdn_m), _p(out), _p(workspace), M, _stream()),
          "moe_experts_lowbit_split_tid2eid")
