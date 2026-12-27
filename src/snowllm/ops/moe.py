# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
import ctypes

from .operation import operator
from .allocation import empty
from snowllm import tensor as st

from .._capi import ABI_VERSION, build_geometry, check, lib, SnowLLMError
from ._common import _kquant_sizes, empty_bytes, empty_shaped, empty_shaped_like, _chk, _p, _passthru, _stream


@operator
def topk_scaled(logits, scale, topk):
    rows, experts = logits.shape
    _chk(logits, "router logits", st.float32)
    _chk(scale, "expert scales", st.float32, experts)
    ids = empty(rows, topk, device=logits.device, dtype=st.int32)
    weights = empty(rows, topk, device=logits.device, dtype=logits.dtype)
    if not logits.is_meta:
        if scale.device != logits.device:
            raise SnowLLMError("expert scales must share the router device")
        check(lib.snowllm_moe_topk_scaled(_p(logits), _p(scale), _p(weights), _p(ids),
                                          rows, experts, topk, _stream()), "moe_topk_scaled")
    return ids, weights


class _ExpertPack(ctypes.Structure):
    _fields_ = [(field, ctypes.c_void_p) for field in ("weight", "up", "p0", "p1", "p2")] + [
        ("experts", ctypes.c_int64), ("kind", ctypes.c_int), ("fmt", ctypes.c_int), ("down", ctypes.c_int)]


_EXPERT_KINDS = {"bf16": 0, "fp8": 1, "kquant": 2, "lowbit": 3, "scale": 4}


def _expert_sizes(kind, fmt, count, role):
    if kind not in ("kquant", "lowbit") or role not in ("gate_up", "down"):
        raise SnowLLMError(f"invalid expert layout {kind}/{role}")
    if ABI_VERSION >= 99:
        sizes = (ctypes.c_int64 * 4)()
        check(lib.snowllm_expert_weight_sizes(_EXPERT_KINDS[kind], fmt, count, role == "down", sizes),
              "expert_weight_sizes")
        return tuple(sizes[:2 if kind == "kquant" else 3]), sizes[3]
    prefix = f"snowllm_moe_{kind}_{role}"
    names = ("quant", "meta") if kind == "kquant" else ("p0", "p1", "p2")
    sizes = tuple(getattr(lib, f"{prefix}_{p}_bytes")(fmt, count) for p in names)
    return sizes, getattr(lib, f"{prefix}_stride")(count) if kind == "lowbit" else 0


def _pack_expert(kind, role, inputs, outputs, count, fmt=0):
    if ABI_VERSION >= 98:
        up = inputs[1] if len(inputs) == 2 else None
        planes = (*outputs, None, None)
        job = _ExpertPack(_p(inputs[0]), _p(up), *map(_p, planes[:3]), count,
                          _EXPERT_KINDS[kind], fmt, role == "down")
        check(lib.snowllm_pack_expert_weight(ctypes.byref(job), _stream()), "pack_expert_weight")
        return
    prefix = kind + "_" if kind in ("lowbit", "kquant", "scale") else ""
    suffix = "_fp8" if kind in ("fp8", "scale") else ""
    if role == "gate_up" and len(inputs) == 1:
        suffix = "_fused"
    name = f"snowllm_moe_{prefix}shuffle_{role}{suffix}"
    args = [fmt] if kind in ("lowbit", "kquant") else []
    check(getattr(lib, name)(*args, *map(_p, inputs), *map(_p, outputs), count, _stream()), name)


@operator
def moe_shuffle_gate_up(gate: st.Tensor, up: st.Tensor) -> st.Tensor:
    ne, I, H = gate.shape
    _chk(gate, "moe gate", st.bfloat16, ne, I, H)
    _chk(up, "moe up", st.bfloat16, ne, I, H)
    out = empty_shaped((ne, 2 * I, H), st.bfloat16)
    _pack_expert("bf16", "gate_up", (gate, up), (out,), ne)
    return out


@operator
def moe_shuffle_gate_up_fused(gate_up: st.Tensor) -> st.Tensor:
    ne = gate_up.shape[0]
    _chk(gate_up, "moe gate_up", st.bfloat16)
    out = empty_shaped_like(gate_up)
    _pack_expert("bf16", "gate_up", (gate_up,), (out,), ne)
    return out


@operator
def moe_scale_shuffle_gate_up_fp8(gate_s: st.Tensor, up_s: st.Tensor) -> st.Tensor:
    ne = gate_s.shape[0]
    out = empty_shaped((2 * (gate_s.numel() + up_s.numel()),), st.bfloat16)
    _pack_expert("scale", "gate_up", (gate_s, up_s), (out,), ne)
    return out


@operator
def moe_scale_shuffle_down_fp8(down_s: st.Tensor) -> st.Tensor:
    out = empty_shaped_like(down_s)
    _pack_expert("scale", "down", (down_s,), (out,), down_s.shape[0])
    return out


@operator
def moe_shuffle_down(down: st.Tensor) -> st.Tensor:
    ne = down.shape[0]
    _chk(down, "moe down", st.bfloat16)
    out = empty_shaped_like(down)
    _pack_expert("bf16", "down", (down,), (out,), ne)
    return out


@operator
def moe_shuffle_gate_up_fp8(gate: st.Tensor, up: st.Tensor) -> st.Tensor:
    ne, I, H = gate.shape
    _chk(gate, "moe gate fp8", st.uint8, ne, I, H)
    _chk(up, "moe up fp8", st.uint8, ne, I, H)
    out = empty_shaped((ne, 2 * I, H), st.uint8)
    _pack_expert("fp8", "gate_up", (gate, up), (out,), ne)
    return out


@operator
def moe_shuffle_down_fp8(down: st.Tensor) -> st.Tensor:
    ne = down.shape[0]
    _chk(down, "moe down fp8", st.uint8)
    out = empty_shaped_like(down)
    _pack_expert("fp8", "down", (down,), (out,), ne)
    return out


@operator
def moe_shuffle_router(router: st.Tensor, bias: st.Tensor | None = None) -> st.Tensor:
    _chk(router, "moe router", st.bfloat16)
    out = empty_bytes(lib.snowllm_moe_shuffle_router_bytes())
    pack = lib.snowllm_pack_router if ABI_VERSION >= 98 else lib.snowllm_moe_shuffle_router
    check(pack(_p(router), _p(bias), _p(out), _stream()), "pack_router")
    return out


moe_workspace_bytes = _passthru("moe_workspace_bytes", _workspace.moe_full)


@operator
def moe_variant_force(index: int) -> None:
    lib.snowllm_moe_variant_force(index)


@operator
def moe_variant_name(index: int) -> str:
    return lib.snowllm_moe_variant_name(index).decode()


_MOE_FULL_WORKSPACE = -1


def _full_moe(hidden, router, out, workspace, gate, down, shared_gate=None, shared_down=None,
              gate_scale=None, down_scale=None):
    from .inference import _weights
    weights = _weights((gate, gate_scale), (down, down_scale), (shared_gate, None), (shared_down, None))
    check(lib.snowllm_inference_moe(weights, _p(hidden), _p(router), None, None, _p(out),
          _p(workspace), workspace.nbytes, hidden.shape[0], _MOE_FULL_WORKSPACE, _stream()), "inference_moe")


@operator
def fused_moe(hidden: st.Tensor, router_w: st.Tensor, gate_up_w: st.Tensor,
              down_w: st.Tensor, out: st.Tensor, workspace: st.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    if ABI_VERSION >= 97:
        return _full_moe(hidden, router_w, out, workspace, gate_up_w, down_w)
    check(lib.snowllm_fused_moe(_p(hidden), _p(router_w), _p(gate_up_w), _p(down_w), _p(out),
                                _p(workspace), M, _stream()), "fused_moe")


@operator
def fused_moe_fp8(hidden: st.Tensor, router_w: st.Tensor, gate_up_w: st.Tensor,
                  down_w: st.Tensor, gate_up_scale: st.Tensor, down_scale: st.Tensor,
                  out: st.Tensor, workspace: st.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    if ABI_VERSION >= 97:
        return _full_moe(hidden, router_w, out, workspace, gate_up_w, down_w,
                         gate_scale=gate_up_scale, down_scale=down_scale)
    check(lib.snowllm_fused_moe_fp8(_p(hidden), _p(router_w), _p(gate_up_w), _p(down_w),
                                    _p(gate_up_scale), _p(down_scale), _p(out), _p(workspace), M,
                                    _stream()), "fused_moe_fp8")


class KQuantExpertWeight:
    def __init__(self, quant: st.Tensor, meta: st.Tensor, fmt: int) -> None:
        self.quant, self.meta, self.fmt = quant, meta, fmt

    @property
    def _snowllm_tensors(self):
        return self.quant, self.meta


SharedWeight = st.Tensor | KQuantExpertWeight


@operator
def kquant_gguf_bytes(fmt: int, rows: int, k: int) -> int:
    return _kquant_sizes(fmt, rows, k)[2]


@operator
def moe_kquant_shuffle_gate_up(gate: st.Tensor, up: st.Tensor, fmt: int,
                               num_experts: int) -> KQuantExpertWeight:
    from .disk_moe import packed_buffer
    (codes, metadata), _ = _expert_sizes("kquant", fmt, num_experts, "gate_up")
    quant = packed_buffer('gate_up', 'quant', num_experts, codes)
    meta = packed_buffer('gate_up', 'meta', num_experts, metadata)
    _pack_expert("kquant", "gate_up", (gate, up), (quant, meta), num_experts, fmt)
    return KQuantExpertWeight(quant, meta, fmt)


@operator
def moe_kquant_shuffle_down(down: st.Tensor, fmt: int,
                            num_experts: int) -> KQuantExpertWeight:
    from .disk_moe import packed_buffer
    if fmt in (21, 23):
        g = build_geometry()
        want = kquant_gguf_bytes(fmt, g.hidden, g.moe_inter) * num_experts
        if down.numel() != want:
            raise SnowLLMError(f'quantized MoE down needs {want} GGUF source bytes at K={g.moe_inter}')
    (codes, metadata), _ = _expert_sizes("kquant", fmt, num_experts, "down")
    quant = packed_buffer('down', 'quant', num_experts, codes)
    meta = packed_buffer('down', 'meta', num_experts, metadata)
    _pack_expert("kquant", "down", (down,), (quant, meta), num_experts, fmt)
    return KQuantExpertWeight(quant, meta, fmt)


def _shared_slab(w: SharedWeight) -> tuple[st.Tensor, st.Tensor | None, int]:
    return (w.quant, w.meta, w.fmt) if isinstance(w, KQuantExpertWeight) else (w, None, 0)


@operator
def fused_moe_kquant_split(hidden: st.Tensor, router_w: st.Tensor,
                           gate_up: KQuantExpertWeight, down: KQuantExpertWeight,
                           shared_gate_up: SharedWeight, shared_down: SharedWeight,
                           out: st.Tensor, workspace: st.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    if ABI_VERSION >= 97:
        return _full_moe(hidden, router_w, out, workspace, gate_up, down,
                         shared_gate_up, shared_down)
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
    if any(w.dtype != st.uint8 or w.numel() != size * (2 if fused else 1) or not w.is_contiguous()
           for w in weights):
        raise SnowLLMError("invalid compact IQ expert tensor")


class LowBitExpertWeight:
    def __init__(self, p0: st.Tensor, p1: st.Tensor, p2: st.Tensor | None, stride: int,
                 fmt: int) -> None:
        self.p0, self.p1, self.p2, self.stride, self.fmt = p0, p1, p2, stride, fmt

    @property
    def _snowllm_tensors(self):
        return self.p0, self.p1, self.p2


def _pack_lowbit(role, inputs, fmt, count):
    from .disk_moe import packed_buffer
    (n0, n1, n2), stride = _expert_sizes("lowbit", fmt, count, role)
    p0 = packed_buffer(role, 'p0', count, n0)
    p1 = packed_buffer(role, 'p1', count, n1)
    p2 = packed_buffer(role, 'p2', count, n2) if n2 else None
    _pack_expert("lowbit", role, inputs, (p0, p1, p2), count, fmt)
    return LowBitExpertWeight(p0, p1, p2, stride, fmt)


@operator
def moe_lowbit_shuffle_gate_up(gate_up: st.Tensor, fmt: int,
                               num_experts: int) -> LowBitExpertWeight:
    _check_compact_iq(fmt, num_experts, gate_up, fused=True)
    return _pack_lowbit("gate_up", (gate_up,), fmt, num_experts)


@operator
def moe_lowbit_shuffle_gate_up_split(gate: st.Tensor, up: st.Tensor, fmt: int,
                                     num_experts: int) -> LowBitExpertWeight:
    _check_compact_iq(fmt, num_experts, gate, up)
    return _pack_lowbit("gate_up", (gate, up), fmt, num_experts)


@operator
def moe_lowbit_shuffle_down(down: st.Tensor, fmt: int,
                            num_experts: int) -> LowBitExpertWeight:
    _check_compact_iq(fmt, num_experts, down, down=True)
    if fmt == IQ3_S:
        g = build_geometry()
        want = kquant_gguf_bytes(21, g.hidden, g.moe_inter) * num_experts
        if down.numel() != want:
            raise SnowLLMError(f'IQ3_S MoE down needs {want} GGUF source bytes at K={g.moe_inter}')
    return _pack_lowbit("down", (down,), fmt, num_experts)


@operator
def fused_moe_lowbit_split(hidden: st.Tensor, router_w: st.Tensor,
                           gate_up: LowBitExpertWeight, down: LowBitExpertWeight,
                           shared_gate_up: SharedWeight, shared_down: SharedWeight,
                           out: st.Tensor, workspace: st.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    if gate_up.stride != down.stride and gate_up.p0.shape == down.p0.shape:
        raise ValueError("gate_up and down planes were shuffled at different expert counts")
    if ABI_VERSION >= 97:
        return _full_moe(hidden, router_w, out, workspace, gate_up, down,
                         shared_gate_up, shared_down)
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_fused_moe_lowbit_split(gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden),
                                             _p(router_w), _p(gate_up.p0), _p(gate_up.p1),
                                             _p(gate_up.p2), _p(down.p0), _p(down.p1), _p(down.p2),
                                             _p(sgu), _p(sgu_m), _p(sdn), _p(sdn_m), _p(out),
                                             _p(workspace), M, _stream()),
          "fused_moe_lowbit_split")


@operator
def fused_moe_lowbit_kquant_down_split(hidden: st.Tensor, router_w: st.Tensor,
                                       gate_up: LowBitExpertWeight, down: KQuantExpertWeight,
                                       shared_gate_up: SharedWeight, shared_down: SharedWeight,
                                       out: st.Tensor, workspace: st.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    if ABI_VERSION >= 97:
        return _full_moe(hidden, router_w, out, workspace, gate_up, down,
                         shared_gate_up, shared_down)
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_fused_moe_lowbit_kquant_down_split(
        gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden), _p(router_w), _p(gate_up.p0),
        _p(gate_up.p1), _p(gate_up.p2), _p(down.quant), _p(down.meta), _p(sgu), _p(sgu_m), _p(sdn),
        _p(sdn_m), _p(out), _p(workspace), M, _stream()),
          "fused_moe_lowbit_kquant_down_split")


moe_router_shuffle_bytes = _passthru("moe_router_shuffle_bytes", _workspace.moe_router)


@operator
def moe_router_tid2eid(hidden: st.Tensor, router_w: st.Tensor, token_ids: st.Tensor,
                       tid2eid: st.Tensor) -> tuple[st.Tensor, st.Tensor]:
    M, all_ = hidden.shape[0], build_geometry().moe_topk_all
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(token_ids, "token_ids", st.int64, M)
    _chk(tid2eid, "tid2eid", st.int32, tid2eid.shape[0], tid2eid.shape[1])
    w = empty(M, all_, dtype=st.float32, device="cuda")
    ids = empty(M, all_, dtype=st.int32, device="cuda")
    shuf = empty_bytes(moe_router_shuffle_bytes(M))
    check(lib.snowllm_moe_router_tid2eid(_p(hidden), _p(router_w), _p(token_ids), _p(tid2eid),
                                         _p(w), _p(ids), _p(shuf), M, _stream()),
          "moe_router_tid2eid")
    return w, ids


@operator
def moe_experts_lowbit_split_tid2eid(hidden: st.Tensor, router_w: st.Tensor,
                                     token_ids: st.Tensor, tid2eid: st.Tensor,
                                     gate_up: LowBitExpertWeight, down: LowBitExpertWeight,
                                     shared_gate_up: SharedWeight, shared_down: SharedWeight,
                                     out: st.Tensor, workspace: st.Tensor) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _chk(token_ids, "token_ids", st.int64, M)
    _chk(tid2eid, "tid2eid", st.int32, tid2eid.shape[0], tid2eid.shape[1])
    sgu, sgu_m, sgu_fmt = _shared_slab(shared_gate_up)
    sdn, sdn_m, sdn_fmt = _shared_slab(shared_down)
    check(lib.snowllm_moe_experts_lowbit_split_tid2eid(
        gate_up.fmt, down.fmt, sgu_fmt, sdn_fmt, _p(hidden), _p(router_w), _p(token_ids),
        _p(tid2eid), _p(gate_up.p0), _p(gate_up.p1), _p(gate_up.p2), _p(down.p0), _p(down.p1),
        _p(down.p2), _p(sgu), _p(sgu_m), _p(sdn), _p(sdn_m), _p(out), _p(workspace), M, _stream()),
          "moe_experts_lowbit_split_tid2eid")
