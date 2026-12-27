# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .allocation import empty, result_tensor
from .inference import _run_mlp
from .operation import operator
from snowllm import tensor as st

from .._capi import SnowLLMError, check, lib
from ._common import (geo, KQuantProjWeight, _chk, _chk_rows, _p, _proj_shuffle_kquant, _shuffle,
                      _passthru, _stream)


@operator
def geglu(gate, up):
    dense = gate.is_contiguous() and up.is_contiguous()
    validate = _chk if dense else _chk_rows
    validate(gate, "GEGLU gate", st.bfloat16)
    validate(up, "GEGLU values", st.bfloat16)
    if gate.device != up.device or gate.shape != up.shape:
        raise SnowLLMError("GEGLU tensors must share a shape and device")
    out = empty(*gate.shape, dtype=gate.dtype, device=gate.device)
    if gate.is_meta:
        return out
    if dense:
        width = gate.numel()
        layout = (1, width, width, width)
    else:
        layout = (*gate.shape, gate.stride(0), up.stride(0))
    check(lib.snowllm_mlp_geglu_rows(_p(gate), _p(up), _p(out), *layout, _stream()), "mlp_geglu_rows")
    return out


@operator
def swiglu(gate, up, out=None, *, limit=0.0, round_silu=False, arena=None) -> st.Tensor:
    """SiLU(gate) * up, with optional asymmetric clamp and BF16 SiLU rounding."""
    out = result_tensor(out, gate, arena=arena)
    for value, name in ((gate, "gate"), (up, "up"), (out, "SwiGLU output")):
        _chk(value, name, st.bfloat16, *gate.shape)
    if limit < 0:
        raise SnowLLMError("SwiGLU clamp must be nonnegative")
    check(lib.snowllm_mlp_swiglu(_p(gate), _p(up), _p(out), gate.numel(), limit,
                               round_silu, _stream()), "mlp_swiglu")
    return out


@operator
def mlp_gate_up_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "gate_up w", st.bfloat16)
    return _shuffle(w, "mlp_gate_up_shuffle_w", geo().hidden)


@operator
def mlp_gate_up_shuffle_w_fp8(w8: st.Tensor) -> st.Tensor:
    _chk(w8, "gate_up w fp8", st.uint8)
    return _shuffle(w8, "mlp_gate_up_shuffle_w_fp8", geo().hidden)


@operator
def mlp_gate_up_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().mlp_gate_up_n, geo().hidden,
                                "mlp_gate_up_shuffle_w_kquant")


@operator
def mlp_gate_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().mlp_inter, geo().hidden,
                                "mlp_gate_shuffle_w_kquant")


@operator
def mlp_up_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().mlp_inter, geo().hidden,
                                "mlp_up_shuffle_w_kquant")


@operator
def mlp_down_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "down w", st.bfloat16)
    return _shuffle(w, "mlp_down_shuffle_w", geo().mlp_inter)


@operator
def mlp_down_shuffle_w_fp8(w8: st.Tensor) -> st.Tensor:
    _chk(w8, "down w fp8", st.uint8)
    return _shuffle(w8, "mlp_down_shuffle_w_fp8", geo().mlp_inter)


@operator
def mlp_down_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().hidden, geo().mlp_inter,
                                "mlp_down_shuffle_w_kquant")


mlp_workspace_bytes = _passthru("fused_mlp_workspace_bytes", _workspace.fused_mlp)


@operator
def fused_mlp(hidden: st.Tensor, gate_up_w: st.Tensor, down_w: st.Tensor,
              out: st.Tensor, workspace: st.Tensor, decode: bool) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _run_mlp(hidden, gate_up_w, down_w, out, workspace, decode)


@operator
def fused_mlp_fp8(hidden: st.Tensor, gate_up_w: st.Tensor, gate_up_scale: st.Tensor,
                  down_w: st.Tensor, down_scale: st.Tensor, out: st.Tensor,
                  workspace: st.Tensor, decode: bool) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _run_mlp(hidden, gate_up_w, down_w, out, workspace, decode, gate_up_scale, down_scale)


@operator
def fused_mlp_kquant(hidden: st.Tensor, gate_up: KQuantProjWeight, down: KQuantProjWeight,
                     out: st.Tensor, workspace: st.Tensor, decode: bool) -> None:
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _run_mlp(hidden, gate_up, down, out, workspace, decode)


@operator
def fused_mlp_kquant_split(hidden: st.Tensor, gate: KQuantProjWeight, up: KQuantProjWeight,
                           down: KQuantProjWeight, out: st.Tensor, workspace: st.Tensor,
                           decode: bool) -> None:
    """The same block with gate and up cut apart -- for a GGUF that stored them at different widths.

    `gate` and `up` must NOT share a format: equal ones are a byte concatenation
    `mlp_gate_up_shuffle_w_kquant` already serves in one weight, and the library refuses the pair
    rather than compile a redundant kernel for it. Workspace and output are `fused_mlp_kquant`'s.
    """
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _run_mlp(hidden, gate, down, out, workspace, decode, up=up)


@operator
def fused_mlp_kquant_bf16_down(hidden: st.Tensor, gate_up: KQuantProjWeight,
                               down_w: st.Tensor, out: st.Tensor, workspace: st.Tensor,
                               decode: bool) -> None:
    """gate|up packed, down read as bf16 -- for a checkpoint whose ffn_down is an unserved format."""
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _run_mlp(hidden, gate_up, down_w, out, workspace, decode)


@operator
def fused_mlp_kquant_split_bf16_down(hidden: st.Tensor, gate: KQuantProjWeight,
                                     up: KQuantProjWeight, down_w: st.Tensor,
                                     out: st.Tensor, workspace: st.Tensor,
                                     decode: bool) -> None:
    """...and the same with gate and up at different widths as well."""
    M = hidden.shape[0]
    _chk(hidden, "hidden", st.bfloat16, M, hidden.shape[1])
    _chk(out, "out", st.bfloat16, M, hidden.shape[1])
    _run_mlp(hidden, gate, down_w, out, workspace, decode, up=up)
