# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import math
from typing import NamedTuple

import numpy as np

from .allocation import empty, result_tensor
from .operation import operator
from snowllm import tensor as st

from .. import snow
from .._capi import ABI_VERSION, check, lib
from ._common import _chk, _p, _stream


def _check_rope(theta: float, dim: int) -> None:
    if dim <= 0 or dim % 2:
        raise ValueError("RoPE requires a positive even rotary dimension")
    if not 0 < theta < math.inf:
        raise ValueError("RoPE requires a finite positive theta")


def _fp32_powers(theta: float, dim: int) -> np.ndarray:
    indices = np.arange(0, dim, 2, dtype=np.float32) / dim
    log_power = np.log(float(np.float32(theta))) * indices.astype(np.float64)
    ln2 = np.log(2.0)
    exponent = np.rint(log_power / ln2).astype(np.int32)
    r = log_power - exponent * ln2
    # Match the FP32 RoPE table's rounding of the nonlinear term, power and reciprocal.
    correction = (np.expm1(r) - r).astype(np.float32)
    return np.ldexp((1 + r + correction).astype(np.float32), exponent)


class RopeTable(NamedTuple):
    inv_freq: st.Tensor
    mscale: float

    def to_device(self) -> "RopeTable":
        return RopeTable(snow.to_device(self.inv_freq), self.mscale)


def rope_table(theta: float, dim: int, *, factor: float = 1.0, original_context: int | None = None,
               beta_fast: float = 32.0, beta_slow: float = 1.0, compute_dtype: st.dtype = st.float32,
               mscale: float | None = None) -> RopeTable:
    _check_rope(theta, dim)
    if compute_dtype == st.float32:
        powers = _fp32_powers(theta, dim)
    elif compute_dtype == st.float64:
        powers = np.power(theta, np.arange(0, dim, 2, dtype=np.float64) / dim)
    else:
        raise ValueError("RoPE tables support FP32 or FP64 computation")
    inv = np.reciprocal(powers)
    if factor != 1.0:
        if original_context is None or original_context <= 0 or not 0 < factor < math.inf:
            raise ValueError("YaRN requires a positive original context and a finite positive factor")
        if theta <= 1 or not 0 < beta_slow <= beta_fast < math.inf:
            raise ValueError("YaRN requires theta > 1 and 0 < beta_slow <= beta_fast")

        def correction(beta: float) -> float:
            return dim * math.log(original_context / (beta * 2 * math.pi)) / (2 * math.log(theta))

        low = max(0, math.floor(correction(beta_fast)))
        high = min(dim - 1, math.ceil(correction(beta_slow)))
        index = np.arange(dim // 2, dtype=powers.dtype)
        ramp = np.clip((index - low) / max(0.001, high - low), 0, 1)
        ext = 1.0 - ramp
        inv = (1.0 / (factor * powers)) * (1.0 - ext) + inv * ext
    scale = 1.0 + 0.1 * math.log(factor) if mscale is None else mscale
    return RopeTable(st.from_numpy(inv.astype(np.float32, copy=False)), scale)


def rope_table_from_config(cfg: dict, factor: float = 1.0, orig_max_pos: int | None = None,
                           beta_fast: float = 32.0, beta_slow: float = 1.0) -> RopeTable:
    rp = cfg["rope_parameters"]
    dim = int(cfg["head_dim"] * rp["partial_rotary_factor"])
    if factor > 1.0 and orig_max_pos is None:
        orig_max_pos = int(cfg["max_position_embeddings"])
    return rope_table(float(rp["rope_theta"]), dim, factor=max(1.0, factor),
                      original_context=orig_max_pos, beta_fast=beta_fast, beta_slow=beta_slow)


def base_inv_freq(theta: float, dim: int) -> st.Tensor:
    return rope_table(theta, dim).inv_freq


def direct_inv_freq(theta: float, dim: int, *, device: str | st.device | None = None,
                    out: st.Tensor | None = None) -> st.Tensor:
    # A negative exponent and a reciprocal of a rounded positive power can round differently.
    _check_rope(theta, dim)
    if out is None:
        out = snow.empty(dim // 2, dtype=st.float32, device=device)
    elif out.dtype != st.float32 or out.shape != (dim // 2,):
        raise ValueError("RoPE requires an FP32 output of length dim // 2")
    elif device is not None:
        target = st.device(device)
        if target.type != out.device.type or (target.index is not None and target != out.device):
            raise ValueError("RoPE output must be on the requested device")
    snow.arange(0, dim, 2, out=out)
    return st.pow(theta, out.div_(-dim), out=out)


def vision_rope_table(positions, inv_freq, *, cls_token=False):
    angles = (positions.unsqueeze(-1) * inv_freq).flatten(1)
    angles = snow.cat((angles, angles), dim=-1)
    if cls_token:
        angles = st.nn.pad(angles, (0, 0, 1, 0))
    return st.cos(angles), st.sin(angles)


@operator
def rope_cos_sin_half(positions, inv_freq):
    rows, = positions.shape
    half, = inv_freq.shape
    _chk(positions, "positions", st.int64)
    _chk(inv_freq, "inverse frequencies", st.float32)
    angles = empty(2, rows, half, dtype=inv_freq.dtype, device=positions.device)
    cos, sin = angles.unbind()
    if not positions.is_meta:
        if positions.device != inv_freq.device:
            raise ValueError("RoPE positions and frequencies must share a device")
        check(lib.snowllm_rope_cos_sin_half(_p(positions), _p(inv_freq), _p(cos), _p(sin),
                                            rows, 2 * half, _stream()), "rope_cos_sin_half")
    return cos, sin


@operator
def rope_cos_sin(position_ids: st.Tensor, inv_freq: st.Tensor, cos: st.Tensor | None = None,
                 sin: st.Tensor | None = None, mrope: bool = True, mscale: st.Tensor | None = None, *,
                 arena=None) -> tuple[st.Tensor, st.Tensor]:
    if cos is None:
        rows = position_ids.numel() // 3 if mrope else position_ids.shape[-1]
        cos = result_tensor(None, position_ids, rows, 64, dtype=st.float32, arena=arena)
    M = cos.shape[0]
    sin = result_tensor(sin, position_ids, M, 64, dtype=st.float32, arena=arena)
    _chk(position_ids, "position_ids", st.int64)
    _chk(inv_freq, "inv_freq", st.float32)
    if mscale is not None:
        _chk(mscale, "RoPE scale", st.float32, 1)
    if ABI_VERSION >= 101 or mscale is not None:
        fn = lib.snowllm_rope_cos_sin if ABI_VERSION >= 101 else lib.snowllm_rope_cos_sin_scaled
        check(fn(_p(position_ids), _p(inv_freq), _p(mscale), _p(cos), _p(sin), M, int(mrope),
                 _stream()), "rope_cos_sin")
    else:
        fn = lib.snowllm_rope_cos_sin_mrope if mrope else lib.snowllm_rope_cos_sin
        check(fn(_p(position_ids), _p(inv_freq), _p(cos), _p(sin), M, _stream()), "rope_cos_sin")
    return cos, sin


@operator
def rope_apply(q: st.Tensor, k: st.Tensor, cos: st.Tensor, sin: st.Tensor) -> None:
    M = q.shape[0]
    check(lib.snowllm_rope_apply_q(_p(q), _p(cos), _p(sin), M, _stream()), "rope_apply_q")
    check(lib.snowllm_rope_apply_k(_p(k), _p(cos), _p(sin), M, _stream()), "rope_apply_k")


@operator
def dsv4_rope_cos_sin(position_ids: st.Tensor, inv_freq: st.Tensor, cos: st.Tensor | None = None,
                      sin: st.Tensor | None = None, mscale: float = 1.0, *,
                      arena=None) -> tuple[st.Tensor, st.Tensor]:
    _chk(inv_freq, "inv_freq", st.float32, 32)
    rows, half = position_ids.numel(), inv_freq.numel()
    cos = result_tensor(cos, position_ids, rows, half, dtype=st.float32, arena=arena)
    sin = result_tensor(sin, position_ids, rows, half, dtype=st.float32, arena=arena)
    _chk(position_ids, "position_ids", st.int64)
    check(lib.snowllm_dsv4_rope_cos_sin(_p(position_ids), _p(inv_freq), mscale, _p(cos), _p(sin),
                                        cos.shape[0], _stream()), "dsv4_rope_cos_sin")
    return cos, sin


@operator
def dsv4_rope_tail(x: st.Tensor, cos: st.Tensor, sin: st.Tensor,
                   inverse: bool = False) -> None:
    _chk(x, "x", st.bfloat16)
    M, heads, head_size = x.shape
    check(lib.snowllm_dsv4_rope_tail(_p(x), _p(cos), _p(sin), head_size, heads, M, int(inverse),
                                     _stream()), "dsv4_rope_tail")


@operator
def dsv4_rope_tail_group(out: st.Tensor, x: st.Tensor, cos: st.Tensor, sin: st.Tensor,
                         head_size: int, col0: int, group_width: int, groups: int = 1,
                         inverse: bool = False) -> None:
    _chk(x, "x", st.bfloat16)
    _chk(out, "out", st.bfloat16)
    M, width = x.shape
    check(lib.snowllm_dsv4_rope_tail_group(_p(out), _p(x), _p(cos), _p(sin), head_size, width, col0,
                                           group_width, groups, M, int(inverse), _stream()),
          "dsv4_rope_tail_group")
