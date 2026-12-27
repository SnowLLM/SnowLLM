# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from contextlib import nullcontext

from . import _workspace
from .allocation import empty, result_tensor
from .operation import operator, workspace_capacity
from snowllm import tensor as st

from .._capi import SnowLLMError, check, lib
from ._common import (geo, KQuantProjWeight, Path, WeightArgs, _chk, _p, _proj_shuffle_kquant,
                      _shuffle, _stream, _projection_norm)


@operator
def linear_in_proj_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "in_proj w", st.bfloat16)
    return _shuffle(w, "linear_in_proj_shuffle_w", geo().hidden)


@operator
def linear_out_proj_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "lin out_proj w", st.bfloat16)
    return _shuffle(w, "linear_out_proj_shuffle_w", geo().lin_value_dim)


@operator
def linear_in_proj_qz_shuffle_w_fp8(w8: st.Tensor) -> st.Tensor:
    _chk(w8, "in_proj qz fp8", st.uint8)
    return _shuffle(w8, "linear_in_proj_qz_shuffle_w_fp8", geo().hidden)


@operator
def linear_in_proj_ba_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "in_proj ba", st.bfloat16)
    return _shuffle(w, "linear_in_proj_ba_shuffle_w", geo().hidden)


@operator
def linear_out_proj_shuffle_w_fp8(w8: st.Tensor) -> st.Tensor:
    _chk(w8, "lin out_proj w fp8", st.uint8)
    return _shuffle(w8, "linear_out_proj_shuffle_w_fp8", geo().lin_value_dim)


@operator
def linear_in_proj_qz_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().lin_off_b, geo().hidden,
                                "linear_in_proj_qz_shuffle_w_kquant")


@operator
def linear_in_proj_qkv_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().lin_conv_dim, geo().hidden,
                                "linear_in_proj_qkv_shuffle_w_kquant")


@operator
def linear_in_proj_z_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().lin_value_dim, geo().hidden,
                                "linear_in_proj_z_shuffle_w_kquant")


@operator
def linear_out_proj_shuffle_w_kquant(blocks: st.Tensor, fmt: int) -> KQuantProjWeight:
    return _proj_shuffle_kquant(blocks, fmt, geo().hidden, geo().lin_value_dim,
                                "linear_out_proj_shuffle_w_kquant")


@operator
def fused_linear_attn_workspace_bytes(M: int, path: Path = Path.PREFILL) -> int:
    return workspace_capacity('fused_linear_attn', int(M), _workspace.fused_linear_attn,
                              int(path))


@operator
def linear_attn_checkpoint_rows(first: int, rows: int, interval: int) -> int:
    """Token capacity for a span that publishes complete periodic checkpoints."""
    return lib.snowllm_linear_attn_checkpoint_rows(first, rows, interval)


def _blocks(w: KQuantProjWeight | None) -> tuple:
    return (w.quant, w.meta) if w is not None else (None, None)


def _fmt(w: KQuantProjWeight | None) -> int:
    return w.fmt if w is not None else 0


class LinearAttnWeights(WeightArgs):
    def __init__(self, in_proj: st.Tensor | KQuantProjWeight | None, conv: st.Tensor,
                 A_log: st.Tensor, dt_bias: st.Tensor, norm_gamma: st.Tensor,
                 out_proj: st.Tensor | KQuantProjWeight | None,
                 in_proj_qz: st.Tensor | None = None,
                 in_proj_qz_scale: st.Tensor | None = None,
                 in_proj_ba: st.Tensor | None = None,
                 out_proj_scale: st.Tensor | None = None,
                 in_proj_qz_kq: KQuantProjWeight | None = None,
                 out_proj_kq: KQuantProjWeight | None = None,
                 in_proj_qkv_kq: KQuantProjWeight | None = None,
                 in_proj_z_kq: KQuantProjWeight | None = None,
                 out_proj_v_stored_order: bool = False) -> None:
        _chk(conv, "conv_w", st.bfloat16)
        nvh = A_log.numel()
        _chk(A_log, "A_log", st.float32, nvh)
        _chk(dt_bias, "dt_bias", st.float32, nvh)
        _chk(norm_gamma, "norm_gamma", st.bfloat16)
        if sum(x is not None for x in (in_proj_qz, in_proj_qz_kq, in_proj_qkv_kq)) > 1:
            raise SnowLLMError("in_proj takes one quantized form: fp8, one k-quant over qkv|z, or "
                               "a k-quant each")
        if (in_proj_qkv_kq is None) != (in_proj_z_kq is None):
            raise SnowLLMError("the split k-quant in_proj needs both halves; a half that cannot go "
                               "quantized takes the whole in_proj to bf16")
        base = (in_proj, conv, A_log, dt_bias, norm_gamma, out_proj, in_proj_qz,
                in_proj_qz_scale, in_proj_ba, out_proj_scale)
        super().__init__(*base, *_blocks(in_proj_qz_kq), *_blocks(out_proj_kq),
                         _fmt(in_proj_qz_kq), _fmt(out_proj_kq),
                         *_blocks(in_proj_qkv_kq), _fmt(in_proj_qkv_kq),
                         *_blocks(in_proj_z_kq), _fmt(in_proj_z_kq), int(out_proj_v_stored_order))


@operator
def fused_linear_attn(x: st.Tensor, w: LinearAttnWeights, cu_seqlens: st.Tensor | None,
                      has_state: st.Tensor | None, state_indices: st.Tensor | None,
                      conv_state: st.Tensor, recurrent_state: st.Tensor,
                      workspace: st.Tensor | None = None, out: st.Tensor | None = None,
                      B: int | None = None, path: Path | None = None,
                      num_accepted: st.Tensor | None = None,
                      ckpt: tuple | None = None,
                      retain: tuple | None = None,
                      residual: st.Tensor | None = None,
                      gamma: st.Tensor | None = None, eps: float = 0.0, *,
                      residual_out: st.Tensor | None = None, arena=None) -> st.Tensor:
    if B is None or path is None:
        raise TypeError("fused_linear_attn requires B and path")
    M = x.shape[0]
    out = result_tensor(out, x, arena=arena)
    decode = path == Path.DECODE
    _chk(x, "x", st.bfloat16, M, x.shape[1])
    _chk(out, "out", st.bfloat16, M, x.shape[1])
    norm = _projection_norm(x, residual, gamma, residual_out)
    if state_indices is not None:
        _chk(state_indices, "state_indices", st.int32, B if (retain or not decode) else M)
    if num_accepted is not None:
        _chk(num_accepted, "num_accepted", st.int32, B)
    at, slots, n, ck_conv, ck_rec = ckpt or (None, None, 0, None, None)
    if n:
        _chk(at, "ckpt_at", st.int32, B, n)
        _chk(slots, "ckpt_slots", st.int32, B, n)
    rq, rc, rb = retain or (None, None, None)
    with arena.frame() if workspace is None and arena is not None else nullcontext():
        if workspace is None:
            size = fused_linear_attn_workspace_bytes(M, path)
            workspace = arena.workspace(size) if arena is not None else empty(size, dtype=st.uint8, device=x.device)
        check(lib.snowllm_fused_linear_attn(_p(x), *norm, eps, *w.args,
                                            _p(cu_seqlens), _p(has_state),
                                            _p(state_indices), _p(num_accepted), _p(conv_state),
                                            _p(recurrent_state), _p(at), _p(slots), n, _p(ck_conv),
                                            _p(ck_rec), _p(workspace), _p(out), B, M,
                                            int(path), _stream(), _p(rq), _p(rc), _p(rb)),
              "fused_linear_attn")
    return out


@operator
def linear_attn_retain_bytes(M: int, *, reserve=False) -> tuple[int, int, int]:
    return tuple(workspace_capacity('linear_retain', int(M), lib.snowllm_linear_attn_retain_bytes,
                                    i, reserve=reserve) for i in range(3))


@operator
def linear_attn_advance(retain: tuple, w: LinearAttnWeights, state_indices: st.Tensor,
                        num_accepted: st.Tensor, conv_state: st.Tensor,
                        recurrent_state: st.Tensor, B: int, T: int,
                        cu_seqlens: st.Tensor | None = None) -> None:
    _chk(state_indices, "state_indices", st.int32, B)
    _chk(num_accepted, "num_accepted", st.int32, B)
    if cu_seqlens is not None:
        _chk(cu_seqlens, "cu_seqlens", st.int32, B+1)
    rq, rc, rb = retain
    check(lib.snowllm_linear_attn_advance(_p(rq), _p(rc), _p(rb), _p(w.t[2]), _p(w.t[3]),
                                          _p(state_indices), _p(num_accepted), _p(conv_state),
                                          _p(recurrent_state), B, T, _p(cu_seqlens), _stream()),
          "linear_attn_advance")


def linear_defer_snapshots(width):
    return hasattr(lib, 'snowllm_linear_commit') and bool(lib.snowllm_linear_defer_snapshots(width))


@operator
def linear_commit(table, slots, kept, width, *, per_token, cu_seqlens=None):
    B = kept.numel()
    _chk(table, 'linear commit table', st.int64, table.shape[0], 7)
    _chk(slots, 'linear state slots', st.int32, B * width if per_token else B)
    _chk(kept, 'committed lengths', st.int32, B)
    if cu_seqlens is not None:
        _chk(cu_seqlens, 'linear row offsets', st.int32, B + 1)
    check(lib.snowllm_linear_commit(_p(table), table.shape[0], _p(slots), _p(kept), B, width,
                                     per_token, _p(cu_seqlens), _stream()), 'linear_commit')


@operator
def linear_state_slots(group: int, live: int, rows: int, slots_per_request: int) -> list[int]:
    import ctypes
    buf = (ctypes.c_int32 * rows)()
    lib.snowllm_linear_state_slots(group, live, rows, slots_per_request, buf)
    return list(buf)
