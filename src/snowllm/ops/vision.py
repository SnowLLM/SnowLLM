# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .operation import operator
from .allocation import empty, result_tensor
from .norm import _layernorm, _norm_output
from snowllm import tensor as st

from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import _chk, _p, _passthru, _stream, drying


def _supported(sym: str) -> tuple[int, ...]:
    import ctypes
    query = getattr(lib, "snowllm_" + sym)
    n = query(None, 0)
    buf = (ctypes.c_int64 * n)()
    query(ctypes.cast(buf, ctypes.c_void_p), n)
    return tuple(buf)


SUPPORTED_HEAD_DIMS = _supported("vision_supported_head_dims")
SUPPORTED_LN_HIDDEN = _supported("vision_supported_ln_hidden")


@operator
def vision_norm_gelu(x: st.Tensor, norm: tuple[st.Tensor, st.Tensor], intermediate: st.Tensor,
                     *, arena, eps: float = 1e-5) -> st.Tensor:
    with arena.frame():
        work = arena.like(x, st.float32)
        stat = arena.new(x.shape[0], 1, dtype=st.float32)
        if work.is_meta:
            return x
        work.copy_(x)
        st.mean(work, dim=1, keepdim=True, out=stat)
        work.sub_(stat)
        st.vector_norm(work, dim=1, keepdim=True, out=stat)
        stat.square_().div_(x.shape[-1]).add_(eps).rsqrt_()
        work.mul_(stat)
        st.addcmul(norm[1], work, norm[0], out=work)
        intermediate.copy_(work)
        st.gelu(intermediate, out=x)
    return x


@operator
def vision_layernorm(x: st.Tensor, gamma: st.Tensor, beta: st.Tensor,
                     out: st.Tensor | None = None, eps: float | None = None, *, arena=None) -> st.Tensor:
    out, eps = _norm_output(x, out, eps, arena)
    shape = x.shape
    rows, width = shape
    _layernorm(x, gamma, beta, out, shape, rows, width, eps)
    return out


vision_gemm_scratch_bytes = _passthru("vision_gemm_scratch_bytes", _workspace.vision_gemm_scratch)
def vision_gemm_workspace_bytes(M, N, K):
    from .operation import workspace_capacity
    return workspace_capacity(
        ("vision_gemm", N, K), M,
        _workspace.vision_gemm, N, K,
    )


def _project(a, b, bias, residual, out, workspace, m, n, k, mode, act=0):
    if ABI_VERSION >= 102:
        size = workspace.nbytes if workspace is not None else 0
        status = lib.snowllm_vision_projection(_p(a), _p(b), _p(bias), _p(residual), _p(out),
                                               _p(workspace), size, m, n, k, mode, act, _stream())
    elif mode == 1:
        status = lib.snowllm_vision_gemm_bias_act(_p(a), _p(b), _p(workspace), _p(out), _p(bias),
                                                  _p(residual), m, n, k, act, _stream())
    else:
        kernel = lib.snowllm_auxiliary_gemm_half if mode == 2 else lib.snowllm_vision_projection
        status = kernel(_p(a), _p(b), _p(bias), _p(out), _p(workspace), m, n, k, _stream())
    check(status, "vision_projection")


@operator
def vision_projection(arena, x, weight, bias, out=None, m=None, n=None, k=None):
    m = x.shape[0] if m is None else m
    k = x.shape[1] if k is None else k
    if n is None:
        n = weight.numel() // k
    out = result_tensor(out, x, m, n, arena=arena)
    from .operation import workspace_capacity
    _chk(x, "projection input", st.bfloat16, m, k)
    _chk(out, "projection output", st.bfloat16, m, n)
    has_bias = bias is not None
    need = workspace_capacity(("vision_projection", n, k, has_bias), m,
                              _workspace.vision_projection, n, k, has_bias)
    with arena.frame():
        scratch = arena.workspace(need)
        _project(x, weight, bias, None, out, scratch, m, n, k, 0)
    return out


@operator
def vision_bias_act(x, bias, residual, out=None, act=0, *, arena=None):
    out = result_tensor(out, x, arena=arena)
    rows, columns = x.shape
    _chk(x, 'x', st.float32, rows, columns)
    _chk(out, 'out', st.bfloat16, rows, columns)
    check(lib.snowllm_vision_bias_act(_p(x), _p(bias), _p(residual), _p(out),
                                     rows, columns, act, _stream()), 'vision_bias_act')
    return out


@operator
def vision_gemm_bias_act(a: st.Tensor, b_shuffled: st.Tensor, a_scratch: st.Tensor,
                         out: st.Tensor, bias: st.Tensor | None,
                         residual: st.Tensor | None, M: int, N: int, K: int, act: int) -> None:
    _chk(a, "a", st.bfloat16, M, K)
    _chk(out, "out", st.bfloat16, M, N)
    _project(a, b_shuffled, bias, residual, out, a_scratch, M, N, K, 1, act)


@operator
def vision_rope_qk(qkv: st.Tensor, cos: st.Tensor, sin: st.Tensor, hidden: int,
                   num_heads: int, head_dim: int) -> None:
    M = qkv.shape[0]
    _chk(cos, "cos", st.float32, M, head_dim)
    _chk(sin, "sin", st.float32, M, head_dim)
    check(lib.snowllm_vision_rope_qk(_p(qkv), _p(cos), _p(sin), M, hidden, num_heads, head_dim,
                                     _stream()), "vision_rope_qk")


@operator
def vision_attn(q: st.Tensor, k: st.Tensor, v: st.Tensor, o: st.Tensor, S: int,
                hidden: int, num_heads: int, head_dim: int) -> None:
    check(lib.snowllm_vision_attn(_p(q), _p(k), _p(v), _p(o), S, hidden, num_heads, head_dim,
                                  _stream()), "vision_attn")


@operator
def vision_pos_embed_add(hidden: st.Tensor, table: st.Tensor,
                         indices: st.Tensor, weights: st.Tensor | None = None) -> None:
    M, H = hidden.shape
    _chk(hidden, "hidden", st.bfloat16, M, H)
    _chk(table, "position table", st.bfloat16, table.shape[0], H)
    _chk(indices, "position indices", st.int32, *((4, M) if weights is not None else (M,)))
    if weights is not None:
        _chk(weights, "position weights", st.float32, 4, M)
    if drying() is None and any(t.device != hidden.device for t in (table, indices, weights) if t is not None):
        raise SnowLLMError("vision_pos_embed_add: all tensors must share a device")
    check(lib.snowllm_vision_pos_embed_add(_p(hidden), _p(table), _p(indices), _p(weights),
                                          M, H, table.shape[0], _stream()),
          "vision_pos_embed_add")


@operator
def vision_attention_tile_map(cu: st.Tensor, rows: int) -> st.Tensor | None:
    if cu.numel() <= 2 or not hasattr(lib, 'snowllm_vision_attention_mapped'):
        return None
    _chk(cu, "image row offsets", st.int32)
    segments = cu.numel() - 1
    count = lib.snowllm_vision_attention_tile_count(rows, segments)
    if not count:
        return None
    out = empty(count,3,dtype=st.int32,device=cu.device)
    check(lib.snowllm_vision_attention_tile_map(_p(cu),_p(out),rows,segments,_stream()),
          "vision_attention_tile_map")
    return out


@operator
def vision_attention(qkv: st.Tensor, cos: st.Tensor | None, sin: st.Tensor | None,
                     cu: st.Tensor | None, out: st.Tensor | None = None, num_heads: int | None = None,
                     head_dim: int | None = None, *, tile_map: st.Tensor | None = None, arena=None) -> st.Tensor:
    if num_heads is None or head_dim is None:
        raise TypeError("vision_attention requires num_heads and head_dim")
    out = result_tensor(out, qkv, qkv.shape[0], num_heads * head_dim, arena=arena)
    M, H = out.shape
    _chk(qkv, "qkv", st.bfloat16, M, 3 * H)
    _chk(out, "attention output", st.bfloat16, M, H)
    if (cos is None) != (sin is None):
        raise SnowLLMError("vision_attention: cos and sin must both be present or absent")
    if cos is not None:
        _chk(cos, "cos", st.float32, M, head_dim)
        _chk(sin, "sin", st.float32, M, head_dim)
    if cu is not None:
        _chk(cu, "image row offsets", st.int32)
        if cu.dim() != 1 or cu.numel() < 1:
            raise SnowLLMError("vision_attention: expected cumulative image row offsets")
    elif M % 4 or cos is not None:
        raise SnowLLMError("vision_attention: four-token windows require M%4=0 without RoPE")
    if drying() is None and any(t.device != qkv.device for t in (cos, sin, cu, out) if t is not None):
        raise SnowLLMError("vision_attention: all tensors must share a device")
    segments = cu.numel() - 1 if cu is not None else M // 4
    args = (_p(qkv), _p(cos), _p(sin), _p(cu), _p(out))
    if tile_map is not None:
        count = lib.snowllm_vision_attention_tile_count(M,segments)
        _chk(tile_map,"vision attention tile map",st.int32,count,3)
        if cu is None or not count or (drying() is None and tile_map.device != qkv.device):
            raise SnowLLMError("vision_attention: tile map requires matching ragged input")
    status = lib.snowllm_vision_attention_mapped(*args, _p(tile_map), M, segments, H, num_heads,
                                                  head_dim, _stream())
    check(status, "vision_attention")
    return out


@operator
def vision_merge_norm(x: st.Tensor, gamma: st.Tensor, beta: st.Tensor,
                       out: st.Tensor | None = None, eps: float | None = None, *, indices: st.Tensor | None = None,
                       mean: st.Tensor | None = None, arena=None) -> st.Tensor:
    if eps is None:
        raise TypeError("vision_merge_norm requires eps")
    m, h = x.shape
    if m % 4 or h != 1152:
        raise SnowLLMError("vision_merge_norm: expected groups of four 1152-wide rows")
    _chk(x, "vision merge input", st.bfloat16, m, h)
    _chk(gamma, "vision merge gamma", st.bfloat16, 4*h)
    _chk(beta, "vision merge beta", st.bfloat16, 4*h)
    out = result_tensor(out, x, m // 4, 4 * h, arena=arena)
    _chk(out, "vision merge output", st.bfloat16, m//4, 4*h)
    if indices is not None:
        _chk(indices, "vision merge indices", st.int64, m)
    if mean is not None:
        _chk(mean, "vision merge mean", st.bfloat16, m//4, h)
    if drying() is None and any(t.device != x.device for t in (gamma, beta, out, indices, mean) if t is not None):
        raise SnowLLMError("vision_merge_norm: all tensors must share a device")
    check(lib.snowllm_vision_merge_norm(_p(x), _p(indices), _p(gamma), _p(beta), _p(out),
          _p(mean), m//4, h, eps, _stream()), "vision_merge_norm")
    return out
