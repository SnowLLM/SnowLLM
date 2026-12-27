# SPDX-License-Identifier: Apache-2.0
from . import _workspace
import ctypes
import functools
from typing import NamedTuple

from snowllm import tensor as st

from .._capi import ABI_VERSION, SnowLLMError, check, lib
from .allocation import empty, empty_like
from .operation import operator, workspace_capacity
from ._common import _chk, _p, _stream


class AttentionPlan(NamedTuple):
    cu: st.Tensor | None
    lengths: st.Tensor
    table: st.Tensor
    blocks: st.Tensor
    scratch: st.Tensor | None
    units: int
    window: int
    image_lookahead: st.Tensor | None = None


@functools.lru_cache(None)
def layout(dim, batch):
    out = (ctypes.c_int64 * 4)()
    check(lib.snowllm_gemma4_attention_layout(dim, batch, out), "gemma4_attention_layout")
    return tuple(out)


def supports_verify(width):
    return (hasattr(lib, "snowllm_gemma4_verify_attention") and
            _workspace.gemma4_verify(1, 256, width) > 0)


@operator
def make_plan(cu, lengths, table, dim, qmap, window, image_lookahead=None, verify_width=0):
    if cu is not None and not verify_width:
        units, blocks = qmap
        return AttentionPlan(cu, lengths, table, blocks, None, units, window, image_lookahead)
    batch = lengths.numel()
    _, slots, plan_elems, scratch_bytes = layout(dim, batch)
    if lengths.is_meta:
        plan_elems = workspace_capacity(("gemma4_decode_plan", dim), batch, lambda b: layout(dim, b)[2])
    if verify_width:
        scratch_bytes = workspace_capacity(("gemma4_verify_scratch", dim, verify_width), batch,
                lambda b: _workspace.gemma4_verify(layout(dim, b)[1], dim, verify_width))
    elif lengths.is_meta:
        scratch_bytes = workspace_capacity(("gemma4_decode_scratch", dim), batch, lambda b: layout(dim, b)[3])
    blocks = empty(plan_elems, dtype=st.int32, device=lengths.device)
    scratch = empty(scratch_bytes, dtype=st.uint8, device=lengths.device)
    if not lengths.is_meta:
        check(lib.snowllm_gemma4_decode_plan(_p(lengths), _p(blocks), batch, dim, slots, _stream()),
              "gemma4_decode_plan")
    return AttentionPlan(None, lengths, table, blocks, scratch, slots, window)


@operator
def attention(q, k, v, q_norm, k_norm, angles, mapping, cache, plan, eps, projection=None):
    rows, heads, dim = q.shape
    keys, values = cache.unbind()
    pages, page_size, kv_heads, cache_dim = keys.shape
    if cache_dim != dim or (dim, kv_heads) not in ((256, 8), (512, 2)) or heads != 16 or page_size != 16:
        raise SnowLLMError("incompatible Gemma 4 query and KV head geometry")
    for t, name, shape in ((q, "queries", q.shape), (keys, "key pages", keys.shape),
                           (values, "value pages", keys.shape)):
        _chk(t, name, st.bfloat16, *shape)
    if any((t is None) != (k is None) for t in (v, k_norm, mapping)):
        raise SnowLLMError("Gemma 4 KV projection, normalization and mapping must be supplied together")
    _chk(q_norm, "query normalization scale", st.float32, dim)
    if k is not None:
        _chk(k, "keys", st.bfloat16, rows, kv_heads, dim)
        _chk(v, "values", st.bfloat16, rows, kv_heads, dim)
        _chk(k_norm, "key normalization scale", st.float32, dim)
        _chk(mapping, "cache slots", st.int32, rows)
    for angle in angles:
        _chk(angle, "RoPE angles", st.float32, rows, dim//2)
    queries = empty_like(q)
    weight = workspace = None
    if projection is not None and plan.cu is not None and hasattr(lib, "snowllm_gemma4_prefill_oproj"):
        weight = projection.quant
        if weight is None or (projection.rows, projection.k, projection.dtype) != (2816, heads * dim, q.dtype):
            raise SnowLLMError("incompatible Gemma 4 output projection")
        size = workspace_capacity(("gemma4_prefill_oproj", dim), rows,
                                  _workspace.gemma4_prefill_oproj, dim)
        workspace = empty(size, device=q.device, dtype=st.uint8)
        out = empty(rows, projection.rows, device=q.device, dtype=q.dtype)
    else:
        out = empty_like(q)
    if not q.is_meta:
        check(lib.snowllm_gemma4_heads(
            _p(q), _p(k), _p(v), _p(q_norm), _p(k_norm), *map(_p, angles), _p(mapping),
            _p(queries), _p(keys) if k is not None else 0, _p(values) if k is not None else 0,
            rows, heads, kv_heads, dim, pages * page_size if k is not None else 0,
            eps, _stream()), "gemma4_heads")
        future = plan.image_lookahead
        if future is not None:
            _chk(future, "image query lookahead", st.int32, rows)
            if plan.cu is None or not plan.window:
                raise SnowLLMError("image query lookahead requires sliding prefill")
        legacy_image = ABI_VERSION < 101 and future is not None
        extra = (_p(future),) if ABI_VERSION >= 101 or legacy_image else ()
        if weight is not None:
            kernel = (lib.snowllm_gemma4_image_prefill_oproj if legacy_image
                      else lib.snowllm_gemma4_prefill_oproj)
            check(kernel(
                _p(queries), _p(keys), _p(values), _p(out), _p(plan.cu), _p(plan.lengths),
                _p(plan.table), _p(plan.blocks), _p(weight.quant), _p(weight.meta), _p(workspace),
                *plan.table.shape, plan.units, rows, dim, plan.window, weight.fmt, *extra, _stream()),
                "gemma4_prefill_oproj")
        elif plan.cu is None and rows != plan.lengths.numel():
            check(lib.snowllm_gemma4_verify_attention(
                _p(queries), _p(keys), _p(values), _p(out), _p(plan.lengths), _p(plan.table),
                _p(plan.blocks), _p(plan.scratch), *plan.table.shape, plan.units, dim, plan.window,
                rows // plan.lengths.numel(), _stream()), "gemma4_verify_attention")
        else:
            kernel = lib.snowllm_gemma4_image_attention if legacy_image else lib.snowllm_gemma4_attention
            check(kernel(
                _p(queries), _p(keys), _p(values), _p(out), _p(plan.cu), _p(plan.lengths),
                _p(plan.table), _p(plan.blocks), _p(plan.scratch), *plan.table.shape, plan.units,
                dim, plan.window, *extra, _stream()),
                "gemma4_attention")
    if weight is not None:
        return out
    ctx = out.flatten(1)
    return projection(None, ctx) if projection is not None else ctx
