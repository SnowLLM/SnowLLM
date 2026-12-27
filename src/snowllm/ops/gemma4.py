# SPDX-License-Identifier: Apache-2.0
from . import _workspace
import ctypes
from dataclasses import replace
from functools import cache

from snowllm import tensor as st

from .._capi import SnowLLMError, check, lib
from ._common import _chk, _overlaps, _p, _stream, empty_bytes
from .allocation import empty
from .disk_moe import Catalog, Layout, Plane, Records, binding, load_buffer, planning_disk
from .inkling import packed_logits, add_residual, combine, normalize_rows
from .moe import KQUANT_FORMATS, topk_scaled
from .operation import operator, workspace_capacity


@operator
def post_norm_residual(residual, x, weight, eps, y=None, y_weight=None, sum_weight=None, scale=None):
    rows, width = residual.shape
    _chk(residual, "Gemma residual", st.float32)
    _chk(x, "Gemma branch output", st.bfloat16, rows, width)
    _chk(weight, "Gemma branch norm", st.float32, width)
    if rows < 1 or width != 2816 or any((t is None) != (y is None) for t in (y_weight, sum_weight, scale)):
        raise SnowLLMError("invalid Gemma post-normalization dimensions or branch weights")
    if y is not None:
        _chk(y, "Gemma expert output", st.bfloat16, rows, width)
        _chk(y_weight, "Gemma expert norm", st.float32, width)
        _chk(sum_weight, "Gemma FFN norm", st.float32, width)
        _chk(scale, "Gemma output scale", st.float32, 1)
    inputs = (x, weight, y, y_weight, sum_weight, scale)
    if any(t.device != residual.device or _overlaps(residual, t) for t in inputs if t is not None):
        raise SnowLLMError("Gemma residual requires independent inputs on the same device")
    if not hasattr(lib, "snowllm_gemma4_post_norm_residual"):
        update = normalize_rows(x, eps, weight)
        if y is not None:
            other = normalize_rows(y, eps, y_weight)
            update = normalize_rows(add_residual(update, other, st.float32), eps, sum_weight)
        return add_residual(residual, update, st.float32, scale=scale, inplace=True)
    if not residual.is_meta:
        check(lib.snowllm_gemma4_post_norm_residual(_p(residual), *map(_p, inputs), rows, width, eps,
                                                   _stream()), "gemma4_post_norm_residual")
    return residual


@operator
def route_bf16(x, weight, scale, topk):
    rows, hidden = x.shape
    experts = scale.numel()
    if (hidden, experts, topk) != (2816, 128, 8) or not hasattr(lib, "snowllm_gemma4_route_bf16"):
        return topk_scaled(packed_logits(x, weight, experts), scale, topk)
    _chk(x, "Gemma router input", st.bfloat16)
    _chk(weight, "Gemma router matrix", st.bfloat16, experts * hidden)
    _chk(scale, "Gemma expert scale", st.float32, experts)
    if weight.device != x.device or scale.device != x.device or rows < 1:
        raise SnowLLMError("Gemma routing requires nonempty rows and colocated tensors")
    size = workspace_capacity(("gemma4_route_bf16",), rows, _workspace.gemma4_route)
    workspace = empty(size, dtype=st.uint8, device=x.device)
    ids = empty(rows, topk, dtype=st.int32, device=x.device)
    weights = empty(rows, topk, dtype=st.float32, device=x.device)
    if not x.is_meta:
        check(lib.snowllm_gemma4_route_bf16(*map(_p, (x, weight, scale, workspace, ids, weights)),
              rows, _stream()), "gemma4_route_bf16")
    return ids, weights


@operator
def pack_expert_weights(raw, quant, layer=None):
    fmt = KQUANT_FORMATS[quant.name]
    nbytes = lib.snowllm_gemma4_packed_expert_bytes(fmt)
    if not nbytes:
        raise SnowLLMError(f"unsupported Gemma 4 expert format {quant.name}")
    rows, columns = (1408, 2816) if quant.name == "Q4_K" else (2816, 704)
    _chk(raw.view(-1), "GGUF expert weights", st.uint8, 128 * rows * quant.nbytes(columns))
    role = "gate_up" if quant.name == "Q4_K" else "down"
    packed = load_buffer(layer, role, "packed", nbytes) if layer is not None else None
    if packed is None:
        packed = empty_bytes(nbytes)
    if not raw.is_meta:
        check(lib.snowllm_gemma4_pack_expert_weights(_p(raw), _p(packed), fmt, _stream()),
              "gemma4_pack_expert_weights")
    return packed


@cache
def _planes(fmt, experts):
    if not hasattr(lib, "snowllm_gemma4_cached_experts"):
        raise SnowLLMError("Gemma 4 disk offload needs SnowLLM-Kernels with snowllm_gemma4_cached_experts")
    values = (ctypes.c_int64 * 3)()
    check(lib.snowllm_gemma4_expert_planes(fmt, values), "gemma4_expert_planes")
    width, offset, metadata = values
    return Plane(width, tail=offset - experts * width), Plane(metadata)


def bind_disk_experts(layer, index):
    build = binding(index)
    if build is None:
        return layer
    experts = layer.expert_gate_up.shape[0]

    def planes(weight):
        return _planes(KQUANT_FORMATS[weight.quant.name], experts)

    layout = Layout(experts, planes(layer.expert_gate_up), planes(layer.expert_down), full_prefill=True)
    if isinstance(build, Catalog):
        build.add(index, layout)
        return layer
    cache = build.layer(index, layout)
    source, output, full_buffers = [], [], []
    cache.full_gate = layer.expert_gate_up if build.mode == 'down' else None
    roles = ("gate_up", "down") if build.mode == "all" else ("down",)
    for role in roles:
        field = "expert_" + role
        weight = getattr(layer, field)
        quant_plane, meta_plane = planes(weight)
        source.extend(weight.data.split([quant_plane.size(experts), meta_plane.size(experts)]))
        data, meta = build.buffers(index, role)
        output.extend((data, meta))
        setattr(layer, field, replace(weight, data=data, meta=meta, slots=cache.capacity))
        if cache.full:
            wide = build.temporary_buffers(index, role)
            full_buffers.extend(wide)
            setattr(cache, 'full_gate' if role == 'gate_up' else 'full_down',
                    replace(weight, data=wide[0], meta=wide[1], slots=experts))
    if cache.full:
        cache.set_full_planes(Records(layout, build.mode, full_buffers, experts))
    records = Records(layout, build.mode, output, cache.capacity)
    build.spool(index, records, source, experts)
    cache.native = build.register(records)
    layer.expert_cache = cache
    return layer


@operator
def routed_experts(x, ids, coefficients, gate_up, down, cache=None):
    tokens, hidden = x.shape
    experts, width, columns = gate_up.shape
    intermediate = width // 2
    topk = ids.size(1)
    if columns != hidden or width % 2 or down.shape != (experts, hidden, intermediate):
        raise SnowLLMError("incompatible expert gate/up and down dimensions")
    if gate_up.quant.name != "Q4_K" or down.quant.name not in ("Q5_0", "Q5_1", "Q8_0"):
        raise SnowLLMError("Gemma 4 requires Q4_K gate/up and Q5_0, Q5_1 or Q8_0 down experts")
    _chk(x, "expert input", st.bfloat16, tokens, hidden)
    _chk(ids, "expert IDs", st.int32, tokens, topk)
    for weight in (gate_up, down):
        fmt = KQUANT_FORMATS[weight.quant.name]
        if weight.meta is None:
            nbytes = lib.snowllm_gemma4_packed_expert_bytes(fmt)
        else:
            q, m = _planes(fmt, experts)
            nbytes = q.size(weight.slots)
            _chk(weight.meta, "cached expert metadata", st.uint8, m.size(weight.slots))
            if weight.meta.device != x.device:
                raise SnowLLMError("cached expert metadata must share the input device")
        _chk(weight.data, "packed expert weights", st.uint8, nbytes)
    if any(t.device != x.device for t in (ids, gate_up.data, down.data)):
        raise SnowLLMError("Gemma 4 expert tensors must share a device")
    adaptive = planning_disk()
    rows = tokens if adaptive or cache is None else cache.chunk_rows(tokens)
    size = workspace_capacity(("gemma4_expert_plan", topk, experts, hidden, intermediate), rows,
                              lambda n: lib.snowllm_gemma4_expert_plan_ints(n, topk, experts, hidden, intermediate),
                              reserve=rows < tokens)
    if size <= 0:
        raise SnowLLMError("unsupported Gemma 4 expert geometry")
    # Wide chunks use logical IDs. Only chunks that fit in the cache need remapped IDs.
    slot_rows = 0
    if adaptive or cache is not None:
        slot_rows = min(rows, experts // topk if adaptive else cache.cache_rows)
    slot_count = slot_rows * topk
    plan = empty(slot_count + size, dtype=st.int32, device=x.device)
    activated = empty(rows, topk, intermediate, dtype=x.dtype, device=x.device)
    projected = empty(rows, topk, hidden, dtype=x.dtype, device=x.device)
    down_format = KQUANT_FORMATS[down.quant.name]
    if cache is None:
        if not x.is_meta:
            check(lib.snowllm_gemma4_cached_experts(
                _p(x), _p(ids), _p(ids), _p(gate_up.data), None, _p(down.data), None,
                _p(activated), _p(projected), _p(plan), tokens, down_format, _stream()),
                "gemma4_cached_experts")
        return combine(projected, coefficients)

    _chk(coefficients, "expert coefficients", st.float32, tokens, topk)
    if coefficients.device != x.device:
        raise SnowLLMError("expert coefficients must share the input device")
    out = empty(tokens, hidden, dtype=x.dtype, device=x.device)
    if not x.is_meta:
        slots, plan = plan[:slot_count].view(slot_rows, topk), plan[slot_count:]
        with cache.store.execution():
            for start in range(0, tokens, rows):
                part = slice(start, start + rows)
                logical = ids[part]
                if cache.full and len(logical) > cache.cache_rows:
                    cache.materialize(logical.numel(), logical)
                    gate, projection = cache.full_gate, cache.full_down
                    gate_ids = down_ids = logical
                else:
                    active_slots = slots[:len(logical)]
                    active_slots.copy_(logical)
                    cache.remap(active_slots)
                    gate, projection = gate_up, down
                    gate_ids = logical if cache.store.mode == "down" else active_slots
                    down_ids = active_slots
                buffers = (x[part], gate_ids, down_ids, gate.data, gate.meta, projection.data,
                           projection.meta, activated, projected, plan)
                check(lib.snowllm_gemma4_cached_experts(*map(_p, buffers), len(logical),
                      down_format, _stream()), "gemma4_cached_experts")
                check(lib.snowllm_inkling_combine_experts(_p(projected), _p(coefficients[part]),
                      _p(out[part]), len(logical), topk, hidden, _stream()), "gemma4_combine_experts")
    return out
