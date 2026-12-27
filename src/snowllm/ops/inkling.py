# SPDX-License-Identifier: Apache-2.0
from . import _workspace
import ctypes
from functools import lru_cache

from snowllm import tensor as st

from .. import snow
from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import KQuantProjWeight, _chk, _chk_rows, _overlaps, _p, _stream, empty_bytes, empty_shaped
from .allocation import empty
from .gemm import _inkling_project
from .metadata import copy_rows
from .operation import operator, workspace_capacity
from .trace import planning


@operator
def converted(x, dtype):
    from .metadata import copy_tensor

    if (x.dtype == dtype and x.is_contiguous()
            and (x.ndim != 2 or x.stride(0) == x.shape[1])):
        return x
    out = empty(x.shape, dtype=dtype, device=x.device)
    if not out.is_meta:
        copy_tensor(out, x)
    return out


@operator
def normalize_rows(x, threshold, weight=None, *, clip=False, positions=None, floor=1., alpha=0.,
                   round_relative=False, slots=None, dest=None, out=None):
    tokens, width = x.shape[0], x.shape[-1]
    heads = x.size(1) if x.ndim == 3 else 1
    if x.ndim not in (2, 3) or x.dtype not in (st.bfloat16, st.float32) or x.stride(-1) != 1:
        raise SnowLLMError("incompatible Inkling normalization input")
    if x.ndim == 3 and (not x.is_contiguous() or x.dtype != st.bfloat16):
        raise SnowLLMError("Inkling per-head normalization expects contiguous BF16")
    if weight is not None:
        _chk(weight, "Inkling norm weights", st.float32, *x.shape[1:])
    if positions is not None:
        _chk(positions, "Inkling norm positions", st.int32, tokens)
    if (slots is None) != (dest is None):
        raise SnowLLMError("Inkling KV normalization requires both cache and slots")
    if dest is None:
        if out is not None:
            _chk(out, "Inkling norm output", st.bfloat16, *x.shape)
        dest = out if out is not None else empty(x.shape, dtype=st.bfloat16, device=x.device)
    else:
        if out is not None:
            raise SnowLLMError("Inkling normalization cannot write both KV and row outputs")
        _chk(slots, "Inkling KV slots", st.int32, tokens)
        if dest.shape[-2:] != (heads, width):
            raise SnowLLMError("Inkling KV head shape differs from normalized input")
        _chk(dest, "Inkling KV destination", st.bfloat16)
    if any(t.device != x.device for t in (dest, weight, slots, positions) if t is not None):
        raise SnowLLMError("Inkling normalization tensors must share a device")
    if not x.is_meta:
        check(lib.snowllm_inkling_norm_rows(_p(x), _p(weight), _p(dest), _p(positions), _p(slots),
              tokens, heads, width, x.stride(-2), x.dtype == st.float32, clip, round_relative,
              threshold, floor, alpha, _stream()), "inkling_norm_rows")
    return dest


@operator
def normalize_qkv(inputs, weights, eps):
    q, k, v = inputs
    rows, width = q.shape
    if q.dtype not in (st.bfloat16, st.float32) or len(weights) != 3:
        raise SnowLLMError("invalid Inkling Q/K/V normalization inputs")
    for x, weight in zip((q, k, v), weights):
        _chk_rows(x, "Inkling Q/K/V input", q.dtype)
        _chk(weight, "Inkling Q/K/V norm weights", st.float32, width)
        if x.shape != q.shape or x.device != q.device or weight.device != q.device:
            raise SnowLLMError("Inkling Q/K/V norms require matching tensors")
    if not hasattr(lib, "snowllm_inkling_normalize_qkv"):
        return tuple(normalize_rows(x, eps, weight) for x, weight in zip(inputs, weights))
    out = empty((3, rows, width), dtype=st.bfloat16, device=q.device)
    if not q.is_meta:
        check(lib.snowllm_inkling_normalize_qkv(*map(_p, inputs), *map(_p, weights), _p(out),
              rows, width, q.stride(0), k.stride(0), v.stride(0), q.dtype == st.float32,
              eps, _stream()), "inkling_normalize_qkv")
    return out.unbind(0)


@operator
def sigmoid_gate(x, gate):
    _chk(x, "Inkling attention values", st.bfloat16)
    _chk(gate, "Inkling gate", st.bfloat16, *x.shape)
    out = empty(x.shape, dtype=x.dtype, device=x.device)
    if gate.device != x.device:
        raise SnowLLMError("Inkling gate must share the attention device")
    if not x.is_meta:
        check(lib.snowllm_inkling_gate(_p(x), _p(gate), _p(out), x.numel(), _stream()), "inkling_gate")
    return out


@operator
def add_residual(x, y, dtype, *, scale=None, inplace=False):
    if (x.dtype, dtype) not in ((st.float32, st.bfloat16), (st.bfloat16, st.float32),
                                (st.float32, st.float32)) or y.device != x.device:
        raise SnowLLMError("invalid Inkling residual precision or device")
    _chk(x, "Inkling residual", x.dtype)
    _chk(y, "Inkling residual addend", st.bfloat16, *x.shape)
    if inplace and (dtype != x.dtype or _overlaps(x, y) or (scale is not None and _overlaps(x, scale))):
        raise SnowLLMError("in-place residual requires matching precision and independent addend and scale")
    out = x if inplace else empty(x.shape, dtype=dtype, device=x.device)
    if scale is not None:
        _chk(scale, "residual scale", st.float32, 1)
        if x.dtype != st.float32 or dtype != st.float32:
            raise SnowLLMError("scaled residual requires FP32 input and output")
        if not x.is_meta:
            if scale.device != x.device:
                raise SnowLLMError("residual scale must share the input device")
            check(lib.snowllm_residual_add_scaled(_p(x), _p(y), _p(scale), _p(out),
                                                  x.numel(), _stream()), "residual_add_scaled")
    elif not x.is_meta:
        check(lib.snowllm_inkling_add(_p(x), _p(y), _p(out), x.numel(), x.dtype == st.float32,
              dtype == st.float32, _stream()), "inkling_add")
    return out


@operator
def capped_logits(x, width, cap):
    rows, stride = x.shape
    _chk(x, "Inkling logits", st.float32)
    out = x if stride == width else empty(rows, width, dtype=x.dtype, device=x.device)
    if not x.is_meta:
        check(lib.snowllm_inkling_softcap(_p(x), _p(out), rows, stride, width, cap, _stream()), "inkling_softcap")
    return out


@operator
def batch_metadata(batch, pages, page_size):
    rows, count = batch.num_tokens, batch.batch_size
    dev = batch.positions.device
    def ints(*shape):
        return empty(*shape, device=dev, dtype=st.int32)
    pos, seq, mapping = (ints(rows) for _ in range(3))
    local = ints(rows) if pages else None
    table = ints(count, pages) if pages else None
    cu = batch.cu_seqlens if batch.is_prefill or rows != count else None
    if not pos.is_meta:
        check(lib.snowllm_inkling_metadata(_p(batch.positions[0]), _p(batch.slot_mapping), _p(cu),
              _p(batch.state_indices), _p(pos), _p(seq), _p(mapping), _p(local), _p(table),
              rows, count, pages, page_size, _stream()), "inkling_metadata")
    return pos, seq, mapping, local, table


@operator
def relative_projection(x, weight):
    n, k = weight.shape
    _chk(weight, "Inkling relative projection table", st.bfloat16)
    _chk(x, "Inkling relative projection input", st.bfloat16)
    if k != 16 or x.size(-1) != k or x.device != weight.device:
        raise SnowLLMError("incompatible Inkling BF16 relative projection tensors")
    out = empty(*x.shape[:-1], n, dtype=st.bfloat16, device=x.device)
    if not x.is_meta:
        check(lib.snowllm_inkling_relative_projection(_p(x), _p(weight), _p(out), x.numel() // k, n,
              _stream()), "inkling_relative_projection")
    return out


def unpacked_linear(x, weight, prefill):
    if weight.dtype == st.bfloat16:
        from ..models.projection import pack_bf16

        padding = -weight.size(1) % 32
        x = x.bfloat16()
        if padding:
            weight = st.nn.pad(weight, (0, padding))
            x = st.nn.pad(x, (0, padding))
        return dense(x.contiguous(), *pack_bf16(weight), prefill)
    if weight.dtype != st.float32:
        raise SnowLLMError("Inkling dense projections require BF16 or FP32 weights")
    return float_projection(x.float().contiguous(), weight.T.contiguous())


@operator
def float_projection(x, weight_kn):
    k, n = weight_kn.shape
    _chk(weight_kn, "Inkling FP32 projection weight", st.float32)
    _chk(x, "Inkling FP32 projection input", st.float32)
    if x.size(-1) != k or x.device != weight_kn.device or min(k, n) < 1:
        raise SnowLLMError("incompatible Inkling FP32 projection tensors")
    out = empty(*x.shape[:-1], n, dtype=st.float32, device=x.device)
    if not x.is_meta and x.numel():
        check(lib.snowllm_inkling_float_projection(_p(x), _p(weight_kn), _p(out), x.numel() // k, n, k,
              _stream()), "inkling_float_projection")
    return out


def q8_projections_available():
    return ABI_VERSION >= 102 or hasattr(lib, "snowllm_inkling_q8_logits")


def _packed_buffers(weight, n, k, device):
    if isinstance(weight, KQuantProjWeight):
        from .gemm import kquant_bytes
        if weight.fmt != 8:
            raise SnowLLMError("Inkling packed dense projections require Q8_0")
        nq, nm, _ = kquant_bytes(8, n, k)
        _chk(weight.quant, "Inkling Q8_0 codes", st.uint8, nq)
        _chk(weight.meta, "Inkling Q8_0 scales", st.uint8, nm)
        if weight.quant.device != device or weight.meta.device != device:
            raise SnowLLMError("Inkling Q8_0 buffers must share the input device")
        return weight.quant, weight.meta
    _chk(weight, "Inkling packed BF16 weight", st.bfloat16, n * k)
    if weight.device != device:
        raise SnowLLMError("Inkling BF16 weight must share the input device")
    return weight, None


def candidate_tiles(batch, rows, columns, hidden, rank):
    if not hasattr(lib, "snowllm_inkling_candidate_tiles"):
        return 0
    return lib.snowllm_inkling_candidate_tiles(batch, rows, columns, hidden, rank)


@operator
def pack_search(weight, columns):
    rows, k = weight.shape
    _chk(weight, "Inkling draft search weights", st.bfloat16, rows, k)
    codes = snow.empty(columns // 16, k // 16, 16, 4, dtype=st.uint8, device=weight.device)
    scales = snow.empty(columns, dtype=st.float32, device=weight.device)
    if not weight.is_meta:
        check(lib.snowllm_inkling_pack_search(_p(weight), _p(codes), _p(scales), min(rows, columns),
              columns, k, _stream()), "inkling_pack_search")
    return codes, scales


@operator
def search_logits(hidden, table):
    codes, scales = table
    rows, k = hidden.shape
    out = empty(rows, scales.numel(), dtype=st.float32, device=hidden.device)
    x = empty(rows, k, dtype=st.float32, device=hidden.device)
    abs_x = empty(rows, k, dtype=st.float32, device=hidden.device)
    scale = empty(rows, 1, dtype=st.float32, device=hidden.device)
    q = empty(rows, k, dtype=st.int8, device=hidden.device)
    sums = empty(rows, dtype=st.int32, device=hidden.device)
    if not hidden.is_meta:
        x.copy_(hidden)
        st.abs(x, out=abs_x)
        st.amax(abs_x, dim=1, keepdim=True, out=scale)
        scale.div_(127).clamp_min_(1e-20)
        q.copy_(x.div_(scale).round_().clamp_(-127,127))
        st.sum(q, dim=1, dtype=st.int32, out=sums)
        check(lib.snowllm_inkling_search_logits(_p(q), _p(codes), _p(scale), _p(sums), _p(scales),
              _p(out), scales.numel(), rows, k, _stream()), "inkling_search_logits")
    return out


@operator
def candidate_groups(base, first_fold, padded_bias, offsets, bias, count):
    rows, n = base.shape
    device = base.device
    grouped = empty(rows, n // 32, dtype=st.float32, device=device)
    peak = empty(rows, 1, dtype=st.float32, device=device)
    best = empty(n // 32, dtype=st.float32, device=device)
    values = empty(count, dtype=st.float32, device=device)
    tiles = empty(count, dtype=st.int64, device=device)
    ids = empty(count, 32, dtype=st.int64, device=device)
    selected_bias = empty(count * 32, dtype=st.float32, device=device)
    if not base.is_meta:
        base.add_(padded_bias).add_(first_fold)
        st.amax(base.view(rows, -1, 32), dim=2, out=grouped)
        st.amax(grouped, dim=1, keepdim=True, out=peak)
        st.amax(grouped.sub_(peak), dim=0, out=best)
        st.topk(best, count, sorted=False, out=(values, tiles))
        ids.copy_(tiles[:, None]).mul_(32).add_(offsets)
        ids.clamp_(max=bias.numel() - 1)
        st.index_select(bias, 0, ids.flatten(), out=selected_bias)
    return tiles, ids.flatten(), selected_bias


@operator
def candidate_token(scores, ids, confidence):
    from . import argmax
    row = empty(1, dtype=st.int64, device=scores.device)
    token = empty(1, dtype=st.int64, device=scores.device)
    argmax(scores, out=row)
    if not scores.is_meta:
        st.index_select(ids, 0, row.view(-1), out=token)
    if confidence is not None:
        peak = empty(1, dtype=st.float32, device=scores.device)
        if not scores.is_meta:
            st.amax(scores, dim=1, out=peak)
            scores.sub_(peak).exp_()
            st.sum(scores, dim=1, out=peak)
            confidence.copy_(peak.reciprocal_())
    return token


@operator
def selected_logits(x, weight, n, tiles, vocab):
    rows, k = x.shape
    w, meta = _packed_buffers(weight, n, k, x.device)
    out = empty(rows, tiles.numel() * 32, dtype=st.float32, device=x.device)
    if not x.is_meta:
        check(lib.snowllm_inkling_selected_logits(_p(x), _p(w), _p(meta), _p(tiles), _p(out),
              rows, tiles.numel(), n, k, vocab, _stream()), "inkling_selected_logits")
    return out


@operator
def pack_compact(weight, n, k, experts=1):
    tiles = weight.numel() // 256
    packed = empty_shaped((tiles, 384), st.uint8)
    tags = empty_shaped((tiles,), st.uint8)
    if not weight.is_meta:
        check(lib.snowllm_inkling_pack_compact(_p(weight), _p(packed), _p(tags), experts, n, k,
              _stream()), "inkling_pack_compact")
    return packed, tags


def _compact_project(x, weight, compact, plan, out, n):
    if not x.is_meta:
        check(lib.snowllm_inkling_compact_project(_p(x), _p(weight), _p(compact[0]), _p(compact[1]),
              _p(plan), _p(out), x.size(0), n, x.size(-1), _stream()), "inkling_compact_project")
    return out


@operator
def packed_logits(x, weight, n, compact=None):
    rows, k = x.shape
    _chk(x, "Inkling logits input", st.bfloat16)
    packed, meta = _packed_buffers(weight, n, k, x.device)
    out = empty(rows, n, dtype=st.float32, device=x.device)
    workspace = None
    if meta is None:
        size = workspace_capacity(("inkling_logits", n, k), rows, _workspace.inkling_logits, n, k)
        if size < 0:
            raise SnowLLMError("incompatible Inkling packed logits tensors")
        use_compact = compact is not None and lib.snowllm_inkling_compact_rows(rows, False)
        workspace = snow.when(not use_compact, empty, size, dtype=st.uint8, device=x.device)
        if use_compact:
            return _compact_project(x, weight, compact, None, out, n)
    if not x.is_meta:
        if ABI_VERSION >= 102:
            _inkling_project(x, packed, meta, out, workspace)
        elif meta is not None:
            check(lib.snowllm_inkling_q8_logits(_p(x), _p(packed), _p(meta), _p(out),
                  rows, n, k, _stream()), "inkling_q8_logits")
        else:
            check(lib.snowllm_inkling_logits(_p(x), _p(weight), _p(out), _p(workspace), rows, n, k,
                  _stream()), "inkling_logits")
    return out


def controller_tanh_table(device):
    bits = snow.arange(32768, device=device, dtype=st.int16)
    result = empty(bits.shape, dtype=st.float32, device=device)
    return result.copy_(bits.view(st.bfloat16)).tanh_()


def pack_controller(down, forget, gain):
    from .gemm import gemm_bf16_shuffle_b

    rank, channels = down.shape
    width = channels // 2
    if (rank != 64 or channels != width * 2 or width % 64
            or forget.shape != (width, rank) or gain.shape != forget.shape):
        raise SnowLLMError("unsupported Inkling controller weight geometry")
    # Adjacent output columns belong to the forget and gain of the same hidden channel.
    gates = snow.stack((forget, gain), dim=1).reshape(channels, rank)
    return gemm_bf16_shuffle_b(down, rank, channels), gemm_bf16_shuffle_b(gates, channels, rank)


class _Controller(ctypes.Structure):
    _fields_ = [(field, ctypes.c_void_p) for field in ("x", "msg", "down", "gates")] + [
        ("sx", ctypes.c_int), ("sm", ctypes.c_int)]

    def __init__(self, x, msg, down, gates):
        super().__init__(_p(x), _p(msg), _p(down), _p(gates), x.stride(0), msg.stride(0))


def _controller(inputs, messages, downs, gates, table, eps, prefill):
    count = len(inputs)
    rows, width = inputs[0].shape
    device = inputs[0].device
    for t in (*inputs, *messages):
        _chk_rows(t, "Inkling controller input", st.float32)
        if t.shape != (rows, width):
            raise SnowLLMError("Inkling controller inputs must match")
    for t in (*downs, *gates):
        _chk(t, "Inkling controller weight", st.bfloat16, 128 * width)
    _chk(table, "Inkling controller tanh table", st.float32, 32768)
    if any(t.device != device for t in (*inputs, *messages, *downs, *gates, table)):
        raise SnowLLMError("Inkling controller tensors must share a device")
    if ABI_VERSION < 102 and count == 3:
        sx, sm = inputs[0].stride(0), messages[0].stride(0)
        if (not hasattr(lib, "snowllm_inkling_qkv_controller")
                or not lib.snowllm_inkling_qkv_controller_supported(rows, width, prefill)
                or any(t.stride(0) != sx for t in inputs) or any(t.stride(0) != sm for t in messages)):
            return tuple(packed_loop_control(x, m, d, g, table, eps, prefill)
                         for x, m, d, g in zip(inputs, messages, downs, gates, strict=True))
    shape = (count, rows) if count == 3 else (rows,)
    hidden = empty(*shape, 64, dtype=st.bfloat16, device=device)
    out = empty(*shape, width, dtype=st.float32, device=device)
    if ABI_VERSION < 102:
        packed = empty(*shape, 2 * width, dtype=st.bfloat16, device=device)
    if not out.is_meta:
        if ABI_VERSION >= 102:
            jobs = (_Controller * count)(*(_Controller(*args) for args in zip(inputs, messages, downs, gates)))
            status = lib.snowllm_inkling_controller(jobs, count, _p(table), _p(hidden), _p(out),
                                                     rows, width, eps, prefill, _stream())
        elif count == 3:
            arrays = [(ctypes.c_void_p * 3)(*map(_p, group)) for group in (inputs, messages, downs, gates)]
            status = lib.snowllm_inkling_qkv_controller(*arrays, _p(table), _p(packed), _p(hidden),
                                                         _p(out), rows, width, sx, sm, eps, _stream())
        else:
            x, msg = inputs[0], messages[0]
            status = lib.snowllm_inkling_controller_gemm(
                _p(packed), _p(downs[0]), _p(gates[0]), _p(table), _p(x), _p(msg), _p(hidden),
                _p(out), rows, width, x.stride(0), msg.stride(0), eps, prefill, _stream())
        check(status, "inkling_controller")
    return out.unbind(0) if count == 3 else out


@operator
def packed_loop_control(x, msg, down, gates, tanh_table, eps, prefill):
    return _controller((x,), (msg,), (down,), (gates,), tanh_table, eps, prefill)


@operator
def qkv_loop_control(inputs, messages, downs, gates, table, eps, prefill):
    if any(len(group) != 3 for group in (inputs, messages, downs, gates)):
        raise SnowLLMError("Inkling QKV control requires three branches")
    return _controller(inputs, messages, downs, gates, table, eps, prefill)


def loop_control(x, msg, down, forget, gain, eps, prefill):
    # Compatibility entry for callers with unpacked weights and non-Inkling geometries.
    width = x.size(-1)
    if (down.size(0) != 64 or width % 64 or any(w.dtype != st.bfloat16 for w in (down, forget, gain))):
        norm = st.nn.rms_norm
        source = snow.cat((norm(x.float(), (width,), eps=eps), norm(msg.float(), (width,), eps=eps)), -1)
        z = unpacked_linear(source, down, prefill)
        f = unpacked_linear(z, forget, prefill).float().tanh()
        g = unpacked_linear(z, gain, prefill).float().tanh()
        return x.float() * (1 - f) + msg.float() * g
    return packed_loop_control(x.float().contiguous(), msg.float().contiguous(),
                               *pack_controller(down.contiguous(), forget, gain), controller_tanh_table(x.device),
                               eps, prefill)


@operator
def residual_mix_blocks(blocks, current, queries, eps, prefill):
    rows, width = current.shape
    count, heads = len(blocks) + 1, queries.size(0)
    states = (*blocks, current)
    if (hasattr(lib, "snowllm_inkling_mix_blocks")
            and lib.snowllm_inkling_mix_blocks_supported(count, width)
            and current.dtype in (st.float32, st.bfloat16)
            and all(x.dtype == st.bfloat16 for x in blocks)
            and all(x.is_contiguous() for x in states)):
        _chk(queries, "Inkling residual queries", st.float32, heads, width)
        if queries.device != current.device or any(x.shape != current.shape or x.device != current.device for x in blocks):
            raise SnowLLMError("Inkling residual blocks must share shape and device")
        out = empty(rows, heads, width, dtype=st.float32, device=current.device)
        if not current.is_meta:
            pointers = (ctypes.c_void_p * count)(*map(_p, states))
            check(lib.snowllm_inkling_mix_blocks(pointers, _p(queries), _p(out), rows, count, heads,
                  width, int(current.dtype == st.bfloat16), eps, _stream()), "inkling_mix_blocks")
        return out
    return residual_mix(snow.stack(states, dim=1), queries, eps, prefill)


@operator
def residual_mix(states, queries, eps, prefill):
    rows, count, width = states.shape
    heads = queries.size(0)
    if states.dtype not in (st.float32, st.bfloat16) or states.device != queries.device:
        raise SnowLLMError("Inkling residual mixing requires colocated FP32 or BF16 states")
    _chk(states, "Inkling residual states", states.dtype)
    _chk(queries, "Inkling residual queries", st.float32, heads, width)
    size = workspace_capacity('inkling_mix_workspace_floats', rows,
                              lib.snowllm_inkling_mix_workspace_floats, count, heads, prefill)
    if size <= 0:
        raise SnowLLMError("Inkling mixing requires a native coefficient workspace")
    coefficients = empty(size, dtype=st.float32, device=states.device)
    out = empty(rows, heads, width, dtype=st.float32, device=states.device)
    if not states.is_meta:
        check(lib.snowllm_inkling_mix(_p(states), _p(queries), _p(coefficients), _p(out),
              rows, count, heads, width, int(states.dtype == st.bfloat16), eps, _stream()), "inkling_mix")
    return out


@lru_cache(None)
def _kquant_expert_sizes(fmt, experts, n, k):
    from .gemm import kquant_bytes

    if (experts, n) != (128, 2304) or (fmt, k) not in ((5, 2304), (8, 2304), (8, 1152)):
        raise SnowLLMError("unsupported Inkling quantized expert layout")
    quant, meta, raw = kquant_bytes(fmt, n, k)
    # Expert slabs share the shuffler's final four-byte padding word.
    return experts * (quant - 4) + 4, experts * meta, experts * raw


@operator
def pack_kquant_experts(raw, fmt, experts, n, k):
    quant_bytes, meta_bytes, raw_bytes = _kquant_expert_sizes(fmt, experts, n, k)
    down = k == 1152
    _chk(raw, "Inkling raw expert codes", st.uint8, raw_bytes)
    weight = empty_bytes(quant_bytes)
    meta = empty_bytes(meta_bytes)
    if not raw.is_meta:
        check(lib.snowllm_inkling_kquant_shuffle(_p(raw), _p(weight), _p(meta), fmt, down, _stream()),
              "inkling_kquant_shuffle")
    return weight, meta


def _expert_project(x, weight, meta, ids, plan, out, experts, fmt, prefill):
    tokens, groups, k = x.shape
    check(lib.snowllm_inkling_expert_linear(_p(x), _p(weight), _p(meta), _p(ids), _p(plan), _p(out),
          tokens, groups, ids.shape[1], experts, out.shape[2], k, fmt, int(prefill), _stream()),
          "inkling_expert_linear")
    return out


@operator
def kquant_expert_linear(x, weight, meta, fmt, ids, plan, *, slots=None):
    tokens, groups, k = x.shape
    down = k == 1152
    if (k, groups) not in ((2304, 1), (1152, 8)):
        raise SnowLLMError("incompatible Inkling quantized expert input")
    _chk(x, "Inkling expert inputs", st.bfloat16)
    _chk(ids, "Inkling expert IDs", st.int32, tokens, 8)
    quant_bytes, meta_bytes, _ = _kquant_expert_sizes(fmt, 128, 2304, k)
    if slots is not None:
        quant_bytes = (quant_bytes - 4) // 128 * slots + 4
        meta_bytes = meta_bytes // 128 * slots
    _chk(weight, "Inkling expert codes", st.uint8, quant_bytes)
    _chk(meta, "Inkling expert scale records", st.uint8, meta_bytes)
    if plan is not None:
        size = lib.snowllm_inkling_bf16_plan_ints(tokens, 128, 8, 2304, 1152, True)
        _chk(plan, "Inkling expert plan", st.int32, size)
    if any(t.device != x.device for t in (weight, meta, ids, plan) if t is not None):
        raise SnowLLMError("Inkling quantized expert tensors must share a device")
    out = empty(tokens, 8, 2304, dtype=x.dtype, device=x.device)
    if not x.is_meta:
        if ABI_VERSION >= 102:
            return _expert_project(x, weight, meta, ids, plan, out, 128 if slots is None else slots,
                                   fmt, plan is not None)
        check(lib.snowllm_inkling_kquant_project(_p(x), _p(weight), _p(meta), _p(ids), _p(plan),
              _p(out), tokens, fmt, down, _stream()), "inkling_kquant_project")
    return out


@operator
def expert_plan(ids, experts, hidden, intermediate, prefill, packed=False):
    query = getattr(lib, "snowllm_inkling_bf16_plan_ints", None)
    if query is None or (ABI_VERSION < 102 and not hasattr(lib, "snowllm_inkling_grouped_project")):
        return None
    tokens, topk = ids.shape
    args = experts, topk, hidden, intermediate, prefill
    ints = query(tokens, *args)
    _chk(ids, "Inkling routed expert IDs", st.int32, tokens, topk)
    capacity = ints if not planning() else workspace_capacity('inkling_bf16_plan', tokens, query, *args)
    plan = snow.when(bool(ints), empty, capacity, device=ids.device, dtype=st.int32)
    if plan is None or not capacity:
        return None
    if capacity != ints:
        plan = plan[:ints]
    if not ids.is_meta:
        check(lib.snowllm_inkling_bf16_sort(_p(ids), _p(plan), tokens, _stream()), "inkling_bf16_sort")
    return plan


bf16_expert_plan = expert_plan


@operator
def expert_linear(x, weight, scales, ids, prefill=False, plan=None, compact=None, *, plan_experts=None):
    tokens, groups, k = x.shape
    tiled = weight.ndim == 5
    if tiled:
        experts, row_tiles, blocks, groups_per_block, panel_bytes = weight.shape
        if scales is None or (groups_per_block, panel_bytes) != (4, 144):
            raise SnowLLMError("invalid Inkling NVFP4 panel layout")
        n, stored_k = row_tiles * 16, blocks * 36
    else:
        experts, n, stored_k = weight.shape
    _chk(x, "Inkling expert inputs", st.bfloat16)
    _chk(ids, "Inkling routed expert ids", st.int32, tokens, ids.shape[-1])
    topk = ids.shape[1]
    if groups not in (1, topk) or not 0 < topk <= experts:
        raise SnowLLMError("Inkling expert input groups differ from the routing table")
    _chk(weight, "Inkling expert weights", st.bfloat16 if scales is None else st.uint8)
    if scales is not None:
        _chk(scales, "Inkling NVFP4 expert scales", st.float32, experts)
    if ((scales is None and stored_k != k) or
            (scales is not None and (k % 64 or stored_k != k // 64 * 36))):
        raise SnowLLMError("Inkling expert weight width differs from the input")
    if any(t.device != x.device for t in (weight, ids) + (() if scales is None else (scales,))):
        raise SnowLLMError("Inkling expert inputs must share a device")
    out = empty(tokens, topk, n, dtype=x.dtype, device=x.device)
    if plan is not None:
        down = groups != 1
        hidden, intermediate = (n, k) if down else (k, n // 2)
        size = lib.snowllm_inkling_bf16_plan_ints(tokens, plan_experts or experts, topk, hidden, intermediate, prefill)
        if (not size and not x.is_meta) or (scales is not None and not tiled) or (not down and n != 2 * intermediate) or plan.device != x.device:
            raise SnowLLMError("incompatible Inkling expert plan")
        _chk(plan, "Inkling expert plan", st.int32, size)
        if compact is not None and lib.snowllm_inkling_compact_rows(tokens, prefill):
            return _compact_project(x, weight, compact, plan, out, n)
        if ABI_VERSION < 102:
            if not x.is_meta:
                check(lib.snowllm_inkling_grouped_project(_p(x), _p(weight), _p(scales), _p(plan),
                      _p(out), tokens, down, _stream()), "inkling_grouped_project")
            return out
    if x.is_meta:
        return out
    if ABI_VERSION >= 102:
        fmt = -1 if scales is None else (-3 if tiled else -2)
        return _expert_project(x, weight, scales, ids, plan, out, experts, fmt, prefill)
    if ABI_VERSION >= 101:
        kernel = lib.snowllm_inkling_expert_linear
        flags = (int(prefill), int(tiled))
    else:
        name = "snowllm_inkling_expert_tiled" if tiled else (
            "snowllm_inkling_expert_prefill" if prefill else "snowllm_inkling_expert_linear")
        kernel = getattr(lib, name, None)
        if kernel is None:
            raise SnowLLMError(f"Inkling experts require a SnowLLM-Kernels build with {name}")
        flags = (int(prefill),) if tiled else ()
    check(kernel(_p(x), _p(weight), _p(scales), _p(ids), _p(out),
          tokens, groups, topk, experts, n, k, *flags, _stream()), "inkling_expert_linear")
    return out


@operator
def route(x, router, bias, topk, scale, prefill=False, *, packed=None):
    tokens, hidden = x.shape
    experts = router.shape[0]
    _chk(x, "Inkling router inputs", st.bfloat16, tokens, hidden)
    _chk(router, "Inkling router", st.float32, experts, hidden)
    if bias is not None:
        _chk(bias, "Inkling router bias", st.float32, experts)
    if router.device != x.device or (bias is not None and bias.device != x.device):
        raise SnowLLMError("Inkling routing tensors must share a device")
    if not 0 < topk <= experts:
        raise SnowLLMError("Inkling top-k exceeds the expert table")
    ids = empty(tokens, topk, dtype=st.int32, device=x.device)
    weights = empty(tokens, topk, dtype=st.float32, device=x.device)
    splits = (lib.snowllm_inkling_router_splits(tokens, experts, hidden, topk, prefill)
              if packed is not None and hasattr(lib, "snowllm_inkling_route_packed") else 0)
    if packed is not None:
        def split_route():
            _chk(packed, "Inkling packed router weight", st.bfloat16, experts * hidden)
            if packed.device != x.device:
                raise SnowLLMError("Inkling packed router and inputs must share a device")
            def count(m):
                return m * lib.snowllm_inkling_router_splits(m, experts, hidden, topk, prefill)
            rows = workspace_capacity(('inkling_router', experts, hidden, topk, prefill),
                                      tokens, count) if planning() else splits * tokens
            partials = empty(rows, experts, dtype=st.float32, device=x.device)
            if not x.is_meta:
                check(lib.snowllm_inkling_route_packed(_p(x), _p(packed), _p(bias), _p(partials), _p(ids),
                      _p(weights), tokens, experts, hidden, topk, splits, scale, _stream()), "inkling_route_packed")
        if not prefill and hasattr(lib, "snowllm_inkling_route_packed"):
            scores = snow.cond(bool(splits), split_route, lambda: packed_logits(x, packed, experts))
            if scores is None:
                return ids, weights
        else:
            scores = packed_logits(x, packed, experts)
    else:
        scores = empty(tokens, experts, dtype=st.float32, device=x.device)
        if not x.is_meta:
            check(lib.snowllm_inkling_router_scores(_p(x), _p(router), 0, _p(scores), _p(scores),
                  tokens, experts, hidden, _stream()), "inkling_router_scores")
    if not x.is_meta:
        check(lib.snowllm_inkling_select(_p(scores), _p(bias), _p(ids), _p(weights), tokens, experts,
              topk, packed is not None, prefill, scale, _stream()), "inkling_select")
    return ids, weights


@operator
def softcapped_swiglu(gate_up, gate_cap, up_cap, prefill=False):
    tokens, topk, channels = gate_up.shape
    _chk(gate_up, "Inkling gate/up", st.bfloat16)
    if channels % 2:
        raise SnowLLMError("Inkling gate/up requires equal projection widths")
    out = empty(tokens, topk, channels//2, dtype=gate_up.dtype, device=gate_up.device)
    if not gate_up.is_meta:
        check(lib.snowllm_inkling_capped_swiglu(_p(gate_up), _p(out), tokens*topk, channels//2,
              gate_cap, up_cap, _stream()), "inkling_capped_swiglu")
    return out


@operator
def combine(expert_out, weights, prefill=False):
    tokens, topk, hidden = expert_out.shape
    _chk(expert_out, "Inkling routed outputs", st.bfloat16)
    _chk(weights, "Inkling routed weights", st.float32, tokens, topk)
    if weights.device != expert_out.device:
        raise SnowLLMError("Inkling routed outputs and weights must share a device")
    out = empty(tokens, hidden, dtype=expert_out.dtype, device=expert_out.device)
    if not expert_out.is_meta:
        check(lib.snowllm_inkling_combine_experts(_p(expert_out), _p(weights), _p(out),
              tokens, topk, hidden, _stream()), "inkling_combine_experts")
    return out


def attention_output_supported(projection):
    return projection == (2304, 3072, 2304) and hasattr(lib, "snowllm_inkling_attention_project")


def input_projections_supported(k, widths):
    return (hasattr(lib, "snowllm_inkling_input_projections")
            and bool(lib.snowllm_inkling_inputs_supported(k, (ctypes.c_int * len(widths))(*widths), len(widths))))


@operator
def input_projections(inputs, weights, widths, prefill, compact=None):
    rows, k = inputs[0].shape
    device = inputs[0].device
    if len(inputs) != 3 or len(weights) != len(widths) or not input_projections_supported(k, widths):
        raise SnowLLMError("unsupported Inkling attention input projections")
    for x in inputs:
        _chk(x, "Inkling normalized input", st.bfloat16, rows, k)
    if any(t.device != device for t in inputs):
        raise SnowLLMError("Inkling attention input projections must share a device")
    buffers = [_packed_buffers(w, ((n + 127) // 128) * 128, k, device) for w,n in zip(weights, widths)]
    packed, meta = zip(*buffers)
    outputs = [empty(rows, width, dtype=st.float32 if i == 5 else st.bfloat16, device=device)
               for i, width in enumerate(widths)]
    if not inputs[0].is_meta:
        def pointers(tensors):
            return (ctypes.c_void_p * len(tensors))(*map(_p, tensors))
        args = pointers(outputs), rows, len(weights), prefill, _stream()
        if compact is not None and lib.snowllm_inkling_compact_rows(rows, prefill):
            codes, tags = zip(*compact)
            status = lib.snowllm_inkling_compact_inputs(pointers(inputs), pointers(packed), pointers(codes),
                pointers(tags), pointers(outputs), (ctypes.c_int * len(widths))(*widths), len(widths), rows, _stream())
        else:
            metadata = pointers(meta) if any(m is not None for m in meta) else None
            kernel = lib.snowllm_inkling_input_projections
            if ABI_VERSION < 101 and metadata is not None:
                kernel = lib.snowllm_inkling_mixed_input_projections
            if ABI_VERSION >= 101 or metadata is not None:
                args = (metadata, *args)
            status = kernel(pointers(inputs), pointers(packed), *args)
        check(status, "inkling_input_projections")
    return outputs


def _dense_workspace_bytes(rows, n, k, prefill):
    def checked(m, n, k, prefill):
        size = _workspace.inkling_dense(m, n, k, prefill)
        if size < 0:
            raise SnowLLMError(f"unsupported Inkling projection shape {(m, n, k)}")
        return size

    if rows <= 1 or not planning():
        return checked(rows, n, k, prefill)
    query = _workspace.inkling_dense
    return workspace_capacity('inkling_dense', rows, query if isinstance(query, _workspace.Query) else checked,
                              n, k, prefill)


@operator
def dense(x, weight, n, k, columns, prefill):
    m = x.size(0)
    _chk(x, "Inkling projection inputs", st.bfloat16, m, k)
    _chk(weight, "Inkling packed projection", st.bfloat16, n * k)
    if weight.device != x.device or not 0 < columns <= n:
        raise SnowLLMError("invalid Inkling packed projection")
    if ABI_VERSION < 102 and not hasattr(lib, "snowllm_inkling_dense"):
        raise SnowLLMError("Inkling projections require a SnowLLM-Kernels build with inkling_dense")
    size = _dense_workspace_bytes(m, n, k, prefill)
    workspace = empty(size, device=x.device, dtype=st.uint8)
    out = empty(m, n, device=x.device, dtype=x.dtype)
    if not x.is_meta and ABI_VERSION >= 102:
        _inkling_project(x, weight, None, out, workspace, prefill)
    elif not x.is_meta:
        check(lib.snowllm_inkling_dense(_p(x), _p(weight), _p(out), _p(workspace),
              m, n, k, prefill, _stream()), "inkling_dense")
    return converted(out[:, :columns], out.dtype) if columns != n else out


@operator
def attention(q, k, v, relative, sinks, sequences, positions, table, window=0, *, prefill=False, output_projection=None):
    tokens, heads, dim = q.shape
    pages, page_size, kv_heads, kv_dim = k.shape
    if dim != 128 or kv_dim != dim or heads % kv_heads:
        raise SnowLLMError("Inkling attention requires grouped 128-wide query and KV heads")
    _chk(q, "Inkling queries", st.bfloat16)
    _chk(k, "Inkling key pages", st.bfloat16)
    _chk(v, "Inkling value pages", st.bfloat16, *k.shape)
    extent = relative.shape[-1]
    if relative.dtype not in (st.bfloat16, st.float32):
        raise SnowLLMError("Inkling attention requires BF16 or FP32 relative logits")
    _chk(relative, "Inkling relative logits", relative.dtype, tokens, heads, extent)
    _chk(sinks, "Inkling sink logits", st.float32, tokens, heads)
    _chk(sequences, "Inkling query sequences", st.int32, tokens)
    _chk(positions, "Inkling query positions", st.int32, tokens)
    batch, width = table.shape
    _chk(table, "Inkling page table", st.int32)
    if window < 0 or any(t.device != q.device for t in (k, v, relative, sinks, sequences, positions, table)):
        raise SnowLLMError("Inkling attention requires colocated tensors and a nonnegative window")
    projected = None
    output_bytes = 0
    if output_projection is not None:
        gate, weight, prefill = output_projection
        _chk(gate, "Inkling attention gate", st.bfloat16, tokens, heads * dim)
        _chk(weight, "Inkling attention output weight", st.bfloat16, 2304 * 3072)
        if (not attention_output_supported((2304, heads * dim, 2304))
                or gate.device != q.device or weight.device != q.device):
            raise SnowLLMError("incompatible Inkling attention output projection")
        projected = empty(tokens, 2304, dtype=st.bfloat16, device=q.device)
        output_bytes = _dense_workspace_bytes(tokens, 2304, 3072, prefill)
    out = empty(q.shape, dtype=q.dtype, device=q.device)
    size = 0
    if not prefill:
        size = workspace_capacity('inkling_attention', tokens, _workspace.inkling_attention,
                                  batch, heads, kv_heads, page_size, width, window)
    size = max(size, output_bytes)
    workspace = empty(size, dtype=st.uint8, device=q.device)
    if q.is_meta:
        return projected if projected is not None else out
    tensors = (_p(q), _p(k), _p(v), _p(relative), _p(sinks), _p(sequences), _p(positions), _p(table), _p(out))
    shape = (tokens, batch, heads, kv_heads, pages, page_size, width, extent, window)
    bf16_bias = relative.dtype == st.bfloat16
    if projected is not None:
        status = lib.snowllm_inkling_attention_project(*tensors, _p(workspace), _p(gate), _p(weight),
                                                       _p(projected), *shape, bf16_bias, prefill, _stream())
    else:
        status = lib.snowllm_inkling_attention_with_workspace(*tensors, _p(workspace), *shape, bf16_bias, _stream())
    check(status, "inkling_attention")
    return projected if projected is not None else out


@operator
def prepare_attention_heads(q, r, k, v, q_weight, r_weight, conv_weights, dynamic, history, caches,
                            plan, mapping, q_threshold, r_threshold, eps, floor, alpha, log_scale, prefill):
    rows, heads, dim = q.shape
    rel_dim = r.size(-1)
    kv_heads = caches[0].size(-2)
    width = kv_heads * dim
    seq, pos, cu, slots = plan
    fused = (hasattr(lib, "snowllm_inkling_prepare_heads")
             and lib.snowllm_inkling_prepare_heads_supported(rows, slots.numel(), dim, rel_dim, prefill)
             and history[0].stride() == history[1].stride())
    if not fused:
        positions = pos if log_scale else None
        q = normalize_rows(q, q_threshold, q_weight, clip=True, positions=positions, floor=floor, alpha=alpha)
        r = normalize_rows(r, r_threshold, r_weight, clip=True, positions=positions, floor=floor, alpha=alpha,
                           round_relative=True)
        for j, x in enumerate((k, v)):
            value = short_conv(x, conv_weights[j], dynamic[j], history[j], seq, pos, cu, slots)
            normalize_rows(value.view(rows, kv_heads, dim), q_threshold if j == 0 else eps, clip=j == 0,
                           slots=mapping, dest=caches[j])
        return q, r

    _chk(q, "Inkling query", st.bfloat16, rows, heads, dim)
    _chk(r, "Inkling relative query", st.bfloat16, rows, heads, rel_dim)
    _chk(q_weight, "Inkling query clip weights", st.float32, heads, dim)
    _chk(r_weight, "Inkling relative clip weights", st.float32, heads, rel_dim)
    for t in (pos, slots, mapping):
        _chk(t, "Inkling decode index", st.int32, rows)
    dynamic_heads = dynamic[0].size(-1) // 4 if dynamic[0] is not None else 0
    for x, w, taps, hist, cache in zip((k, v), conv_weights, dynamic, history, caches, strict=True):
        _chk(x, "Inkling projected KV", st.bfloat16, rows, width)
        _chk(w, "Inkling convolution weights", st.float32, width, 4)
        if (taps is None) != (dynamic_heads == 0):
            raise SnowLLMError("Inkling K and V must use matching dynamic tap counts")
        if taps is not None:
            _chk(taps, "Inkling dynamic taps", st.bfloat16, rows, dynamic_heads * 4)
        if hist.ndim != 3 or hist.shape[1:] != (3, width) or hist.dtype != x.dtype or hist.stride(-1) != 1:
            raise SnowLLMError("invalid Inkling KV convolution history")
        _chk(cache, "Inkling KV cache", st.bfloat16)
        if cache.shape[-2:] != (kv_heads, dim):
            raise SnowLLMError("Inkling KV cache head shape differs from projected KV")
    tensors = (q, r, q_weight, r_weight, k, v, *conv_weights, *dynamic, *history, *caches, pos, slots, mapping)
    if any(t.device != q.device for t in tensors if t is not None):
        raise SnowLLMError("Inkling attention preparation tensors must share a device")
    qo = empty(q.shape, dtype=q.dtype, device=q.device)
    ro = empty(r.shape, dtype=r.dtype, device=r.device)
    if not q.is_meta:
        check(lib.snowllm_inkling_prepare_heads(*map(_p, tensors), _p(qo), _p(ro), rows, heads, kv_heads,
              dynamic_heads, log_scale, *history[0].stride()[:2], q_threshold, r_threshold, eps, floor, alpha,
              _stream()), "inkling_prepare_heads")
    return qo, ro


@operator
def short_conv(x, weight, dynamic, history, sequences, positions, cu, slots, *, residual=None, out_dtype=None,
               expert_weights=None, prefill=False, out=None):
    batch = slots.numel()
    if expert_weights is not None:
        rows, topk, width = x.shape
        _chk(expert_weights, "Inkling routed weights", st.float32, rows, topk)
        if (not hasattr(lib, "snowllm_inkling_combine_post_conv_supported") or dynamic is not None
                or out_dtype != st.bfloat16 or residual is None
                or not lib.snowllm_inkling_combine_post_conv_supported(rows, batch, topk, prefill)):
            x = combine(x, expert_weights, prefill)
            expert_weights = None
    else:
        rows, width = x.shape
    _chk(x, "Inkling convolution inputs", st.bfloat16)
    _chk(weight, "Inkling convolution weights", st.float32, width, 4)
    if (history.ndim != 3 or history.shape[1:] != (3, width)
            or history.dtype != x.dtype or history.stride(2) != 1):
        raise SnowLLMError("Inkling convolution requires three channel-contiguous history rows per slot")
    _chk(positions, "Inkling convolution positions", st.int32, rows)
    _chk(sequences, "Inkling convolution sequences", st.int32, rows)
    _chk(slots, "Inkling convolution state indices", st.int32, batch)
    if cu is not None:
        _chk(cu, "Inkling convolution sequence offsets", st.int32, batch + 1)
    heads = 0
    if dynamic is not None:
        heads = dynamic.shape[-1] // 4
        _chk(dynamic, "Inkling dynamic taps", st.bfloat16, rows, heads * 4)
    if residual is not None:
        if out_dtype not in (st.float32, st.bfloat16):
            raise SnowLLMError("Inkling convolution residual requires an output dtype")
        residual_dtype = st.bfloat16 if out_dtype == st.float32 else st.float32
        _chk(residual, "Inkling post-convolution residual", residual_dtype, rows, width)
    if out_dtype is not None and (dynamic is not None or out_dtype not in (st.float32, st.bfloat16)
                                  or (out_dtype == st.bfloat16 and residual is None)):
        raise SnowLLMError("invalid Inkling post-convolution output or taps")
    if any(t.device != x.device for t in (weight, dynamic, history, sequences, positions, cu, slots, residual, expert_weights)
           if t is not None):
        raise SnowLLMError("Inkling convolution inputs must share a device")
    if out_dtype is not None and not hasattr(lib, "snowllm_inkling_post_conv"):
        if out is not None:
            raise SnowLLMError("Inkling direct outputs require native post-convolution")
        value = short_conv(x, weight, None, history, sequences, positions, cu, slots)
        if residual is None:
            return converted(value, out_dtype)
        if out_dtype == st.float32:
            return add_residual(value, residual, out_dtype)
        return add_residual(residual, value, out_dtype)
    if out is None:
        out = empty(rows, width, dtype=out_dtype or x.dtype, device=x.device)
    else:
        _chk(out, "Inkling convolution output", out_dtype or x.dtype, rows, width)
        if out.device != x.device:
            raise SnowLLMError("Inkling convolution output and input must share a device")
    if x.is_meta:
        return out
    if expert_weights is not None:
        check(lib.snowllm_inkling_combine_post_conv(_p(x), _p(expert_weights), _p(weight), _p(history),
              _p(positions), _p(slots), _p(residual), _p(out), rows, width, *history.stride()[:2], _stream()),
              "inkling_combine_post_conv")
        return out
    if out_dtype is not None:
        check(lib.snowllm_inkling_post_conv(_p(x), _p(weight), _p(history), _p(residual), _p(out),
              _p(sequences), _p(positions), _p(cu), _p(slots), rows, batch, width, *history.stride()[:2],
              out_dtype == st.float32, _stream()), "inkling_post_conv")
        return out
    if not hasattr(lib, "snowllm_inkling_conv"):
        raise SnowLLMError("Inkling convolution requires a SnowLLM-Kernels build with inkling_conv")
    check(lib.snowllm_inkling_conv(_p(x), _p(weight), _p(dynamic), _p(history), _p(out), _p(sequences),
          _p(positions), _p(cu), _p(slots), rows, batch, width, heads, *history.stride()[:2], _stream()),
          "inkling_conv")
    return out


@operator
def draft_mix(taps, alpha, gamma, eps, *, out=None, indices=None, tap_slots=(0, 1, 2, 3)):
    hidden = gamma.numel()
    rows = taps.size(0) if indices is None else indices.numel()
    if taps.ndim == 3:
        if len(tap_slots) != 4 or taps.size(2) != hidden:
            raise SnowLLMError("Inkling draft requires four hidden state planes")
        planes = tuple(taps[:, j] for j in tap_slots)
        for plane in planes:
            _chk(plane, "Inkling tap plane", st.bfloat16, taps.size(0), hidden)
        if indices is not None:
            _chk(indices, "Inkling tap row indices", st.int64, rows)
    else:
        if indices is not None:
            raise SnowLLMError("Inkling indexed mixing requires separate tap planes")
        _chk(taps, "Inkling draft taps", st.bfloat16, rows, 4*hidden)
    _chk(alpha, "Inkling tap mixture", st.float32, 4)
    _chk(gamma, "Inkling context norm", st.float32, hidden)
    if out is None:
        out = empty(rows, hidden, device=taps.device, dtype=st.bfloat16)
    _chk(out, "Inkling draft context", st.bfloat16, rows, hidden)
    if any(t.device != taps.device for t in (alpha, gamma, out, indices) if t is not None):
        raise SnowLLMError("Inkling draft tensors must share a device")
    if not out.is_meta:
        if taps.ndim == 3:
            check(lib.snowllm_inkling_dspark_mix_rows(*map(_p, planes), _p(indices), _p(alpha),
                  _p(gamma), _p(out), taps.size(0), rows, hidden, eps, _stream()), "inkling_dspark_mix_rows")
        else:
            check(lib.snowllm_inkling_dspark_mix(_p(taps), _p(alpha), _p(gamma), _p(out),
                  rows, hidden, eps, _stream()), "inkling_dspark_mix")
    return out


@operator
def draft_gates(proj, bias, state):
    rows, rank = state.shape
    _chk(state, "Inkling draft recurrent state", st.bfloat16, rows, rank)
    _chk(bias, "Inkling joint projection bias", st.float32, 3*rank)
    _chk(proj, "Inkling joint projection", st.float32, rows, 3*rank)
    latent = empty(rows, rank, device=state.device, dtype=state.dtype)
    if not latent.is_meta:
        check(lib.snowllm_inkling_dspark_gates(_p(proj), _p(bias), _p(state), _p(latent),
              rows, rank, proj.stride(0), _stream()), "inkling_dspark_gates")
    return latent


@operator
def draft_scores(base, fold, bias, cap):
    rows, vocab = base.shape[0], bias.numel()
    _chk_rows(base, "Inkling draft target scores", st.float32)
    _chk(fold, "Inkling draft folded scores", st.float32, rows, fold.size(1))
    _chk(bias, "Inkling folded bias", st.float32, vocab)
    if min(base.size(1),fold.size(1)) < vocab:
        raise SnowLLMError("Inkling draft scores do not cover the vocabulary")
    out = empty(rows, vocab, dtype=st.float32, device=base.device)
    if not out.is_meta:
        check(lib.snowllm_inkling_dspark_scores(_p(base), _p(fold), _p(bias), _p(out), rows,
              vocab, base.stride(0), fold.stride(0), cap, _stream()), "inkling_dspark_scores")
    return out


@operator
def sample_draft_step(scores, temperature, uniform, slots, candidates, probabilities):
    batch, width = scores.shape[0], candidates.shape[-1]

    def buffer(*shape, dtype=st.float32):
        return empty(*shape, dtype=dtype, device=scores.device)

    values, ids = buffer(batch, width), buffer(batch, width, dtype=st.int64)
    centered, probs = buffer(batch, width), buffer(batch, width)
    scale, cdf = buffer(batch, 1), buffer(batch, width)
    below = buffer(batch, width, dtype=st.bool)
    index, token = buffer(batch, 1, dtype=st.int64), buffer(batch, 1, dtype=st.int64)
    if not scores.is_meta:
        st.topk(scores, width, dim=-1, out=(values, ids))
        st.sub(values, values[:, :1], out=centered)
        st.clamp_min(temperature[:, None], st.finfo(st.float32).tiny, out=scale)
        centered.div_(scale)
        st.softmax(centered, -1, out=probs)
        st.cumsum(probs, -1, out=cdf)
        st.mul(uniform, cdf[:, -1], out=scale[:, 0])
        st.lt(cdf, scale, out=below)
        st.sum(below, dim=-1, keepdim=True, out=index)
        index.clamp_max_(width - 1)
        st.gather(ids, 1, index, out=token)
    copy_rows(candidates, ids, dst_index=slots)
    copy_rows(probabilities, probs, dst_index=slots)
    return token.view(-1)


@operator
def commit_history(inputs, history, slots, accepted, stride, cu=None):
    rows, visits, width = inputs.shape
    _chk(inputs, "Inkling tentative inputs", st.bfloat16, rows, visits, width)
    _chk(history, "Inkling convolution history", st.bfloat16, history.size(0), visits, 3, width)
    _chk(accepted, "Inkling committed rows", st.int32, slots.numel())
    _chk(slots, "Inkling commit slots", st.int32, slots.numel())
    if cu is not None:
        _chk(cu, "Inkling verify offsets", st.int32, slots.numel()+1)
    if not history.is_meta:
        check(lib.snowllm_inkling_history_commit(_p(inputs), _p(history), _p(slots), _p(accepted),
              _p(cu), slots.numel(), width, visits, stride, _stream()), "inkling_history_commit")
