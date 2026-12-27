# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext

from . import _workspace
from .allocation import result_tensor
from .operation import operator, geometry_cache, workspace_capacity

from snowllm import tensor as st

from ._common import Path, _chk, _p, _stream, check, lib, SnowLLMError
from .trace import planning


def projection_path(rows, path):
    return Path(lib.snowllm_dsv41_projection_path(rows, path))


@geometry_cache
def output_projection_plan(rows, path, low_capacity):
    path = projection_path(rows, path)
    query = _workspace.dsv4_o_proj
    need = query(rows, path, low_capacity)
    reuse = need < query(rows, path, 0)
    if planning():
        # The low buffer aliases the query tensor and scales with its row count.
        stride = low_capacity // rows

        def scratch(m):
            full = query(m, path, 0)
            shared = query(m, path, m * stride)
            return shared if (shared < full) == reuse else 0

        need = max(need, workspace_capacity(('dsv41_o_proj', path, stride, reuse), rows, scratch))
    return path, need, reuse


@operator
def projection(arena, which, x, weight, quant, out=None, k=None, path=None, *, n=None):
    rows = x.shape[0]
    if n is None:
        if out is None:
            raise TypeError("projection requires n or out")
        n = out.shape[1]
    if k is None:
        k = x.shape[1]
    if path is None:
        raise TypeError("projection requires path")
    out = result_tensor(out, x, rows, n, arena=arena)
    _chk(x, "projection input", st.bfloat16, rows, k)
    _chk(out, "projection output", st.bfloat16, rows, n)
    packed = quant is not None
    mode = projection_path(rows, path) if planning() else path
    need = workspace_capacity(('dsv41_projection', which, k, packed, mode), rows,
        _workspace.dsv41_projection, which, k, packed, mode)
    with arena.frame():
        scratch = arena.flat(need, st.uint8)
        fmt, w, meta = (quant.fmt, quant.quant, quant.meta) if quant is not None else (0, weight, None)
        check(lib.snowllm_dsv41_projection(which, fmt, _p(x), _p(w), _p(meta), _p(out), _p(scratch),
                                           rows, n, k, path, _stream()), "dsv41_projection")
    return out


@operator
def dspark_mxfp4(arena, x, router, bias, routed, shared, out=None):
    out = result_tensor(out, x, arena=arena)
    rows = x.shape[0]
    _chk(x, "DSpark input", st.bfloat16, rows, 5120)
    _chk(out, "DSpark output", st.bfloat16, rows, 5120)
    _chk(router, "DSpark router", st.bfloat16, 128, 5120)
    _chk(bias, "DSpark bias", st.float32, 128)
    for w, s, shape in zip(routed, shared, ((2304, 5120), (2304, 5120), (5120, 2304)), strict=True):
        _chk(w, "DSpark MXFP4 experts", st.uint8, 128 * 2304 * 5120 // 32 * 17)
        _chk(s, "DSpark shared expert", st.bfloat16, *shape)
    need = _workspace.dspark_mxfp4(rows)
    if not need:
        raise SnowLLMError(f"unsupported DSpark MXFP4 batch of {rows} rows")
    if planning():
        need = workspace_capacity('dspark_mxfp4', rows, _workspace.dspark_mxfp4)
    with arena.frame():
        scratch = arena.flat(need, st.uint8)
        args = (x, router, bias, *routed, *shared, out, scratch)
        check(lib.snowllm_dspark_mxfp4(rows, *map(_p, args), need, _stream()), "dspark_mxfp4")
    return out


@operator
def hc_init(mix, pre=None):
    _chk(mix, "V4.1 HC initial mix", st.float32, mix.shape[0], 24)
    if pre is not None:
        from ._common import _chk_rows
        _chk_rows(pre, "V4.1 saved HC mix", st.float32)
        if pre.shape != (mix.shape[0], 4):
            raise SnowLLMError("saved HC mix must have four columns per token")
    check(lib.snowllm_dsv41_hc_init(_p(mix), _p(pre), mix.shape[0],
          0 if pre is None else pre.stride(0), _stream()), "dsv41_hc_init")
    return mix


@geometry_cache
@operator
def attention_scratch_bytes(rows, compressed, *, exact=False):
    query = _workspace.dsv41_attention
    if query is None:
        return 0
    size = query(rows, int(compressed))
    if exact or not size or not planning():
        return size
    return workspace_capacity('dsv41_attention', rows, query, int(compressed))


@operator
def attention(q, raw, table, positions, seq, sinks, out=None, window=None, *, compressed=None,
              comp_table=None, selection=None, counts=None, start=0, reference=False,
              scratch=None, arena=None, split=False):
    if window is None:
        raise TypeError("attention requires window")
    out = result_tensor(out, q, arena=arena)
    rows = q.shape[0]
    _chk(q, "V4.1 attention Q", st.bfloat16, rows, 64, 512)
    _chk(raw, "V4.1 raw KV", st.bfloat16)
    _chk(out, "V4.1 attention output", st.bfloat16, rows, 64, 512)
    _chk(table, "V4.1 raw table", st.int32)
    _chk(positions, "V4.1 attention positions", st.int64, rows)
    _chk(seq, "V4.1 attention requests", st.int32, rows)
    _chk(sinks, "V4.1 attention sinks", st.float32, 64)
    if not 0 < window <= 128 or start < 0:
        raise SnowLLMError("V4.1 attention requires window 1..128 and a nonnegative replay start")
    if compressed is not None:
        _chk(compressed, "V4.1 compressed KV", st.uint8, compressed.shape[0], 288)
        _chk(comp_table, "V4.1 compressed table", st.int32)
        _chk(selection, "V4.1 attention selection", st.int32, rows, selection.shape[1])
        _chk(counts, "V4.1 attention counts", st.int32, rows)
        if selection.shape[1] > 512:
            raise SnowLLMError("V4.1 attention supports at most 512 selected compressed tokens")
    name = "snowllm_dsv41_attention_reference" if reference else "snowllm_dsv41_attention"
    function = getattr(lib, name, None)
    if function is None:
        raise SnowLLMError(f"the kernel library has no {name}; rebuild it")
    extra = []
    with arena.frame() if arena is not None else nullcontext():
        if split and scratch is None and not reference:
            need = attention_scratch_bytes(rows, compressed is not None)
            if need:
                scratch = arena.workspace(need) if arena is not None else result_tensor(None, q, need, dtype=st.uint8)
        if scratch is not None and not reference:
            _chk(scratch, "V4.1 attention scratch", st.uint8)
            need = attention_scratch_bytes(rows, compressed is not None)
            if scratch.nbytes < need:
                raise SnowLLMError(f"V4.1 attention needs {need} scratch bytes")
            function = lib.snowllm_dsv41_attention_split
            extra = [_p(scratch), scratch.nbytes]
        check(function(*[_p(t) for t in
            (q, raw, compressed, table, comp_table, positions, seq, selection, counts, sinks, out)],
            rows, table.shape[1], 0 if comp_table is None else comp_table.shape[1],
            0 if selection is None else selection.shape[1], window, start, *extra, _stream()), "dsv41_attention")
    return out


@operator
def hc_mixes(x, weight, out=None, eps=None, *, arena=None):
    if eps is None:
        raise TypeError("hc_mixes requires eps")
    out = result_tensor(out, x, x.shape[0], 24, dtype=st.float32, arena=arena)
    rows, hc, hidden = x.shape
    _chk(x, "V4.1 HC residual", st.bfloat16, rows, 4, hidden)
    _chk(weight, "V4.1 HC projection", st.float32, 24, hc * hidden)
    _chk(out, "V4.1 HC mixes", st.float32, rows, 24)
    check(lib.snowllm_dsv41_hc_mixes(_p(x), _p(weight), _p(out), rows, hc * hidden,
        eps, _stream()), "dsv41_hc_mixes")
    return out


@operator
def fp8_quant(x):
    _chk(x, "V4.1 FP8 activation", st.bfloat16)
    if x.numel() % 32:
        raise SnowLLMError("V4.1 FP8 activations require groups of 32")
    check(lib.snowllm_dsv41_fp8_quant(_p(x), x.numel(), _stream()), "dsv41_fp8_quant")
    return x


@operator
def index_scores(q, key, table, weights, positions, seq, lengths, out=None, ratio=None,
                 candidates=None, candidate_block=8, *, width=None, arena=None):
    if ratio is None:
        raise TypeError("index_scores requires ratio")
    if out is None:
        if width is None:
            raise TypeError("index_scores requires width or out")
        out = result_tensor(None, q, q.shape[0], width, dtype=st.float32, arena=arena)
    rows = q.shape[0]
    _chk(q, "V4.1 index Q", st.bfloat16, rows, 32, 128)
    _chk(key, "V4.1 index K", st.uint8, key.shape[0], 68)
    _chk(weights, "V4.1 index weights", st.float32, rows, 32)
    _chk(table, "V4.1 index table", st.int32)
    _chk(positions, "V4.1 positions", st.int64, rows)
    _chk(seq, "V4.1 request index", st.int32, rows)
    _chk(lengths, "V4.1 compressed lengths", st.int32)
    _chk(out, "V4.1 index scores", st.float32, rows, out.shape[1])
    if ratio <= 0 or candidate_block <= 0:
        raise SnowLLMError("V4.1 index ratios and candidate blocks must be positive")
    if candidates is not None:
        _chk(candidates, "V4.1 candidate mask", st.int8, rows, candidates.shape[1])
        if candidates.shape[1] * candidate_block < out.shape[1]:
            raise SnowLLMError("V4.1 candidate mask is shorter than the score axis")
    check(lib.snowllm_dsv41_index_scores(*[_p(t) for t in
        (q, key, table, weights, positions, seq, lengths, candidates, out)],
        rows, out.shape[1], table.shape[1], ratio,
        0 if candidates is None else candidates.shape[1], candidate_block, _stream()), "dsv41_index_scores")
    return out


@operator
def candidate_scores(scores, out=None, positions=None, lengths=None, seq=None, block_positions=None,
                     block_lengths=None, block=None, *, width=None, arena=None):
    if positions is None or lengths is None or seq is None or block is None:
        raise TypeError("candidate_scores requires positions, lengths, seq and block")
    if out is None:
        if width is None:
            raise TypeError("candidate_scores requires width or out")
        out = result_tensor(None, scores, scores.shape[0], width, dtype=st.float32, arena=arena)
    block_positions = result_tensor(block_positions, positions, dtype=st.int64, arena=arena)
    block_lengths = result_tensor(block_lengths, lengths, dtype=st.int32, arena=arena)
    _chk(scores, "V4.1 candidate input", st.float32)
    _chk(out, "V4.1 candidate scores", st.float32)
    _chk(positions, "V4.1 candidate positions", st.int64, scores.shape[0])
    _chk(seq, "V4.1 candidate requests", st.int32, scores.shape[0])
    _chk(lengths, "V4.1 candidate lengths", st.int32)
    _chk(block_positions, "V4.1 block positions", st.int64, scores.shape[0])
    _chk(block_lengths, "V4.1 block lengths", st.int32, *lengths.shape)
    if block <= 0 or out.shape[0] != scores.shape[0]:
        raise SnowLLMError("invalid V4.1 candidate dimensions")
    check(lib.snowllm_dsv41_candidate_scores(*[_p(t) for t in
        (scores, out, positions, lengths, seq, block_positions, block_lengths)],
        scores.shape[0], scores.shape[1], out.shape[1], block, _stream()), "dsv41_candidate_scores")
    return out, block_positions, block_lengths


@operator
def engram_unpack(raw, out=None, *, arena=None):
    if out is None:
        if raw.numel() % (264 * 24):
            raise SnowLLMError("Engram embeddings require 24 rows per token")
        out = result_tensor(None, raw, raw.numel() // (264 * 24), 6144, arena=arena)
    _chk(raw, "Engram row bytes", st.uint8)
    _chk(out, "Engram embeddings", st.bfloat16)
    if raw.numel() % 264 or out.numel() != raw.numel() // 264 * 256:
        raise SnowLLMError("Engram rows require 256 E4M3 weights and eight E8M0 scales")
    check(lib.snowllm_dsv41_engram_unpack(_p(raw), _p(out), raw.numel() // 264, _stream()), "dsv41_engram_unpack")
    return out


@operator
def engram_gate(x, kv, weight, out=None, eps=None, *, arena=None):
    if eps is None:
        raise TypeError("engram_gate requires eps")
    out = result_tensor(out, x, arena=arena)
    rows, hc, hidden = x.shape
    _chk(x, "Engram residual", st.bfloat16, rows, 4, hidden)
    _chk(kv, "Engram projection", st.bfloat16, rows, 5 * hidden)
    _chk(weight, "Engram gate weights", st.float32, 4, hidden)
    _chk(out, "Engram output", st.bfloat16, rows, hc, hidden)
    check(lib.snowllm_dsv41_engram_gate(_p(x), _p(kv), _p(weight), _p(out),
        rows, hidden, eps, _stream()), "dsv41_engram_gate")
    return out
