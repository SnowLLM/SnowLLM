# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the llama.cpp project

from functools import partial
from math import prod

from snowllm import tensor as st

from ... import snow
from ..._capi import SnowLLMError
from .grids import GRID_SHAPE, grid, ksigns

QK_K = 256
CHUNK_BLOCKS = 1 << 14


def _destination(raw, shape, dtype, out):
    if out is None:
        return snow.empty(shape, dtype=dtype, device=raw.device)
    if (out.dtype != dtype or out.device != raw.device or not out.is_contiguous()
            or tuple(out.shape) != shape):
        raise SnowLLMError(f"dequantization needs a contiguous {shape} {dtype} destination on {raw.device}")
    if (not out.is_meta and out.numel() and raw.data_ptr() < out.data_ptr() + out.nbytes
            and out.data_ptr() < raw.data_ptr() + raw.nbytes):
        raise SnowLLMError('dequantization input and destination overlap')
    return out


def _buffers(rows, layout, device):
    # Align all typed views without padding by placing the widest types first.
    specs = sorted(layout.items(), key=lambda item: -item[1][0].itemsize)
    size = sum(t.itemsize * prod(dims) for _, (t, *dims) in specs) * rows
    if not size:
        return {}
    storage = snow.empty((1, size), dtype=st.uint8, device=device).view(-1)
    result = {}
    offset = 0
    for key, (t, *dims) in specs:
        nbytes = t.itemsize * prod(dims) * rows
        result[key] = storage[offset:offset + nbytes].view(t).view(rows, *dims)
        offset += nbytes
    return result


def pack_q8(weight, *, ggml=False, device=None, out=None):
    if weight.ndim != 2 or weight.shape[1] % 32:
        raise SnowLLMError('Q8_0 needs rows of complete 32-weight blocks')
    blocks = weight.view(-1, 32)
    count = blocks.shape[0]
    if out is None:
        out = snow.empty(count * 34, dtype=st.uint8, device=device or weight.device)
    elif out.dtype != st.uint8 or out.shape != (count * 34,) or not out.is_contiguous():
        raise SnowLLMError('Q8_0 needs a contiguous destination of 34 bytes per block')
    if not count:
        return out
    layout = dict(values=(st.float32, 32), magnitude=(st.float32, 32), scale=(st.float32, 1))
    if ggml:
        layout.update(wide=(st.float64, 1), mask=(st.bool, 32), codes=(st.float32, 32))
    if weight.device != out.device:
        layout['transfer'] = (weight.dtype, 32)
    capacity = min(CHUNK_BLOCKS, count)
    scratch = _buffers(capacity, layout, out.device)
    for lo in range(0, count, capacity):
        n = min(capacity, count - lo)
        dst = out.view(-1, 34)[lo:lo + n]
        src = blocks[lo:lo + n]
        if 'transfer' in scratch:
            src = scratch['transfer'][:n].copy_(src)
        values = scratch['values'][:n].copy_(src)
        magnitude = scratch['magnitude'][:n]
        scale = scratch['scale'][:n]
        st.abs(values, out=magnitude)
        st.amax(magnitude, dim=1, keepdim=True, out=scale)
        if ggml:
            # Match GGML's division and nearest rounding with ties away from zero.
            wide, mask, codes = (scratch[key][:n] for key in ('wide', 'mask', 'codes'))
            scale.copy_(wide.copy_(scale).div_(127))
            dst[:, :2].view(st.float16).copy_(scale)
            st.eq(scale, 0, out=mask[:, :1])
            scale.copy_(wide.copy_(scale).reciprocal_()).masked_fill_(mask[:, :1], 0)
            magnitude.mul_(scale)
            st.floor(magnitude, out=codes)
            st.ge(magnitude.sub_(codes), 0.5, out=mask)
            codes.add_(mask).copysign_(values)
        else:
            scale.div_(127.0)
            dst[:, :2].view(st.float16).copy_(scale)
            codes = values.div_(scale.clamp_min_(1e-30)).round_().clamp_(-127, 127)
        dst[:, 2:].view(st.int8).copy_(codes)
    return out


def fp8_blocks(weights, scales, bn, bk, dtype, *, out=None, exponents=False):
    n, k = weights.shape
    if (bn <= 0 or bk <= 0 or scales.ndim != 2 or scales.device != weights.device
            or scales.shape[0] * bn < n or scales.shape[1] * bk < k):
        raise SnowLLMError("incompatible FP8 scale grid")
    out = _destination(weights, (n, k), dtype, out)
    if not n or not k:
        return out
    full, tail = divmod(k, bk)
    count = full + bool(tail)
    layout = dict(scales=(st.float32, count), scratch=(st.float32, min(bn, n), k))
    if exponents:
        layout['exponents'] = (st.int32, count)
    buffers = _buffers(1, layout, weights.device)
    scale, scratch = buffers['scales'][0], buffers['scratch'][0]
    for lo in range(0, n, bn):
        rows = min(bn, n - lo)
        block = scratch[:rows].copy_(weights[lo:lo + rows])
        source = scales[lo // bn, :count]
        if exponents:
            exponent = buffers['exponents'][0].copy_(source).sub_(127)
            st.ldexp(scale.fill_(1), exponent, out=scale)
        else:
            scale.copy_(source)
        # Broadcast one scale per tile, including an incomplete final column tile.
        if full:
            block[:, :full * bk].view(rows, full, bk).mul_(scale[:full, None])
        if tail:
            block[:, full * bk:].mul_(scale[-1:])
        out[lo:lo + rows].copy_(block)
    return out


def fp8_32x32(raw: st.Tensor, shape: tuple[int, int], dtype: st.dtype, *, out=None) -> st.Tensor:
    rows, cols = shape
    elements = rows * cols
    weights = raw[:elements].view(st.float8_e4m3fn).view(rows, cols)
    scales = raw[elements:].view(-(-rows // 32), -(-cols // 32))
    return fp8_blocks(weights, scales, 32, 32, dtype, out=out, exponents=True)


_U8 = st.uint8
_F32 = st.float32
_I32 = st.int32
_Q5 = dict(codes=(_U8, 2, 16), high=(_U8, 4, 8))
_Q36 = dict(codes=(_U8, 2, 4, 32), high=(_U8, 2, 4, 32), factors=(_F32, 16))
_Q45 = dict(codes=(_U8, 4, 2, 32), factors=(_F32, 2, 8))
_IQ2 = dict(indices=(_I32, 32), factors=(_F32, 16), signs=(_U8, 32, 8))
_IQ3 = dict(indices=(_I32, 64), factors=(_F32, 8), signs=(_U8, 32, 8))
_XXS = dict(words=(_I32, 8), tmp=(_I32, 8), packed=(_U8, 32), factors=(_F32, 8))
_LAYOUT = {
    'Q2_0': dict(codes=(_U8, 16, 4)),
    'Q5_0': _Q5, 'Q5_1': _Q5, 'Q8_0': {},
    'Q2_K': dict(codes=(_U8, 2, 4, 32), factors=(_F32, 2, 16)),
    'Q3_K': _Q36, 'Q4_K': _Q45, 'Q5_K': dict(_Q45, high=(_U8, 4, 2, 32)), 'Q6_K': _Q36,
    'IQ2_XXS': _IQ2 | _XXS, 'IQ3_XXS': _IQ3 | _XXS,
    'IQ2_XS': dict(_IQ2, packed=(_U8, 32)), 'IQ2_S': _IQ2, 'IQ3_S': _IQ3,
    'IQ4_NL': dict(indices=(_I32, 1, 2, 16)),
    'IQ4_XS': dict(indices=(_I32, 8, 2, 16), scales=(_U8, 8), high=(_U8, 8), factors=(_F32, 8)),
    'MXFP4': dict(indices=(_I32, 1, 2, 16), factors=(_F32, 1), exponents=(_I32, 1)),
}


class DequantTile:
    @classmethod
    def quant(cls, name, max_numel, device, dtype, *, iq4_values=None, misaligned=False):
        if max_numel < 0:
            raise SnowLLMError('invalid dequantization capacity')
        if name in DENSE or not max_numel:
            return None
        if name not in _BLOCK:
            raise SnowLLMError(f"SnowLLM cannot dequantize {name} weights")
        block = _BLOCK[name][0]
        tile = cls()
        tile.name = name
        tile.capacity = -(-min(max_numel, CHUNK_BLOCKS * block) // block)
        layout = dict(_LAYOUT[name])
        if dtype != st.float32:
            layout['work'] = (_F32, block)
        if misaligned and name != 'MXFP4':
            layout['unaligned'] = (_U8, 2)
        tile.buffers = _buffers(tile.capacity, layout, device)
        if name not in ('Q8_0', 'IQ4_NL', 'MXFP4'):
            tile.shifts = snow.tensor(tuple(range(8)), dtype=_U8, device=device)
        if name in GRID_SHAPE:
            tile.table = grid(name, device)
        if name in ('IQ2_XXS', 'IQ3_XXS', 'IQ2_XS'):
            tile.sign_table = ksigns(device)
        if name in ('IQ2_XXS', 'IQ3_XXS'):
            tile.sign_shift = snow.tensor((0, 7, 14, 21), dtype=_I32, device=device)
        if name in ('IQ4_NL', 'IQ4_XS'):
            tile.table = (iq4_values if name == 'IQ4_NL' and iq4_values is not None
                          else snow.tensor(_IQ4_KVALUES, dtype=_F32, device=device))
        if name == 'MXFP4':
            tile.table = snow.tensor(_MXFP4, dtype=_F32, device=device)
            tile.powers = snow.tensor(_MXFP4_POWERS, dtype=_F32, device=device)
        return tile

    def temp(self, name):
        return self.buffers[name][:self.rows]

    def half(self, b, off):
        source = b[:, off:off + 2]
        if source.storage_offset() % 2:
            if 'unaligned' not in self.buffers:
                raise SnowLLMError('unaligned GGUF source needs a tile with misaligned=True')
            source = self.temp('unaligned').copy_(source)
        return source.view(st.float16)


def _q8_0(b, y, tile):
    y.copy_(b[:, 2:34].view(st.int8)).mul_(tile.half(b, 0))


def _q2_0(b, y, tile):
    codes = tile.temp('codes')
    st.bitwise_right_shift(b[:, 2:18, None], tile.shifts[::2], out=codes)
    y.copy_(codes.bitwise_and_(3).view_as(y)).sub_(1).mul_(tile.half(b, 0))


def _q5(b, y, tile, *, affine):
    off = 4 if affine else 2
    codes = tile.temp('codes')
    high = tile.temp('high')
    st.bitwise_right_shift(b[:, None, off + 4:off + 20],
                              tile.shifts[::4][:, None], out=codes)
    st.bitwise_right_shift(b[:, off:off + 4, None], tile.shifts, out=high)
    codes.bitwise_and_(15).bitwise_or_(high.bitwise_and_(1).bitwise_left_shift_(4).view_as(codes))
    y.copy_(codes.view_as(y))
    if not affine:
        y.sub_(16)
    y.mul_(tile.half(b, 0))
    if affine:
        y.add_(tile.half(b, 2))


def _q2_k(b, y, tile):
    n = b.shape[0]
    factors = tile.temp('factors')
    codes = tile.temp('codes')
    tmp = codes[:, 0, 0, :16]
    st.bitwise_and(b[:, :16], 15, out=tmp)
    factors[:, 0].copy_(tmp).mul_(tile.half(b, 80))
    st.bitwise_right_shift(b[:, :16], 4, out=tmp)
    factors[:, 1].copy_(tmp).mul_(tile.half(b, 82))
    st.bitwise_right_shift(b[:, 16:80].view(n, 2, 1, 32), tile.shifts[::2][:, None], out=codes)
    values = y.copy_(codes.bitwise_and_(3).view_as(y)).view(n, 16, 16)
    values.mul_(factors[:, 0, :, None]).sub_(factors[:, 1, :, None])


def _q3_k(b, y, tile):
    n = b.shape[0]
    codes = tile.temp('codes')
    high = tile.temp('high')
    factors = tile.temp('factors')
    lo, hi = codes[:, 0, 0, :16], high[:, 0, 0, :16]
    st.bitwise_right_shift(b[:, None, 96:104], tile.shifts[::4][:, None], out=lo.view(n, 2, 8))
    shifts = tile.shifts[::2][:, None]
    st.bitwise_right_shift(b[:, None, 104:108], shifts, out=hi.view(n, 4, 4))
    lo.bitwise_and_(15).bitwise_or_(hi.bitwise_and_(3).bitwise_left_shift_(4))
    factors.copy_(lo).sub_(32).mul_(tile.half(b, 108))
    st.bitwise_right_shift(b[:, 32:96].view(n, 2, 1, 32), shifts, out=codes)
    st.bitwise_right_shift(b[:, None, None, :32], tile.shifts.view(2, 4, 1), out=high)
    codes.bitwise_and_(3).sub_(high.bitwise_and_(1).bitwise_xor_(1).bitwise_left_shift_(2))
    y.copy_(codes.view(st.int8).view_as(y)).view(n, 16, 16).mul_(factors[:, :, None])


def _q45_k(b, y, tile, *, high_bits):
    n = b.shape[0]
    factors = tile.temp('factors')
    codes = tile.temp('codes')
    scale, bias, tmp = codes[:, 0, 0, :8], codes[:, 0, 1, :8], codes[:, 1, 0, :4]
    st.bitwise_and(b[:, 4:8], 63, out=scale[:, :4])
    st.bitwise_and(b[:, 8:12], 63, out=bias[:, :4])
    st.bitwise_and(b[:, 12:16], 15, out=scale[:, 4:])
    st.bitwise_right_shift(b[:, 12:16], 4, out=bias[:, 4:])
    for dst, src in ((scale, b[:, 4:8]), (bias, b[:, 8:12])):
        st.bitwise_right_shift(src, 6, out=tmp)
        dst[:, 4:].bitwise_or_(tmp.bitwise_left_shift_(4))
    factors[:, 0].copy_(scale).mul_(tile.half(b, 0))
    factors[:, 1].copy_(bias).mul_(tile.half(b, 2))
    st.bitwise_right_shift(b[:, -128:].view(n, 4, 1, 32), tile.shifts[::4][:, None], out=codes)
    codes.bitwise_and_(15)
    if high_bits:
        high = tile.temp('high')
        shifts = tile.shifts.view(4, 2, 1)
        st.bitwise_right_shift(b[:, None, None, 16:48], shifts, out=high)
        codes.bitwise_or_(high.bitwise_and_(1).bitwise_left_shift_(4))
    values = y.copy_(codes.view_as(y)).view(n, 8, 32)
    values.mul_(factors[:, 0, :, None]).sub_(factors[:, 1, :, None])


def _q6_k(b, y, tile):
    n = b.shape[0]
    codes = tile.temp('codes')
    high = tile.temp('high')
    scales = tile.temp('factors')
    scales.copy_(b[:, 192:208].view(st.int8)).mul_(tile.half(b, 208))
    st.bitwise_right_shift(b[:, :128].view(n, 2, 1, 64), tile.shifts[::4][:, None],
                              out=codes.view(n, 2, 2, 64))
    st.bitwise_right_shift(b[:, 128:192].view(n, 2, 1, 32), tile.shifts[::2][:, None], out=high)
    codes.bitwise_and_(15).bitwise_or_(high.bitwise_and_(3).bitwise_left_shift_(4))
    y.copy_(codes.view_as(y)).sub_(32).view(n, 16, 16).mul_(scales[:, :, None])


def _lookup(table, indices, out):
    st.index_select(table, 0, indices.view(-1), out=out.view(-1, *table.shape[1:]))


def _signs(tile, packed):
    bits = tile.temp('signs')
    st.bitwise_right_shift(packed[:, :, None], tile.shifts, out=bits)
    return bits.bitwise_and_(1).mul_(2).neg_().add_(1).view(st.int8)


def _indexed_signs(tile, indices, table):
    packed = tile.temp('packed')
    _lookup(table, indices, packed)
    return _signs(tile, packed)


def _iq_xxs(b, y, tile, *, three):
    n = b.shape[0]
    indices = tile.temp('indices')
    words = tile.temp('words')
    tmp = tile.temp('tmp')
    factors = tile.temp('factors')
    if three:
        indices.copy_(b[:, 2:66])
        data = b[:, 66:98].view(n, 8, 4)
    else:
        q = b[:, 2:66].view(n, 8, 8)
        indices.view(n, 8, 4).copy_(q[:, :, :4])
        data = q[:, :, 4:]
    _lookup(tile.table, indices, y)
    words.copy_(data[:, :, 3])
    for j in (2, 1, 0):
        words.bitwise_left_shift_(8).bitwise_or_(data[:, :, j])
    st.bitwise_right_shift(words, 28, out=tmp)
    factors.copy_(tmp.bitwise_and_(15)).add_(0.5).mul_(tile.half(b, 0)).mul_(0.5 if three else 0.25)
    sign_ids = indices.view(-1)[:n * 32].view(n, 8, 4)
    st.bitwise_right_shift(words[:, :, None], tile.sign_shift, out=sign_ids)
    sign = _indexed_signs(tile, sign_ids.bitwise_and_(127), tile.sign_table)
    y.view(n, 8, 32).mul_(factors[:, :, None]).mul_(sign.view(n, 8, 32))


def _nibbles(src, dst, tile):
    n = src.shape[0]
    st.bitwise_right_shift(src[:, :, None], tile.shifts[::4], out=dst.view(n, -1, 2))
    dst.bitwise_and_(15)


def _iq2_s(b, y, tile):
    n = b.shape[0]
    indices = tile.temp('indices')
    factors = tile.temp('factors')
    _nibbles(b[:, 74:82], indices[:, :16], tile)
    factors.copy_(indices[:, :16]).add_(0.5).mul_(tile.half(b, 0)).mul_(0.25)
    st.bitwise_right_shift(b[:, 66:74, None], tile.shifts[::2], out=indices.view(n, 8, 4))
    indices.bitwise_and_(3).bitwise_left_shift_(8).bitwise_or_(b[:, 2:34])
    _lookup(tile.table, indices, y)
    sign = _signs(tile, b[:, 34:66])
    y.view(n, 16, 16).mul_(factors[:, :, None]).mul_(sign.view(n, 16, 16))


def _iq3_s(b, y, tile):
    n = b.shape[0]
    indices = tile.temp('indices')
    factors = tile.temp('factors')
    _nibbles(b[:, 106:110], indices[:, :8], tile)
    factors.copy_(indices[:, :8]).mul_(2).add_(1).mul_(tile.half(b, 0))
    st.bitwise_right_shift(b[:, 66:74, None], tile.shifts, out=indices.view(n, 8, 8))
    indices.bitwise_and_(1).bitwise_left_shift_(8).bitwise_or_(b[:, 2:66])
    _lookup(tile.table, indices, y)
    sign = _signs(tile, b[:, 74:106])
    y.view(n, 8, 32).mul_(factors[:, :, None]).mul_(sign.view(n, 8, 32))


def _iq2_xs(b, y, tile):
    n = b.shape[0]
    indices = tile.temp('indices')
    factors = tile.temp('factors')
    _nibbles(b[:, 66:74], indices[:, :16], tile)
    factors.copy_(indices[:, :16]).add_(0.5).mul_(tile.half(b, 0)).mul_(0.25)
    indices.copy_(b[:, 3:66:2]).bitwise_and_(1).bitwise_left_shift_(8).bitwise_or_(b[:, 2:66:2])
    _lookup(tile.table, indices, y)
    st.bitwise_right_shift(b[:, 3:66:2], 1, out=indices)
    sign = _indexed_signs(tile, indices, tile.sign_table)
    y.view(n, 16, 16).mul_(factors[:, :, None]).mul_(sign.view(n, 16, 16))


_MXFP4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)

# llama.cpp's kvalues_iq4nl, copied verbatim -- nothing derives these.
_IQ4_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _lookup4(src, y, table, tile):
    n = src.shape[0]
    indices = tile.temp('indices')
    raw = src.view(n, -1, 16)
    st.bitwise_and(raw, 15, out=indices[:, :, 0])
    st.bitwise_right_shift(raw, 4, out=indices[:, :, 1])
    _lookup(table, indices, y)


def _mxfp4(b, y, tile):
    _lookup4(b[:, 1:17], y, tile.table, tile)
    factors = tile.temp('factors')
    indices = tile.temp('exponents').copy_(b[:, :1])
    powers = tile.powers
    _lookup(powers, indices, factors)
    y.mul_(factors)


_MXFP4_POWERS = tuple(2.0 ** (e - 128) for e in range(256))


def _iq4_nl(b, y, tile, *, kv=None):
    if kv is None:
        kv = tile.table
    _lookup4(b[:, 2:18], y, kv, tile)
    y.mul_(tile.half(b, 0))


def _iq4_xs(b, y, tile):
    n = b.shape[0]
    scales = tile.temp('scales')
    high = tile.temp('high')
    factors = tile.temp('factors')
    _nibbles(b[:, 4:8], scales, tile)
    st.bitwise_right_shift(b[:, 2:4, None], tile.shifts[::2], out=high.view(n, 2, 4))
    scales.bitwise_or_(high.bitwise_and_(3).bitwise_left_shift_(4))
    factors.copy_(scales).sub_(32).mul_(tile.half(b, 0))
    _lookup4(b[:, 8:136], y, tile.table, tile)
    y.view(n, 8, 32).mul_(factors[:, :, None])


_BLOCK = {
    "Q2_0": (64, 18, _q2_0),
    "Q5_0": (32, 22, partial(_q5, affine=False)),
    "Q5_1": (32, 24, partial(_q5, affine=True)),
    "Q8_0": (32, 34, _q8_0),
    "Q2_K": (256, 84, _q2_k),
    "Q3_K": (256, 110, _q3_k),
    "Q4_K": (256, 144, partial(_q45_k, high_bits=False)),
    "Q5_K": (256, 176, partial(_q45_k, high_bits=True)),
    "Q6_K": (256, 210, _q6_k),
    "IQ2_XXS": (256, 66, partial(_iq_xxs, three=False)),
    "IQ2_XS": (256, 74, _iq2_xs),
    "IQ2_S": (256, 82, _iq2_s),
    "IQ3_XXS": (256, 98, partial(_iq_xxs, three=True)),
    "IQ3_S": (256, 110, _iq3_s),
    "IQ4_NL": (32, 18, _iq4_nl),
    "IQ4_XS": (256, 136, _iq4_xs),
    "MXFP4": (32, 17, _mxfp4),
}

DENSE = {"F32": st.float32, "F16": st.float16, "BF16": st.bfloat16}


def supported(quant_name: str) -> bool:
    return quant_name in _BLOCK or quant_name in DENSE


def supported_names() -> list[str]:
    return sorted(_BLOCK) + sorted(DENSE)


def dequantize(raw: st.Tensor, quant_name: str, numel: int,
               dtype: st.dtype = st.bfloat16, *, iq4_values=None, out=None, tile=None) -> st.Tensor:
    if quant_name in DENSE:
        src = raw.view(DENSE[quant_name]).view(-1)
        if src.numel() != numel:
            raise SnowLLMError(f"{quant_name}: expected {numel} elements, got {src.numel()}")
        if out is None and src.dtype == dtype:
            return src
        return _destination(raw, (numel,), dtype, out).copy_(src)
    try:
        block, stride, unpack = _BLOCK[quant_name]
    except KeyError:
        raise SnowLLMError(f"SnowLLM cannot dequantize {quant_name} weights") from None
    if numel % block:
        raise SnowLLMError(f"{numel} weights is not a whole number of {quant_name} blocks")
    nb = numel // block
    if raw.numel() != nb * stride:
        raise SnowLLMError(f"{quant_name}: {raw.numel()} bytes for {nb} blocks, want {nb * stride}")

    out = _destination(raw, (numel,), dtype, out)
    if nb == 0:
        return out
    blocks = raw.view(nb, stride)
    if tile is None:
        tile = DequantTile.quant(quant_name, numel, raw.device, dtype, iq4_values=iq4_values,
                                 misaligned=bool(raw.storage_offset() % 2))
    if tile.name != quant_name or (dtype != st.float32 and 'work' not in tile.buffers):
        raise SnowLLMError('incompatible GGUF dequantization tile')
    if quant_name == 'IQ4_NL' and iq4_values is not None:
        unpack = partial(unpack, kv=iq4_values)
    for lo in range(0, nb, tile.capacity):
        hi = min(lo + tile.capacity, nb)
        tile.rows = hi - lo
        dst = out[lo * block:hi * block].view(tile.rows, block)
        work = dst if dtype == st.float32 else tile.temp('work')
        unpack(blocks[lo:hi], work, tile)
        if work is not dst:
            dst.copy_(work)
    return out
