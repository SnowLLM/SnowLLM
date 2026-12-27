# SPDX-License-Identifier: Apache-2.0

from .allocation import result_tensor
from .operation import operator
from snowllm import tensor as st

from ._common import _chk, _chk_rows, _p, _stream, check, lib, SnowLLMError


@operator
def dsv41_fp4_row_bytes(index: bool = False) -> int:
    return lib.snowllm_dsv41_fp4_row_bytes(int(index))


@operator
def dsv41_fp4_pack(x: st.Tensor, cache: st.Tensor | None = None, slots: st.Tensor | None = None, *,
                    index: bool = False, count: st.Tensor | None = None,
                    cos: st.Tensor | None = None, sin: st.Tensor | None = None, arena=None) -> st.Tensor:
    if cache is None:
        if slots is not None:
            raise SnowLLMError("indexed FP4 updates require a destination cache")
        cache = result_tensor(None, x, x.shape[0], dsv41_fp4_row_bytes(index), dtype=st.uint8, arena=arena)
    width = 128 if index else 512
    _chk_rows(x, "FP4 source", st.bfloat16)
    if x.shape[1] != width:
        raise SnowLLMError(f"FP4 source width must be {width}")
    _chk(cache, "FP4 cache", st.uint8, cache.shape[0], dsv41_fp4_row_bytes(index))
    rows = x.shape[0]
    if slots is not None:
        _chk(slots, "FP4 slots", st.int32, rows)
    elif rows > cache.shape[0]:
        raise SnowLLMError("FP4 source exceeds cache capacity")
    if count is not None:
        _chk(count, "FP4 row count", st.int32, 1)
    if (cos is None) != (sin is None):
        raise SnowLLMError("FP4 RoPE requires both cos and sin")
    if cos is not None:
        _chk(cos, "FP4 RoPE cos", st.float32, rows, 32)
        _chk(sin, "FP4 RoPE sin", st.float32, rows, 32)
    check(lib.snowllm_dsv41_fp4_pack(_p(x), x.stride(0), _p(cache), _p(slots),
        cache.shape[0], rows, int(index), _p(count), _p(cos), _p(sin), _stream()), "dsv41_fp4_pack")
    return cache


@operator
def dsv41_fp4_unpack(cache: st.Tensor, out: st.Tensor | None = None,
                      slots: st.Tensor | None = None, *, index: bool = False, arena=None) -> st.Tensor:
    rows = slots.numel() if slots is not None else cache.shape[0]
    out = result_tensor(out, cache, rows, 128 if index else 512, arena=arena)
    _chk(cache, "FP4 cache", st.uint8, cache.shape[0], dsv41_fp4_row_bytes(index))
    _chk(out, "FP4 output", st.bfloat16, out.shape[0], 128 if index else 512)
    rows = out.shape[0]
    if slots is not None:
        _chk(slots, "FP4 slots", st.int32, rows)
    elif rows > cache.shape[0]:
        raise SnowLLMError("FP4 output exceeds cache capacity")
    check(lib.snowllm_dsv41_fp4_unpack(_p(cache), _p(out), _p(slots), cache.shape[0], rows,
                                      int(index), _stream()), "dsv41_fp4_unpack")
    return out
