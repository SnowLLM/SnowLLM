# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from .operation import operator
from .allocation import empty
from snowllm import tensor as st

from .._capi import ABI_VERSION, check, lib
from ._common import _chk, _p, _stream


def _store(k, v, kc, vc, slots, k_stride, v_stride, block, scales):
    _chk(slots, "slot_mapping", st.int32)
    args = (_p(k), _p(v), k_stride, v_stride, _p(kc), _p(vc))
    tail = (_p(slots), slots.numel(), block)
    if ABI_VERSION >= 101:
        check(lib.snowllm_reshape_and_cache(*args, *(scales or (0, 0)), *tail, int(bool(scales)),
                                            _stream()), "reshape_and_cache")
    else:
        fn = lib.snowllm_reshape_and_cache_int8 if scales else lib.snowllm_reshape_and_cache
        check(fn(*args, *scales, *tail, _stream()), "reshape_and_cache")


@operator
def reshape_and_cache(k: st.Tensor, v: st.Tensor, k_cache: st.Tensor,
                      v_cache: st.Tensor | None, slot_mapping: st.Tensor, k_row_stride: int,
                      v_row_stride: int, block_size: int) -> None:
    _store(k, v, k_cache, v_cache, slot_mapping, k_row_stride, v_row_stride, block_size, ())


@operator
def reshape_and_cache_int8(k: st.Tensor, v: st.Tensor, k_cache: st.Tensor,
                           v_cache: st.Tensor, k_scale: st.Tensor, v_scale: st.Tensor,
                           slot_mapping: st.Tensor, k_row_stride: int, v_row_stride: int,
                           block_size: int) -> None:
    _chk(k_cache, "k_cache", st.int8)
    _chk(v_cache, "v_cache", st.int8)
    _chk(k_scale, "k_scale", st.bfloat16)
    _chk(v_scale, "v_scale", st.bfloat16)
    _store(k, v, k_cache, v_cache, slot_mapping, k_row_stride, v_row_stride, block_size,
           (_p(k_scale), _p(v_scale)))


@operator
def resolve_slots(block_tables: st.Tensor, row_seq: st.Tensor, row_pos: st.Tensor,
                  block_size: int, *, out: st.Tensor | None = None) -> st.Tensor:
    M = row_seq.numel()
    _chk(block_tables, "block_tables", st.int32)
    _chk(row_seq, "row_seq", st.int32)
    _chk(row_pos, "row_pos", st.int32)
    if out is None:
        out = empty(M, dtype=st.int32, device="cuda")
    _chk(out, "slot_mapping", st.int32, M)
    check(lib.snowllm_resolve_slots(_p(block_tables), block_tables.shape[1], _p(row_seq),
                                    _p(row_pos), _p(out), M, block_size, _stream()),
          "resolve_slots")
    return out


@operator
def kv_blocks_for(num_tokens: int, block_size: int) -> int:
    return lib.snowllm_kv_blocks_for(num_tokens, block_size)
