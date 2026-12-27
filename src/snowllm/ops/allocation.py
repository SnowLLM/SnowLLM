# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

from .. import snow, tensor as st
from ..snow.storage import (activate, active_arena, empty, empty_like, zeros, zeros_like)
from .operation import operator


@contextmanager
def scratch_buffer(workspace, size, device, arena=None):
    if workspace is not None:
        yield workspace
        return
    arena = active_arena() if arena is None else arena
    if arena is None:
        yield empty(size, dtype=st.uint8, device=device)
    else:
        with arena.frame():
            yield arena.workspace(size)


def result_tensor(out: st.Tensor | None, source: st.Tensor, *shape: int,
                  dtype: st.dtype = st.bfloat16, arena=None) -> st.Tensor:
    if out is not None:
        return out
    shape = shape or source.shape
    if arena is not None:
        return arena.new(*shape, dtype=dtype)
    return empty(shape, dtype=dtype, device=source.device)


@operator
def add_into(out, x, y):
    if not out.is_meta:
        snow.add(x, y, out=out)
    return out


@operator
def copy_into(dst, src):
    return dst.copy_(src)
