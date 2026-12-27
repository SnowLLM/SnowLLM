# SPDX-License-Identifier: Apache-2.0
import contextlib
import sys
from contextvars import ContextVar
from typing import TYPE_CHECKING

from snowllm import tensor as st

from .dim import DynInt

if TYPE_CHECKING:
    from ..ops.arena import Arena

_arena: ContextVar["Arena | None"] = ContextVar("snowllm_activation_arena", default=None)
active_arena = _arena.get


@contextlib.contextmanager
def activate(arena):
    token = _arena.set(arena)
    try:
        yield
    finally:
        _arena.reset(token)


def allocated_bytes(device):
    return st.cuda.memory_allocated(device)


def drying():
    common = sys.modules.get("snowllm.ops._common")
    return getattr(common, "_dry", None) is not None


def materialize(size):
    if isinstance(size, DynInt):
        if size.lower < 0:
            raise ValueError(f"negative dimension in {size}")
        return size.upper
    return size


def device_empty(shape, dtype, device="cuda"):
    return st.empty(shape, dtype=dtype, device=device)


def buffer(size):
    return device_empty((size,), st.uint8)


def _shape(args):
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = args[0]
    return tuple(materialize(i) for i in args)


def empty(*size, dtype=None, device=None, **options):
    if not size and "size" in options:
        size = (options.pop("size"),)
    shape = _shape(size)
    if device is None or st.device(device).type not in ("cuda", "meta"):
        return st.empty(shape, dtype=dtype, device=device, **options)
    if options:
        if active_arena() is not None:
            raise ValueError(f"unsupported planned allocation options: {tuple(options)}")
        return st.empty(shape, dtype=dtype, device=device, **options)
    dtype = dtype or st.get_default_dtype()
    arena = active_arena()
    if arena is not None:
        if dtype == st.uint8 and len(shape) == 1:
            return arena.workspace(shape[0])
        return arena.new(*shape, dtype=dtype)
    if st.device(device).type == "meta":
        return st.empty(shape, dtype=dtype, device=device)
    return device_empty(shape, dtype, device)


def empty_like(input, *, dtype=None, device=None, **options):
    device = input.device if device is None else st.device(device)
    if device.type not in ("cuda", "meta"):
        return st.empty_like(input, dtype=dtype, device=device, **options)
    out = empty(input.shape, dtype=dtype or input.dtype, device=device, **options)
    if active_arena() is not None or options or input.is_contiguous():
        return out
    # Preserve a dense permutation without retaining gaps in a sliced input.
    stride = 1
    for step, n in sorted(zip(input.stride(), input.shape)):
        if n > 1:
            if step != stride:
                return out
            stride *= n
    return out.as_strided(input.shape, input.stride())


def zeros(*size, **options):
    return empty(*size, **options).zero_()


def to_device(x: st.Tensor, device: st.device | str = "cuda", *, dtype: st.dtype | None = None,
              non_blocking: bool = False) -> st.Tensor:
    target = st.device(device)
    if target.type != "cuda" or (drying() and active_arena() is None):
        return x.to(device=target, dtype=dtype, non_blocking=non_blocking)
    dtype = dtype or x.dtype
    if (x.is_cuda and x.dtype == dtype and
            x.device.index == (st.cuda.current_device() if target.index is None else target.index)):
        return x
    out = empty(x.shape, dtype=dtype, device=target)
    return out.copy_(x, non_blocking=non_blocking)


def zeros_like(input, **options):
    return empty_like(input, **options).zero_()


def ones(*size, **options):
    return empty(*size, **options).fill_(1)


def ones_like(input, **options):
    return empty_like(input, **options).fill_(1)


def full(size, fill_value, *, dtype=None, device=None, **options):
    if dtype is None:
        dtype = st.full((), fill_value, device="meta").dtype
    return empty(size, dtype=dtype, device=device, **options).fill_(fill_value)


def _on_device(device):
    return device is not None and st.device(device).type == "cuda"


def tensor(data, *, dtype=None, device=None, **options):
    if not _on_device(device) or options or isinstance(data, st.Tensor):
        return st.tensor(data, dtype=dtype, device=device, **options)
    host = st.tensor(data, dtype=dtype, device="cpu")
    dst = empty(host.shape, dtype=host.dtype, device=device)
    if not dst.is_meta:
        dst.copy_(host)
    return dst


def arange(*args, dtype=None, device=None, **options):
    if (not _on_device(device) or options
            or not all(isinstance(v, (int, float)) for v in args)):
        return st.arange(*args, dtype=dtype, device=device, **options)
    meta = st.arange(*args, dtype=dtype, device="meta")
    out = empty(meta.shape, dtype=meta.dtype, device=device)
    return out if out.is_meta else st.arange(*args, out=out)


def rand(*size, generator=None, dtype=None, device=None, **options):
    if not _on_device(device) or options:
        if dtype is not None:
            options["dtype"] = dtype
        if device is not None:
            options["device"] = device
        return st.rand(*size, generator=generator, **options)
    out = empty(*size, dtype=dtype, device=device)
    return out if out.is_meta else st.rand(out.shape, generator=generator, out=out)


def _join(op, tensors, dim, out):
    if (out is not None or not tensors or tensors[0].device.type not in ("cuda", "meta")
            or any(t.ndim != tensors[0].ndim for t in tensors)):
        return op(tensors, dim=dim, out=out)
    first = tensors[0]
    shape = list(first.shape)
    axis = dim if dim >= 0 else len(shape) + int(op is st.stack) + dim
    if op is st.stack:
        shape.insert(axis, len(tensors))
    else:
        shape[axis] = sum(t.shape[axis] for t in tensors)
    dtype = first.dtype
    for t in tensors[1:]:
        if t.dtype != dtype:
            dtype = st.promote_types(dtype, t.dtype)
    dst = empty(shape, dtype=dtype, device=first.device)
    return op(tensors, dim=dim, out=dst)


def cat(tensors, dim=0, *, out=None):
    return _join(st.cat, tensors, dim, out)


def stack(tensors, dim=0, *, out=None):
    return _join(st.stack, tensors, dim, out)
