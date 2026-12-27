# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, ParamSpec, Protocol, TypeVar

from .core import output

_P = ParamSpec("_P")
_R = TypeVar("_R", covariant=True)


class _HasForward(Protocol[_P, _R]):
    def forward(self, *args: _P.args, **kwargs: _P.kwargs) -> _R: ...


class Module:
    if TYPE_CHECKING:
        def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def __call__(self: _HasForward[_P, _R], *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self.forward(*args, **kwargs)

    def modules(self) -> Iterator["Module"]:
        seen = set()
        def walk(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            yield value
            for child in value if isinstance(value, ModuleList) else vars(value).values():
                if isinstance(child, Module):
                    yield from walk(child)
        yield from walk(self)


_M = TypeVar("_M", bound=Module)


class ModuleList(list[_M], Module):
    __hash__ = object.__hash__  # type: ignore[assignment]
    __eq__ = object.__eq__


def pad(x, padding, value=0):
    shape = list(x.shape)
    index = [slice(None)] * x.ndim
    for i in range(len(padding)//2):
        lo, hi = padding[2*i:2*i+2]
        j = x.ndim-i-1
        index[j] = slice(lo, lo+shape[j])
        shape[j] += lo + hi
    out = output(shape, x.dtype, x.device).fill_(value)
    out[tuple(index)].copy_(x)
    return out


def rms_norm(x, normalized_shape, weight=None, *, eps):
    if tuple(normalized_shape) != (x.shape[-1],):
        raise ValueError('expected normalization over the final axis')
    if weight is not None and weight.shape != (x.shape[-1],):
        raise ValueError('wrong normalization weight length')
    if x.is_cuda:
        from .ops import _cuda
        args = (x,) if weight is None else (x, weight)
        return _cuda('rms_norm', output(x.shape, x.dtype, x.device), *args, dim=x.ndim-1, eps=eps)
    y = x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return y if weight is None else (y * weight).to(dtype=x.dtype)
