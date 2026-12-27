# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Generic, TypeVar

from snowllm import tensor as st
from snowllm.tensor import nn

from .. import ops, snow
from ..checkpoint.gguf import TYPES
from ..ops.allocation import result_tensor
from .geometry import pad_gemm_n

if TYPE_CHECKING:
    from typing import TypedDict

    from typing_extensions import Unpack

    from ..engine.forward_context import ForwardContext

    class LinearOptions(TypedDict, total=False):
        dtype: st.dtype
        compact: bool

    class QuantizedOptions(LinearOptions, total=False):
        rows: int


def pack_bf16(weight: st.Tensor, *, shape: tuple[int, int] | None = None) -> tuple[st.Tensor, int, int, int]:
    rows, columns = weight.shape
    n, k = shape if shape is not None else (pad_gemm_n(rows), columns)
    weight = snow.to_device(weight, dtype=st.bfloat16)
    if (n, k) != (rows, columns):
        padded = snow.zeros(n, k, dtype=st.bfloat16, device=weight.device)
        padded[:rows, :columns].copy_(weight)
        weight = padded
    return ops.gemm_bf16_shuffle_b(weight.contiguous(), n, k), n, k, rows


def pack_kquant(raw: st.Tensor, fmt: int, n: int, k: int, row0: int = 0) -> ops.KQuantProjWeight:
    size = ops.kquant_bytes(fmt, n, k)[2]
    if row0 or raw.numel() != size:
        stride = ops.kquant_bytes(fmt, 1, k)[2]
        raw = raw[row0 * stride:row0 * stride + size].contiguous()
    quant, meta = ops.gemm_kquant_shuffle_b(fmt, raw, n, k)
    return ops.KQuantProjWeight(quant, meta, fmt)


_BLOCK_WIDTH = {ops.KQUANT_FORMATS[q.name]: q.block for q in TYPES.values() if q.name in ops.KQUANT_FORMATS}

_Weight = TypeVar("_Weight", bound=st.Tensor | ops.KQuantProjWeight)


class Linear(nn.Module, Generic[_Weight]):
    def __init__(self, n: int, k: int, weight: _Weight, *,
                 rows: int | None = None, columns: int | None = None,
                 dtype: st.dtype = st.bfloat16, compact: bool = False) -> None:
        super().__init__()
        self.n, self.k, self.weight = n, k, weight
        self.rows = n if rows is None else rows
        self.columns = k if columns is None else columns
        if not (0 < self.rows <= n and 0 < self.columns <= k):
            raise ops.SnowLLMError(f"invalid linear dimensions {(self.rows, self.columns)} in {(n, k)}")
        self.dtype, self.compact = dtype, compact

    @classmethod
    def from_bf16(cls: type[Linear[st.Tensor]], tensor: st.Tensor,
                  **options: Unpack[LinearOptions]) -> Linear[st.Tensor]:
        rows, columns = tensor.shape
        shape = pad_gemm_n(rows), -(-columns // 32) * 32
        weight, n, k, rows = pack_bf16(tensor, shape=shape)
        return cls(n, k, weight, rows=rows, columns=columns, **options)

    @classmethod
    def from_kquant(cls: type[Linear[ops.KQuantProjWeight]], raw: st.Tensor, fmt: int, n: int, k: int,
                    row0: int = 0, **options: Unpack[QuantizedOptions]) -> Linear[ops.KQuantProjWeight]:
        # GGUF stores complete blocks, including the last partial input group.
        width = _BLOCK_WIDTH[fmt]
        packed_k = -(-k // width) * width
        return cls(n, packed_k, pack_kquant(raw, fmt, n, packed_k, row0), columns=k, **options)

    @property
    def dense(self) -> st.Tensor | None:
        return self.weight if isinstance(self.weight, st.Tensor) else None

    @property
    def quant(self) -> ops.KQuantProjWeight | None:
        return self.weight if isinstance(self.weight, ops.KQuantProjWeight) else None

    def weight_tensors(self) -> Iterator[st.Tensor]:
        if isinstance(self.weight, ops.KQuantProjWeight):
            yield self.weight.quant
            yield self.weight.meta
        else:
            yield self.weight

    def prepare_input(self, x: st.Tensor, *, arena: ops.Arena | None = None) -> st.Tensor:
        if x.ndim != 2 or x.shape[1] != self.columns:
            raise ops.SnowLLMError(f"linear input must have {self.columns} columns, got {x.shape}")
        if self.columns == self.k:
            return x
        padded = result_tensor(None, x, x.shape[0], self.k, dtype=x.dtype, arena=arena)
        padded.zero_()
        ops.copy_tensor(padded[:, :self.columns], x)
        return padded

    def _project(self, ctx: ForwardContext | None, x: st.Tensor, out: st.Tensor, dtype: st.dtype) -> st.Tensor:
        return ops.project_packed(x, self.weight, out=out, n=self.n, k=self.k, dtype=dtype,
                                  arena=ctx.arena if ctx is not None else None)

    def forward(self, ctx: ForwardContext | None, x: st.Tensor, out: st.Tensor | None = None, *,
                dtype: st.dtype | None = None) -> st.Tensor:
        dtype = self.dtype if dtype is None else dtype
        arena = ctx.arena if ctx is not None else None
        x = self.prepare_input(x, arena=arena)
        m = x.shape[0]
        if out is not None and (out.shape != (m, self.rows) or out.dtype != dtype):
            raise ops.SnowLLMError(f"linear output must have shape {(m, self.rows)} and dtype {dtype}")
        dest = result_tensor(out if self.rows == self.n else None, x, m, self.n, dtype=dtype, arena=arena)
        result = self._project(ctx, x, dest, dtype)
        if self.rows == self.n:
            return result
        live = result[:, :self.rows]
        if out is None and not self.compact:
            return live
        # A one-row view looks contiguous even when padded. Keep the plan stable across batch sizes.
        out = result_tensor(out, x, m, self.rows, dtype=dtype, arena=arena)
        return ops.copy_tensor(out, live)
