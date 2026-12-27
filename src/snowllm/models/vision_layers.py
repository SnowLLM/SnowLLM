# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, TypeVar, cast

from snowllm import tensor as st

from .. import ops, snow
from ..ops.allocation import active_arena, result_tensor, scratch_buffer
from .geometry import pad_gemm_n
from .projection import pack_bf16

_R = TypeVar("_R")

if TYPE_CHECKING:
    from ..checkpoint.vision_cache import StreamedLinear, StreamedTable, _TowerWeights


class VisionLinear(NamedTuple):
    weight: st.Tensor
    bias: st.Tensor | None
    n: int
    k: int

    @classmethod
    def pack(cls, weight: st.Tensor, bias: st.Tensor | None, *, pad: bool = True) -> VisionLinear:
        rows, columns = weight.shape
        shape = (pad_gemm_n(rows), pad_gemm_n(columns)) if pad else (rows, columns)
        packed, n, k, _ = pack_bf16(weight, shape=shape)
        if n != rows and bias is not None:
            padded = snow.zeros(n, dtype=st.bfloat16, device=bias.device)
            padded[:rows].copy_(bias)
            bias = padded
        return cls(packed, bias, n, k)

    def forward(self, x: st.Tensor, out: st.Tensor | None = None, scratch: st.Tensor | None = None, act: int = 0,
                residual: st.Tensor | None = None, *, arena: ops.Arena | None = None) -> st.Tensor:
        out = result_tensor(out, x, x.shape[0], self.n, arena=arena)
        need = ops.vision_gemm_workspace_bytes(x.shape[0], self.n, self.k) if scratch is None else 0
        with scratch_buffer(scratch, need, x.device, arena) as ws:
            ops.vision_gemm_bias_act(x, self.weight, ws, out, self.bias, residual,
                                     x.shape[0], self.n, self.k, act)
        return out


@dataclass
class VisionBlock:
    norm1: tuple[st.Tensor, st.Tensor]
    norm2: tuple[st.Tensor, st.Tensor]
    qkv: TowerLinear
    proj: TowerLinear
    fc1: TowerLinear
    fc2: TowerLinear
    activation: int = 1

    def attention(self, x: st.Tensor, cu: st.Tensor | None, buffers: Mapping[str, st.Tensor | None], heads: int,
                  dim: int, eps: float, cos: st.Tensor | None = None, sin: st.Tensor | None = None) -> st.Tensor:
        m = x.shape[0]
        ln = qkv = attn = None
        if active_arena() is None:
            buffers = cast(Mapping[str, st.Tensor], buffers)
            ln, qkv, attn = (buffers[name][:m] for name in ("norm", "qkv", "attention"))
        scratch = buffers["scratch"]
        ln = ops.vision_layernorm(x, *self.norm1, eps=eps, out=ln)
        qkv = self.qkv.forward(ln, out=qkv, scratch=scratch)
        attn = ops.vision_attention(qkv, cos, sin, cu, num_heads=heads, head_dim=dim,
                                    tile_map=buffers.get("tile_map"), out=attn)
        return self.proj.forward(attn, out=x, scratch=scratch, residual=x)

    def forward(self, x: st.Tensor, cu: st.Tensor | None, buffers: Mapping[str, st.Tensor | None], heads: int,
                dim: int, eps: float, cos: st.Tensor | None = None, sin: st.Tensor | None = None) -> st.Tensor:
        x = self.attention(x, cu, buffers, heads, dim, eps, cos, sin)
        ln = ff = None
        if active_arena() is None:
            buffers = cast(Mapping[str, st.Tensor], buffers)
            m = x.shape[0]
            ln = buffers["norm"][:m]
            ff = buffers["ff"].view(-1)[:m*self.fc1.n].view(m,self.fc1.n)
        scratch = buffers["scratch"]
        ln = ops.vision_layernorm(x, *self.norm2, eps=eps, out=ln)
        ff = self.fc1.forward(ln, out=ff, scratch=scratch, act=self.activation)
        return self.fc2.forward(ff, out=x, scratch=scratch, residual=x)


def check_vision_room(required: int) -> None:
    from .. import capacity, host_alloc
    from .._platform import device_memory_snapshot, release_device_cache

    def available() -> int:
        if host_alloc.enabled():
            return host_alloc.memory_info()[0]
        memory = device_memory_snapshot()
        return memory.allowance(capacity.budget.gpu_limit(memory.total))

    room = available()
    if required > room:
        release_device_cache()
        room = available()
        if required > room:
            raise ValueError(f"image encoding needs {required} bytes, with {max(0, room)} available")


class ResidentVisionWeights:
    @staticmethod
    def linear(read: Callable[[], st.Tensor], bias: st.Tensor | None, *, pad: bool = True) -> VisionLinear:
        return VisionLinear.pack(read(), bias, pad=pad)

    @staticmethod
    def table(read: Callable[[], st.Tensor]) -> st.Tensor:
        return read()


if TYPE_CHECKING:
    TowerLinear = VisionLinear | StreamedLinear
    TowerWeights = ResidentVisionWeights | _TowerWeights


RESIDENT_VISION = ResidentVisionWeights()


def position_weights(table: st.Tensor | StreamedTable, arena: ops.Arena | None) -> st.Tensor:
    return table if isinstance(table, st.Tensor) else table.materialize(arena)


def execute_vision(arena: ops.Arena, key: tuple, rows: int, walk: Callable[[], _R], streamed: bool,
                   admit: Callable[[int], None] | None = check_vision_room) -> _R:
    if not streamed:
        return arena.execute(key, rows, walk, admit=admit)
    from .._platform import release_device_cache
    from ..checkpoint.reader import FileReader
    try:
        with FileReader(1, 1 << 20, 2) as arena.vision_reader:
            return arena.execute(key, rows, walk, admit=admit)
    finally:
        arena.release()
        release_device_cache()
