# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the HuggingFace transformers project

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

from snowllm import tensor as st

from .. import ops, snow
from .._capi import SnowLLMError
from ..ops.allocation import active_arena, copy_into
from .geometry import pad_gemm_n
from .vision_layers import (
    RESIDENT_VISION,
    VisionBlock,
    check_vision_room,
    execute_vision,
    position_weights,
)

ROPE_THETA = 10000.0
LN_EPS = 1e-6


@dataclass(frozen=True)
class VisionGeometry:
    depth: int
    hidden: int
    num_heads: int
    intermediate: int
    spatial_merge: int
    out_hidden: int
    num_pos: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int

    @classmethod
    def from_config(cls, cfg: dict) -> "VisionGeometry":
        return cls(
            depth=cfg["depth"],
            hidden=cfg["hidden_size"],
            num_heads=cfg["num_heads"],
            intermediate=cfg["intermediate_size"],
            spatial_merge=cfg["spatial_merge_size"],
            out_hidden=cfg["out_hidden_size"],
            num_pos=cfg["num_position_embeddings"],
            in_channels=cfg["in_channels"],
            patch_size=cfg["patch_size"],
            temporal_patch_size=cfg["temporal_patch_size"],
        )

    @property
    def head_dim(self) -> int:
        return self.hidden // self.num_heads

    @property
    def patch_in(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    @property
    def intermediate_pad(self) -> int:
        return pad_gemm_n(self.intermediate)

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge ** 2

    @property
    def merge_in(self) -> int:
        return self.hidden * self.merge_unit

    @property
    def grid_side(self) -> int:
        return math.isqrt(self.num_pos)


def _seg_lengths(grid_thw: st.Tensor) -> list[int]:
    out: list[int] = []
    for t, h, w in grid_thw.tolist():
        out.extend([int(h) * int(w)] * int(t))
    return out


def _position_ids(grid_thw: st.Tensor, merge: int) -> st.Tensor:
    m = merge
    parts = []
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        hpos = snow.arange(h).unsqueeze(1).expand(h, w)
        wpos = snow.arange(w).unsqueeze(0).expand(h, w)
        bs = (h // m, m, w // m, m)
        hpos = hpos.reshape(bs).transpose(1, 2).flatten()
        wpos = wpos.reshape(bs).transpose(1, 2).flatten()
        parts.append(snow.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return snow.cat(parts, dim=0)


def _rope_cos_sin(grid_thw: st.Tensor, device: st.device | str,
                  g: VisionGeometry) -> tuple[st.Tensor, st.Tensor]:
    dim = g.head_dim // 2
    inv_freq = ops.base_inv_freq(ROPE_THETA, dim)
    pos = _position_ids(grid_thw, g.spatial_merge).to(st.float32)
    cos, sin = ops.vision_rope_table(pos, inv_freq)
    return snow.to_device(cos, device).contiguous(), snow.to_device(sin, device).contiguous()


def _bilinear_pos_inputs(grid_thw: st.Tensor, side: int,
                         m: int) -> tuple[st.Tensor, st.Tensor]:
    idx_parts: list[list[st.Tensor]] = [[] for _ in range(4)]
    w_parts: list[list[st.Tensor]] = [[] for _ in range(4)]
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        h_grid = st.linspace(0, side - 1, h)
        w_grid = st.linspace(0, side - 1, w)
        h_floor = h_grid.int()
        w_floor = w_grid.int()
        h_ceil = (h_floor + 1).clamp(max=side - 1)
        w_ceil = (w_floor + 1).clamp(max=side - 1)
        h_frac = h_grid - h_floor
        w_frac = w_grid - w_floor
        hfo = h_floor * side
        hco = h_ceil * side
        corners = [
            (hfo[:, None] + w_floor[None, :]).flatten(),
            (hfo[:, None] + w_ceil[None, :]).flatten(),
            (hco[:, None] + w_floor[None, :]).flatten(),
            (hco[:, None] + w_ceil[None, :]).flatten(),
        ]
        weights = [
            ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
            ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
            (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
            (h_frac[:, None] * w_frac[None, :]).flatten(),
        ]
        h_idx = snow.arange(h).view(h // m, m)
        w_idx = snow.arange(w).view(w // m, m)
        reorder = (h_idx[:, :, None, None] * w + w_idx[None, None, :, :]).transpose(1, 2).flatten()
        reorder = reorder.repeat(t)
        for i in range(4):
            idx_parts[i].append(corners[i][reorder])
            w_parts[i].append(weights[i][reorder])
    indices = snow.stack([snow.cat(p) for p in idx_parts]).to(st.int32)
    weights = snow.stack([snow.cat(p) for p in w_parts]).to(st.float32)
    return indices, weights


def _vision_grid(pixel_values: st.Tensor, grid_thw: st.Tensor, g: VisionGeometry) -> st.Tensor:
    if grid_thw.dim() != 2 or grid_thw.shape[1] != 3:
        raise SnowLLMError("vision grid_thw must be an [images,3] tensor")
    grid_thw = grid_thw.cpu()
    grids = grid_thw.tolist()
    if not grids or any(int(v) != v or v <= 0 for row in grids for v in row):
        raise SnowLLMError("vision grids must contain positive integer dimensions")
    if any(h % g.spatial_merge or w % g.spatial_merge for _, h, w in grids):
        raise SnowLLMError("vision spatial grids must be divisible by spatial_merge")
    if pixel_values.dim() != 2 or pixel_values.shape[1] != g.patch_in:
        raise SnowLLMError("vision pixel_values has the wrong patch shape")
    if sum(t * h * w for t, h, w in grids) != pixel_values.shape[0]:
        raise SnowLLMError("vision grid patch count does not match pixel_values")
    return grid_thw


def _boundaries(grid_thw: st.Tensor, device: st.device | str) -> st.Tensor:
    cu = [0]
    for length in _seg_lengths(grid_thw):
        cu.append(cu[-1] + length)
    return snow.tensor(cu, dtype=st.int32, device=device)


def prepare_vision_inputs(pixel_values: st.Tensor, grid_thw: st.Tensor, g: VisionGeometry, *,
                          admit: Callable[[int], None] | None = None) -> tuple[st.Tensor, st.Tensor, st.Tensor, st.Tensor, st.Tensor]:
    grid_thw = _vision_grid(pixel_values, grid_thw, g)
    if admit is not None:
        sizes = [pixel_values.shape[0] * g.head_dim * 4] * 2
        sizes.append((sum(t for t, _, _ in grid_thw.tolist()) + 1) * 4)
        if not pixel_values.is_cuda or pixel_values.dtype != st.bfloat16:
            sizes.append(pixel_values.numel() * 2)
        admit(sum((size + 511) // 512 * 512 for size in sizes))
    x = snow.to_device(pixel_values, dtype=st.bfloat16)

    cos, sin = _rope_cos_sin(grid_thw, "cuda", g)
    return x, grid_thw, cos, sin, _boundaries(grid_thw, x.device)


if TYPE_CHECKING:
    from ..checkpoint.vision_cache import StreamedTable
    from .vision_layers import TowerLinear, TowerWeights

    class Merger(TypedDict):
        norm_w: st.Tensor
        norm_b: st.Tensor
        fc1: TowerLinear
        fc2: TowerLinear


class VisionModel:
    def __init__(self, patch: TowerLinear, pos_embed: st.Tensor | StreamedTable, blocks: list[VisionBlock],
                 merger: Merger, geo: VisionGeometry, *, streamed: bool = False) -> None:
        self.geo = geo
        self.streamed = streamed
        self.patch, self.pos_embed = patch, pos_embed
        self.blocks, self.merger = blocks, merger
        self._cache: dict[str, st.Tensor] = {}

    def execute_plan(self, key: tuple, rows: int, walk: Callable[[], st.Tensor], *,
                     arena: ops.Arena | None = None, admit: bool = True, family: tuple | None = None,
                     probe: Callable[[], st.Tensor] | None = None) -> st.Tensor:
        key = (*key, rows)
        if getattr(self, 'streamed', False):
            return execute_vision(ops.Arena(), key, rows, walk, True,
                                  getattr(self, '_memory_admit', check_vision_room))
        if getattr(self, '_native_eager', False):
            capacity = self.__dict__.get('_eager_arena')
            if capacity is None:
                from ..ops.arena import CapacityArena
                capacity = self._eager_arena = CapacityArena()
            memory = getattr(self, '_memory_admit', None) if admit else None
            if arena is None:
                return capacity.execute(key, rows, walk, admit=memory, family=family, probe=probe)
            plan = capacity.prepare(key, rows, walk)
            assert plan is not None
            arena.planner.install(key, plan)
            return ops.Arena.execute(arena, key, rows, walk, admit=memory, lifetimes='references')
        plans = self.__dict__.setdefault('_plans', {})
        if arena is None:
            arena = ops.Arena()
        if key in plans:
            arena.planner.install(key, plans[key])
        result = arena.execute(key, rows, walk,
                               admit=getattr(self, '_memory_admit', None) if admit else None)
        if key not in plans:
            if len(plans) >= 16:
                plans.pop(next(iter(plans)))
            plans[key] = arena.planner.plans[key]
        return result

    def _buf(self, name: str, rows: int, cols: int,
             dtype: st.dtype = st.bfloat16) -> st.Tensor:
        arena = active_arena()
        if arena is not None:
            return arena.new(rows,cols,dtype=dtype,name='vision:'+name)
        n = rows * cols
        b = self._cache.get(name)
        if b is None or b.numel() < n or b.dtype != dtype:
            b = snow.empty(n, dtype=dtype, device="cuda")
            self._cache[name] = b
        return b[:n].view(rows, cols)

    def _byte_buf(self, name: str, nbytes: int) -> st.Tensor:
        arena = active_arena()
        if arena is not None:
            return arena.workspace(nbytes,'workspace:vision:'+name)
        b = self._cache.get(name)
        if b is None or b.numel() < nbytes:
            b = snow.empty(int(nbytes), dtype=st.uint8, device="cuda")
            self._cache[name] = b
        return b[:nbytes]

    @classmethod
    def from_hf_state(cls, sd: dict[str, st.Tensor], vision_config: dict,
                      prefix: str = "model.visual.", weights: TowerWeights = RESIDENT_VISION) -> "VisionModel":
        geo = VisionGeometry.from_config(vision_config)
        HIDDEN, PATCH_IN = geo.hidden, geo.patch_in

        def g(name: str) -> st.Tensor:
            return snow.to_device(sd[prefix + name], dtype=st.bfloat16)

        def linear(name: str) -> TowerLinear:
            return weights.linear(lambda: g(name + ".weight"), g(name + ".bias"))

        def norm(name: str) -> tuple[st.Tensor, st.Tensor]:
            return g(name + ".weight"), g(name + ".bias")

        patch = weights.linear(lambda: g("patch_embed.proj.weight").reshape(HIDDEN, PATCH_IN),
                                  g("patch_embed.proj.bias"), pad=False)
        pos_embed = weights.table(lambda: g("pos_embed.weight"))
        blocks = []
        for i in range(geo.depth):
            p = f"blocks.{i}."
            blocks.append(VisionBlock(
                norm1=norm(p + "norm1"), norm2=norm(p + "norm2"),
                qkv=linear(p + "attn.qkv"), proj=linear(p + "attn.proj"),
                fc1=linear(p + "mlp.linear_fc1"), fc2=linear(p + "mlp.linear_fc2")))

        mp = "merger."
        fc1, fc2 = linear(mp + "linear_fc1"), linear(mp + "linear_fc2")
        merger: Merger = {
            "norm_w": g(mp + "norm.weight"), "norm_b": g(mp + "norm.bias"),
            "fc1": fc1, "fc2": fc2,
        }
        return cls(patch, pos_embed, blocks, merger, geo, streamed=weights is not RESIDENT_VISION)

    def forward(self, pixel_values: st.Tensor, grid_thw: st.Tensor) -> st.Tensor:
        g = self.geo
        grid_thw = _vision_grid(pixel_values, grid_thw, g)
        M = pixel_values.shape[0]
        x = pixel_values if pixel_values.is_cuda else pixel_values.to(st.bfloat16).contiguous()
        cos, sin = _rope_cos_sin(grid_thw, "cpu", g)
        cu = _boundaries(grid_thw, "cpu")
        indices, weights = _bilinear_pos_inputs(grid_thw, g.grid_side, g.spatial_merge)
        if self.streamed:
            check_vision_room(M // g.merge_unit * g.out_hidden * 2)
        out = snow.empty(M // g.merge_unit, g.out_hidden, dtype=st.bfloat16, device="cuda")
        stage = x.device != out.device or x.dtype != out.dtype or not x.is_contiguous()
        return self.execute_plan(('vision', cu.numel(), stage), M,
            lambda: self._forward_gpu(x, indices, weights, cos, sin, cu, out, stage))

    def _forward_gpu(self, x: st.Tensor, indices: st.Tensor, weights: st.Tensor, cos: st.Tensor, sin: st.Tensor,
                     cu: st.Tensor, out: st.Tensor, stage: bool) -> st.Tensor:
        g = self.geo
        MERGE_IN, MERGE_UNIT = g.merge_in, g.merge_unit
        M = x.shape[0]
        arena = active_arena()
        assert arena is not None
        patches = copy_into(arena.like(x, st.bfloat16), x) if stage else x
        hidden = self.patch.forward(patches)
        with arena.frame():
            ids = copy_into(arena.like(indices), indices)
            coeff = copy_into(arena.like(weights), weights)
            ops.vision_pos_embed_add(hidden, position_weights(self.pos_embed, arena), ids, coeff)
        cos, sin, cu = (copy_into(arena.like(t), t) for t in (cos, sin, cu))
        buffers = dict(scratch=None, tile_map=ops.vision_attention_tile_map(cu,M))
        for blk in self.blocks:
            hidden = blk.forward(hidden, cu, buffers, g.num_heads, g.head_dim, LN_EPS, cos, sin)

        mg = self.merger
        mnorm = ops.vision_layernorm(hidden, mg["norm_w"], mg["norm_b"], eps=LN_EPS)
        merged_in = mnorm.reshape(M // MERGE_UNIT, MERGE_IN)
        h = mg["fc1"].forward(merged_in, act=2)
        return mg["fc2"].forward(h, out=out)
