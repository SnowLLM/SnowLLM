# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the HuggingFace transformers project

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import SnowLLMError
from ...ops.allocation import copy_into
from ..vision_layers import (
    RESIDENT_VISION,
    VisionBlock,
    check_vision_room,
    execute_vision,
    position_weights,
)

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFReader
    from ..vision_layers import TowerLinear, TowerWeights


def _cu(grids: Sequence[tuple[int, int]]) -> st.Tensor:
    values = [0]
    for h, w in grids:
        values.append(values[-1] + h * w)
    return snow.tensor(values, dtype=st.int32)


def _windows(grids: Sequence[tuple[int, int]]) -> st.Tensor:
    rows, start = [], 0
    for h, w in grids:
        indices = snow.arange(h * w).reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).flatten()
        rows.append(st.add(indices, start))
        start += h * w
    return snow.cat(rows)


class MiniCPMVision:
    def __init__(self, sd: Mapping[str, st.Tensor], cfg: dict, weights: TowerWeights = RESIDENT_VISION) -> None:
        self.streamed = weights is not RESIDENT_VISION
        self.config = cfg
        self.hidden = h = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.dim = h // self.heads
        self.eps = cfg["layer_norm_eps"]
        self.downsample_mode = cfg["downsample_mode"]
        self.insert_layer = cfg["insert_layer_id"]
        self.patch_size = cfg["patch_size"]
        self.out_hidden = cfg["out_hidden_size"]
        p = "model.vision_tower."

        def get(name: str, prefix: str = p) -> st.Tensor:
            return snow.to_device(sd[prefix + name], dtype=st.bfloat16)

        def linear(name: str) -> TowerLinear:
            return weights.linear(lambda: get(name + ".weight"), get(name + ".bias"))

        def attention(name: str) -> TowerLinear:
            return weights.linear(
                lambda: snow.cat([get(name + f".{proj}_proj.weight") for proj in ("q", "k", "v")]),
                snow.cat([get(name + f".{proj}_proj.bias") for proj in ("q", "k", "v")]))

        def norm(name: str) -> tuple[st.Tensor, st.Tensor]:
            return get(name + ".weight"), get(name + ".bias")

        self.patch = weights.linear(lambda: get("embeddings.patch_embedding.weight").reshape(h, -1),
                                       get("embeddings.patch_embedding.bias"))
        self.positions = weights.table(lambda: get("embeddings.position_embedding.weight"))
        self.post_norm = norm("post_layernorm")
        self.blocks: list[VisionBlock] = []
        for i in range(cfg["num_hidden_layers"]):
            b = f"encoder.layers.{i}."
            self.blocks.append(VisionBlock(
                norm1=norm(b + "layer_norm1"), norm2=norm(b + "layer_norm2"),
                qkv=attention(b + "self_attn"), proj=linear(b + "self_attn.out_proj"),
                fc1=linear(b + "mlp.fc1"), fc2=linear(b + "mlp.fc2")))
        self.window = None
        if p + "vit_merger.layer_norm1.weight" in sd:
            b = "vit_merger."
            self.window = VisionBlock(
                norm1=norm(b + "layer_norm1"), norm2=norm(b + "pre_norm"),
                qkv=attention(b + "self_attn"), proj=linear(b + "self_attn.out_proj"),
                fc1=linear(b + "linear_1"), fc2=linear(b + "linear_2"))
        mp = "model.merger.mlp.0."
        self.merger_norm = tuple(get("pre_norm." + s, mp) for s in ("weight", "bias"))
        self.merger = [weights.linear(lambda: get(name + ".weight", mp), get(name + ".bias", mp))
                       for name in ("linear_1", "linear_2")]

    @classmethod
    def from_gguf(cls, rd: GGUFReader, weights: TowerWeights = RESIDENT_VISION) -> MiniCPMVision:
        from ...checkpoint.gguf.minicpmv import vision_config, vision_names
        from ...checkpoint.reader import TensorMapping
        cfg = vision_config(rd.gguf)
        names = vision_names(rd.gguf)
        return cls(TensorMapping(names, lambda key: rd.tensor(names[key])), cfg, weights)

    def _grids(self, target_sizes: st.Tensor, mode: str) -> list[tuple[int, int]]:
        if mode not in ("4x", "16x"):
            raise SnowLLMError(f"unknown MiniCPM downsample_mode {mode!r}")
        if mode == "16x" and (self.window is None or self.insert_layer < 0):
            raise SnowLLMError("this MiniCPM projector has no 16x window merger; use 4x")
        target_sizes = target_sizes.cpu()
        if target_sizes.ndim != 2 or target_sizes.shape[1] != 2:
            raise SnowLLMError("MiniCPM target_sizes must be [crops,2]")
        grids = target_sizes.tolist()
        factor = 4 if mode == "16x" else 2
        if not grids or any(v <= 0 or int(v) != v or int(v) % factor for g in grids for v in g):
            raise SnowLLMError(f"MiniCPM patch grids must be positive multiples of {factor}")
        return [(int(h), int(w)) for h, w in grids]

    def workspace_bytes(self, target_sizes: st.Tensor, mode: str | None = None) -> int:
        mode = mode or self.downsample_mode
        grids = self._grids(target_sizes,mode)
        m = sum(y*x for y,x in grids)
        patches = snow.empty(m, self.patch.k, dtype=st.bfloat16, device="meta_cpu")
        arena = ops.Arena()
        with ops.dry_load():
            out = snow.empty(m//(16 if mode=='16x' else 4),self.out_hidden,
                              dtype=st.bfloat16,device='cuda')
            def walk() -> st.Tensor:
                arena.planner.begin(('vision',))
                arena.reset()
                try:return self._forward_gpu(arena,grids,mode,patches,out)
                finally:arena.end_plan()
            arena.plan(('vision',),m,walk,lifetimes='uses')
        return arena.planner.high + out.nbytes

    def forward(self, pixel_values: st.Tensor, target_sizes: st.Tensor,
                downsample_mode: str | None = None) -> st.Tensor:
        mode = downsample_mode or self.downsample_mode
        grids = self._grids(target_sizes, mode)
        m, p = sum(y * x for y, x in grids), self.patch_size
        if tuple(pixel_values.shape) != (1, 3, p, m * p):
            raise SnowLLMError("MiniCPM pixel_values do not match target_sizes")
        patches = snow.zeros(m, self.patch.k, dtype=st.bfloat16)
        patches[:, :3*p*p].view(m, 3, p, p).copy_(pixel_values.cpu().reshape(3, p, m, p)
                                                  .permute(2, 0, 1, 3))
        rows = m // (16 if mode == '16x' else 4)
        if self.streamed:
            check_vision_room(rows * self.out_hidden * 2)
        out = snow.empty(rows, self.out_hidden, dtype=st.bfloat16, device='cuda')
        arena = ops.Arena()
        return execute_vision(arena, ('vision',), m,
            lambda: self._forward_gpu(arena,grids,mode,patches,out), self.streamed)

    def _forward_gpu(self, arena: ops.Arena, grids: Sequence[tuple[int, int]],
                     mode: str, patches: st.Tensor, out: st.Tensor) -> st.Tensor:
        from .processing import nearest_position_ids

        def upload(t: st.Tensor) -> st.Tensor:
            return copy_into(arena.like(t), t)

        hidden = self.patch.forward(upload(patches))
        ids = nearest_position_ids(grids, math.isqrt(self.positions.shape[0]))
        ops.vision_pos_embed_add(hidden, position_weights(self.positions, arena), upload(ids))
        cu = upload(_cu(grids))
        buffers = dict(scratch=None, tile_map=ops.vision_attention_tile_map(cu, hidden.shape[0]))
        for i, block in enumerate(self.blocks):
            hidden = block.forward(hidden, cu, buffers, self.heads, self.dim, self.eps)
            if mode == "16x" and i == self.insert_layer:
                window = self.window
                assert window is not None
                reordered = ops.gather_rows(hidden, upload(_windows(grids)))
                reordered = window.attention(reordered, None, {"scratch": None}, self.heads, self.dim, self.eps)
                residual = arena.new(hidden.shape[0] // 4, self.hidden)
                ln = ops.vision_merge_norm(reordered, *window.norm2, eps=self.eps, mean=residual)
                ff = window.fc1.forward(ln, act=1)
                hidden = window.fc2.forward(ff, residual=residual)
                grids = [(y // 2, x // 2) for y, x in grids]
                cu = upload(_cu(grids))
                buffers["tile_map"] = ops.vision_attention_tile_map(cu, hidden.shape[0])
        ln = ops.vision_layernorm(hidden, *self.post_norm, eps=self.eps)
        merged_norm = ops.vision_merge_norm(ln, *self.merger_norm, eps=self.eps, indices=upload(_windows(grids)))
        merged = self.merger[0].forward(merged_norm, act=2)
        return self.merger[1].forward(merged, out=out)
