# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from .... import ops, snow
from .... import tensor as st
from ....checkpoint.reader import cast_weight
from ...vision import VisionGeometry, VisionModel, prepare_vision_inputs
from ...vision_layers import RESIDENT_VISION, VisionBlock, check_vision_room

if TYPE_CHECKING:
    from ....checkpoint.loader import WeightSource
    from ...vision_layers import TowerLinear, TowerWeights


class Qwen2Vision(VisionModel):
    def __init__(self, source: WeightSource, config: dict, weights: TowerWeights = RESIDENT_VISION) -> None:
        self.streamed = weights is not RESIDENT_VISION
        hidden = config["embed_dim"]
        self.geo = VisionGeometry(
            config["depth"],
            hidden,
            config["num_heads"],
            int(hidden * config["mlp_ratio"]),
            config["spatial_merge_size"],
            config["hidden_size"],
            0,
            config["in_channels"],
            config["patch_size"],
            config["temporal_patch_size"],
        )
        self._cache = {}

        def read(name: str) -> st.Tensor:
            return cast_weight(source.read_dequant("visual." + name), st.bfloat16)

        def linear(name: str) -> TowerLinear:
            return weights.linear(lambda: read(name + ".weight"), read(name + ".bias"))

        def norm(name: str) -> tuple[st.Tensor, st.Tensor]:
            return read(name + ".weight"), read(name + ".bias")

        self.patch = weights.linear(lambda: read("patch_embed.proj.weight").reshape(hidden, -1),
                                    snow.zeros(hidden, dtype=st.bfloat16, device="cuda"))
        self.blocks = []
        for i in range(config["depth"]):
            prefix = f"blocks.{i}."
            self.blocks.append(
                VisionBlock(
                    norm(prefix + "norm1"),
                    norm(prefix + "norm2"),
                    linear(prefix + "attn.qkv"),
                    linear(prefix + "attn.proj"),
                    linear(prefix + "mlp.fc1"),
                    linear(prefix + "mlp.fc2"),
                    activation=3,
                )
            )
        self.norm = norm("merger.ln_q")
        self.first, self.second = linear("merger.mlp.0"), linear("merger.mlp.2")

    def forward(self, pixel_values: st.Tensor, grid_thw: st.Tensor) -> st.Tensor:
        g = self.geo
        cache = getattr(self, "_native_graph_cache", None)
        admit = cache.admit if cache else (check_vision_room if self.streamed else None)
        pixels, _, cos, sin, cu = prepare_vision_inputs(
            pixel_values, grid_thw, g, admit=admit
        )
        rows = pixels.shape[0]
        if admit is not None:
            admit((rows // g.merge_unit * g.out_hidden * 2 + 511) // 512 * 512)
        out = snow.empty(
            rows // g.merge_unit, g.out_hidden, dtype=st.bfloat16, device="cuda"
        )
        values = (pixels, cos, sin, cu)
        if cache is not None and not self.streamed:
            return cache.native(self.execute_prepared, values, out)
        return self.execute_prepared(*values, out)

    def execute_prepared(self, pixels: st.Tensor, cos: st.Tensor, sin: st.Tensor, cu: st.Tensor,
                         out: st.Tensor, *, arena: ops.Arena | None = None, admit: bool = True) -> st.Tensor:
        g = self.geo
        rows = pixels.shape[0]

        def execute(pixels: st.Tensor = pixels, cos: st.Tensor = cos,
                    sin: st.Tensor = sin, out: st.Tensor = out) -> st.Tensor:
            rows = pixels.shape[0]
            patch = self._buf("patch", rows, self.patch.k)
            patch.zero_()
            patch[:, : g.patch_in].copy_(pixels)
            hidden = self._buf("hidden", rows, g.hidden)
            self.patch.forward(patch, hidden, None)
            buffers = {"scratch": None, "tile_map": ops.vision_attention_tile_map(cu,rows)}
            for block in self.blocks:
                block.forward(
                    hidden,
                    cu,
                    buffers,
                    g.num_heads,
                    g.head_dim,
                    1e-6,
                    cos,
                    sin,
                )
            merged = self._buf("merge_norm", rows, g.hidden)
            ops.vision_layernorm(hidden, *self.norm, merged, 1e-6)
            intermediate = self._buf("merge_hidden", rows // g.merge_unit, self.first.n)
            self.first.forward(merged.view(-1, g.merge_in), intermediate, None, act=2)
            self.second.forward(intermediate, out, None)
            return out

        def probe() -> st.Tensor:
            capacity = (rows + 511) // 512 * 512
            def metadata(x: st.Tensor, shape: tuple[int, ...]) -> st.Tensor:
                return snow.empty(shape, dtype=x.dtype, device=x.device)
            return execute(
                metadata(pixels, (capacity, pixels.shape[1])),
                metadata(cos, (capacity, cos.shape[1])),
                metadata(sin, (capacity, sin.shape[1])),
                metadata(out, (capacity // g.merge_unit, g.out_hidden)),
            )

        return self.execute_plan(
            ("qwen2_vision", cu.numel()), rows, execute, arena=arena, admit=admit,
            family=("qwen2_vision", cu.numel()),
            probe=probe,
        )
