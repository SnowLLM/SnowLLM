# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops
from ...errors import SnowLLMError
from ..gated_vision import GatedVisionTower, gated_projection
from ..image_processing import aligned_grid, padded_clip_patches, padded_rgb_bytes

if TYPE_CHECKING:
    from PIL.Image import Image
    from typing_extensions import Unpack

    from ...checkpoint.gguf.source import GGUFReader
    from ..gated_vision import ImageGrid, VisionOptions
    from ..vision_layers import TowerLinear


class Glm5NextVision(GatedVisionTower):
    model_type = 'glm5_next'
    merge = 2
    merge_key = 'spatial_merge_size'
    merger = 'mm.patch_merger'
    temporal_planes = 2
    qk_norm = True
    group_patches = True
    pixel_dtype = st.float32
    round_before_weight = True

    def __init__(self, rd: GGUFReader, **options: Unpack[VisionOptions]) -> None:
        g = rd.gguf
        if g.get('clip.projector_type') != 'glm5v':
            raise SnowLLMError(f"{g.path.name} does not match {self.model_type}")
        super().__init__(rd, **options)
        unit = (self.patch_size * self.merge) ** 2
        self.max_tokens = int(cast(int, g.need('clip.vision.image_max_pixels'))) // unit
        self.min_tokens = int(cast(int, g.need('clip.vision.image_min_pixels'))) // unit

    def load_projector(self, rd: GGUFReader, linear: Callable[[str], TowerLinear]) -> None:
        super().load_projector(rd, linear)
        self.proj = linear('mm.model.fc')
        self.norm = rd.tensor('mm.post_norm.weight'), rd.tensor('mm.post_norm.bias')
        self.gate, self.up, self.down = (linear('mm.' + k) for k in ('gate', 'up', 'down'))

    def project(self, a: ops.Arena, x: st.Tensor, offsets: list[int], grids: list[ImageGrid],
                cells: int) -> st.Tensor:
        y = self.merge_proj.forward(x.view(cells, -1), arena=a)
        z = self.proj.forward(y, arena=a)
        z = ops.vision_norm_gelu(z, self.norm, y, arena=a)
        return gated_projection(a, z, self.gate, self.up, self.down, self.limit)

    def image_grid(self, image: Image) -> tuple[int, int]:
        return aligned_grid(image, self.patch_size, self.merge, self.min_tokens, self.max_tokens)

    @property
    def min_pixels(self) -> int:
        return self.min_tokens * (self.patch_size * self.merge) ** 2

    def preprocessing_bytes(self, im: Image, w: int, rgb_bytes: int) -> int:
        width = w * self.patch_size
        output = 0 if self.workspace is not None else rgb_bytes * self.temporal_planes * self.pixel_dtype.itemsize
        return padded_rgb_bytes(im, width, rgb_bytes // (3 * width), self.min_pixels, output)

    def patches(self, image: Image, h: int, w: int, *, out: st.Tensor | None = None) -> st.Tensor:
        if (h, w) != self.image_grid(image):
            raise ValueError("GLM image processor and planned grid disagree")
        return padded_clip_patches(image, h, w, self.patch_size, self.merge, self.temporal_planes,
                                   self.min_pixels, out=out)
