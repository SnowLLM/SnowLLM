# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn, cast, overload

from snowllm import tensor as st

from ... import ops
from ...errors import SnowLLMError
from ...ops.allocation import copy_into
from ..gated_vision import GatedVisionBlock, GatedVisionTower
from ..vision_layers import VisionLinear
from . import image_processing

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from PIL import Image
    from transformers import PreTrainedTokenizerBase
    from typing_extensions import Unpack

    from ...checkpoint.gguf.source import GGUFReader
    from ..gated_vision import ImageGrid, VisionOptions, VisionTarget
    from ..vision_layers import TowerLinear
    from .layers import MoE
    from .v41 import DeepSeekV41ForCausalLM
    from .vq_moe import VQMoE


class _V41Vision(GatedVisionTower):
    down: TowerLinear
    start: st.Tensor
    newline: st.Tensor
    end: st.Tensor
    min_pixels: int
    model_type = 'deepseek_v41'
    merge = 3
    merge_key = 'downsample_ratio'
    merger = 'mm.0'
    temporal_planes = 1
    pixel_dtype = st.bfloat16
    round_before_weight = False
    token_count = staticmethod(image_processing.image_token_count)
    min_tokens = image_processing.image_token_count(1, 1)

    def project(self, a: ops.Arena, x: st.Tensor, offsets: Sequence[int], grids: list[ImageGrid],
                cells: int) -> st.Tensor:
        r, width = self.merge, self.hidden
        merged = a.new(cells, r * r * width)
        merged.zero_()
        at = 0
        for i, grid in enumerate(grids):
            h, w = grid.height, grid.width
            dst = merged[at:at + grid.cells].view(grid.rows, grid.cols, r, r, width)
            src = x[offsets[i]:offsets[i + 1]].view(h, w, width)
            for dy in range(min(h, r)):
                for dx in range(min(w, r)):
                    tile = src[dy::r, dx::r]
                    copy_into(dst[:tile.shape[0], :tile.shape[1], dy, dx], tile)
            at += grid.cells
        y = self.merge_proj.forward(merged, act=2, arena=a)
        return self.down.forward(y, arena=a)

    def write_image(self, out: st.Tensor, image: st.Tensor, gh: int, gw: int) -> None:
        lines = out[1:-1].view(gh, gw + 1, self.out_hidden)
        ops.copy_tensor(out[0], self.start)
        ops.copy_tensor(lines[:, :gw], image.view(gh, gw, -1))
        ops.copy_tensor(lines[:, gw], self.newline.expand(gh, -1))
        ops.copy_tensor(out[-1], self.end)

    def prepare_images(self, tokenizer: PreTrainedTokenizerBase, messages: list[dict],
                       images: list[Image.Image], marker: int | None, **kwargs: object
                       ) -> dict[str, st.Tensor | list[int]]:
        kwargs['vision_inputs'] = True
        return super().prepare_images(tokenizer, messages, images, marker, **kwargs)

    def image_grid(self, im: Image.Image) -> tuple[int, int]:
        return image_processing.image_grid(im.width, im.height, self.patch_size, self.merge,
                                          self.min_pixels, self.max_tokens)

    def preprocessing_bytes(self, im: Image.Image, w: int, rgb_bytes: int) -> int:
        # Pillow can hold a horizontal resize pass at source height before padding.
        target_width = w * self.patch_size
        converted = 0 if im.mode == 'RGB' else im.width * im.height * 4
        resize = converted + 4 * target_width * im.height + 2 * rgb_bytes * 4 // 3
        return max(resize, rgb_bytes * (1 + 1 + 4 + 2))

    def patches(self, im: Image.Image, h: int, w: int, *, out: st.Tensor | None = None) -> st.Tensor:
        return image_processing.patches(im, h, w, self.patch_size, workspace=self.workspace, out=out)


class DeepSeekV41Vision(_V41Vision):
    @classmethod
    def attach(cls, model: VisionTarget, rd: GGUFReader, **options: Unpack[VisionOptions]) -> None:
        super().attach(model, rd, **options)
        for i, layer in enumerate(cast("DeepSeekV41ForCausalLM", model).layers):
            cast("VQMoE", layer.moe).vision_bias = rd.tensor(f"blk.{i}.exp_probs_b_vl.bias", st.float32)

    def __init__(self, rd: GGUFReader, **options: Unpack[VisionOptions]) -> None:
        g = rd.gguf
        if g.get('{arch}.sidecar') != 'vision' or g.get('{arch}.variant') != 'v41_flash':
            raise SnowLLMError(f"{g.path.name} does not match {self.model_type}")
        super().__init__(rd, **options)
        self.max_tokens = int(cast(int, g.need('{arch}.vision.max_image_tokens')))
        self.min_pixels = int(cast(int, g.need('{arch}.vision.min_pixels')))

    @staticmethod
    def projection_names(stem: str) -> tuple[str, ...]:
        if stem.endswith('.ffn_gate_up'):
            return stem.removesuffix('_up'), stem.removesuffix('gate_up') + 'up'
        return (stem,)

    def load_block(self, rd: GGUFReader, linear: Callable[[str], TowerLinear], p: str) -> GatedVisionBlock:
        if self.streamed:
            gate, up = (linear(stem) for stem in self.projection_names(p + 'ffn_gate_up'))
        else:
            fused = rd.tensor(p + 'ffn_gate_up.weight')
            gate, up = (VisionLinear.pack(w, None) for w in fused.chunk(2))
            del fused
        return GatedVisionBlock(
            rd.tensor(p + 'attn_norm.weight'), linear(p + 'attn_qkv'), linear(p + 'attn_output'), (),
            rd.tensor(p + 'ffn_norm.weight'), gate, up, linear(p + 'ffn_down'),
        )

    def load_projector(self, rd: GGUFReader, linear: Callable[[str], TowerLinear]) -> None:
        self.out_hidden = int(cast(int, rd.gguf.need('{arch}.embedding_length')))
        self.post = rd.tensor('v.output_norm.weight')
        self.down = linear('mm.1')
        self.start, self.newline, self.end = (
            rd.tensor('v.image_' + k + '.weight') for k in ('start', 'newline', 'end')
        )


class DeepSeekV41ClipVision(_V41Vision):
    merge_key = 'projector.scale_factor'
    merger = 'mm.1'

    @classmethod
    @overload
    def attach(cls, model: VisionTarget, rd: GGUFReader, *, main: GGUFReader,
               **options: Unpack[VisionOptions]) -> None: ...

    @classmethod
    @overload
    def attach(cls, model: VisionTarget, rd: GGUFReader, **options: Unpack[VisionOptions]) -> NoReturn: ...

    @classmethod
    def attach(cls, model: VisionTarget, rd: GGUFReader, *, main: GGUFReader | None = None,
               **options: Unpack[VisionOptions]) -> None:
        if main is None:
            raise TypeError("DeepSeekV41ClipVision.attach requires the main checkpoint reader")
        super().attach(model, rd, **options)
        for i, layer in enumerate(cast("DeepSeekV41ForCausalLM", model).layers):
            bias = main.tensor(f"blk.{i}.exp_probs_b_vl.bias", st.float32)
            router = main.tensor(f"blk.{i}.ffn_gate_inp.weight")
            cast("MoE", layer.moe).vision_router = ops.moe_shuffle_router(router, bias)

    def __init__(self, rd: GGUFReader, **options: Unpack[VisionOptions]) -> None:
        g = rd.gguf
        if g.get("clip.projector_type") != "deepseek41v" or g.get("clip.vision.projection_dim") != 5120:
            raise SnowLLMError(f"{g.path.name} does not match the deepseek41 text model")
        super().__init__(rd, **options)
        # The deepseek41v converter omits the fixed per-image token limit.
        self.max_tokens = 1024
        self.min_pixels = int(cast(int, g.need('clip.vision.image_min_pixels')))

    def load_projector(self, rd: GGUFReader, linear: Callable[[str], TowerLinear]) -> None:
        super().load_projector(rd, linear)
        self.down = linear('mm.2')
        self.start, self.newline, self.end = (rd.tensor(name) for name in
            ('v.token_embd.img_start', 'v.image_newline', 'v.token_embd.img_end'))
