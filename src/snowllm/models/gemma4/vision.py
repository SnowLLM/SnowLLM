# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING, Literal, cast, overload

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import ABI_VERSION, check, lib
from ...errors import SnowLLMError
from ...ops._common import _p, _stream
from ...ops.allocation import add_into, copy_into, result_tensor
from ...ops.mlp import geglu
from ...ops.norm import rmsnorm_rows
from ...ops.operation import operator
from ..gated_vision import GatedVisionTower
from ..image_processing import pooled_grid
from ..vision_layers import RESIDENT_VISION, execute_vision, position_weights

if TYPE_CHECKING:
    from PIL import Image
    from transformers import PreTrainedTokenizerBase

    from ...checkpoint.gguf.source import GGUFReader
    from ...engine.request import Request
    from ..vision_layers import TowerLinear, TowerWeights


def image_lookahead(spans: Sequence[tuple[Request, int, int]]) -> list[int]:
    future = []
    for request, lo, hi in spans:
        base = len(future)
        future.extend([0] * (hi - lo))
        for start, end in request.whole_image_ranges:
            if end <= lo or start >= hi:
                continue
            if start < lo or end > hi:
                raise ValueError("Gemma image tokens must be in one prefill chunk")
            future[base + start - lo:base + end - lo] = range(end - start - 1, -1, -1)
    return future


def axial_order(weights: st.Tensor) -> st.Tensor:
    # Pair x/y half-heads with the common rotate_half implementation before packing.
    return weights.reshape(-1, 2, 2, 18, *weights.shape[1:]).transpose(1, 2).reshape(weights.shape)


@operator
def vision_attention(qkv: st.Tensor, cos: st.Tensor, sin: st.Tensor, out: st.Tensor | None = None,
                     *, arena: ops.Arena | None = None) -> st.Tensor:
    out = result_tensor(out, qkv, qkv.shape[0], qkv.shape[1] // 3, arena=arena)
    if not out.is_meta:
        check(lib.snowllm_gemma4_vision_attention(
            _p(qkv), _p(cos), _p(sin), _p(out), out.shape[0], _stream()), "gemma4_vision_attention")
    return out


@operator
def pool(x: st.Tensor, h: int, w: int, pooled: st.Tensor | None = None,
         work: st.Tensor | None = None, bias: st.Tensor | None = None,
         scale: st.Tensor | None = None, *, arena: ops.Arena | None = None) -> st.Tensor:
    pooled = result_tensor(pooled, x, h * w // 9, x.shape[-1], arena=arena)
    work = result_tensor(work, pooled, dtype=st.float32, arena=arena)
    if not pooled.is_meta:
        gh, gw = h // 3, w // 3
        st.mean(x.view(gh, 3, gw, 3, -1), dim=(1, 3), dtype=st.float32,
                   out=work.view(gh, gw, -1))
        pooled.copy_(work)
        work.copy_(pooled).mul_(sqrt(x.shape[-1])).sub_(bias).mul_(scale)
        pooled.copy_(work)
    return pooled


@dataclass
class GemmaVisionBlock:
    attn_norm: st.Tensor
    qkv: TowerLinear
    head_norms: tuple[st.Tensor, st.Tensor, None]
    proj: TowerLinear
    post_attn: st.Tensor
    ffn_norm: st.Tensor
    gate: TowerLinear
    up: TowerLinear
    down: TowerLinear
    post_ffn: st.Tensor

    def forward(self, a: ops.Arena, x: st.Tensor, cos: st.Tensor, sin: st.Tensor, eps: float) -> st.Tensor:
        rows, width = x.shape
        with a.frame():
            norm = rmsnorm_rows(x, self.attn_norm, eps=eps, arena=a)
            qkv = self.qkv.forward(norm, arena=a)
            for part, gamma in zip(qkv.split(width, dim=1), self.head_norms):
                with a.frame():
                    heads = a.dense(part).view(-1, 72)
                    rmsnorm_rows(heads, gamma, out=heads, eps=eps)
                    copy_into(part, heads.view(rows, width))
            attended = vision_attention(qkv, cos, sin, arena=a)
            norm = self.proj.forward(attended, out=norm, arena=a)
            norm = rmsnorm_rows(norm, self.post_attn, out=norm, eps=eps)
            add_into(x, x, norm)
        with a.frame():
            norm = rmsnorm_rows(x, self.ffn_norm, eps=eps, arena=a)
            gate = self.gate.forward(norm, arena=a)
            up = self.up.forward(norm, arena=a)
            norm = self.down.forward(geglu(gate, up), out=norm, arena=a)
            norm = rmsnorm_rows(norm, self.post_ffn, out=norm, eps=eps)
            add_into(x, x, norm)
        return x


class Gemma4Vision(GatedVisionTower):
    whole_image_prefill = True
    temporal_planes = 1
    merge = 3
    min_tokens, max_tokens = 1, 280
    rope_dim = 72
    theta = 100.0
    pixel_dtype = st.bfloat16

    def __init__(self, rd: GGUFReader, weights: TowerWeights, max_images: int,
                 budgets: dict[tuple[int, int, int], int]) -> None:
        g = rd.gguf
        if not hasattr(lib, "snowllm_gemma4_vision_attention") or (
                ABI_VERSION < 101 and not hasattr(lib, "snowllm_gemma4_image_prefill_oproj")):
            raise SnowLLMError("the loaded native library lacks Gemma 4 image attention")
        self.max_images, self._budgets = max_images, budgets
        self.streamed = weights is not RESIDENT_VISION
        self.hidden = int(cast(int, g.need("clip.vision.embedding_length")))
        self.out_hidden = int(cast(int, g.need("clip.vision.projection_dim")))
        self.patch_size = int(cast(int, g.need("clip.vision.patch_size")))
        n_layers = int(cast(int, g.need("clip.vision.block_count")))
        if (self.hidden, self.out_hidden, self.patch_size, n_layers, g.need("clip.vision.attention.head_count")) != (
                1152, 2816, 16, 27, 16):
            raise SnowLLMError("unsupported Gemma 4 vision dimensions")
        self.eps = float(cast(float, g.need("clip.vision.attention.layer_norm_epsilon")))
        self.patch = weights.linear(lambda: rd.tensor("v.patch_embd.weight").permute(0, 2, 3, 1).flatten(1), None)
        # With a 280-token budget the longest patch axis is 840, including panoramas.
        self.pos = weights.table(lambda: rd.tensor("v.position_embd.weight")[:, :self.max_tokens*self.merge].contiguous())

        def layer(i: int) -> GemmaVisionBlock:
            prefix = f"v.blk.{i}."
            def read(name: str) -> st.Tensor:
                return rd.tensor(prefix + name + ".weight")
            def linear(name: str) -> TowerLinear:
                return weights.linear(lambda: read(name), None)
            qkv = weights.linear(lambda: snow.cat((axial_order(read("attn_q")), axial_order(read("attn_k")),
                                                    read("attn_v"))), None)
            head_norms = (axial_order(read("attn_q_norm")), axial_order(read("attn_k_norm")), None)
            return GemmaVisionBlock(read("ln1"), qkv, head_norms, linear("attn_out"), read("attn_post_norm"),
                                    read("ln2"), linear("ffn_gate"), linear("ffn_up"), linear("ffn_down"),
                                    read("ffn_post_norm"))
        self.blocks = [layer(i) for i in range(n_layers)]
        self.bias, self.scale = (rd.tensor("v.std_" + name, st.float32) for name in ("bias", "scale"))
        self.projector = weights.linear(lambda: rd.tensor("mm.input_projection.weight"), None)

    def image_delimiters(self, tokenizer: PreTrainedTokenizerBase) -> tuple[tuple[int, ...], tuple[int, ...]]:
        start = cast(int, tokenizer.convert_tokens_to_ids("<|image>"))
        end = cast(int, tokenizer.convert_tokens_to_ids("<image|>"))
        return (start,), (end,)

    def image_grid(self, image: Image.Image) -> tuple[int, int]:
        return pooled_grid(image, self.patch_size, self.merge, self.max_tokens)

    def preprocessing_bytes(self, image: Image.Image, w: int, rgb_bytes: int) -> int:
        # RGB conversion, the bicubic horizontal pass, and the output rasters coexist during resizing.
        resize = image.width * image.height * 4 + w * self.patch_size * image.height * 4 + rgb_bytes * 2
        return max(resize, rgb_bytes * (1 + 4 + 4 + 2))

    def patches(self, image: Image.Image, h: int, w: int, *, out: st.Tensor | None = None) -> st.Tensor:
        import numpy as np
        from PIL import Image
        p = self.patch_size
        rgb = image.convert("RGB").resize((w*p, h*p), resample=Image.Resampling.BICUBIC)
        pixels = st.from_numpy(np.array(rgb))
        del rgb
        if out is not None:
            if self.workspace is None:
                raise ValueError("preallocated image patches require a vision workspace")
            return self.workspace.normalize(pixels.view(h, p, w, p, 3), out, channels_first=False)
        px = pixels.to(st.float32).div_(255).sub_(0.5)
        st.mul(px, 2, out=px)
        del pixels
        return px.view(h, p, w, p, 3).transpose(1, 2).reshape(h*w, -1).to(self.pixel_dtype)

    def encode_images(self, images: Sequence[tuple[st.Tensor, int, int, st.Tensor]],
                      *, estimate: bool = False) -> int | None:
        if estimate:
            return max((self.encode(*image, estimate=True) for image in images), default=0)
        for patches, h, w, out in images:
            self.encode(patches, h, w, out)

    @overload
    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor, *, estimate: Literal[True]) -> int: ...

    @overload
    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor,
               *, estimate: Literal[False] = False) -> st.Tensor: ...

    @overload
    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor, *, estimate: bool) -> st.Tensor | int: ...

    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor,
               *, estimate: bool = False) -> st.Tensor | int:
        a = ops.Arena()
        rows = h * w
        workspace = None if estimate else self.workspace
        if workspace is not None:
            coords, tables = workspace.rope(self, h, w, xy=True)
        else:
            device = 'meta_cpu' if estimate else 'cpu'
            y, x = st.meshgrid(snow.arange(h, device=device), snow.arange(w, device=device), indexing="ij")
            coords = snow.stack((x.flatten(), y.flatten()), dim=1)
            inv = ops.direct_inv_freq(self.theta, self.rope_dim // 2, device=device)
            tables = ops.vision_rope_table(coords, inv)

        def walk() -> st.Tensor:
            px = copy_into(a.like(patches), patches)
            x = self.patch.forward(px)
            with a.frame():
                pos = position_weights(self.pos, a)
                indices = copy_into(a.new(2, rows, dtype=st.int64), coords.T)
                emb_x = ops.gather_rows(pos[0], indices[0])
                emb_y = ops.gather_rows(pos[1], indices[1])
                add_into(emb_x, emb_x, emb_y)
                add_into(x, x, emb_x)
            cos, sin = (copy_into(a.like(t), t) for t in tables)
            for block in self.blocks:
                x = block.forward(a, x, cos, sin, self.eps)
            pooled = pool(x, h, w, bias=self.bias, scale=self.scale, arena=a)
            pooled = rmsnorm_rows(pooled, None, out=pooled, eps=self.eps)
            return self.projector.forward(pooled, out=out)

        if estimate:
            a.plan(("gemma4_vision",), rows, walk, lifetimes="uses")
            return a.planner.high
        if workspace is not None:
            return workspace.execute(a, ("gemma4_vision",), rows, walk)
        return execute_vision(a, ("gemma4_vision",), rows, walk, self.streamed)
