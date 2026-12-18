# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from math import sqrt

import torch

from ... import ops
from ..._capi import check, lib
from ...errors import SnowLLMError
from ...ops._common import _p, _stream
from ...ops.allocation import add_into, copy_into
from ...ops.mlp import geglu
from ...ops.norm import rmsnorm_rows
from ...ops.operation import operator
from ..gated_vision import GatedVisionTower
from ..vision_layers import RESIDENT_VISION, VisionLinear, execute_vision, position_weights


def image_lookahead(spans):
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


def axial_order(weights):
    # Pair x/y half-heads with the common rotate_half implementation before packing.
    return weights.reshape(-1, 2, 2, 18, *weights.shape[1:]).transpose(1, 2).reshape(weights.shape)


@operator
def vision_attention(qkv, cos, sin, out):
    if not out.is_meta:
        check(lib.snowllm_gemma4_vision_attention(
            _p(qkv), _p(cos), _p(sin), _p(out), out.shape[0], _stream()), "gemma4_vision_attention")


@operator
def pool(x, h, w, pooled, work, bias, scale):
    if not pooled.is_meta:
        gh, gw = h // 3, w // 3
        torch.mean(x.view(gh, 3, gw, 3, -1), dim=(1, 3), dtype=torch.float32,
                   out=work.view(gh, gw, -1))
        pooled.copy_(work)
        work.copy_(pooled).mul_(sqrt(x.shape[-1])).sub_(bias).mul_(scale)
        pooled.copy_(work)


@dataclass
class GemmaVisionBlock:
    attn_norm: torch.Tensor
    qkv: VisionLinear
    head_norms: tuple
    proj: VisionLinear
    post_attn: torch.Tensor
    ffn_norm: torch.Tensor
    gate: VisionLinear
    up: VisionLinear
    down: VisionLinear
    post_ffn: torch.Tensor

    def forward(self, a, x, cos, sin, eps):
        rows, width = x.shape
        with a.frame():
            norm = a.like(x)
            rmsnorm_rows(x, self.attn_norm, norm, eps)
            qkv = a.new(rows, 3 * width)
            self.qkv.forward(norm, qkv, None)
            for part, gamma in zip(qkv.split(width, dim=1), self.head_norms):
                with a.frame():
                    heads = a.dense(part).view(-1, 72)
                    rmsnorm_rows(heads, gamma, heads, eps)
                    copy_into(part, heads.view(rows, width))
            attended = a.like(x)
            vision_attention(qkv, cos, sin, attended)
            self.proj.forward(attended, norm, None)
            rmsnorm_rows(norm, self.post_attn, norm, eps)
            add_into(x, x, norm)
        with a.frame():
            norm = a.like(x)
            rmsnorm_rows(x, self.ffn_norm, norm, eps)
            gate = a.new(rows, self.gate.n)
            up = a.like(gate)
            self.gate.forward(norm, gate, None)
            self.up.forward(norm, up, None)
            self.down.forward(geglu(gate, up), norm, None)
            rmsnorm_rows(norm, self.post_ffn, norm, eps)
            add_into(x, x, norm)


class Gemma4Vision(GatedVisionTower):
    whole_image_prefill = True
    temporal_planes = 1
    merge = 3
    min_tokens, max_tokens = 1, 280
    rope_dim = 72
    theta = 100.0
    pixel_dtype = torch.bfloat16

    def __init__(self, rd, weights, max_images, budgets):
        g = rd.gguf
        if not hasattr(lib, "snowllm_gemma4_vision_attention") or not hasattr(lib, "snowllm_gemma4_image_prefill_oproj"):
            raise SnowLLMError("the loaded native library lacks Gemma 4 image attention")
        self.max_images, self._budgets = max_images, budgets
        self.streamed = weights is not RESIDENT_VISION
        self.hidden = int(g.need("clip.vision.embedding_length"))
        self.out_hidden = int(g.need("clip.vision.projection_dim"))
        self.patch_size = int(g.need("clip.vision.patch_size"))
        n_layers = int(g.need("clip.vision.block_count"))
        if (self.hidden, self.out_hidden, self.patch_size, n_layers, g.need("clip.vision.attention.head_count")) != (
                1152, 2816, 16, 27, 16):
            raise SnowLLMError("unsupported Gemma 4 vision dimensions")
        self.eps = float(g.need("clip.vision.attention.layer_norm_epsilon"))
        self.patch = weights.linear(lambda: rd.tensor("v.patch_embd.weight").permute(0, 2, 3, 1).flatten(1), None)
        # With a 280-token budget the longest patch axis is 840, including panoramas.
        self.pos = weights.table(lambda: rd.tensor("v.position_embd.weight")[:, :self.max_tokens*self.merge].contiguous())

        def layer(i):
            prefix = f"v.blk.{i}."
            def read(name):
                return rd.tensor(prefix + name + ".weight")
            def linear(name):
                return weights.linear(lambda: read(name), None)
            qkv = weights.linear(lambda: torch.cat((axial_order(read("attn_q")), axial_order(read("attn_k")),
                                                    read("attn_v"))), None)
            head_norms = (axial_order(read("attn_q_norm")), axial_order(read("attn_k_norm")), None)
            return GemmaVisionBlock(read("ln1"), qkv, head_norms, linear("attn_out"), read("attn_post_norm"),
                                    read("ln2"), linear("ffn_gate"), linear("ffn_up"), linear("ffn_down"),
                                    read("ffn_post_norm"))
        self.blocks = [layer(i) for i in range(n_layers)]
        self.bias, self.scale = (rd.tensor("v.std_" + name, torch.float32) for name in ("bias", "scale"))
        self.projector = weights.linear(lambda: rd.tensor("mm.input_projection.weight"), None)

    @staticmethod
    def token_count(gh, gw):
        return gh * gw

    def image_delimiters(self, tokenizer):
        return (tokenizer.convert_tokens_to_ids("<|image>"),), (tokenizer.convert_tokens_to_ids("<image|>"),)

    def image_grid(self, image):
        from transformers.models.gemma4.image_processing_pil_gemma4 import get_aspect_ratio_preserving_size
        h, w = get_aspect_ratio_preserving_size(image.height, image.width, self.patch_size,
                                                 self.max_tokens * self.merge**2, self.merge)
        return h // self.patch_size, w // self.patch_size

    def preprocessing_bytes(self, image, w, rgb_bytes):
        # RGB conversion, the bicubic horizontal pass, and the output rasters coexist during resizing.
        resize = image.width * image.height * 4 + w * self.patch_size * image.height * 4 + rgb_bytes * 2
        return max(resize, rgb_bytes * (1 + 4 + 4 + 2))

    def patches(self, image, h, w, *, out=None):
        from PIL import Image
        import numpy as np
        p = self.patch_size
        rgb = image.convert("RGB").resize((w*p, h*p), resample=Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(rgb))
        del rgb
        if out is not None:
            return self.workspace.normalize(pixels.view(h, p, w, p, 3), out, channels_first=False)
        px = pixels.float().div_(255).sub_(0.5).mul_(2)
        del pixels
        return px.view(h, p, w, p, 3).transpose(1, 2).reshape(h*w, -1).to(self.pixel_dtype)

    def encode_images(self, images):
        for patches, h, w, out in images:
            self.encode(patches, h, w, out)

    @torch.inference_mode()
    def encode(self, patches, h, w, out, *, estimate=False):
        a = ops.Arena()
        rows = h * w
        workspace = None if estimate else self.workspace
        if workspace is not None:
            coords, tables = workspace.rope(self, h, w, xy=True)
        else:
            device = 'meta' if estimate else 'cpu'
            y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
            coords = torch.stack((x.flatten(), y.flatten()), dim=1)
            inv = 100.0 ** (-torch.arange(0, self.rope_dim // 2, 2, device=device).float() / (self.rope_dim // 2))
            tables = ops.vision_rope_table(coords, inv)

        def walk():
            x = a.new(rows, self.hidden)
            with a.frame():
                px = copy_into(a.like(patches), patches)
                self.patch.forward(px, x, None)
                pos = position_weights(self.pos, a)
                indices = copy_into(a.new(2, rows, dtype=torch.int64), coords.T)
                emb_x = ops.gather_rows(pos[0], indices[0])
                emb_y = ops.gather_rows(pos[1], indices[1])
                add_into(emb_x, emb_x, emb_y)
                add_into(x, x, emb_x)
            cos, sin = (copy_into(a.like(t), t) for t in tables)
            for block in self.blocks:
                block.forward(a, x, cos, sin, self.eps)
            cells = rows // self.merge**2
            pooled = a.new(cells, self.hidden)
            with a.frame():
                work = a.like(pooled, torch.float32)
                pool(x, h, w, pooled, work, self.bias, self.scale)
            rmsnorm_rows(pooled, None, pooled, self.eps)
            self.projector.forward(pooled, out, None)

        if estimate:
            a.plan(("gemma4_vision",), rows, walk, lifetimes="uses")
            return a.planner.high
        if workspace is not None:
            return workspace.execute(a, ("gemma4_vision",), rows, walk)
        return execute_vision(a, ("gemma4_vision",), rows, walk, self.streamed)
