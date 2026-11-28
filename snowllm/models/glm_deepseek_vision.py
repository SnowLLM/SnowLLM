# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch

from .. import ops
from ..capacity import release_host, reserve_host
from ..errors import SnowLLMError
from ..ops.allocation import copy_into
from ..ops.mlp import swiglu
from ..ops.norm import rmsnorm_rows
from ..ops.operation import operator
from .vision_layers import VisionLinear


@dataclass
class Block:
    attn_norm: torch.Tensor
    qkv: VisionLinear
    proj: VisionLinear
    qk_norm: tuple
    ffn_norm: torch.Tensor
    gate: VisionLinear
    up: VisionLinear
    down: VisionLinear

    def forward(self, a, x, cos, sin, cu, eps, limit):
        rows, width = x.shape
        with a.frame():
            norm = a.like(x)
            rmsnorm_rows(x, self.attn_norm, norm, eps, round_before_weight=bool(self.qk_norm))
            qkv = a.new(rows, self.qkv.n)
            self.qkv.forward(norm, qkv, None)
            for part, gamma in zip(qkv.split(width, dim=1), self.qk_norm):
                dense = a.dense(part).view(-1, 64)
                rmsnorm_rows(dense, gamma, dense, eps, round_before_weight=True)
                copy_into(part, dense.view(rows, width))
            attn = a.like(x)
            ops.vision_attention(qkv, cos, sin, cu, attn, width // 64, 64)
            self.proj.forward(attn, norm, None)
            add_residual(x, norm)
        with a.frame():
            norm = a.like(x)
            rmsnorm_rows(x, self.ffn_norm, norm, eps, round_before_weight=bool(self.qk_norm))
            gated_projection(a, norm, self.gate, self.up, self.down, limit, norm)
            add_residual(x, norm)


@operator
def add_residual(x, branch):
    torch.add(x, branch, out=x)


def gated_projection(a, x, gate, up, down, limit, out):
    g = a.new(x.shape[0], gate.n)
    u = a.like(g)
    gate.forward(x, g, None)
    up.forward(x, u, None)
    swiglu(g, u, g, limit=limit, round_silu=True)
    down.forward(g, out, None)


@operator
def norm_gelu(x, norm, intermediate, work, stat):
    if work.device.type != 'meta':
        work.copy_(x)
        torch.mean(work, dim=1, keepdim=True, out=stat)
        work.sub_(stat)
        torch.linalg.vector_norm(work, dim=1, keepdim=True, out=stat)
        stat.square_().div_(x.shape[-1]).add_(1e-5).rsqrt_()
        work.mul_(stat)
        torch.addcmul(norm[1], work, norm[0], out=work)
        intermediate.copy_(work)
        torch.ops.aten.gelu.out(intermediate, out=x)


class VisionTower:
    def __init__(self, rd, model_type, *, max_images=4, budgets=None):
        g = rd.gguf
        self.glm = model_type == 'glm5_next'
        self.max_images = max_images
        self._budgets = {} if budgets is None else budgets
        if self.glm:
            valid = g.get('clip.projector_type') == 'glm5v'
        else:
            valid = g.get('{arch}.sidecar') == 'vision' and g.get('{arch}.variant') == 'v41_flash'
        if not valid:
            raise SnowLLMError(f"{g.path.name} does not match {model_type}")
        h = int(g.need('{arch}.vision.embedding_length'))
        heads = int(g.need('{arch}.vision.attention.head_count'))
        self.patch_size = int(g.need('{arch}.vision.patch_size'))
        self.merge = int(
            g.need('{arch}.vision.' + ('spatial_merge_size' if self.glm else 'downsample_ratio'))
        )
        if (h, heads, self.patch_size, self.merge) != (1024, 16, 14, 2 if self.glm else 3):
            raise SnowLLMError("unsupported vision geometry")
        from ..ops.vision import SUPPORTED_HEAD_DIMS

        if 64 not in SUPPORTED_HEAD_DIMS:
            raise SnowLLMError("the loaded native library lacks 64-wide vision attention")
        self.hidden = h
        self.out_hidden = int(
            g.need('clip.vision.projection_dim' if self.glm else '{arch}.embedding_length')
        )
        self.eps = float(g.get('clip.vision.attention.layer_norm_epsilon', 1.0e-6))
        self.limit = float(g.get('clip.vision.swiglu_clamp', 0.0))
        self.theta = float(g.get('{arch}.vision.rope.freq_base', 10000.0))

        def linear(stem, weight=None):
            bias = rd.tensor(stem + '.bias') if stem + '.bias' in g else None
            return VisionLinear.pack(rd.tensor(stem + '.weight') if weight is None else weight, bias)

        patch = rd.tensor('v.patch_embd.weight')
        if self.glm:
            patch = torch.stack((patch, rd.tensor('v.patch_embd.weight.1')), dim=2)
        self.patch = linear('v.patch_embd', patch.flatten(1))
        self.blocks = []
        for i in range(int(g.need('{arch}.vision.block_count'))):
            p = f'v.blk.{i}.'
            if self.glm:
                gate, up = linear(p + 'ffn_gate'), linear(p + 'ffn_up')
                norms = tuple(rd.tensor(p + 'attn_' + v + '_norm.weight') for v in ('q', 'k'))
            else:
                fused = rd.tensor(p + 'ffn_gate_up.weight')
                gate, up = (VisionLinear.pack(w, None) for w in fused.chunk(2))
                del fused
                norms = ()
            self.blocks.append(
                Block(
                    rd.tensor(p + ('ln1' if self.glm else 'attn_norm') + '.weight'),
                    linear(p + 'attn_qkv'),
                    linear(p + ('attn_out' if self.glm else 'attn_output')),
                    norms,
                    rd.tensor(p + ('ln2' if self.glm else 'ffn_norm') + '.weight'),
                    gate,
                    up,
                    linear(p + 'ffn_down'),
                )
            )
        self.post = rd.tensor('v.post_ln.weight' if self.glm else 'v.output_norm.weight')
        merger = 'mm.patch_merger' if self.glm else 'mm.0'
        weight = rd.tensor(merger + '.weight').reshape(self.out_hidden, h, self.merge, self.merge)
        self.merge_proj = linear(merger, weight.permute(0, 2, 3, 1).reshape(self.out_hidden, -1))
        if self.glm:
            unit = (self.patch_size * self.merge) ** 2
            self.max_tokens = int(g.need('clip.vision.image_max_pixels')) // unit
            self.min_tokens = int(g.need('clip.vision.image_min_pixels')) // unit
            try:
                from transformers.models.glm5_next.image_processing_pil_glm5_next import (
                    Glm5NextImageProcessorPil,
                )
            except ImportError as exc:
                raise SnowLLMError(
                    "GLM image input requires transformers with Glm5NextImageProcessorPil"
                ) from exc
            self.processor = Glm5NextImageProcessorPil(
                min_image_tokens=self.min_tokens, max_image_tokens=self.max_tokens
            )
            self.proj = linear('mm.model.fc')
            self.norm = rd.tensor('mm.post_norm.weight'), rd.tensor('mm.post_norm.bias')
            self.gate, self.up, self.down = (linear('mm.' + k) for k in ('gate', 'up', 'down'))
        else:
            self.down = linear('mm.1')
            self.start, self.newline, self.end = (
                rd.tensor('v.image_' + k + '.weight') for k in ('start', 'newline', 'end')
            )
            self.max_tokens = int(g.need('{arch}.vision.max_image_tokens'))
            self.min_pixels = int(g.need('{arch}.vision.min_pixels'))

    def request_bytes(self, context, slots):
        tokens = min(context - 1, self.max_tokens)
        if not self.max_images or tokens < (self.min_tokens if self.glm else 4):
            return 0
        # In V4.1 the widest one-row grid maximizes patches for a given token
        # budget, including the start, newline and end tokens.
        columns = tokens if self.glm else tokens - 3
        key = (tokens, context, slots)
        if key not in self._budgets:
            h, w = self.merge, columns * self.merge
            inputs = torch.empty(
                (h * w, self.patch_size**2 * (6 if self.glm else 3)),
                device='meta',
                dtype=torch.float32 if self.glm else torch.bfloat16,
            )
            out = inputs.new_empty((tokens, self.out_hidden), dtype=torch.bfloat16)
            arena_bytes = self.encode(inputs, h, w, out, estimate=True)
            output_bytes = min(context - 1, self.max_images * self.max_tokens) * self.out_hidden * 2
            self._budgets[key] = arena_bytes + slots * output_bytes
        return self._budgets[key]

    @torch.inference_mode()
    def encode(self, patches, h, w, out, *, estimate=False):
        from .vision_layers import check_vision_room

        r, width = self.merge, self.hidden
        gh, gw = -(-h // r), -(-w // r)
        device = 'meta' if estimate else 'cpu'
        row, col = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij'
        )
        coords = torch.stack((row, col), dim=-1)
        if self.glm:
            coords = coords.reshape(gh, r, gw, r, 2).transpose(1, 2)
        inv = self.theta ** (-torch.arange(0, 32, 2, device=device).float() / 32)
        angle = (coords.reshape(-1, 2, 1) * inv).reshape(h * w, 32).repeat(1, 2)
        cos, sin = angle.cos(), angle.sin()
        del angle, coords, row, col
        offsets = torch.tensor([0, h * w], dtype=torch.int32, device=device)
        a = ops.Arena()

        def upload(t):
            return copy_into(a.like(t), t)

        def walk():
            x = a.new(h * w, width)
            with a.frame():
                px = a.new(h * w, self.patch.k)
                px.zero_()
                ops.copy_tensor(px[:, : patches.shape[1]], upload(patches))
                self.patch.forward(px, x, None)
            c, s, cu = upload(cos), upload(sin), upload(offsets)
            for block in self.blocks:
                block.forward(a, x, c, s, cu, self.eps, self.limit)
            rmsnorm_rows(x, self.post, x, self.eps, round_before_weight=self.glm)
            if self.glm:
                merged = x.view(gh * gw, -1)
            else:
                padded = a.new(gh * r, gw * r, width)
                padded.zero_()
                copy_into(padded[:h, :w], x.view(h, w, width))
                merged = a.dense(padded.view(gh, r, gw, r, width).transpose(1, 2)).view(gh * gw, -1)
            y = a.new(gh * gw, self.out_hidden)
            self.merge_proj.forward(merged, y, None, act=0 if self.glm else 2)
            if self.glm:
                z = a.like(y)
                self.proj.forward(y, z, None)
                with a.frame():
                    work = a.like(z, torch.float32)
                    stat = a.new(z.shape[0], 1, dtype=torch.float32)
                    norm_gelu(z, self.norm, y, work, stat)
                gated_projection(a, z, self.gate, self.up, self.down, self.limit, out)
            else:
                features = a.like(y)
                self.down.forward(y, features, None)
                lines = out[1:-1].view(gh, gw + 1, self.out_hidden)
                ops.copy_tensor(out[0], self.start)
                ops.copy_tensor(lines[:, :gw], features.view(gh, gw, -1))
                ops.copy_tensor(lines[:, gw], self.newline.expand(gh, -1))
                ops.copy_tensor(out[-1], self.end)

        if estimate:
            a.plan(('vision',), h * w, walk, lifetimes='uses')
            return a.planner.high
        a.execute(('vision',), h * w, walk, admit=check_vision_room)


def prepare(model, tokenizer, messages, images, **kwargs):
    from .vision_layers import check_vision_room
    from .deepseek_v4.image_processing import image_grid, patches

    v = model.visual
    if v.glm:
        from transformers.models.glm5_next.image_processing_pil_glm5_next import smart_resize

        processor = v.processor
        grids = []
        for image in images:
            height, width = smart_resize(
                height=image.height,
                width=image.width,
                num_frames=2,
                temporal_factor=2,
                factor=v.patch_size * v.merge,
                min_pixels=processor.min_image_tokens,
                max_pixels=processor.max_image_tokens,
            )
            grids.append((height // v.patch_size, width // v.patch_size))
    else:
        grids = [
            image_grid(im.width, im.height, v.patch_size, v.merge, v.min_pixels, v.max_tokens)
            for im in images
        ]
        kwargs['vision_inputs'] = True
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, add_generation_prompt=True, **kwargs
    )['input_ids']
    marker = model.image_token_id
    if marker is None or ids.count(marker) != len(images):
        raise ValueError("expected one image placeholder per supplied image")
    sizes = []
    for h, w in grids:
        gh, gw = -(-h // v.merge), -(-w // v.merge)
        sizes.append(gh * gw if v.glm else gh * (gw + 1) + 2)
    total = sum(sizes)
    if len(ids) - len(images) + total >= tokenizer.model_max_length:
        raise ValueError("the text and image tokens fill the model context")
    prompt, indices = [], []
    counts = iter(sizes)
    for token in ids:
        if token == marker:
            count = next(counts)
            indices.extend(range(len(prompt), len(prompt) + count))
            prompt.extend([token] * count)
        else:
            prompt.append(token)
    check_vision_room(total * v.out_hidden * 2)
    embeds = v.post.new_empty(total, v.out_hidden)
    offset = 0

    for im, (h, w), count in zip(images, grids, sizes):
        rows = h * w
        rgb_bytes = rows * v.patch_size**2 * 3
        if v.glm:
            source_pixels = im.width * im.height
            alpha = 'A' in im.getbands() or im.info.get('transparency') is not None
            # PIL RGB(A) rasters and the packed RGB bytes used to construct the NumPy input.
            convert = source_pixels * ((3 if alpha else 1) * 4 + 2 * 3)
            resize = source_pixels * (3 + 4) + 4 * (w * v.patch_size) * im.height + rgb_bytes * 4
            # Patchification and concatenation can hold both float32 temporal planes twice.
            preprocessing = max(convert, resize, source_pixels * 3 + rgb_bytes * (1 + 2 * 2 * 4))
            patch_bytes = rgb_bytes * 2 * 4
        else:
            # Pillow can hold a horizontal resize pass at source height before padding.
            target_width = w * v.patch_size
            converted = 0 if im.mode == 'RGB' else im.width * im.height * 4
            resize = converted + 4 * target_width * im.height + 2 * h * v.patch_size * target_width * 4
            preprocessing = max(resize, rgb_bytes * (1 + 1 + 4 + 2))
            patch_bytes = rgb_bytes * 2
        # The two-axis int64 coordinates coexist with FP32 angles, cosine and sine.
        rope_bytes = (h + w) * 8 + rows * (2 * 8 + 3 * 64 * 4) + 16 * 4 + 2 * 4
        host_bytes = max(preprocessing, patch_bytes + rope_bytes)
        try:
            reserve_host(host_bytes)
        except SnowLLMError as exc:
            raise ValueError(str(exc)) from exc
        try:
            if v.glm:
                enc = processor(images=im, return_tensors='np')
                if enc.image_grid_thw.tolist() != [[1, h, w]]:
                    raise ValueError("GLM image processor and planned grid disagree")
                pixels = torch.from_numpy(enc.pixel_values)
                del enc
            else:
                pixels = patches(im, h, w, v.patch_size)
            v.encode(pixels, h, w, embeds[offset : offset + count])
            del pixels
        finally:
            release_host(host_bytes)
        offset += count
    return dict(prompt=prompt, embeds=embeds, embed_rows=indices)
