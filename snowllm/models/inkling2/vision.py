# SPDX-License-Identifier: Apache-2.0
import math

import torch

from ... import ops
from ...errors import SnowLLMError
from ...ops.allocation import copy_into
from ..vision_layers import VisionBlock, VisionLinear


class InklingVision:
    def __init__(self, rd, cfg):
        g = rd.gguf
        self.hidden = h = cfg["hidden_size"]
        self.heads = heads = cfg["num_heads"]
        self.patch_size = cfg["patch_size"]
        self.merge = cfg["spatial_merge_size"]
        self.side = math.isqrt(cfg["num_position_embeddings"])
        self.out_hidden = cfg["out_hidden_size"]
        self.eps = g.need("clip.vision.attention.layer_norm_epsilon")
        if (g.get("clip.vision.projector_type") != "inkling2v"
                or (h, heads, self.patch_size, self.merge, self.out_hidden) != (1024, 16, 20, 2, 2304)
                or g["v.patch_embd.weight"].shape != (h, 3, self.patch_size, self.patch_size)
                or g["v.position_embd.weight"].shape != (self.side**2, h)
                or g["mm.1.weight"].shape[1] != self.merge**2 * h
                or g["mm.2.weight"].shape != (self.out_hidden, g["mm.1.weight"].shape[0])):
            raise SnowLLMError("Inkling-2-Mini requires its matching inkling2v projector")
        from ...ops.vision import SUPPORTED_HEAD_DIMS, SUPPORTED_LN_HIDDEN
        if h // heads not in SUPPORTED_HEAD_DIMS or h not in SUPPORTED_LN_HIDDEN:
            raise SnowLLMError("Inkling vision requires SnowLLM-Kernels with 64-wide vision heads and 1024-wide LayerNorm")

        def norm(key):
            return rd.tensor(key + ".weight"), rd.tensor(key + ".bias")

        def linear(key, scale=None):
            weight, bias = norm(key)
            if scale is not None:
                weight = (weight.float() * scale[:, None]).bfloat16()
                bias = (bias.float() * scale).bfloat16()
            return VisionLinear.pack(weight, bias)

        self.cls = (rd.tensor("v.class_embd", torch.float32)
                    + rd.tensor("v.class_position_embd.weight", torch.float32)).bfloat16()
        self.positions = rd.tensor("v.position_embd.weight")
        self.patch = VisionLinear.pack(rd.tensor("v.patch_embd.weight").flatten(1), None)
        self.pre_norm = norm("v.pre_ln")
        self.blocks = []
        for i in range(cfg["depth"]):
            prefix = f"v.blk.{i}."
            weights, biases = [], []
            for proj in ("q", "k", "v"):
                w, b = norm(prefix + "attn_" + proj)
                if proj != "v":
                    # The shared rotary kernel pairs head halves; Inkling pairs adjacent channels.
                    w = w.reshape(heads, -1, 2, h).transpose(1, 2).reshape(h, h)
                    b = b.reshape(heads, -1, 2).transpose(1, 2).reshape(h)
                weights.append(w)
                biases.append(b)
            self.blocks.append(VisionBlock(
                norm(prefix + "ln1"), norm(prefix + "ln2"),
                VisionLinear.pack(torch.cat(weights), torch.cat(biases)),
                linear(prefix + "attn_out", rd.tensor(prefix + "ls1.weight", torch.float32)),
                linear(prefix + "ffn_up"),
                linear(prefix + "ffn_down", rd.tensor(prefix + "ls2.weight", torch.float32)),
                activation=2))
        self.fc1 = VisionLinear.pack(rd.tensor("mm.1.weight"), None)
        self.fc2 = VisionLinear.pack(rd.tensor("mm.2.weight"), None)

    @staticmethod
    def check_room(required):
        from ... import capacity, host_alloc
        from ..._platform import device_memory_snapshot, release_device_cache

        def available():
            if host_alloc.enabled():
                return host_alloc.memory_info()[0]
            memory = device_memory_snapshot()
            return memory.allowance(capacity.budget.gpu_limit(memory.total))

        room = available()
        if required > room:
            release_device_cache()
            room = available()
            if required > room:
                raise ValueError(f"Inkling image encoding needs {required} bytes, with {max(0, room)} available")

    def allocate_output(self, rows):
        self.check_room(rows * self.out_hidden * self.positions.element_size())
        return self.positions.new_empty((rows, self.out_hidden))

    @torch.inference_mode()
    def forward(self, patches, rows, cols, out):
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids

        grid = torch.tensor([[1, rows * self.merge, cols * self.merge]])
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid, self.side, mode="bilinear", align_corners=False, spatial_merge_size=self.merge)
        positions = get_vision_position_ids(grid, self.merge) + 1
        dim = self.hidden // self.heads
        inv = 10000 ** (-torch.arange(0, dim // 2, 2).float() / (dim // 2))
        angles = (positions.flip(-1).unsqueeze(-1) * inv).flatten(1).repeat(1, 2)
        angles = torch.nn.functional.pad(angles, (0, 0, 1, 0))
        arena = ops.Arena()
        n = patches.size(0)

        def upload(t):
            return copy_into(arena.new(*t.shape, dtype=t.dtype), t)

        # Prepare host metadata once for both the shape walk and the execution.
        cos, sin = angles.cos(), angles.sin()
        corners, fractions = indices.T.int().contiguous(), weights.T.contiguous()
        cu = torch.tensor([0, n + 1], dtype=torch.int32)

        def encode():
            pixels = arena.new(n, self.patch.k)
            pixels.zero_()
            copy_into(pixels[:, :patches.size(1)], patches)
            inp = arena.new(n + 1, self.hidden)
            copy_into(inp[0], self.cls)
            self.patch.forward(pixels, inp[1:], None)
            ops.vision_pos_embed_add(inp[1:], self.positions, upload(corners), upload(fractions))
            hidden = arena.like(inp)
            ops.vision_layernorm(inp, *self.pre_norm, hidden, self.eps)
            offsets, c, s = upload(cu), upload(cos), upload(sin)
            for block in self.blocks:
                block.forward(hidden, offsets, {"scratch": None}, self.heads, dim, self.eps, c, s)
            merged = hidden[1:].view(rows * cols, -1)
            ff = arena.new(rows * cols, self.fc1.n)
            self.fc1.forward(merged, ff, None, act=2)
            self.fc2.forward(ff, out, None)

        arena.execute(("inkling_vision",), n + 1, encode, admit=self.check_room)
