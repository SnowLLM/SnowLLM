# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch

from ...ops.metadata import index_copy
from ...ops.allocation import active_arena
from ...ops.inkling import capped_logits, float_projection, normalize_qkv, normalize_rows
from ...ops.mlp import geglu
from ...ops.moe import topk_scaled
from ...ops.norm import rmsnorm_f32_rows
from ...ops.rope import rope_cos_sin_half
from ...ops.gemma4 import post_norm_residual, route_bf16, routed_experts
from ...ops.gemma4_attention import attention
from .weights import linear_group


@dataclass(frozen=True)
class Gemma4Geometry:
    hidden: int
    vocab_size: int


def inverse_frequencies(cfg, rope_freqs):
    inverse = {}
    for local, dim in ((True, cfg["head_dim"]), (False, cfg["global_head_dim"])):
        kind = "sliding_attention" if local else "full_attention"
        theta = cfg["rope_parameters"][kind]["rope_theta"]
        exponents = torch.arange(0, dim, 2, device=rope_freqs.device, dtype=torch.float32) / -dim
        frequencies = theta ** exponents
        inverse[local] = frequencies if local else frequencies / rope_freqs
    return inverse


class Gemma4TextModel:
    def __init__(self, cfg, weights, mtp=None):
        self.mtp = mtp
        self.config, self.weights, self.layers = cfg, weights, weights.layers
        self.geo = Gemma4Geometry(cfg["hidden_size"], cfg["vocab_size"])
        self.eps = cfg["rms_norm_eps"]
        self.local = tuple(kind == "sliding_attention" for kind in cfg["layer_types"])
        self.heads = cfg["num_attention_heads"]
        self.topk = cfg["num_experts_per_tok"]
        self.scale = math.sqrt(self.geo.hidden)
        self.kv_geometry = {
            True: (cfg["num_key_value_heads"], cfg["head_dim"]),
            False: (cfg["num_global_key_value_heads"], cfg["global_head_dim"]),
        }
        self.inv_freqs = inverse_frequencies(cfg, weights.rope_freqs)

    def weight_tensors(self):
        yield from self.weights.weight_tensors()
        yield from self.inv_freqs.values()
        if self.mtp is not None:
            yield from self.mtp.weight_tensors()

    def _feed_forward(self, x, layer):
        if layer.router.dtype == torch.bfloat16:
            dense, router_input, inputs = normalize_qkv(
                (x, x, x), (layer.ffn_norm, layer.router_scale, layer.pre_expert_norm), self.eps)
            ids, coefficients = route_bf16(router_input, layer.router, layer.expert_scale, self.topk)
        else:
            dense = normalize_rows(x, self.eps, layer.ffn_norm)
            router_input = rmsnorm_f32_rows(x, layer.router_scale, self.eps)
            logits = float_projection(router_input, layer.router)
            ids, coefficients = topk_scaled(logits, layer.expert_scale, self.topk)
            inputs = normalize_rows(x, self.eps, layer.pre_expert_norm)
        if layer.up is None:
            gate, up = layer.gate.linear(dense).chunk(2, dim=1)
        else:
            gate, up = linear_group(dense, layer.gate, layer.up)
        shared = layer.down.linear(geglu(gate, up))
        routed = routed_experts(inputs, ids, coefficients, layer.expert_gate_up, layer.expert_down,
                                layer.expert_cache)
        post_norm_residual(x, shared, layer.post_dense_norm, self.eps,
                           routed, layer.post_expert_norm, layer.post_ffn_norm, layer.output_scale)

    def hidden(self, ids, pos, cache_for, embeds=None, embed_rows=None):
        x = self.weights.embed.lookup(ids, scale=self.scale)
        if embeds is not None:
            index_copy(x, 0, embed_rows, embeds)
        angles = {local: rope_cos_sin_half(pos, inverse) for local, inverse in self.inv_freqs.items()}
        arena = active_arena()
        frame = arena.frame if arena is not None else nullcontext
        for i, (layer, local) in enumerate(zip(self.layers, self.local)):
            cache, mapping, plan = cache_for(i, local)
            kv_heads, dim = self.kv_geometry[local]
            with frame():
                norm = normalize_rows(x, self.eps, layer.attn_norm)
                matrices = (layer.q, layer.k) if layer.v is None else (layer.q, layer.k, layer.v)
                projections = linear_group(norm, *matrices)
                q = projections[0].view(-1, self.heads, dim)
                k = projections[1].view(-1, kv_heads, dim)
                v = k if layer.v is None else projections[2].view_as(k)
                projected = attention(q, k, v, layer.q_norm, layer.k_norm, angles[local], mapping,
                                      cache, plan, self.eps, projection=layer.o)
                post_norm_residual(x, projected, layer.post_attn_norm, self.eps)
            with frame():
                self._feed_forward(x, layer)
        return x

    def normalize(self, x):
        return normalize_rows(x, self.eps, self.weights.norm)

    def logits(self, x):
        return self.logits_from_normalized(self.normalize(x))

    def logits_from_normalized(self, x):
        logits = self.weights.head.linear(x)
        return capped_logits(logits, self.geo.vocab_size, self.config["final_logit_softcapping"])
