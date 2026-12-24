# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from ... import ops
from ..._capi import GEO_MINICPM5_MOE, SnowLLMError, build_geometry
from ...checkpoint.gguf.source import KQUANT_ID, pack_routed_expert, routed_formats, routed_staging_bytes
from ...ops.inkling import sigmoid_gate
from .. import placement
from ..embedding import VocabEmbedding
from ..geometry import ModelGeometry
from ..lfm2.layers import DenseMLP, Layer, Lfm2MoeForCausalLM, Projection
from ..projection import pack_kquant
from ..qwen3_5.layers import FullAttention, FusedMoE, LMHead


class Attention(FullAttention):
    def __init__(self, q, k, v, gate, output, geo):
        nn.Module.__init__(self)
        self.q, self.k, self.v = q, k, v
        self.gate, self.output, self.geo = gate, output, geo
        self.attn_scale = geo.head_size ** -0.5
        self.kv = self.kv_scale = None

    def shuf(self, ctx, proj, row0=0):
        return 0, 0, 0

    def forward(self, ctx, x, out):
        g, a, rows = self.geo, ctx.arena, ctx.M
        with a.frame():
            q, k, v = (a.new(rows, width) for width in (g.q_dim, g.kv_dim, g.kv_dim))
            self.q(ctx, x, q)
            self.k(ctx, x, k)
            self.v(ctx, x, v)
            q = q.view(rows, g.num_heads, g.head_size)
            k = k.view(rows, g.num_kv_heads, g.head_size)
            ops.rope_apply(q, k, ctx.cos, ctx.sin)
            slots = ctx.batch.slot_mapping
            if ctx.kv_int8:
                ops.reshape_and_cache_int8(k, v, *self.kv, *self.kv_scale, slots,
                                           g.kv_dim, g.kv_dim, ctx.block_size)
            else:
                ops.reshape_and_cache(k, v, *self.kv, slots, g.kv_dim, g.kv_dim, ctx.block_size)
            values = a.new(rows, g.num_heads, g.head_size)
            pools = self.kv + (self.kv_scale if ctx.kv_int8 else ())
            self._attend(ctx, q, pools, values, None)
            gate = a.new(rows, g.q_dim)
            self.gate(ctx, x, gate)
            self.output(ctx, sigmoid_gate(values.view(rows, g.q_dim), gate), out)


class MiniCPM5MoEForCausalLM(Lfm2MoeForCausalLM):
    thinking_required = False


def validate_config(cfg):
    ops.select_geometry(GEO_MINICPM5_MOE)
    g = build_geometry()
    expected = dict(hidden_size=g.hidden, vocab_size=g.vocab_size, head_dim=g.head_size,
                    num_attention_heads=g.num_heads, num_key_value_heads=g.num_kv_heads,
                    n_routed_experts=g.moe_num_experts, num_experts_per_tok=g.moe_topk,
                    n_shared_experts=1, first_k_dense_replace=1, use_gated_attention=True,
                    intermediate_size=8192, moe_intermediate_size=g.moe_inter)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise SnowLLMError(f"MiniCPM5 expects {key}={value}, got {cfg.get(key)!r}")
    if abs(cfg["routed_scaling_factor"] - 3.66) > 1e-6:
        raise SnowLLMError("unsupported MiniCPM5 router scale")


def _format(rd, name):
    fmt = KQUANT_ID.get(rd.gguf[name].quant.name)
    if fmt not in (4, 6, 8):
        raise SnowLLMError(f"{name}: unsupported MiniCPM5 weight format {rd.gguf[name].quant.name}")
    return fmt


def _experts(rd, prefix, suffix, count, device_map, i, group):
    gate, up, down = [prefix + f"ffn_{op}_{suffix}.weight" for op in ("gate", "up", "down")]
    if suffix == "exps":
        gf, df = routed_formats(rd, gate, up, down)
    else:
        gf, df = ("kquant", _format(rd, gate)), ("kquant", _format(rd, down))
        if _format(rd, up) != gf[1]:
            raise SnowLLMError(f"{prefix}gate and up expert weights must share a format")
    with placement.place(device_map, group + ".gate_up", i):
        gu = pack_routed_expert(gf, rd.transient(gate, up), count)
    with placement.place(device_map, group + ".down", i):
        dw = pack_routed_expert(df, rd.transient(down), count, down=True)
    return gu, dw


def load_gguf_weights(rd, cfg, want, device_map=None, mtp=False):
    want = tuple(want)
    if want != tuple(range(cfg["num_hidden_layers"])):
        raise SnowLLMError("MiniCPM5 serving requires all target layers")
    geo = ModelGeometry(cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
                        cfg["head_dim"], cfg["vocab_size"], len(want), True, 0, 0, 0, 0, 0,
                        cfg["n_routed_experts"], cfg["moe_intermediate_size"], cfg["num_experts_per_tok"],
                        cfg["intermediate_size"])

    def projection(name):
        n, k = rd.gguf[name].shape
        return Projection(n, k, quant=pack_kquant(rd.raw(name), _format(rd, name), n, k))

    embed_name = "token_embd.weight"
    if rd.gguf[embed_name].quant.name == "Q4_K":
        embed = VocabEmbedding(rd.raw(embed_name).view(geo.vocab_size, -1), 4)
    else:
        embed = VocabEmbedding(rd.tensor(embed_name))
    with placement.place(device_map, "head"):
        head = LMHead(ops.lm_head_kquant_shuffle_weight(rd.raw("output.weight"), _format(rd, "output.weight")))
    rd.reserve_transient(routed_staging_bytes(rd, (i for i in want if i >= cfg["first_k_dense_replace"])))
    layers = []
    for i in want:
        p = f"blk.{i}."
        with placement.place(device_map, "dense", i):
            attn = Attention(*(projection(p + "attn_" + op + ".weight")
                               for op in ("q", "k", "v", "gate", "output")), geo)
            if i < cfg["first_k_dense_replace"]:
                mlp = DenseMLP(*(projection(p + "ffn_" + op + ".weight") for op in ("gate", "up", "down")))
        if i >= cfg["first_k_dense_replace"]:
            router_name = p + "ffn_gate_inp.weight"
            if not rd.gguf.is_bf16_exact(router_name):
                raise SnowLLMError(f"{router_name} requires an FP32 router backend")
            router = ops.moe_shuffle_router(rd.tensor(router_name, torch.bfloat16),
                                            rd.tensor(p + "exp_probs_b.bias", torch.float32))
            gu, dw = _experts(rd, p, "exps", geo.moe_num_experts, device_map, i, "experts")
            sg, sd = _experts(rd, p, "shexp", 1, device_map, i, "shared")
            mlp = FusedMoE(router, gu, dw, shared_gate_up_w=sg, shared_down_w=sd)
            mlp.bind_disk(i)
        layers.append(Layer(attn, mlp, rd.tensor(p + "attn_norm.weight"), rd.tensor(p + "ffn_norm.weight")))
    rd.drop_transient()
    model = MiniCPM5MoEForCausalLM(dict(cfg, norm_eps=cfg["rms_norm_eps"]), geo, layers, embed,
                                   rd.tensor("output_norm.weight"), head)
    model.device_map = device_map
    return model
