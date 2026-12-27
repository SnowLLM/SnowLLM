# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from snowllm import tensor as st

from ... import ops, snow, term
from ..._capi import GEO_LFM25_8B_A1B, SnowLLMError, build_geometry
from ...checkpoint.gguf.source import (
    KQUANT_ID,
    pack_routed_expert,
    routed_formats,
    routed_staging_bytes,
)
from ...checkpoint.reader import cast_weight
from .. import placement
from ..embedding import VocabEmbedding
from ..geometry import ModelGeometry
from ..head import LMHead
from ..moe import FusedMoE
from ..projection import Linear
from .layers import Attention, DenseMLP, Layer, ShortConv
from .model import Lfm2MoeForCausalLM

if TYPE_CHECKING:
    from ...checkpoint.gguf.source import GGUFReader
    from ...checkpoint.loader import WeightSource


def validate_config(c: dict) -> None:
    ops.select_geometry(GEO_LFM25_8B_A1B)
    g = build_geometry()
    expected = dict(hidden_size=g.hidden,vocab_size=g.vocab_size,
        num_attention_heads=g.num_heads,num_key_value_heads=g.num_kv_heads,
        num_experts=g.moe_num_experts,num_experts_per_tok=g.moe_topk,
        moe_intermediate_size=g.moe_inter,intermediate_size=7168,num_dense_layers=2,
        conv_L_cache=3,conv_bias=False,norm_topk_prob=True,use_expert_bias=True,
        routed_scaling_factor=1.0,tie_word_embeddings=True)
    bad = [f"{k}={c.get(k)!r} (want {v!r})" for k,v in expected.items() if c.get(k)!=v]
    types = c.get('layer_types',[])
    if len(types)!=c['num_hidden_layers'] or not types or any(t not in ('conv','full_attention') for t in types):
        bad.append('layer_types must describe each conv or attention layer')
    if c.get('num_dense_layers',0)>len(types):
        bad.append('num_dense_layers exceeds trunk layers')
    if c.get('quantization_config'):
        bad.append('quantized safetensors are not supported; use BF16 or GGUF')
    if bad:
        raise SnowLLMError('unsupported LFM geometry: '+', '.join(bad))


def geometry(c: dict) -> ModelGeometry:
    return ModelGeometry(c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],
        c['hidden_size']//c['num_attention_heads'],c['vocab_size'],c['num_hidden_layers'],
        False,0,0,0,0,3,c['num_experts'],c['moe_intermediate_size'],c['num_experts_per_tok'])


def _finish(c: dict, layers: list[Layer], embed: VocabEmbedding,
            norm: st.Tensor, head: LMHead) -> Lfm2MoeForCausalLM:
    cfg = dict(c)
    cfg['rope_theta'] = (c.get('rope_parameters') or {}).get('rope_theta',c.get('rope_theta',5000000.0))
    return Lfm2MoeForCausalLM(cfg,geometry(c),layers,embed,norm,head)


def _check_layers(cfg: dict, want: Sequence[int]) -> None:
    if tuple(want)!=tuple(range(cfg['num_hidden_layers'])):
        raise SnowLLMError('LFM serving requires all trunk layers')


def _dense(t: st.Tensor) -> Linear[st.Tensor]:
    return Linear.from_bf16(cast_weight(t, st.bfloat16))


def _experts(w: WeightSource, key: str, g: ModelGeometry, router: st.Tensor) -> FusedMoE:
    ne, h, inter = g.moe_num_experts, g.hidden, g.moe_inter

    def read_part(i: int, name: str, dst: st.Tensor) -> None:
        part = f"{key}{i}.{name}.weight"
        if hasattr(w, 'rd') and w.rd.spec(part)[0] == dst.dtype:
            w.read(part, out=dst)
        else:
            dst.copy_(w.read(part))

    if w.has(key + 'gate_up_proj'):
        gate_up = cast_weight(w.read(key + 'gate_up_proj'), st.bfloat16)
        if gate_up.shape != (ne, 2 * inter, h):
            raise SnowLLMError(f"{key}gate_up_proj: invalid shape {tuple(gate_up.shape)}")
        packed = ops.moe_shuffle_gate_up_fused(gate_up)
        del gate_up
        down = cast_weight(w.read(key + 'down_proj'), st.bfloat16)
    else:
        stage = snow.empty(ne, 2 * inter, h, dtype=st.bfloat16, device="cuda")
        for i in range(ne):
            read_part(i, 'w1', stage[i, :inter])
            read_part(i, 'w3', stage[i, inter:])
        packed = ops.moe_shuffle_gate_up_fused(stage)
        down = stage.view(-1)[:ne * h * inter].view(ne, h, inter)
        for i in range(ne):
            read_part(i, 'w2', down[i])
    if down.shape != (ne, h, inter):
        raise SnowLLMError(f"{key}down_proj: invalid shape {tuple(down.shape)}")
    return FusedMoE(router, packed, ops.moe_shuffle_down(down))


def load_weights(w: WeightSource, cfg: dict, want: Sequence[int], fp8: bool, with_mtp: bool,
                 device_map: placement.DeviceMap | None = None) -> Lfm2MoeForCausalLM:
    _check_layers(cfg,want)
    if fp8:
        raise SnowLLMError('LFM safetensors requires BF16 weights')
    def read(key: str) -> st.Tensor:
        return cast_weight(w.read(key), st.bfloat16)

    embed_weight=read('model.embed_tokens.weight')
    embed=VocabEmbedding(embed_weight)
    with placement.place(device_map,'head'):
        head=LMHead(ops.lm_head_shuffle_weight(embed_weight))
    g,layers=geometry(cfg),[]
    for i in want:
        p=f'model.layers.{i}.'
        with placement.place(device_map,'dense',i):
            def proj(name: str) -> Linear[st.Tensor]:
                return _dense(read(p + name + '.weight'))

            if cfg['layer_types'][i]=='conv':
                attn=ShortConv(proj('conv.in_proj'),read(p+'conv.conv.weight').reshape(g.hidden,3),proj('conv.out_proj'))
            else:
                q, k, v, out = (proj('self_attn.' + n + '_proj') for n in ('q', 'k', 'v', 'out'))
                attn = Attention(q, k, v, out, read(p + 'self_attn.q_layernorm.weight'),
                                 read(p + 'self_attn.k_layernorm.weight'), g)
            mlp=(DenseMLP(*(proj('feed_forward.'+n) for n in ('w1','w3','w2')))
                 if i<cfg['num_dense_layers'] else None)
        if mlp is None:
            router=ops.moe_shuffle_router(read(p+'feed_forward.gate.weight'),
                cast_weight(w.read(p+'feed_forward.expert_bias'), st.float32))
            with placement.place(device_map,'experts',i):
                mlp = _experts(w, p + 'feed_forward.experts.', g, router)
        if isinstance(mlp, FusedMoE):
            mlp.bind_disk(i)
        layers.append(Layer(attn,mlp,read(p+'operator_norm.weight'),read(p+'ffn_norm.weight')))
    model=_finish(cfg,layers,embed,read('model.embedding_norm.weight'),head)
    model.device_map=device_map
    return model


def _gguf_experts(rd: GGUFReader, device_map: placement.DeviceMap | None, i: int, count: int) -> FusedMoE:
    p = f'blk.{i}.'
    router = ops.moe_shuffle_router(rd.tensor(p+'ffn_gate_inp.weight'), rd.tensor(p+'exp_probs_b.bias', st.float32))
    with placement.place(device_map, 'experts', i):
        names = [p+f'ffn_{n}_exps.weight' for n in ('gate', 'up', 'down')]
        gf, df = routed_formats(rd, *names)
        gu = pack_routed_expert(gf, rd.transient(*names[:2]), count)
        dw = pack_routed_expert(df, rd.transient(names[2]), count, down=True)
        mlp = FusedMoE(router, gu, dw)
    mlp.bind_disk(i)
    return mlp


def load_gguf_weights(rd: GGUFReader, cfg: dict, want: Sequence[int],
                      device_map: placement.DeviceMap | None = None, mtp: bool = False) -> Lfm2MoeForCausalLM:
    _check_layers(cfg,want)
    validate_config(cfg)
    g,layers=geometry(cfg),[]
    def proj(name: str) -> Linear[st.Tensor] | Linear[ops.KQuantProjWeight]:
        t=rd.gguf[name]
        fmt=KQUANT_ID.get(t.quant.name)
        if fmt is None:
            return _dense(rd.tensor(name))
        if fmt not in (4,6,8):
            raise SnowLLMError(f'{name}: LFM projections support Q4_K, Q6_K, Q8_0 and BF16')
        n,k=t.shape
        return Linear.from_kquant(rd.raw(name), fmt, n, k)
    # Expert staging can borrow the still-unwritten embedding and dense weights.
    routed = [i for i in want if i >= cfg['num_dense_layers']]
    experts = {}
    rd.reserve_transient(routed_staging_bytes(rd, routed))
    try:
        for j, i in enumerate(routed, 1):
            experts[i] = _gguf_experts(rd, device_map, i, g.moe_num_experts)
            if ops.drying() is None:
                st.cuda.synchronize()
                print(f'{term.stamp()} LFM expert layer {j}/{len(routed)}', flush=True)
    finally:
        rd.drop_transient()
    t=rd.gguf['token_embd.weight']
    embed=VocabEmbedding(rd.raw(t.name).view(g.vocab_size,-1),4) if t.quant.name=='Q4_K' else VocabEmbedding(rd.tensor(t.name))
    with placement.place(device_map,'head'):
        name='output.weight' if 'output.weight' in rd.gguf else t.name
        fmt=KQUANT_ID.get(rd.gguf[name].quant.name)
        head=LMHead(ops.lm_head_kquant_shuffle_weight(rd.raw(name),fmt) if fmt is not None
                    else ops.lm_head_shuffle_weight(rd.tensor(name)))
    for i in want:
        p=f'blk.{i}.'
        with placement.place(device_map,'dense',i):
            if cfg['layer_types'][i]=='conv':
                attn=ShortConv(proj(p+'shortconv.in_proj.weight'),rd.tensor(p+'shortconv.conv.weight'),proj(p+'shortconv.out_proj.weight'))
            else:
                q, k, v, out = (proj(p + 'attn_' + n + '.weight') for n in ('q', 'k', 'v', 'output'))
                attn = Attention(q, k, v, out, rd.tensor(p + 'attn_q_norm.weight'),
                                 rd.tensor(p + 'attn_k_norm.weight'), g)
            mlp=(DenseMLP(*(proj(p+'ffn_'+n+'.weight') for n in ('gate','up','down')))
                 if i<cfg['num_dense_layers'] else experts[i])
        layers.append(Layer(attn,mlp,rd.tensor(p+'attn_norm.weight'),rd.tensor(p+'ffn_norm.weight')))
    model=_finish(cfg,layers,embed,rd.tensor('token_embd_norm.weight'),head)
    model.device_map=device_map
    return model
