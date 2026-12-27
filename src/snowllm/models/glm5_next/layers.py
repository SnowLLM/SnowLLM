# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

from snowllm import tensor as st
from snowllm.tensor import nn

from ... import ops, snow
from ...engine.cache import RequestState
from ...engine.cache import tensor as _cache
from ...ops.allocation import active_arena, add_into, result_tensor
from ...ops.glm5_next import (
    grouped_proj,
    hc_norm_proj,
    hc_norm_proj_workspace_bytes,
    hc_projection,
    hc_projection_prepare,
    hc_weighted_norm,
    kda,
    projection,
    projection_fanout,
    projection_fanout_prepare,
    projection_plan,
    sparse_attention,
    sparse_geometry,
    sparse_produce,
    sparse_workspace_bytes,
)
from .. import moe
from ..projection import Linear

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ...engine.forward_context import ForwardContext, Glm5NextContext
    from ..projection import LinearOptions, QuantizedOptions

    class SparseMetadata(Protocol):
        cu: st.Tensor
        pool_lens: st.Tensor
        row_seq: st.Tensor
        positions: st.Tensor
        qmap: st.Tensor
        max_pools: int

    class GlmConfig(TypedDict):
        vocab_size: int
        hc_mult: int
        hidden_size: int
        num_attention_heads: int
        num_hidden_layers: int
        layer_types: list[str]
        first_k_dense_replace: int
        n_routed_experts: int
        n_shared_experts: int
        swiglu_limit: list[float]
        rms_norm_eps: float
        layer_norm_eps: float
        hc_eps: float
        hc_sinkhorn_iters: int
        linear_lower_bound: float
        linear_head_dim: int
        linear_conv_kernel_dim: int
        index_kpool: int
        index_head_dim: int
        index_n_heads: int
        index_topk: int
        kv_lora_rank: int
        qk_nope_head_dim: int


def _arena(ctx: ForwardContext | None) -> ops.Arena | None:
    return getattr(ctx, 'arena', None) or active_arena()


def _dense(x: st.Tensor, arena: ops.Arena | None) -> st.Tensor:
    if arena is not None:
        return arena.dense(x)
    return x if x.is_contiguous() else snow.empty(x.shape, dtype=x.dtype, device=x.device).copy_(x)


def _activation(x: st.Tensor, *shape: int, ctx: ForwardContext | None = None,
                dtype: st.dtype | None = None) -> st.Tensor:
    return result_tensor(None, x, *shape, dtype=dtype or x.dtype, arena=_arena(ctx))


def norm(x: st.Tensor, gamma: st.Tensor, eps: float, ctx: ForwardContext | None = None, *,
         out: st.Tensor | None = None) -> st.Tensor:
    return ops.rmsnorm_rows(x, gamma, out=out, eps=eps, round_before_weight=True, arena=_arena(ctx))


def gather_rows(x: st.Tensor, rows: st.Tensor, ctx: ForwardContext | None = None, *,
                out: st.Tensor | None = None) -> st.Tensor:
    out = out if out is not None else _activation(x,rows.numel(),x.shape[-1],ctx=ctx)
    return ops.gather_rows(x, rows, out=out)


def add(x: st.Tensor, y: st.Tensor, ctx: ForwardContext | None = None) -> st.Tensor:
    out = _activation(x,*x.shape,ctx=ctx)
    return add_into(out, x, y)


def _head_io(hidden: st.Tensor, storage: st.Tensor | None) -> tuple[st.Tensor, st.Tensor | None]:
    if storage is None:
        return hidden, None
    # A hidden-only prefill can exceed the largest legal all-row projection.
    if ops.planning():
        hidden = hidden[:storage.shape[0]]
    return hidden, storage[:hidden.shape[0]]


def _workspace(ctx: ForwardContext | None, x: st.Tensor, need: int, *,
               cache: Projection | None = None) -> st.Tensor | None:
    if ctx is not None:
        return cast("Glm5NextContext", ctx).workspace(need)
    if (arena := active_arena()) is not None:
        return arena.workspace(need)
    if not need:
        return None
    if cache is None:
        return snow.empty(need, dtype=st.uint8, device=x.device)
    if cache._decode_ws is None or cache._decode_ws.numel() < need:
        cache._decode_ws = snow.empty(need, dtype=st.uint8, device=x.device)
    return cache._decode_ws


class Projection(Linear):
    if TYPE_CHECKING:
        @classmethod
        def from_kquant(cls, raw: st.Tensor, fmt: int, n: int, k: int, row0: int = 0,
                        **options: Unpack[QuantizedOptions]) -> Projection: ...

    shortlist_q2: st.Tensor | None = None
    _decode_ws: st.Tensor | None = None

    @classmethod
    def from_bf16(cls, tensor: st.Tensor, **options: Unpack[LinearOptions]) -> Projection:
        # GLM's narrow beta kernel reads the original rows without padding or shuffling.
        n, k = tensor.shape
        return cls(n, k, snow.to_device(tensor, dtype=st.bfloat16).contiguous(), **options)

    def _project(self, ctx: ForwardContext | None, x: st.Tensor, out: st.Tensor, dtype: st.dtype) -> st.Tensor:
        x = _dense(x, _arena(ctx))
        _, _, need, cache = projection_plan(self, x.shape[0], dtype)
        ws = _workspace(ctx, x, need, cache=self if cache else None)
        return projection(self, x, out, ws)


def _projection_outputs(x: st.Tensor, projections: Sequence[Projection], packed: int, out: st.Tensor | None,
                        ctx: ForwardContext | None) -> tuple[list[tuple[st.Tensor, int]], list[st.Tensor]]:
    m=x.shape[0]
    outputs=[];result=[];column=0
    if packed:
        width=sum(p.n for p in projections[:packed])
        out=out if out is not None else _activation(x,m,width,ctx=ctx)
        result.append(out)
    for i,p in enumerate(projections):
        if i<packed:
            outputs.append((out,column));column+=p.n
        else:
            y=_activation(x,m,p.n,ctx=ctx)
            outputs.append((y,0));result.append(y)
    return outputs,result


def project_many(x: st.Tensor, projections: Sequence[Projection], ctx: ForwardContext | None = None, *,
                 packed: int = 0, out: st.Tensor | None = None) -> list[st.Tensor]:
    x = _dense(x, _arena(ctx))
    outputs,result=_projection_outputs(x,projections,packed,out,ctx)
    jobs,need=projection_fanout_prepare(x,projections,outputs)
    projection_fanout(x, jobs, _workspace(ctx, x, need))
    return result


def project_hc(streams: st.Tensor, weights: st.Tensor, gamma: st.Tensor, eps: float,
               projections: Sequence[Projection], ctx: ForwardContext | None = None, *,
               packed: int = 0) -> tuple[st.Tensor, list[st.Tensor]]:
    hidden=_activation(streams,streams.shape[0],streams.shape[2],ctx=ctx)
    outputs,result=_projection_outputs(streams,projections,packed,None,ctx)
    jobs,need=hc_projection_prepare(streams,projections,outputs)
    ws = _workspace(ctx, streams, need)
    hc_projection(streams,weights,gamma,eps,hidden,jobs,ws)
    return hidden,result


class GroupedProjection(nn.Module):
    def __init__(self, weight: st.Tensor, kind: int) -> None:
        super().__init__()
        self.kind = kind
        heads,n,k = weight.shape
        self.weight = snow.empty(heads,n*k,dtype=weight.dtype,device=weight.device)
        # The grouped BF16 weight stays on device. Its temporary shuffle must
        # not inherit an outer dense-offload scope and leak pinned host buffers.
        with ops.host_memory(False):
            for h in range(heads):
                self.weight[h].copy_(ops.gemm_bf16_shuffle_b(weight[h],n,k))

    @property
    def device(self) -> st.device:
        return self.weight.device

    def forward(self, ctx: Glm5NextContext, x: st.Tensor) -> st.Tensor:
        return grouped_proj(x,self.weight,self.kind,_arena(ctx))


class HyperConnection(nn.Module):
    def __init__(self, fn: st.Tensor, scale: st.Tensor, base: st.Tensor, cfg: GlmConfig) -> None:
        super().__init__()
        self.fn, self.scale, self.base = fn, scale, base
        self.eps, self.hc_eps, self.iters = cfg["rms_norm_eps"], cfg["hc_eps"], cfg["hc_sinkhorn_iters"]
        self._proj_ws: st.Tensor | None = None

    def connection_weights(self, streams: st.Tensor, ctx: Glm5NextContext | None = None) -> st.Tensor:
        m, h, _ = streams.shape
        need = hc_norm_proj_workspace_bytes(m)
        if ctx is not None:
            ws = ctx.workspace(need)
        elif (arena := active_arena()) is not None:
            ws = arena.workspace(need)
        else:
            if self._proj_ws is None or self._proj_ws.numel() < need:
                self._proj_ws = snow.empty(need,dtype=st.uint8,device=streams.device)
            ws = self._proj_ws
        mixes = hc_norm_proj(streams, self.fn, ws=ws, eps=self.eps, arena=_arena(ctx))
        return ops.dsv4_hc_split_sinkhorn(mixes, self.scale, self.base, n_hc=h,
                                           iters=self.iters, eps=self.hc_eps, arena=_arena(ctx))

    def collapse(self, streams: st.Tensor, ctx: Glm5NextContext | None = None,
                 gamma: st.Tensor | None = None) -> tuple[st.Tensor, st.Tensor]:
        weights = self.connection_weights(streams, ctx)
        if gamma is None:
            x = ops.dsv4_hc_weighted_sum(streams, weights[:, :streams.shape[1]], arena=_arena(ctx))
        else:
            x = hc_weighted_norm(streams, weights, gamma, eps=self.eps, arena=_arena(ctx))
        return x, weights

    def expand(self, streams: st.Tensor, x: st.Tensor, weights: st.Tensor,
               ctx: Glm5NextContext | None = None) -> st.Tensor:
        h = streams.shape[1]
        return ops.dsv4_hc_expand(x, streams, weights[:, h:2*h], weights[:, 2*h:], arena=_arena(ctx))


class LinearAttention(nn.Module):
    def __init__(self, qkv: list[Projection], forget_a: Projection, forget_b: Projection, beta: Projection,
                 gate_a: Projection, gate_b: Projection, output: Projection, conv: st.Tensor, a_log: st.Tensor,
                 dt: st.Tensor, gamma: st.Tensor, cfg: GlmConfig) -> None:
        super().__init__()
        self.qkv = nn.ModuleList(qkv)
        self.forget_a, self.forget_b, self.beta = forget_a, forget_b, beta
        self.gate_a, self.gate_b, self.output = gate_a, gate_b, output
        self.conv, self.a_log, self.dt, self.gamma = conv, a_log, dt, gamma
        self.eps, self.lower = cfg["rms_norm_eps"], cfg["linear_lower_bound"]
        self.heads, self.dim = cfg["num_attention_heads"], cfg["linear_head_dim"]
        self.history_rows = cfg["linear_conv_kernel_dim"]-1
        self.history = self.state = None
        self.ckpt = None

    def allocate(self, slots: int, slabs: ops.Slabs | None = None) -> None:
        self.history = _cache(slabs, (slots,3,self.history_rows,self.heads,self.dim), st.bfloat16, zero=True)
        self.state = _cache(slabs, (slots,self.heads,self.dim,self.dim), st.float32, zero=True)

    def allocate_checkpoint(self, slots: int, slabs: ops.Slabs) -> None:
        self.ckpt = RequestState((self.history, self.state)).layout.allocate(slots, slabs)

    def project_qkv(self, x: st.Tensor, out: st.Tensor | None = None) -> st.Tensor:
        return project_many(x, self.qkv, packed=3, out=out)[0]

    def forward(self, ctx: Glm5NextContext, x: st.Tensor) -> st.Tensor:
        qkv,fa,ga = project_many(x,(*self.qkv,self.forget_a,self.gate_a),ctx,packed=3)
        return self._forward(ctx, x, qkv, fa, ga)

    def forward_hc(self, ctx: Glm5NextContext, streams: st.Tensor, weights: st.Tensor, gamma: st.Tensor, eps: float,
                   sparse: SparseMetadata) -> st.Tensor:
        x,(qkv,fa,ga)=project_hc(streams,weights,gamma,eps,
                                (*self.qkv,self.forget_a,self.gate_a),ctx,packed=3)
        return self._forward(ctx, x, qkv, fa, ga)

    def _forward(self, ctx: Glm5NextContext, x: st.Tensor, qkv: st.Tensor, fa: st.Tensor,
                 ga: st.Tensor) -> st.Tensor:
        forget = self.forget_b(ctx, fa)
        beta = self.beta(ctx, x)
        out = kda(qkv, forget, beta, self.conv, self.a_log, self.dt, ctx.batch,
                  self.history, self.state, self.lower,_arena(ctx), ckpt=self.ckpt)
        gate = self.gate_b(ctx, ga).view_as(out)
        gated = ops.rmsnorm_gated_rows(out, gate, self.gamma, eps=self.eps, sigmoid=True, arena=_arena(ctx))
        return self.output(ctx, gated.flatten(1))


class SparseAttention(nn.Module):
    def __init__(self, q_a: Projection, q_b: Projection, kv_a: Projection, q_norm: st.Tensor, kv_norm: st.Tensor,
                 wk: st.Tensor, wv: st.Tensor, output: Projection, index_q: Projection, index_k: Projection,
                 index_norm: st.Tensor, index_bias: st.Tensor, index_weight: Projection, index_gate: Projection,
                 ape: st.Tensor, cfg: GlmConfig) -> None:
        super().__init__()
        self.q_a, self.q_b, self.kv_a = q_a, q_b, kv_a
        self.q_norm, self.kv_norm = q_norm, kv_norm
        self.output = output
        self.index_q, self.index_k = index_q, index_k
        self.index_norm, self.index_bias = index_norm, index_bias
        self.index_weight, self.index_gate, self.ape = index_weight, index_gate, ape
        self.cfg = cfg
        sparse_geometry(cfg)
        self.wk,self.wv = GroupedProjection(wk,0),GroupedProjection(wv,1)
        self.kv = self.index = self.carry_k = self.carry_g = None

    def allocate(self, blocks: int, bs: int, slots: int, slabs: ops.Slabs | None = None) -> None:
        self.bs = bs
        ratio = self.cfg["index_kpool"]
        self.kv = _cache(slabs, (blocks*bs,self.cfg["kv_lora_rank"]), st.bfloat16)
        self.index = _cache(slabs, (blocks*bs//ratio,self.cfg["index_head_dim"]), st.bfloat16)
        self.carry_k = _cache(slabs, (slots,ratio,self.cfg["index_head_dim"]), st.bfloat16, zero=True)
        self.carry_g = _cache(slabs, self.carry_k.shape, st.bfloat16, zero=True)
        self.sinks = _cache(slabs, (self.cfg["num_attention_heads"],), st.float32).fill_(-st.inf)

    def forward(self, ctx: Glm5NextContext, x: st.Tensor, sparse: SparseMetadata) -> st.Tensor:
        return self._forward(ctx, [x, *project_many(
            x, (self.q_a, self.kv_a, self.index_k, self.index_gate), ctx)], sparse)

    def forward_hc(self, ctx: Glm5NextContext, streams: st.Tensor, weights: st.Tensor, gamma: st.Tensor, eps: float,
                   sparse: SparseMetadata) -> st.Tensor:
        x,projections=project_hc(streams,weights,gamma,eps,
                                (self.q_a,self.kv_a,self.index_k,self.index_gate),ctx)
        projections.insert(0,x)
        del x
        return self._forward(ctx, projections, sparse)

    def _forward(self, ctx: Glm5NextContext, projections: list[st.Tensor], sparse: SparseMetadata) -> st.Tensor:
        x,qa_raw,latent_raw,raw_key,gates = projections
        # Caller frames must not retain projections past their last use below.
        projections.clear()
        c,b = self.cfg,ctx.batch
        m,heads = x.shape[0],c["num_attention_heads"]
        qa = norm(qa_raw,self.q_norm,c["rms_norm_eps"],ctx)
        del qa_raw
        qb,iq = project_many(qa,(self.q_b,self.index_q),ctx)
        del qa
        q = self.wk(ctx, qb.view(m, heads, c["qk_nope_head_dim"]))
        del qb
        ops.latent_norm_store(latent_raw,self.kv_norm,self.kv,b.slot_mapping,
                              mode=0,eps=c["rms_norm_eps"])
        del latent_raw
        iq = iq.view(m,c["index_n_heads"],c["index_head_dim"])
        ik = ops.layernorm_rows(raw_key, self.index_norm, self.index_bias,
                                eps=c["layer_norm_eps"], arena=_arena(ctx))
        del raw_key
        iw = self.index_weight(ctx, x, dtype=st.float32)
        del x
        scale = (c["index_n_heads"] * c["index_head_dim"]) ** -0.5
        scaled_iw = ops.dsv4_indexer_weights(iw, scale=scale, arena=_arena(ctx))
        del iw
        sparse_produce(ik,gates,self.ape,self.carry_k,self.carry_g,sparse.cu,
                       b.seq_lens,b.state_indices,b.slot_mapping,None,self.index,self.kv,self.bs,
                       spec=b.chunk_decode, source_offset=b.carry_source_offset,
                       accepted=b.num_accepted if not b.chunk_decode and not b.is_prefill else None)
        del ik,gates
        # One scratch buffer is shared sequentially by all trunk and MTP layers.
        ws = ctx.workspace(sparse_workspace_bytes(m,sparse.max_pools,c["index_topk"]))
        result = sparse_attention(q,self.kv,self.index,iq,scaled_iw,b,sparse,
                                  c["index_topk"],c["qk_nope_head_dim"]**-0.5,ws,self.sinks,
                                  _arena(ctx))
        del q,iq,scaled_iw
        value = self.wv(ctx, result)
        del result
        return self.output(ctx, value.reshape(m, -1))


class DenseMLP(nn.Module):
    def __init__(self, gate: Projection, up: Projection, down: Projection) -> None:
        super().__init__()
        self.gate, self.up, self.down = gate, up, down

    def forward(self, ctx: Glm5NextContext, x: st.Tensor) -> st.Tensor:
        gate, up = self.gate(ctx, x), self.up(ctx, x)
        act = ops.swiglu(gate, up, limit=10.0, round_silu=True, arena=_arena(ctx))
        return self.down(ctx, act)


class MoE(moe.StandardMoE["moe.OffloadMoE"]):
    @property
    def router(self) -> st.Tensor:
        return self.router_w

    def forward(self, ctx: Glm5NextContext, x: st.Tensor) -> st.Tensor:
        backend = self.backend
        ws = ctx.workspace(backend.workspace_bytes(len(x)))
        return backend.forward(x, self.router_w, self.shared_gate_up, self.shared_down,
                               workspace=ws, arena=_arena(ctx))


class Layer(nn.Module):
    def __init__(self, attention: LinearAttention | SparseAttention, mlp: DenseMLP | MoE, attn_hc: HyperConnection,
                 ffn_hc: HyperConnection, attn_norm: st.Tensor, ffn_norm: st.Tensor, eps: float) -> None:
        super().__init__()
        self.attention, self.mlp = attention, mlp
        self.attn_hc, self.ffn_hc = attn_hc, ffn_hc
        self.attn_norm, self.ffn_norm, self.eps = attn_norm, ffn_norm, eps

    def forward(self, ctx: Glm5NextContext, streams: st.Tensor, sparse: SparseMetadata) -> st.Tensor:
        w = self.attn_hc.connection_weights(streams, ctx)
        x = self.attention.forward_hc(ctx, streams, w, self.attn_norm, self.attn_hc.eps, sparse)
        streams = self.attn_hc.expand(streams, x, w, ctx)
        x, w = self.ffn_hc.collapse(streams, ctx, self.ffn_norm)
        x = self.mlp(ctx, x)
        return self.ffn_hc.expand(streams, x, w, ctx)
