# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .dspark_draft import DSparkDraft

from snowllm import tensor as st

from ... import ops, snow
from ...checkpoint.gguf.dflash import DraftSource, prepare_draft_source
from ...engine.resources import ActivationProbe, DraftWorkspace, allocate_draft_pool
from ...ops.allocation import active_arena, empty, empty_like, zeros_like
from ..geometry import DFlashGeometry

d = ops.dflash


class Workspace(DraftWorkspace):
    def prepare(self, draft: DraftBackbone, arena: ops.Arena, context_rows: int, slots: int, num_spec: int,
                block_size: int, decode_rows: int) -> None:
        draft.arena, draft.block_size = arena, block_size
        blocks = ops.kv_blocks_for(max(context_rows, decode_rows), block_size)
        draft.pools = cast(list[tuple[st.Tensor, st.Tensor]],
                           allocate_draft_pool(draft.geo, blocks, block_size, ops.Slabs()))

    def cases(self, draft: DraftBackbone, context_rows: int, slots: int, num_spec: int, block_size: int,
              decode_rows: int) -> Iterator[ActivationProbe]:
        rows = max(context_rows, decode_rows)
        taps = empty(rows, draft.geo.fc_k, dtype=st.bfloat16, device='cuda')
        positions = snow.arange(rows, dtype=st.int64, device='cuda')
        mapping = snow.arange(rows, dtype=st.int32, device='cuda')
        def context() -> None:
            feat = draft.context_feature(taps)
            draft.write_context(feat, positions, mapping)
        yield ActivationProbe(('draft_context', rows), rows, context, retain_inputs=True)


class DraftBackbone:
    def __init__(self, weights: dict, pools: list[tuple[st.Tensor, st.Tensor]],
                 geo: DFlashGeometry, arena: ops.Arena, block_size: int) -> None:
        self.w = weights
        self.pools = pools
        self.block_size = block_size
        self.geo = geo
        self.arena = arena
        self.eps = geo.eps
        table = ops.rope_table(geo.rope_theta, geo.head_size, compute_dtype=st.float64)
        self.inv_freq = table.to_device().inv_freq
        self._scratch = None
        self._sel_ws = None

    def scratch(self, m: int, *, reserve: bool = False) -> st.Tensor:
        need = d.projections_workspace_bytes(m, reserve=reserve)
        arena = active_arena()
        if arena is not None:
            return arena.workspace(need,'workspace:draft-projections')
        if self._scratch is None or self._scratch.numel() < need:
            self._scratch = empty(need, dtype=st.uint8, device="cuda")
        return self._scratch

    def context_feature(self, taps: st.Tensor) -> st.Tensor:
        out = d.proj(d.Proj.FC, taps, self.w["fc"], arena=self.arena)
        return ops.rmsnorm(out, self.w["hidden_norm"], out=out, eps=self.eps)

    def write_context(self, ctx_feat: st.Tensor, positions: st.Tensor,
                      slots: st.Tensor) -> None:
        a = self.arena
        with a.frame():
            kv = d.proj(d.Proj.CTX_KV, ctx_feat, self.w["ctx_kv"], arena=a)
            cos, sin = d.rope_cos_sin(positions, self.inv_freq, arena=a)
            for layer, (kc, vc) in enumerate(self.pools):
                d.norm_rope_store(kv, None, self.w["layers"][layer]["k_norm"], cos, sin,
                                  k_cache=kc, v_cache=vc, slots=slots, eps=self.eps,
                                  block_size=self.block_size, layer=layer)

    def reserve(self, m: int, selector_rows: int = 0) -> None:
        self.scratch(m, reserve=True)
        if self.geo.dflash2 and selector_rows:
            self._sel_ws = empty(d.select_scratch_bytes(selector_rows, reserve=True), dtype=st.uint8,
                                       device="cuda")

    def forward(self, noise: st.Tensor, positions: st.Tensor, slots: st.Tensor, block_tables: st.Tensor,
                seq_lens: st.Tensor, *, local_table: st.Tensor | None = None,
                local_slots: st.Tensor | None = None, initial_zeros: st.Tensor | None = None,
                attention_block: int | None = None) -> st.Tensor:
        M = noise.shape[0]
        B = seq_lens.numel()
        blk = M // B
        query_rows = attention_block or blk
        g = self.geo
        sc = self.scratch(M)
        cos, sin = d.rope_cos_sin(positions, self.inv_freq)
        num_slots = d.paged_attn_num_slots(B)
        scale = g.head_size ** -0.5

        # Keep every query's window, including the oldest partial page.
        views = {False: (block_tables, seq_lens)} if g.num_sliding_layers < g.num_layers else {}
        if g.num_sliding_layers:
            views[True] = (ops.paged_window_view(block_tables if local_table is None else local_table, seq_lens, 0,
                           g.sliding_window + blk + self.block_size - 2,
                           self.block_size, end_offset=-1)
                           if g.sliding_window else (block_tables, seq_lens))
        plans = {w: d.paged_attn_plan(v[1], num_slots, self.block_size)
                 for w, v in views.items()}
        ws = empty(d.paged_attn_workspace_size(num_slots, query_rows), dtype=st.uint8,
                         device="cuda")

        h = noise
        if initial_zeros is None:
            residual = zeros_like(h)
        else:
            residual = empty_like(h)
            ops.copy_rows(residual, initial_zeros)
        padded_q = empty(B, query_rows, g.q_dim, dtype=st.bfloat16, device="cuda")
        padded_out = empty_like(padded_q)
        # Right alignment preserves query positions and window masks with the compact KV lengths.
        q_tail = padded_q[:, -blk:]
        out_tail = padded_out[:, -blk:]
        repack = B > 1 and query_rows != blk
        if repack:
            q = empty(M, g.q_dim, dtype=st.bfloat16, device="cuda")
            attn = empty_like(q)
        else:
            q, attn = q_tail.view(M, g.q_dim), out_tail.view(M, g.q_dim)
        mlp_ws = empty(max(d.gate_up_swiglu_workspace_bytes(M,w["gate_up"])
                                for w in self.w["layers"]),dtype=st.uint8,device="cuda")
        proj = o = x = act = None
        conv = g.dflash2
        dyn = xc = oc = None

        def site0(src: st.Tensor, cw: dict | None) -> st.Tensor:
            nonlocal dyn, xc
            if not conv:
                return src
            assert cw is not None
            dyn = d.proj(d.Proj.CONV, src, cw["proj"], sc, out=dyn)
            xc = d.dyn_conv(src, dyn, cw["base"], out=xc, blk=blk, site=0)
            return xc

        def site1(out: st.Tensor, cw: dict | None) -> st.Tensor:
            nonlocal oc
            if not conv:
                return out
            assert cw is not None and dyn is not None
            oc = d.dyn_conv(out, dyn, cw["base"], out=oc, blk=blk, site=1)
            return oc

        sub = h
        for layer, (kc, vc) in enumerate(self.pools):
            w = self.w["layers"][layer]
            x = ops.rmsnorm_residual(sub, residual, w["in_norm"], out=x, eps=self.eps)
            proj = d.proj(d.Proj.QKV, site0(x, w.get("attn_conv")), w["qkv"], sc, out=proj)
            windowed = g.sliding(layer)
            kv_slots = local_slots if windowed and local_slots is not None else slots
            q = d.norm_rope_store(proj, w["q_norm"], w["k_norm"], cos, sin, q=q,
                                  k_cache=kc, v_cache=vc, slots=kv_slots, eps=self.eps,
                                  block_size=self.block_size)
            v_bt, v_len = views[windowed]
            if repack:
                assert q is not None
                ops.copy_tensor(q_tail, q.view_as(q_tail))
            d.paged_attn(padded_q.view(-1, g.num_heads, g.head_size), v_len, kc, vc,
                         out=padded_out, block_tables=v_bt, plan=plans[windowed],
                         num_slots=num_slots, workspace=ws, scale=scale, q_tokens=query_rows,
                         block_size=self.block_size, window=g.sliding_window if windowed else 0,
                         causal=g.causal(layer))
            if repack:
                ops.copy_tensor(attn.view_as(out_tail), out_tail)
            o = d.proj(d.Proj.O, attn, w["o"], sc, out=o)
            sub = site1(o, w.get("attn_conv"))
            x = ops.rmsnorm_residual(sub, residual, w["post_norm"], out=x, eps=self.eps)
            mlp_x = site0(x, w.get("mlp_conv"))
            act = d.gate_up_swiglu(mlp_x, w["gate_up"], out=act, scratch=mlp_ws)
            o = d.proj(d.Proj.DOWN, act, w["down"], sc, out=o)
            sub = site1(o, w.get("mlp_conv"))

        return ops.rmsnorm_residual(sub, residual, self.w["norm"], eps=self.eps)


class DFlashDraft(DraftBackbone):
    def propose(self, hidden: st.Tensor, logits: st.Tensor, anchor: st.Tensor, path: st.Tensor | None = None, *,
                temperature: st.Tensor | None = None, uniform: st.Tensor | None = None,
                slots: st.Tensor | None = None, candidate_ids: st.Tensor | None = None,
                probabilities: st.Tensor | None = None) -> st.Tensor:
        n = hidden.shape[0]
        hp = d.proj(d.Proj.SELECTOR_HIDDEN, hidden, self.w["sel_hidden"], self.scratch(n))
        need = d.select_scratch_bytes(n)
        arena = active_arena()
        if arena is not None:
            scratch = arena.workspace(need,'workspace:draft-selector')
        else:
            if self._sel_ws is None or self._sel_ws.numel() < need:
                self._sel_ws = empty(need, dtype=st.uint8, device="cuda")
            scratch = self._sel_ws
        return d.select_path(hp, logits, self.w["sel_pred"], self.w["sel_succ"], anchor,
                             path=path, scratch=scratch, temperature=temperature, uniform=uniform,
                             slots=slots, candidate_ids=candidate_ids, probabilities=probabilities)


def _proj(src: DraftSource, which: d.Proj, names: Sequence[str]) -> st.Tensor | ops.KQuantProjWeight:
    formats = {src.fmt(name) for name in names}
    fmt = formats.pop() if len(formats) == 1 else None
    read = src.packed if fmt is not None else src.dense
    weight = read(names[0]) if len(names) == 1 else snow.cat([read(name) for name in names])
    if fmt is not None:
        return d.proj_shuffle_w_kquant(which, weight, fmt)
    weight = snow.to_device(weight)
    return d.proj_shuffle_w(which, weight)


def load(src: DraftSource, geo: DFlashGeometry,
         pools: list[tuple[st.Tensor, st.Tensor]], arena: ops.Arena,
         block_size: int, *, candidate_search: bool = False) -> DFlashDraft | DSparkDraft:
    src = prepare_draft_source(src, geo)

    def cu(name: str) -> st.Tensor:
        return snow.to_device(src.dense(name))

    ctx_rows = []
    for layer in range(geo.num_layers):
        ctx_rows.append(f"layers.{layer}.self_attn.k_proj.weight")
        ctx_rows.append(f"layers.{layer}.self_attn.v_proj.weight")

    w = {"norm": cu("norm.weight"), "layers": []}
    if not geo.inkling:
        w.update(fc=_proj(src, d.Proj.FC, ["fc.weight"]), hidden_norm=cu("hidden_norm.weight"),
                 ctx_kv=_proj(src, d.Proj.CTX_KV, ctx_rows))
    if geo.dflash2:
        w["sel_hidden"] = _proj(src, d.Proj.SELECTOR_HIDDEN,
                                ["candidate_selector.hidden_projection.weight"])
    for layer in range(geo.num_layers):
        p = f"layers.{layer}."
        w["layers"].append({
            "in_norm": cu(p + "input_layernorm.weight"),
            "post_norm": cu(p + "post_attention_layernorm.weight"),
            "q_norm": cu(p + "self_attn.q_norm.weight"),
            "k_norm": cu(p + "self_attn.k_norm.weight"),
            "qkv": _proj(src, d.Proj.QKV, [p + "self_attn.q_proj.weight",
                                           p + "self_attn.k_proj.weight",
                                           p + "self_attn.v_proj.weight"]),
            "o": _proj(src, d.Proj.O, [p + "self_attn.o_proj.weight"]),
            "gate_up": _proj(src, d.Proj.GATE_UP, [p + "mlp.gate_proj.weight",
                                                   p + "mlp.up_proj.weight"]),
            "down": _proj(src, d.Proj.DOWN, [p + "mlp.down_proj.weight"]),
        })
        if not geo.dflash2:
            continue
        for name, key in (("attn_conv", "attention_conv"), ("mlp_conv", "mlp_conv")):
            w["layers"][layer][name] = {
                "proj": _proj(src, d.Proj.CONV, [p + key + ".kernel_projection.weight"]),
                "base": cu(p + key + ".base_kernel").contiguous(),
            }
    if geo.dflash2:
        # Leave the codebook slots free for the last layer's concatenated gate and up weights.
        w["sel_pred"] = cu("candidate_selector.predecessor_codebook")
        w["sel_succ"] = cu("candidate_selector.successor_codebook")
    if geo.inkling:
        from ..inkling2.dspark import load_inkling
        return load_inkling(src, w, pools, geo, arena, block_size, candidate_search)
    if geo.dspark:
        from .dspark_draft import DSparkDraft, load_heads
        load_heads(src, geo, w)
        return DSparkDraft(w, pools, geo, arena, block_size)
    return DFlashDraft(w, pools, geo, arena, block_size)
