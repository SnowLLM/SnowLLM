# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import ops, snow
from ...checkpoint.gguf.dflash import DRAFT_FORMATS
from ...ops.allocation import empty
from ...ops.inkling import (
    candidate_groups,
    candidate_tiles,
    candidate_token,
    draft_gates,
    draft_mix,
    draft_scores,
    normalize_rows,
    pack_search,
    packed_logits,
    sample_draft_step,
    search_logits,
    selected_logits,
)
from ..projection import pack_bf16, pack_kquant
from ..qwen3_5.dflash_draft import DFlashDraft

if TYPE_CHECKING:
    from ...checkpoint.gguf.dflash import DraftSource, GGUFDraftSource, NeoXSource
    from ...engine.dflash_sampling import DFlashSampling
    from ..geometry import DFlashGeometry
    from .model import InklingTextModel


class InklingDraft(DFlashDraft):
    tap_slots: tuple[int, ...] = (0, 1, 2, 3)

    def context_feature(self, taps: st.Tensor) -> st.Tensor:
        return taps

    def recurrent_feature(self, taps: st.Tensor, *, out: st.Tensor | None = None,
                          indices: st.Tensor | None = None) -> st.Tensor:
        return draft_mix(taps, self.w["rnn_mix"], self.w["rnn_norm"], self.eps,
                         out=out, indices=indices, tap_slots=self.tap_slots)

    def write_context(self, ctx_feat: st.Tensor, positions: st.Tensor, slots: st.Tensor, *,
                      local_slots: st.Tensor | None = None, indices: st.Tensor | None = None) -> None:
        taps = ctx_feat
        g, d = self.geo, ops.dflash
        rows = taps.size(0) if indices is None else indices.numel()
        cos, sin = d.rope_cos_sin(positions, self.inv_freq, arena=self.arena)
        with self.arena.activate(), self.arena.frame():
            kv = self.arena.new(rows, 2*g.kv_dim)
            sizes = [ops.projection_workspace_bytes(w["ctx_kv"], rows, g.hidden)
                     for w in self.w["layers"]]
            scratch = self.arena.workspace(max(sizes))
            for layer,(w,(kc,vc)) in enumerate(zip(self.w["layers"], self.pools)):
                with self.arena.frame():
                    feat = draft_mix(taps, w["mix"], w["ctx_norm"], self.eps,
                                     indices=indices, tap_slots=self.tap_slots)
                    weight = w["ctx_kv"]
                    ops.project_packed(feat, weight, kv, 2 * g.kv_dim, g.hidden, scratch[:sizes[layer]])
                    d.norm_rope_store(kv, None, w["ctx_k_norm"], cos, sin, None, kc, vc,
                                      local_slots if g.sliding(layer) and local_slots is not None else slots,
                                      self.eps, self.block_size, layer=0)

    def embed_block(self, model: InklingTextModel, anchor: st.Tensor, noise: st.Tensor) -> None:
        count, hidden = anchor.numel(), self.geo.hidden
        width = self.geo.block_size
        view = noise.view(count, width, hidden)
        embedded = ops.gather_rows(model.embedding, anchor)
        ops.copy_rows(view[:,0], normalize_rows(embedded, self.eps, self.w["embed_norm"]))
        for b in range(count):
            ops.copy_rows(view[b,1:], self.w["mask"])

    def propose_recurrent(self, model: InklingTextModel, hidden: st.Tensor, anchor: st.Tensor, context: st.Tensor,
                          out: st.Tensor, initial_zeros: st.Tensor, sampling: DFlashSampling | None = None,
                          confidence: st.Tensor | None = None) -> None:
        g = self.geo
        batch, n = out.shape
        hidden = hidden.view(batch, g.block_size, g.hidden)
        w = self.w
        vocab = w["fold_bias"].numel()
        search = (candidate_tiles(batch, n, model.output_columns, g.hidden, g.markov_rank)
                  if sampling is None and getattr(model, "search_head", None) is not None and "search_fold" in w else 0)
        rough = base = tiles = ids = None
        if search:
            head = hidden[0, 1:n+1]
            rough = search_logits(head, model.search_head)
        else:
            head = hidden if n + 1 == g.block_size else hidden[:, 1:n+1]
            if not head.is_contiguous():
                head = ops.copy_tensor(empty(head.shape, dtype=head.dtype, device=head.device), head)
            base = packed_logits(head.view(-1, g.hidden), model.output, model.output_columns)
            base = base.view(batch, head.size(1), -1)[:, -n:]
        state = empty(batch, g.markov_rank, dtype=st.bfloat16, device=hidden.device)
        ops.copy_rows(state, initial_zeros.flatten()[:state.numel()].view_as(state))
        joint = empty(batch, 2*g.markov_rank + 2*g.hidden, device=hidden.device, dtype=st.bfloat16)
        state_in, token_in, hidden_in, context_in = joint.split((g.markov_rank,g.markov_rank,g.hidden,g.hidden),dim=1)
        ops.copy_rows(context_in, context)
        prev = anchor
        bias = w["fold_bias"]
        for step in range(n):
            ops.copy_rows(token_in, w["w1"], src_index=prev)
            ops.copy_batch((state_in, hidden_in), (state, hidden[:,step+1]))
            proj = packed_logits(joint, *w["joint"])
            latent = draft_gates(proj, w["joint_bias"], state)
            if search:
                if step == 0:
                    tiles, ids, bias = candidate_groups(rough, search_logits(latent, w["search_fold"]),
                        w["search_bias"], w["tile_offsets"], bias, search)
                    base = selected_logits(head, model.output, model.output_columns, tiles, vocab).unsqueeze(0)
                fold_weight, columns = w["fold"]
                fold = selected_logits(latent, fold_weight, columns, tiles, vocab)
            else:
                fold = packed_logits(latent, *w["fold"])
            assert base is not None
            scores = draft_scores(base[:,step], fold, bias, model.config["final_logit_softcapping"])
            if sampling is None:
                if search:
                    prev = candidate_token(scores, ids, confidence[:,step] if confidence is not None else None)
                else:
                    prev = ops.argmax(scores)
            else:
                prev = sample_draft_step(scores, sampling.temperature[:batch], sampling.uniform[:batch, step],
                                   sampling.slots[:batch], sampling.candidates[:, step], sampling.q[:, step])
            ops.copy_rows(out[:,step], prev)


def load_inkling(src: DraftSource, w: dict, pools: list[tuple[st.Tensor, st.Tensor]], geo: DFlashGeometry,
                 arena: ops.Arena, block_size: int, candidate_search: bool = False) -> InklingDraft:
    rd = cast("GGUFDraftSource | NeoXSource", src).rd
    def weight(name: str, dtype: st.dtype = st.bfloat16) -> st.Tensor:
        return snow.to_device(rd.tensor(name, dtype))
    def packed(name: str) -> tuple[st.Tensor, int]:
        shuffled, columns, _, _ = pack_bf16(weight(name))
        return shuffled, columns
    w.update(rnn_mix=weight("markov_ctx_mix.weight", st.float32),
             rnn_norm=weight("markov_ctx_norm.weight", st.float32),
             mask=weight("mask_embd.weight"), embed_norm=weight("token_embd_norm.weight", st.float32),
             joint=packed("joint_proj.weight"), joint_bias=weight("joint_proj.bias", st.float32),
             fold_bias=weight("markov_w2.bias",st.float32),
             w1=weight("markov_w1.weight"))
    fold = weight("markov_w2.weight")
    shuffled, columns, _, _ = pack_bf16(fold)
    w["fold"] = shuffled, columns
    if candidate_search and candidate_tiles(1, 1, columns, geo.hidden, geo.markov_rank):
        w["search_fold"] = pack_search(fold, columns)
        bias = w["fold_bias"]
        w["search_bias"] = snow.full((columns,), -float("inf"), dtype=bias.dtype, device=bias.device)
        w["search_bias"][:bias.numel()].copy_(bias)
        w["tile_offsets"] = snow.arange(32, device=fold.device, dtype=st.int64)
    del fold
    for i, layer in enumerate(w["layers"]):
        prefix=f"blk.{i}."
        names=[prefix+"attn_"+v+"_ctx.weight" for v in ("k","v")]
        formats = {DRAFT_FORMATS.get(rd.gguf[name].quant.name) for name in names}
        fmt = formats.pop() if len(formats) == 1 else None
        if fmt is not None:
            ctx = pack_kquant(snow.cat([rd.raw(n) for n in names]), fmt, 2*geo.kv_dim, geo.hidden)
        else:
            ctx = pack_bf16(snow.cat([weight(n) for n in names]))[0]
        layer.update(mix=weight(prefix+"ctx_mix.weight",st.float32),
                     ctx_norm=weight(prefix+"ctx_norm.weight",st.float32),
                     ctx_k_norm=weight(prefix+"attn_k_ctx_norm.weight"),
                     ctx_kv=ctx)
    return InklingDraft(w,pools,geo,arena,block_size)
