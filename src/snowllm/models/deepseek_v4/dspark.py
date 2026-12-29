# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from snowllm import tensor as st

from ... import _capi, ops, snow
from ..._capi import SnowLLMError
from ...checkpoint.gguf import dspark as dspark_gguf
from ...checkpoint.gguf.source import GGUFReader
from ...engine import DraftPlan
from ...engine.cache import CacheStorage
from ...engine.forward_context import PLAN_DRAFT, Batch, Dsv4Walker
from ...engine.resources import ActivationProbe, DraftWorkspace
from ...ops.attention_full import prefill_q_host_map
from ..geometry import DSparkGeometry
from ..norm import RMSNormRows
from . import weights as target_weights
from .model import DeepSeekV4ForCausalLM
from .pools import create_cache

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ...checkpoint.gguf import Tensor as GGUFTensor
    from ...checkpoint.vq import VQBlob
    from .layers import Attention
    from .v41 import Attention as AttentionV41
    from .v41 import DeepSeekV41ForCausalLM, V41Projection


class DSparkDraft:
    def __init__(self, walker: Dsv4Walker, stack: DeepSeekV4ForCausalLM | DeepSeekV41ForCausalLM,
                 geo: DSparkGeometry, tap_layers: tuple[int, ...], fc: st.Tensor | V41Projection,
                 enc_norm: RMSNormRows, markov_w1: st.Tensor, markov_w2: st.Tensor,
                 conf_proj: st.Tensor | None = None, conf_bias: st.Tensor | None = None) -> None:
        self.walker = walker
        self.stack = stack
        self.geo = geo
        self.tap_layers = tap_layers
        # Packed dense weights keep logical shapes; native owns the physical layout.
        self.fc = fc if geo.stack.v41 else ops.dspark_pack_weight(fc)
        self.enc_norm = enc_norm
        self.markov_w1 = markov_w1
        self.markov_w2 = ops.dspark_pack_weight(markov_w2)
        self.conf_proj = conf_proj
        self.conf_bias = conf_bias
        self.cache: CacheStorage | None = None

    def _context_key(self, rows: int) -> tuple[str, ops.Path | None]:
        path = None if self.geo.stack.v41 else ops.dsv4_projection_plan(rows, self.walker.decode_max_m).path
        return ('dspark_context', path)

    def context_feature(self, taps: st.Tensor) -> st.Tensor:
        if taps.shape[1] != self.geo.fc_k:
            raise SnowLLMError(f"this drafter reads {self.geo.num_taps} taps of "
                               f"{self.geo.stack.hidden} ({self.geo.fc_k} in all), the runner "
                               f"offered {taps.shape[1]}")
        ctx = self.walker.bare_context(self.stack, taps.shape[0], self._context_key(taps.shape[0]))
        # The feature stays live through the KV writes in write_context.
        ctx.begin_plan()
        with ctx.arena.activate():
            if self.geo.stack.v41:
                assert not isinstance(self.fc, st.Tensor)
                return self.enc_norm(ctx, self.fc(ctx, taps))
            return ops.dspark_context(taps, self.fc, arena=ctx.arena)

    def write_context(self, feat: st.Tensor, positions: st.Tensor,
                      slots: st.Tensor) -> None:
        geo = self.geo.stack
        ctx = self.walker.bare_context(self.stack, feat.shape[0])
        try:
            with ctx.arena.activate():
                cos, sin = self.stack.rope(ctx, positions, False)
                assert self.cache is not None
                for i, layer in enumerate(self.stack.layers):
                    attn = layer.attn
                    with ctx.arena.frame():
                        if geo.v41:
                            cast("AttentionV41", attn).project_kv(ctx, feat, cos, sin, self.cache.layers[i].raw, slots)
                        else:
                            attn = cast("Attention", attn)
                            raw = attn.fanout.kv(ctx, feat, self.enc_norm.gamma, ctx.eps)
                            attn.store_kv(ctx,raw,cos,sin,self.cache.layers[i].raw,slots)
        finally:
            ctx.end_plan()

    def forward(self, noise: st.Tensor, positions: st.Tensor, slots: st.Tensor,
                block_tables: st.Tensor, seq_lens: st.Tensor,
                pre_head: st.Tensor | None = None) -> st.Tensor:
        M = noise.shape[0]
        B = seq_lens.numel()
        blk = M // B
        ctx = self.walker.bare_context(self.stack, M, (PLAN_DRAFT, B, blk))
        ctx.cache = self.cache
        ctx.tap_at, ctx.taps = self.walker.tap_at, self.walker.taps
        # Projection dispatch is independent of the block's bidirectional attention mask.
        ctx.path = ops.Path.DECODE if self.geo.stack.v41 else ops.Path.PREFILL
        ctx.plan_started = ctx.defer_end = True
        ctx.begin_plan()
        try:
            with ctx.arena.activate():
                # Pass the fixed query map by value to the kernel, avoiding a captured host copy.
                total_q, query = prefill_q_host_map([blk] * B)
                qmap, tokens, seq_of_row, cu, states = ops.metadata_ranges([
                    (st.int32, [(value, 0, 1) for value in query]),
                    (st.int64, [(0, 0, M)]), (st.int32, [(i, 0, blk) for i in range(B)]),
                    (st.int32, [(0, blk, B+1)]), (st.int32, [(0, 1, B)])])
                ctx.batch = Batch(
                    input_ids=tokens, positions=positions, seq_of_row=seq_of_row,
                    cu_seqlens=cu, seq_lens=seq_lens, block_tables=block_tables, slot_mapping=slots,
                    total_q_blocks=total_q, q_block_map=qmap, plans={}, block_q=True,
                    is_prefill=True, num_tokens=M, state_indices=states)
                return self.stack(ctx, embedded=noise, pre_head=pre_head)
        finally:
            ctx.end_plan()

    def markov(self, base: st.Tensor, anchor: st.Tensor, block: int,
               pre_head: st.Tensor | None = None,
               conf: st.Tensor | None = None) -> st.Tensor:
        B = anchor.numel()
        if base.shape[0] != B * block:
            raise SnowLLMError(f"the Markov head was given {base.shape[0]} logit rows for "
                               f"{B} blocks of {block}")
        if conf is not None and (self.conf_proj is None or pre_head is None):
            raise SnowLLMError("the confidence head needs conf_proj.weight and the pre-norm "
                               "hidden state; this drafter has "
                               + ("no conf_proj" if self.conf_proj is None else "no pre_head"))
        ctx = self.walker.bare_context(self.stack, B * block, ('dspark_markov', block))
        ctx.begin_plan()
        try:
            return ops.dspark_markov(base, self.markov_w1, self.markov_w2, anchor, block,
                                     pre_head=pre_head, conf_weight=self.conf_proj,
                                     conf_bias=self.conf_bias, confidence=conf,
                                     arena=ctx.arena, fp32_bias=True)
        finally:
            ctx.end_plan()


def weight_plan(rd: GGUFReader, geo: DSparkGeometry) -> DraftPlan:
    from ...checkpoint.weight_pool import plan_weights
    # The target's embedding and LM head are shared and own no storage in this plan.
    shared = snow.empty(0, dtype=st.bfloat16, device="meta")
    target = SimpleNamespace(embed=SimpleNamespace(weight=shared), head=object(),
                             geo=SimpleNamespace(num_layers=max(geo.tap_layers, default=0)))
    with ops.dry_load() as dry:
        draft, weights = plan_weights(dry, lambda: load(rd, geo, target, Dsv4Walker()))
        return DraftPlan.from_load(geo, dry, Workspace(draft), rd._io_bytes, weights)


class Workspace(DraftWorkspace):
    def context_rows(self, rows: int) -> int:
        geo = self.draft.geo.stack
        return max(rows, geo.sliding_window) if geo.v41 else rows

    def prepare(self, draft: DSparkDraft, arena: ops.Arena, context_rows: int, slots: int, num_spec: int,
                block_size: int, decode_rows: int) -> None:
        draft.walker = Dsv4Walker(arena, decode_rows)
        blocks = ops.kv_blocks_for(max(context_rows, decode_rows) + num_spec, block_size)
        draft.cache = create_cache(draft.geo.stack, slots * blocks, {}, block_size, slots)

    def cases(self, draft: DSparkDraft, context_rows: int, slots: int, num_spec: int, block_size: int,
              decode_rows: int) -> Iterator[ActivationProbe]:
        geo = draft.geo
        block = num_spec
        for rows in sorted({context_rows, decode_rows}):
            taps = snow.empty(rows, geo.fc_k, dtype=st.bfloat16, device='cuda')
            positions = snow.arange(rows, dtype=st.int64, device='cuda')
            mapping = snow.arange(rows, dtype=st.int32, device='cuda')
            def context(taps: st.Tensor = taps, positions: st.Tensor = positions,
                        mapping: st.Tensor = mapping) -> None:
                feat = draft.context_feature(taps)
                draft.write_context(feat, positions, mapping)
            yield ActivationProbe(draft._context_key(rows), rows, context)
        for count in range(1, slots + 1):
            rows = count * block
            noise = snow.empty(rows, geo.stack.hidden, dtype=st.bfloat16, device='cuda')
            positions = snow.arange(rows, dtype=st.int64, device='cuda')
            mapping = snow.arange(rows, dtype=st.int32, device='cuda')
            assert draft.cache is not None and draft.cache.plan is not None
            tables = snow.arange(draft.cache.plan.raw_blocks, dtype=st.int32, device='cuda').view(slots, -1)[:count]
            lengths = snow.full((count,), block, dtype=st.int32, device='cuda')
            yield ActivationProbe((PLAN_DRAFT, count, block), rows,
                lambda noise=noise, positions=positions, mapping=mapping, tables=tables, lengths=lengths:
                    draft.forward(noise, positions, mapping, tables, lengths))
        rows = slots * block
        base = snow.empty(rows, geo.stack.vocab_size, dtype=st.float32, device='cuda')
        anchor = snow.zeros(slots, dtype=st.int64, device='cuda')
        pre = snow.empty(rows, geo.stack.hidden, dtype=st.bfloat16, device='cuda')
        confidence = snow.empty(slots, block, dtype=st.float32, device='cuda')
        yield ActivationProbe(('dspark_markov', block), rows,
            lambda: draft.markov(base, anchor, block, pre,
                                 confidence if draft.conf_proj is not None else None))


def load(rd: GGUFReader, geo: DSparkGeometry,
         target: DeepSeekV4ForCausalLM | DeepSeekV41ForCausalLM | SimpleNamespace, walker: Dsv4Walker,
         host: bool = True) -> DSparkDraft:
    if not geo.windowed_only:
        raise SnowLLMError(
            f"this DSpark drafter has compressed layers ({geo.stack.compress_ratios}); the block "
            f"is denoised bidirectionally and only the windowed attention has that mode")
    if geo.stack.v41:
        from . import v41
        ops.select_geometry(_capi.GEO_DEEPSEEK_V41_FLASH)
        if rd.gguf.arch == "dflash":
            if (geo.block_size, geo.markov_rank, geo.tap_layers, geo.stack.num_layers,
                geo.stack.vocab_size) != (5, 256, (37, 38, 39), 3, 129280):
                raise SnowLLMError("unsupported single-pass DSpark geometry")
        else:
            rd = cast(GGUFReader, NativeReader(rd))
        stack = v41.load(rd, geo.stack, target=target)
        return DSparkDraft(walker, stack, geo,
            dspark_gguf.taps_in(geo.tap_layers, target.geo.num_layers),
            v41.linear(rd, "fc.weight"),
            RMSNormRows(target_weights._bf16(rd, "enc.output_norm.weight")),
            rd.tensor("markov_w1.weight"), rd.tensor("markov_w2.weight"),
            rd.tensor("conf_proj.weight", st.float32).flatten())
    ops.select_geometry(_capi.GEO_DEEPSEEK_V4_FLASH)
    with ops.host_memory() if host else contextlib.nullcontext():
        stack = target_weights.load(rd, geo.stack, embed=target.embed.weight,
                                      head=target.head)
    conf_proj = conf_bias = None
    if "conf_proj.weight" in rd.gguf:
        conf_proj = snow.to_device(rd.tensor("conf_proj.weight", st.float32).reshape(-1)).contiguous()
        if "conf_proj.bias" in rd.gguf:
            conf_bias = snow.to_device(rd.tensor("conf_proj.bias", st.float32).reshape(-1)).contiguous()
    return DSparkDraft(
        walker, stack, geo, dspark_gguf.taps_in(geo.tap_layers, target.geo.num_layers),
        snow.to_device(rd.tensor("fc.weight").reshape(geo.stack.hidden, geo.fc_k)).contiguous(),
        RMSNormRows(snow.to_device(rd.tensor("enc.output_norm.weight")).contiguous()),
        snow.to_device(rd.tensor("markov_w1.weight").reshape(-1, geo.markov_rank)).contiguous(),
        snow.to_device(rd.tensor("markov_w2.weight").reshape(-1, geo.markov_rank)).contiguous(),
        conf_proj, conf_bias)


class NativeReader:
    arch = "deepseek4"

    def __init__(self, rd: GGUFReader) -> None:
        self.reader = rd
        self.gguf = self

    names = {
        "output_norm.weight": "mtp.out_norm.weight",
        "fc.weight": "mtp.main_proj.weight",
        "enc.output_norm.weight": "mtp.main_norm.weight",
        "markov_w1.weight": "mtp.markov_embd.weight",
        "markov_w2.weight": "mtp.markov_head.weight",
        "conf_proj.weight": "mtp.confidence.weight",
    }

    @classmethod
    def name(cls, key: str) -> str:
        return cls.names.get(key, key.replace("blk.", "mtp.", 1))

    def __contains__(self, key: str) -> bool:
        return self.name(key) in self.reader.gguf

    def __getitem__(self, key: str) -> GGUFTensor:
        return self.reader.gguf[self.name(key)]

    def read(self, key: str, *args: int) -> bytes:
        return self.reader.gguf.read(self.name(key), *args)

    def vq_layout(self, key: str) -> VQBlob:
        return self.reader.gguf.vq_layout(self.name(key))

    def raw(self, key: str, **kwargs: st.Tensor | None) -> st.Tensor:
        return self.reader.raw(self.name(key), **kwargs)

    def tensor(self, key: str, dtype: st.dtype = st.bfloat16) -> st.Tensor:
        return self.reader.tensor(self.name(key), dtype)
