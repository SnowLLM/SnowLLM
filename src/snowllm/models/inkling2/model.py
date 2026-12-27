# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypedDict, cast

from snowllm import tensor as st

from ... import ops, snow
from ..._platform import gpu_mem_info
from ...checkpoint.gguf.inkling2 import config
from ...checkpoint.gguf.source import GGUFReader
from ...errors import SnowLLMError
from ...ops.inkling import (
    attention,
    attention_output_supported,
    capped_logits,
    controller_tanh_table,
    converted,
    dense,
    float_projection,
    input_projections,
    input_projections_supported,
    normalize_qkv,
    normalize_rows,
    pack_compact,
    pack_controller,
    pack_search,
    packed_logits,
    packed_loop_control,
    prepare_attention_heads,
    q8_projections_available,
    qkv_loop_control,
    relative_projection,
    residual_mix_blocks,
    short_conv,
    sigmoid_gate,
)
from ..geometry import pad_gemm_n
from ..projection import Linear, pack_bf16, pack_kquant
from .experts import InklingMoE

if TYPE_CHECKING:
    from ..placement import DeviceMap
    from .experts import ConvPlan
    from .runtime import InklingRuntime
    from .vision import InklingVision

    RangeSpec = tuple[int, int, int]

    class InklingConfig(TypedDict):
        head_dim: int
        hidden_size: int
        num_hidden_layers: int
        num_attention_heads: int
        num_key_value_heads: int
        unpadded_vocab_size: int
        layer_types: list[str]
        sliding_window: int
        max_position_embeddings: int
        n_layers_per_attn_res_block: int
        sconv_kernel_size: int
        loop_config: dict[str, int]
        d_rel: int
        rms_norm_eps: float
        qk_l2_clip_threshold: float
        rel_l2_clip_threshold: float
        log_scaling_n_floor: int
        log_scaling_alpha: float
        num_experts: int
        num_experts_per_tok: int
        moe_intermediate_size: int
        route_scale: float
        mlp_gate_softcap: float
        mlp_up_softcap: float
        final_logit_softcapping: float


def mix(blocks: Sequence[st.Tensor], current: st.Tensor, query: st.Tensor, eps: float, prefill: bool) -> st.Tensor:
    return residual_mix_blocks(blocks, current, query.view(-1, current.size(-1)), eps, prefill)


class LayerState:
    def __init__(self, cfg: InklingConfig, pages: int, page_size: int, device: st.device) -> None:
        dim, kv = cfg["head_dim"], cfg["num_key_value_heads"]
        shape = (pages, page_size, kv, dim)
        self.k, self.v = (snow.empty(shape, device=device, dtype=st.bfloat16) for _ in range(2))
        channels = (kv * dim, kv * dim, cfg["hidden_size"], cfg["hidden_size"])
        self.history = [snow.zeros((1, cfg["sconv_kernel_size"] - 1, width), dtype=st.bfloat16,
                                    device=device) for width in channels]


if TYPE_CHECKING:
    VisitInputs = tuple[LayerState | SimpleNamespace, st.Tensor, st.Tensor]


class InklingCache:
    def __init__(self, model: InklingTextModel, capacity: int, chunk_size: int) -> None:
        cfg = model.config
        if not 0 < chunk_size <= capacity <= cfg["max_position_embeddings"]:
            raise ValueError("Inkling cache requires 0 < chunk_size <= capacity <= model context")
        self.model, self.capacity, self.chunk_size = model, capacity, chunk_size
        self.position = 0
        page_size = 16
        full = math.ceil(capacity / page_size)
        # The whole chunk is stored before attention reads the oldest visible key.
        local = min(full, math.ceil((cfg["sliding_window"] - 1 + chunk_size) / page_size))
        device = model.embedding.device
        self.tables = {size: snow.arange(size, dtype=st.int32, device=device).view(1, -1)
                       for size in {local, full}}
        self.states = [LayerState(cfg, local if model.layers[i].local else full, page_size, device)
                       for i in model.visits]


class InklingLayer:
    def __init__(self, rd: GGUFReader, cfg: InklingConfig, index: int, controller_tanh: st.Tensor,
                 device_map: DeviceMap | None = None, compact: bool = False) -> None:
        self.controller_tanh = controller_tanh
        self.cfg = cfg
        self.local = cfg["layer_types"][index] == "sliding_attention"
        self.block_start = index % cfg["n_layers_per_attn_res_block"] == 0
        prefix = f"blk.{index}."
        self.input_names = ("attn_q", "attn_gate", "attn_k", "attn_v", "attn_rel", "attn_sink_proj")
        if not self.local:
            self.input_names += ("attn_k_conv_proj", "attn_v_conv_proj")
        inputs = [rd.gguf.tensors.get(prefix + key + ".weight") for key in self.input_names]
        hidden = cfg["hidden_size"]
        self.input_widths = tuple(w.shape[0] for w in inputs if w is not None)
        group_inputs = (all(w is not None and len(w.shape) == 2 and w.shape[1] == hidden
                            and w.quant.name in ("Q8_0", "BF16") for w in inputs)
                        and input_projections_supported(hidden, self.input_widths))
        self.weights: dict[str, st.Tensor] = {}
        self.projections: dict[str, Linear[st.Tensor] | Linear[ops.KQuantProjWeight]] = {}
        for name, tensor in rd.gguf.tensors.items():
            if not name.startswith(prefix) or not name.endswith(".weight"):
                continue
            key = name[len(prefix):-len(".weight")]
            if key in ("ffn_gate_up_exps", "ffn_down_exps", "ffn_gate_inp"):
                continue
            if tensor.quant.name not in ("F32", "BF16", "Q8_0"):
                raise SnowLLMError(f"{name}: unsupported dense Inkling weight {tensor.quant.name}")
            if (group_inputs and key in self.input_names and tensor.quant.name == "Q8_0"
                    and tensor.shape[0] % 128 == 0 and q8_projections_available()):
                n, k = tensor.shape
                self.projections[key] = Linear.from_kquant(rd.raw(name), 8, n, k)
                continue
            dtype = st.float32 if tensor.quant.name == "F32" and "_ctrl_" not in key else st.bfloat16
            weight = rd.tensor(name, dtype)
            if key in self.input_names or key == "attn_output":
                if dtype == st.float32:
                    self.weights[key] = weight.T.contiguous()
                else:
                    self.projections[key] = Linear.from_bf16(weight)
            else:
                self.weights[key] = weight.bfloat16() if key == "attn_rel_bias" else weight
        for key in tuple(self.weights):
            if key.startswith("loop_") and key.endswith("_ctrl_down"):
                stem = key[:-4]
                down, gates = pack_controller(self.weights.pop(key), self.weights.pop(stem + "forget"),
                                              self.weights.pop(stem + "gain"))
                self.weights[key], self.weights[stem + "gates"] = down, gates
        inputs = tuple(self.projections[key] for key in self.input_names) if group_inputs else ()
        self.input_weights = tuple(proj.weight for proj in inputs)
        self.compact_inputs = None
        if compact and inputs and all(proj.dense is not None for proj in inputs):
            self.compact_inputs = tuple(pack_compact(proj.weight, proj.n, hidden) for proj in inputs)
        output = self.projections.get("attn_output")
        self.project_attention = (output.weight if group_inputs and output is not None
                                  and attention_output_supported((output.n, output.k, output.rows)) else None)
        self.moe = InklingMoE(rd, cfg, index, device_map, compact=compact)

    def linear(self, x: st.Tensor, name: str, prefill: bool) -> st.Tensor:
        proj = self.projections.get(name)
        if proj is None:
            return float_projection(converted(x, st.float32), self.weights[name])
        x = proj.prepare_input(converted(x, st.bfloat16))
        return dense(x, proj.weight, proj.n, proj.k, proj.rows, prefill)

    def control(self, x: st.Tensor, msg: st.Tensor, name: str, prefill: bool) -> st.Tensor:
        stem = f"loop_{name}_ctrl_"
        w = self.weights
        return cast(st.Tensor, packed_loop_control(x, msg, w[stem + "down"], w[stem + "gates"],
                                                   self.controller_tanh, self.cfg["rms_norm_eps"], prefill))

    def attend(self, inputs: Sequence[st.Tensor], state: LayerState | SimpleNamespace, table: st.Tensor,
               position: st.Tensor, sequences: st.Tensor, indices: st.Tensor, plan: ConvPlan, prefill: bool,
               residual: st.Tensor | None) -> st.Tensor:
        cfg, w = self.cfg, self.weights
        heads, dim = cfg["num_attention_heads"], cfg["head_dim"]
        if self.input_weights:
            q, gate, k, v, r, sinks, *dynamic = input_projections(
                inputs, self.input_weights, self.input_widths, prefill, self.compact_inputs)
        else:
            sources = (0, 0, 1, 2, 0, 0, 1, 2)
            q, gate, k, v, r, sinks, *dynamic = (
                self.linear(inputs[i], name, prefill) for i, name in zip(sources, self.input_names))
            sinks = converted(sinks, st.float32)
        retained = getattr(state, "retain", None)
        if retained is not None:
            ops.copy_batch(retained[:2], (k,v))
        q, r = prepare_attention_heads(
            q.view(-1, heads, dim), r.view(-1, heads, cfg["d_rel"]), k, v, w["attn_q_clip"], w["attn_rel_clip"],
            (w["attn_k_conv"], w["attn_v_conv"]), (None, None) if self.local else dynamic,
            state.history[:2], (state.k, state.v), plan, indices, cfg["qk_l2_clip_threshold"],
            cfg["rel_l2_clip_threshold"], cfg["rms_norm_eps"], cfg["log_scaling_n_floor"],
            cfg["log_scaling_alpha"], not self.local, prefill)
        relative = relative_projection(r, w["attn_rel_bias"])
        project = self.project_attention
        y = attention(q, state.k, state.v, relative, sinks, sequences, position, table,
                      cfg["sliding_window"] if self.local else 0,
                      prefill=prefill, output_projection=(gate, project, prefill) if project is not None else None)
        if project is None:
            y = self.linear(sigmoid_gate(y.flatten(1), gate), "attn_output", prefill)
        if retained is not None:
            ops.copy_rows(retained[2], y)
        return short_conv(y, w["attn_post_conv"], None,
                          state.history[2], *plan, residual=residual, out_dtype=st.float32)

    def __call__(self, x: st.Tensor, blocks: list[st.Tensor], bank: tuple[st.Tensor, ...] | None,
                 state: LayerState | SimpleNamespace, table: st.Tensor, position: st.Tensor, sequences: st.Tensor,
                 indices: st.Tensor, plan: ConvPlan, prefill: bool, bank_messages: st.Tensor | None = None, *,
                 out: st.Tensor | None = None) -> st.Tensor:
        w, eps = self.weights, self.cfg["rms_norm_eps"]
        query = w.get("attn_res_query")
        mixed = (x,) if query is None else mix(blocks, x, query, eps, prefill).unbind(1)
        inputs = mixed * 3 if len(mixed) == 1 else mixed
        messages = None
        if bank is not None:
            if bank_messages is None:
                bank_messages = mix(bank[:-1], bank[-1], w["loop_msg_query"], eps, prefill)
            messages = bank_messages.unbind(1)
            downs = tuple(w[f"loop_{n}_ctrl_down"] for n in ("q", "k", "v"))
            gates = tuple(w[f"loop_{n}_ctrl_gates"] for n in ("q", "k", "v"))
            inputs = qkv_loop_control(inputs, messages[:3], downs, gates, self.controller_tanh, eps, prefill)
        norms = ("attn_norm",) * 3 if self.local else tuple(f"attn_{n}_inp_norm" for n in ("q", "k", "v"))
        inputs = normalize_qkv(inputs, tuple(w[n] for n in norms), eps)
        y = self.attend(inputs, state, table, position, sequences, indices, plan, prefill,
                        None if self.block_start else x)
        if self.block_start:
            blocks.append(x)
        z = mix(blocks, y, w["ffn_res_query"], eps, prefill).squeeze(1)
        if messages is not None:
            z = self.control(z, messages[3], "ffn", prefill)
        z = normalize_rows(z, eps, w["ffn_norm"])
        retained = getattr(state, "retain", None)
        if retained is not None:
            raw = self.moe(z, prefill)
            ops.copy_rows(retained[3], raw)
            return short_conv(raw, w["ffn_post_conv"], None, state.history[3], *plan,
                              residual=y, out_dtype=st.bfloat16, out=out)
        return self.moe(z, prefill,
                        post_conv=(w["ffn_post_conv"], state.history[3], plan, y, out))


@dataclass(frozen=True)
class InklingGeometry:
    hidden: int
    vocab_size: int


class InklingTextModel:
    planning_model: InklingTextModel
    visual: InklingVision
    image_token_id: int | None

    @staticmethod
    def runtime() -> InklingRuntime:
        from .runtime import InklingRuntime
        return InklingRuntime()

    mtp = None

    @classmethod
    def from_gguf(cls, path: str | Path) -> InklingTextModel:
        with GGUFReader(Path(path)) as reader:
            with ops.dry_load() as allocations:
                planned = cls(reader)
                needed = allocations.peak_device
            available, _ = gpu_mem_info()
            if needed > available:
                raise SnowLLMError(f"Inkling weights need {needed} device bytes, {available} available")
            model = cls(reader)
            model.planning_model = planned
            return model

    def __init__(self, reader: GGUFReader, device_map: DeviceMap | None = None, fast_draft: bool = False) -> None:
        cfg = self.config = cast("InklingConfig", config(reader.gguf))
        tokens = cast(list[str], reader.gguf.need("tokenizer.ggml.tokens"))
        self.chat_channels = {tokens.index("<|message_model|>"): "role", tokens.index("<|end_message|>"): "end",
                              tokens.index("<|content_thinking|>"): "thinking", tokens.index("<|content_text|>"): "text"}
        self.tool_invoke_id = tokens.index("<|content_invoke_tool_json|>")
        self.geo = InklingGeometry(cfg["hidden_size"], cfg["unpadded_vocab_size"])
        self.embedding = reader.tensor("token_embd.weight")
        self.embed_norm = reader.tensor("token_embd_norm.weight", st.float32)
        head = reader.gguf["output.weight"]
        self.output_columns = pad_gemm_n(self.geo.vocab_size)
        self.search_head: tuple[st.Tensor, st.Tensor] | None = None
        self.compact_head: tuple[st.Tensor, st.Tensor] | None = None
        compact = fast_draft and head.quant.name == "BF16"
        if (q8_projections_available() and head.quant.name == "Q8_0" and head.shape[0] >= self.output_columns
                and (self.output_columns, self.geo.hidden) == (200064, 2304)):
            raw = reader.raw(head.name)
            self.output = pack_kquant(raw, 8, self.output_columns, self.geo.hidden)
            if fast_draft:
                from ...checkpoint.gguf.source import dequantize
                rows, k = self.output_columns, self.geo.hidden
                dense_head = dequantize(raw[:rows * (k // 32) * 34], "Q8_0", rows * k, st.bfloat16)
                self.search_head = pack_search(dense_head.view(rows, k), rows)
                del dense_head
            del raw
        else:
            dense_head = reader.tensor(head.name)
            self.output, self.output_columns, _, _ = pack_bf16(dense_head[:self.geo.vocab_size])
            if fast_draft:
                self.search_head = pack_search(dense_head, self.output_columns)
            if compact:
                self.compact_head = pack_compact(self.output, self.output_columns, self.geo.hidden)
            del dense_head
        self.norm = reader.tensor("output_norm.weight", st.float32)
        self.output_query = reader.tensor("output_res_query.weight", st.float32)
        self.controller_tanh = controller_tanh_table(self.embedding.device)
        self.layers = [InklingLayer(reader, cfg, i, self.controller_tanh, device_map, compact)
                       for i in range(cfg["num_hidden_layers"])]
        loop = cfg["loop_config"]
        self.start, self.end, self.passes = loop["core_start"], loop["core_end"], loop["num_passes"]
        self.visits = (*range(self.start), *(tuple(range(self.start, self.end)) * self.passes),
                       *range(self.end, len(self.layers)))

        self.loop_queries: st.Tensor | None = None
        if self.passes > 1 and self.start < self.end:
            core = self.layers[self.start:self.end]
            queries = snow.stack([layer.weights["loop_msg_query"].view(4, -1) for layer in core])
            self.loop_queries = queries
            for layer, query in zip(core, queries.unbind(0)):
                layer.weights["loop_msg_query"] = query.view_as(layer.weights["loop_msg_query"])

    def weight_tensors(self) -> Iterator[st.Tensor]:
        def buffers(weights: Iterable[st.Tensor | ops.KQuantProjWeight]) -> Iterator[st.Tensor]:
            for weight in weights:
                if isinstance(weight, ops.KQuantProjWeight):
                    yield weight.quant
                    yield weight.meta
                else:
                    yield weight
        yield from buffers((self.embedding, self.embed_norm, self.output, self.norm, self.output_query, self.controller_tanh))
        yield from self.search_head or ()
        yield from self.compact_head or ()
        for layer in self.layers:
            for pair in layer.compact_inputs or ():
                yield from pair
            for projection in (layer.moe.gate_up, layer.moe.down):
                yield from projection.compact or ()
            yield from layer.weights.values()
            for projection in layer.projections.values():
                yield from projection.weight_tensors()
            moe = layer.moe
            yield moe.router
            if moe.packed_router is not None:
                yield moe.packed_router
            if moe.bias is not None:
                yield moe.bias
            for proj in (moe.gate_up, moe.down):
                yield proj.weight
                if proj.scale is not None:
                    yield proj.scale
                if proj.meta is not None:
                    yield proj.meta

    def cache(self, capacity: int, chunk_size: int) -> InklingCache:
        return InklingCache(self, capacity, chunk_size)

    def forward(self, input_ids: st.Tensor, cache: InklingCache, *, prefill: bool | None = None) -> st.Tensor:
        size = input_ids.numel()
        if cache.model is not self or cache.position < 0:
            raise ValueError("Inkling cache belongs to another model or an interrupted forward")
        if input_ids.ndim != 1 or not 0 < size <= cache.chunk_size or cache.position + size > cache.capacity:
            raise ValueError("Inkling input exceeds the request cache or chunk size")
        if input_ids.device != self.embedding.device or input_ids.dtype not in (st.int32, st.int64):
            raise ValueError("Inkling expects integer token ids on the model device")
        offset = cache.position
        def i32(*ranges: RangeSpec) -> tuple[st.dtype, tuple[RangeSpec, ...]]:
            return st.int32, ranges
        position, sequences, cu, state_slot = ops.metadata_ranges([
            i32((offset, 1, size)), i32((0, 0, size)), i32((0, size, 2)), i32((0, 0, 1))])
        plan = sequences, position, cu, state_slot
        mappings: dict[int, st.Tensor] = {}
        for pages in cache.tables:
            capacity = pages * 16
            start = offset % capacity
            first = min(size, capacity - start)
            mappings[pages], = ops.metadata_ranges([i32((start, 1, first), (0, 1, size-first))])
        cache.position = -1
        def visit_inputs(visit: int) -> tuple[LayerState, st.Tensor, st.Tensor]:
            state = cache.states[visit]
            pages = state.k.size(0)
            return state, cache.tables[pages], mappings[pages]
        if prefill is None:
            prefill = offset == 0 or size > 1
        x = self.hidden(input_ids, position, sequences, visit_inputs, plan, prefill)
        logits = self.logits(x)
        cache.position = offset + size
        return logits

    def tap_layout(self, visits: tuple[int, ...]) -> tuple[dict[int, int], tuple[int, ...]]:
        # Every pass starts from the same saved input to the loop.
        tap_at: dict[int, int] = {}
        slots = []
        for visit in visits:
            if visit < len(self.visits) and self.visits[visit] == self.start:
                visit = self.start
            slots.append(tap_at.setdefault(visit, len(tap_at)))
        return tap_at, tuple(slots)

    def hidden(self, input_ids: st.Tensor, position: st.Tensor, sequences: st.Tensor,
               visit_inputs: Callable[[int], VisitInputs], plan: ConvPlan, prefill: bool, *,
               taps: st.Tensor | None = None, tap_at: dict[int, int] | None = None, embeds: st.Tensor | None = None,
               embed_rows: st.Tensor | None = None) -> st.Tensor:
        eps = self.config["rms_norm_eps"]
        direct = taps is not None and taps.stride(0) == taps.size(-1)
        outputs: dict[int, st.Tensor] = {}
        if direct:
            assert taps is not None and tap_at is not None
            outputs = {i: taps[:, j] for i, j in tap_at.items()}
        final = outputs.pop(len(self.visits), None)
        x = normalize_rows(ops.gather_rows(self.embedding, input_ids), eps, self.embed_norm,
                           out=outputs.get(0))
        if embeds is not None:
            ops.index_copy(x, 0, embed_rows, embeds)
        blocks: list[st.Tensor] = []
        bank = pass_messages = None
        initial, initial_blocks = None, ()
        for visit, i in enumerate(self.visits):
            if i == self.start:
                if visit == self.start:
                    initial, initial_blocks = x, tuple(blocks)
                else:
                    assert initial is not None
                    bank = (*blocks[len(initial_blocks) + 1:], x)
                    if not prefill:
                        assert self.loop_queries is not None
                        all_messages = mix(bank[:-1], bank[-1], self.loop_queries, eps, prefill)
                        pass_messages = all_messages.unflatten(1, (self.end - self.start, 4)).unbind(1)
                    x, blocks = initial, list(initial_blocks)
            if i == self.end:
                bank, pass_messages = None, None
            if taps is not None and tap_at is not None and not direct and visit in tap_at:
                ops.copy_rows(taps[:, tap_at[visit]], x)
            state, table, slots = visit_inputs(visit)
            x = self.layers[i](x, blocks, bank, state, table, position, sequences, slots, plan, prefill,
                               None if pass_messages is None else pass_messages[i - self.start],
                               out=outputs.get(visit + 1))
        x = mix(blocks, x, self.output_query, eps, prefill).squeeze(1)
        x = normalize_rows(x, eps, self.norm, out=final)
        if taps is not None and tap_at is not None and not direct and len(self.visits) in tap_at:
            ops.copy_rows(taps[:, tap_at[len(self.visits)]], x)
        return x

    def logits(self, x: st.Tensor) -> st.Tensor:
        logits = packed_logits(x, self.output, self.output_columns, self.compact_head)
        return capped_logits(logits, self.geo.vocab_size, self.config["final_logit_softcapping"])
