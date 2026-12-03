# SPDX-License-Identifier: Apache-2.0
import torch

from .._capi import SnowLLMError, check, lib
from ._common import _chk, _overlaps, _p, _stream, empty_bytes
from .allocation import empty
from .inkling import packed_logits, add_residual, combine, normalize_rows
from .moe import KQUANT_FORMATS, topk_scaled
from .operation import operator, workspace_capacity


@operator
def post_norm_residual(residual, x, weight, eps, y=None, y_weight=None, sum_weight=None, scale=None):
    rows, width = residual.shape
    _chk(residual, "Gemma residual", torch.float32)
    _chk(x, "Gemma branch output", torch.bfloat16, rows, width)
    _chk(weight, "Gemma branch norm", torch.float32, width)
    if rows < 1 or width != 2816 or any((t is None) != (y is None) for t in (y_weight, sum_weight, scale)):
        raise SnowLLMError("invalid Gemma post-normalization dimensions or branch weights")
    if y is not None:
        _chk(y, "Gemma expert output", torch.bfloat16, rows, width)
        _chk(y_weight, "Gemma expert norm", torch.float32, width)
        _chk(sum_weight, "Gemma FFN norm", torch.float32, width)
        _chk(scale, "Gemma output scale", torch.float32, 1)
    inputs = (x, weight, y, y_weight, sum_weight, scale)
    if any(t.device != residual.device or _overlaps(residual, t) for t in inputs if t is not None):
        raise SnowLLMError("Gemma residual requires independent inputs on the same device")
    if not hasattr(lib, "snowllm_gemma4_post_norm_residual"):
        update = normalize_rows(x, eps, weight)
        if y is not None:
            other = normalize_rows(y, eps, y_weight)
            update = normalize_rows(add_residual(update, other, torch.float32), eps, sum_weight)
        return add_residual(residual, update, torch.float32, scale=scale, inplace=True)
    if not residual.is_meta:
        check(lib.snowllm_gemma4_post_norm_residual(_p(residual), *map(_p, inputs), rows, width, eps,
                                                   _stream()), "gemma4_post_norm_residual")
    return residual


@operator
def route_bf16(x, weight, scale, topk):
    rows, hidden = x.shape
    experts = scale.numel()
    if (hidden, experts, topk) != (2816, 128, 8) or not hasattr(lib, "snowllm_gemma4_route_bf16"):
        return topk_scaled(packed_logits(x, weight, experts), scale, topk)
    _chk(x, "Gemma router input", torch.bfloat16)
    _chk(weight, "Gemma router matrix", torch.bfloat16, experts * hidden)
    _chk(scale, "Gemma expert scale", torch.float32, experts)
    if weight.device != x.device or scale.device != x.device or rows < 1:
        raise SnowLLMError("Gemma routing requires nonempty rows and colocated tensors")
    size = workspace_capacity(("gemma4_route_bf16",), rows, lib.snowllm_gemma4_route_workspace_bytes)
    workspace = empty(size, dtype=torch.uint8, device=x.device)
    ids = empty(rows, topk, dtype=torch.int32, device=x.device)
    weights = empty(rows, topk, dtype=torch.float32, device=x.device)
    if not x.is_meta:
        check(lib.snowllm_gemma4_route_bf16(*map(_p, (x, weight, scale, workspace, ids, weights)),
              rows, _stream()), "gemma4_route_bf16")
    return ids, weights


def pack_expert_weights(raw, quant):
    fmt = KQUANT_FORMATS[quant.name]
    nbytes = lib.snowllm_gemma4_packed_expert_bytes(fmt)
    if not nbytes:
        raise SnowLLMError(f"unsupported Gemma 4 expert format {quant.name}")
    rows, columns = (1408, 2816) if quant.name == "Q4_K" else (2816, 704)
    _chk(raw.view(-1), "GGUF expert weights", torch.uint8, 128 * rows * quant.nbytes(columns))
    packed = empty_bytes(nbytes)
    if not raw.is_meta:
        check(lib.snowllm_gemma4_pack_expert_weights(_p(raw), _p(packed), fmt, _stream()),
              "gemma4_pack_expert_weights")
    return packed


@operator
def routed_experts(x, ids, coefficients, gate_up, down):
    tokens, hidden = x.shape
    experts, width, columns = gate_up.shape
    intermediate = width // 2
    topk = ids.size(1)
    if columns != hidden or width % 2 or down.shape != (experts, hidden, intermediate):
        raise SnowLLMError("incompatible expert gate/up and down dimensions")
    if gate_up.quant.name != "Q4_K" or down.quant.name not in ("Q5_0", "Q8_0"):
        raise SnowLLMError("Gemma 4 requires Q4_K gate/up and Q5_0 or Q8_0 down experts")
    _chk(x, "expert input", torch.bfloat16, tokens, hidden)
    _chk(ids, "expert IDs", torch.int32, tokens, topk)
    for weight in (gate_up, down):
        nbytes = lib.snowllm_gemma4_packed_expert_bytes(KQUANT_FORMATS[weight.quant.name])
        _chk(weight.data, "packed expert weights", torch.uint8, nbytes)
    if any(t.device != x.device for t in (ids, gate_up.data, down.data)):
        raise SnowLLMError("Gemma 4 expert tensors must share a device")
    size = lib.snowllm_gemma4_expert_plan_ints(tokens, topk, experts, hidden, intermediate)
    if size <= 0:
        raise SnowLLMError("unsupported Gemma 4 expert geometry")
    plan = empty(size, dtype=torch.int32, device=x.device)
    activated = empty(tokens, topk, intermediate, dtype=x.dtype, device=x.device)
    projected = empty(tokens, topk, hidden, dtype=x.dtype, device=x.device)
    if not x.is_meta:
        check(lib.snowllm_gemma4_grouped_experts(
            _p(x), _p(ids), _p(gate_up.data), _p(down.data), _p(activated), _p(projected),
            _p(plan), tokens, KQUANT_FORMATS[down.quant.name], _stream()), "gemma4_grouped_experts")
    return combine(projected, coefficients)
