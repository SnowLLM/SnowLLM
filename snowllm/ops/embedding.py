# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from .operation import operator
import torch

from .._capi import SnowLLMError, check, lib
from ._common import empty_bytes, _chk, _p, _shuffle, _passthru, _stream
from .moe import KQuantExpertWeight


@operator
def lm_head_shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    _chk(w, "lm_head w", torch.bfloat16)
    return _shuffle(w, "lm_head_shuffle_weight")


@operator
def gather_embedding(input_ids: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    M = input_ids.numel()
    _chk(input_ids, "input_ids", torch.int64)
    _chk(weight, "embed weight", torch.bfloat16)
    _chk(out, "out", torch.bfloat16, M, weight.shape[1])
    check(lib.snowllm_gather_embedding(_p(input_ids), _p(weight), _p(out), M, _stream()),
          "gather_embedding")


@operator
def gather_embedding_q4_k(input_ids: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    if out.ndim != 2 or weight.ndim != 2 or out.shape[1] == 0 or weight.shape[0] == 0:
        raise SnowLLMError("Q4_K embedding needs matrix weights and a positive hidden size and vocabulary")
    rows, hidden = out.shape
    _chk(input_ids, "Q4_K embedding ids", torch.int64, rows)
    _chk(out, "Q4_K embedding output", torch.bfloat16, rows, hidden)
    if hidden % 256:
        raise SnowLLMError("Q4_K embedding hidden size must be divisible by 256")
    _chk(weight, "Q4_K embedding weight", torch.uint8, weight.shape[0], hidden // 256 * 144)
    if weight.storage_offset() % 2 or out.storage_offset() % 2:
        raise SnowLLMError("Q4_K embedding needs aligned weight blocks and BF16 output pairs")
    check(lib.snowllm_gather_embedding_q4_k(_p(input_ids), _p(weight), _p(out), rows,
          weight.shape[0], hidden, _stream()), "gather_embedding_q4_k")


@operator
def gather_embedding_packed(ids, weight, vocab, hidden, scale):
    from .allocation import empty
    from .gemm import kquant_bytes
    _chk(ids, "packed embedding ids", torch.int64)
    if ids.ndim != 1 or vocab % 32 or not lib.snowllm_packed_embedding_supported(weight.fmt, vocab, hidden):
        raise SnowLLMError("invalid packed embedding shape or format")
    codes, metadata, _ = kquant_bytes(weight.fmt, vocab, hidden)
    _chk(weight.quant, "packed embedding codes", torch.uint8, codes)
    _chk(weight.meta, "packed embedding scales", torch.uint8, metadata)
    if ids.device != weight.quant.device or ids.device != weight.meta.device:
        raise SnowLLMError("packed embedding tensors must share a device")
    out = empty(ids.numel(), hidden, dtype=torch.float32, device=ids.device)
    if not ids.is_meta:
        check(lib.snowllm_gather_embedding_packed(weight.fmt, _p(ids), _p(weight.quant), _p(weight.meta),
              _p(out), codes, metadata, ids.numel(), vocab, hidden, scale, _stream()), "gather_embedding_packed")
    return out


lm_head_scratch_bytes = _passthru("lm_head_scratch_bytes")


@operator
def lm_head_kquant_shuffle_weight(blocks: torch.Tensor, fmt: int) -> KQuantExpertWeight:
    from .moe import KQuantExpertWeight
    want = lib.snowllm_lm_head_kquant_gguf_bytes(fmt)
    if blocks.numel() != want:
        raise SnowLLMError(f"lm_head: {blocks.numel()} bytes of blocks, the format wants {want}")
    quant = empty_bytes(lib.snowllm_lm_head_kquant_quant_bytes(fmt))
    meta = empty_bytes(lib.snowllm_lm_head_kquant_meta_bytes(fmt))
    check(lib.snowllm_lm_head_kquant_shuffle_weight(fmt, _p(blocks), _p(quant), _p(meta),
                                                    _stream()), "lm_head_kquant_shuffle_weight")
    return KQuantExpertWeight(quant, meta, fmt)


@operator
def lm_head_kquant(hidden: torch.Tensor, w: KQuantExpertWeight, logits: torch.Tensor,
                   scratch: torch.Tensor | None) -> None:
    _chk(hidden, "hidden", torch.bfloat16)
    check(lib.snowllm_lm_head_kquant(w.fmt, _p(hidden), _p(w.quant), _p(w.meta), _p(logits),
                                     hidden.shape[0], _p(scratch), _stream()), "lm_head_kquant")


@operator
def lm_head(hidden: torch.Tensor, w: torch.Tensor, logits: torch.Tensor,
            scratch: torch.Tensor | None) -> None:
    _chk(hidden, "hidden", torch.bfloat16)
    check(lib.snowllm_lm_head(_p(hidden), _p(w), _p(logits), hidden.shape[0], _p(scratch),
                              _stream()), "lm_head")


@operator
def mtp_head_proxy_q4(raw: torch.Tensor, hidden: int, vocab: int):
    if not hasattr(lib, 'snowllm_mtp_head_proxy_q4'):
        raise SnowLLMError("the native library does not support MTP head shortlisting")
    _chk(raw, "MTP head Q8_0", torch.uint8, lib.snowllm_kquant_gguf_bytes(8, vocab, hidden))
    q4 = empty_bytes(lib.snowllm_kquant_gguf_bytes(4, vocab, hidden))
    if not raw.is_meta:
        check(lib.snowllm_mtp_head_proxy_q4(_p(raw), _p(q4), hidden, vocab, _stream()),
              "mtp_head_proxy_q4")
    return q4


def mtp_head_refine_bytes(hidden, vocab):
    size = lib.snowllm_mtp_head_refine_bytes(hidden, vocab)
    if size < 0:
        raise SnowLLMError(f"unsupported MTP head dimensions {vocab} x {hidden}")
    return size


@operator
def mtp_head_refine(x, target, logits, workspace):
    rows, hidden = x.shape
    vocab = logits.shape[1]
    _chk(x, "MTP head hidden", torch.bfloat16, rows, hidden)
    _chk(logits, "MTP head logits", torch.float32, rows, vocab)
    if target.fmt != 8:
        raise SnowLLMError("MTP head refinement requires packed Q8_0 weights")
    _chk(target.quant, "MTP head codes", torch.uint8, lib.snowllm_kquant_quant_bytes(8, vocab, hidden))
    _chk(target.meta, "MTP head scales", torch.uint8, lib.snowllm_kquant_meta_bytes(8, vocab, hidden))
    _chk(workspace, "MTP head workspace", torch.uint8)
    if workspace.nbytes < mtp_head_refine_bytes(hidden, vocab):
        raise SnowLLMError("MTP head refinement workspace is too small")
    if not x.is_meta:
        check(lib.snowllm_mtp_head_refine(_p(x), _p(target.quant), _p(target.meta),
              _p(logits), _p(workspace), workspace.nbytes, rows, hidden, vocab, _stream()),
              "mtp_head_refine")
