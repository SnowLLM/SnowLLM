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


def _mtp_head_op(name, fmt, *args):
    fn = getattr(lib, name + "_kquant", None)
    if fn is not None:
        return fn(fmt, *args)
    if fmt == 8 and hasattr(lib, name):
        return getattr(lib, name)(*args)
    raise SnowLLMError("MTP head shortlisting for this format requires updated SnowLLM-Kernels")


def mtp_head_refine_bytes(hidden, vocab, fmt=8):
    size = _mtp_head_op("snowllm_mtp_head_refine_bytes", fmt, hidden, vocab)
    if size < 0:
        raise SnowLLMError(f"unsupported MTP head format {fmt} or dimensions {vocab} x {hidden}")
    return size


@operator
def mtp_head_proxy_q4(raw: torch.Tensor, hidden: int, vocab: int, fmt: int = 8):
    mtp_head_refine_bytes(hidden, vocab, fmt)
    _chk(raw, "MTP head blocks", torch.uint8, lib.snowllm_kquant_gguf_bytes(fmt, vocab, hidden))
    q4 = empty_bytes(lib.snowllm_kquant_gguf_bytes(4, vocab, hidden))
    if not raw.is_meta:
        check(_mtp_head_op("snowllm_mtp_head_proxy_q4", fmt, _p(raw), _p(q4), hidden, vocab, _stream()),
              "mtp_head_proxy_q4")
    return q4


def mtp_head_q2_bytes(hidden, vocab, fmt, *, workspace=False):
    if not hasattr(lib, "snowllm_mtp_head_q2_bytes"):
        raise SnowLLMError("Q2 MTP head shortlisting requires updated SnowLLM-Kernels")
    size = lib.snowllm_mtp_head_q2_bytes(fmt, hidden, vocab, workspace)
    if size < 0:
        raise SnowLLMError(f"Q2 MTP screening unavailable for output format {fmt}, {vocab} x {hidden}. "
                           "Check the GGUF head and SnowLLM-Kernels version.")
    return size


@operator
def mtp_head_proxy_q2(raw, hidden, vocab, fmt):
    size = mtp_head_q2_bytes(hidden, vocab, fmt)
    _chk(raw, "MTP head blocks", torch.uint8, lib.snowllm_kquant_gguf_bytes(fmt, vocab, hidden))
    proxy = empty_bytes(size)
    if not raw.is_meta:
        check(lib.snowllm_mtp_head_proxy_q2(_p(raw), _p(proxy), fmt, hidden, vocab, _stream()),
              "mtp_head_proxy_q2")
    return proxy


@operator
def mtp_head_q2(x, proxy, target, logits, workspace):
    rows, hidden = x.shape
    vocab, fmt = logits.shape[1], target.fmt
    _chk(proxy, "MTP Q2 proxy", torch.uint8, mtp_head_q2_bytes(hidden, vocab, fmt))
    _check_refine(x, target, logits, workspace, mtp_head_q2_bytes(hidden, vocab, fmt, workspace=True))
    if not x.is_meta:
        check(lib.snowllm_mtp_head_q2(_p(x), _p(proxy), _p(target.quant), _p(target.meta), _p(logits),
                                      _p(workspace), workspace.nbytes, rows, fmt, hidden, vocab, _stream()),
              "mtp_head_q2")


def _check_refine(x, target, logits, workspace, need):
    rows, hidden = x.shape
    vocab = logits.shape[1]
    fmt = target.fmt
    _chk(x, "MTP head hidden", torch.bfloat16, rows, hidden)
    _chk(logits, "MTP head logits", torch.float32, rows, vocab)
    _chk(target.quant, "MTP head codes", torch.uint8, lib.snowllm_kquant_quant_bytes(fmt, vocab, hidden))
    _chk(target.meta, "MTP head scales", torch.uint8, lib.snowllm_kquant_meta_bytes(fmt, vocab, hidden))
    _chk(workspace, "MTP head workspace", torch.uint8)
    if workspace.nbytes < need:
        raise SnowLLMError("MTP head refinement workspace is too small")


@operator
def mtp_head_refine(x, target, logits, workspace):
    rows, hidden = x.shape
    vocab, fmt = logits.shape[1], target.fmt
    _check_refine(x, target, logits, workspace, mtp_head_refine_bytes(hidden, vocab, fmt))
    if not x.is_meta:
        check(_mtp_head_op("snowllm_mtp_head_refine", fmt, _p(x), _p(target.quant), _p(target.meta),
                           _p(logits), _p(workspace), workspace.nbytes, rows, hidden, vocab, _stream()),
              "mtp_head_refine")
