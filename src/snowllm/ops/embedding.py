# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .allocation import result_tensor
from .inference import _run_head
from .operation import operator
from snowllm import tensor as st

from .._capi import ABI_VERSION, SnowLLMError, check, lib
from ._common import _kquant_sizes, _pack_matrix, geo, empty_bytes, _chk, _p, _shuffle, _passthru, _stream
from .moe import KQuantExpertWeight


@operator
def lm_head_shuffle_weight(w: st.Tensor) -> st.Tensor:
    _chk(w, "lm_head w", st.bfloat16)
    return _shuffle(w, "lm_head_shuffle_weight", geo().hidden)


@operator
def gather_embedding(input_ids: st.Tensor, weight: st.Tensor, out: st.Tensor | None = None,
                     *, arena=None) -> st.Tensor:
    M = input_ids.numel()
    _chk(input_ids, "input_ids", st.int64)
    _chk(weight, "embed weight", st.bfloat16)
    out = result_tensor(out, input_ids, M, weight.shape[1], arena=arena)
    _chk(out, "out", st.bfloat16, M, weight.shape[1])
    check(lib.snowllm_gather_embedding(_p(input_ids), _p(weight), _p(out), M, _stream()),
          "gather_embedding")
    return out


@operator
def gather_embedding_q4_k(input_ids: st.Tensor, weight: st.Tensor, out: st.Tensor | None = None,
                          *, arena=None) -> st.Tensor:
    if weight.ndim != 2 or weight.shape[1] % 144:
        raise SnowLLMError("Q4_K embedding needs whole 144-byte blocks per row")
    out = result_tensor(out, input_ids, input_ids.numel(), weight.shape[1] // 144 * 256, arena=arena)
    if out.ndim != 2 or out.shape[1] == 0 or weight.shape[0] == 0:
        raise SnowLLMError("Q4_K embedding needs matrix weights and a positive hidden size and vocabulary")
    rows, hidden = out.shape
    _chk(input_ids, "Q4_K embedding ids", st.int64, rows)
    _chk(out, "Q4_K embedding output", st.bfloat16, rows, hidden)
    if hidden % 256:
        raise SnowLLMError("Q4_K embedding hidden size must be divisible by 256")
    _chk(weight, "Q4_K embedding weight", st.uint8, weight.shape[0], hidden // 256 * 144)
    if weight.storage_offset() % 2 or out.storage_offset() % 2:
        raise SnowLLMError("Q4_K embedding needs aligned weight blocks and BF16 output pairs")
    check(lib.snowllm_gather_embedding_q4_k(_p(input_ids), _p(weight), _p(out), rows,
          weight.shape[0], hidden, _stream()), "gather_embedding_q4_k")
    return out


@operator
def gather_embedding_packed(ids, weight, vocab, hidden, scale):
    from .allocation import empty
    from .gemm import kquant_bytes
    _chk(ids, "packed embedding ids", st.int64)
    if ids.ndim != 1 or vocab % 32 or not lib.snowllm_packed_embedding_supported(weight.fmt, vocab, hidden):
        raise SnowLLMError("invalid packed embedding shape or format")
    codes, metadata, _ = kquant_bytes(weight.fmt, vocab, hidden)
    _chk(weight.quant, "packed embedding codes", st.uint8, codes)
    _chk(weight.meta, "packed embedding scales", st.uint8, metadata)
    if ids.device != weight.quant.device or ids.device != weight.meta.device:
        raise SnowLLMError("packed embedding tensors must share a device")
    out = empty(ids.numel(), hidden, dtype=st.float32, device=ids.device)
    if not ids.is_meta:
        check(lib.snowllm_gather_embedding_packed(weight.fmt, _p(ids), _p(weight.quant), _p(weight.meta),
              _p(out), codes, metadata, ids.numel(), vocab, hidden, scale, _stream()), "gather_embedding_packed")
    return out


lm_head_scratch_bytes = _passthru("lm_head_scratch_bytes", _workspace.lm_head)


@operator
def lm_head_kquant_shuffle_weight(blocks: st.Tensor, fmt: int) -> KQuantExpertWeight:
    from .moe import KQuantExpertWeight
    n, k = geo().vocab_size, geo().hidden
    codes, metadata, want = _kquant_sizes(fmt, n, k)
    if blocks.numel() != want:
        raise SnowLLMError(f"lm_head: {blocks.numel()} bytes of blocks, the format wants {want}")
    quant = empty_bytes(codes)
    meta = empty_bytes(metadata)
    _pack_matrix("lm_head_kquant_shuffle_weight", blocks, quant, n, k, fmt, meta)
    return KQuantExpertWeight(quant, meta, fmt)


@operator
def lm_head_kquant(hidden: st.Tensor, w: KQuantExpertWeight, logits: st.Tensor,
                   scratch: st.Tensor | None) -> None:
    _chk(hidden, "hidden", st.bfloat16)
    _run_head(hidden, w, logits, scratch)


@operator
def lm_head(hidden: st.Tensor, w: st.Tensor, logits: st.Tensor,
            scratch: st.Tensor | None) -> None:
    _chk(hidden, "hidden", st.bfloat16)
    _run_head(hidden, w, logits, scratch)


def _pack_proxy(raw, proxy, fmt, hidden, vocab, bits):
    if ABI_VERSION >= 98:
        status = lib.snowllm_pack_proxy_weight(_p(raw), _p(proxy), fmt, hidden, vocab, bits, _stream())
    elif bits == 2:
        status = lib.snowllm_mtp_head_proxy_q2(_p(raw), _p(proxy), fmt, hidden, vocab, _stream())
    else:
        status = lib.snowllm_mtp_head_proxy_q4_kquant(fmt, _p(raw), _p(proxy), hidden, vocab, _stream())
    check(status, "pack_proxy_weight")


def mtp_head_refine_bytes(hidden, vocab, fmt=8):
    size = lib.snowllm_mtp_head_refine_bytes_kquant(fmt, hidden, vocab)
    if size < 0:
        raise SnowLLMError(f"unsupported MTP head format {fmt} or dimensions {vocab} x {hidden}")
    return size


@operator
def mtp_head_proxy_q4(raw: st.Tensor, hidden: int, vocab: int, fmt: int = 8):
    mtp_head_refine_bytes(hidden, vocab, fmt)
    _chk(raw, "MTP head blocks", st.uint8, _kquant_sizes(fmt, vocab, hidden)[2])
    q4 = empty_bytes(_kquant_sizes(4, vocab, hidden)[2])
    if not raw.is_meta:
        _pack_proxy(raw, q4, fmt, hidden, vocab, 4)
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
    _chk(raw, "MTP head blocks", st.uint8, _kquant_sizes(fmt, vocab, hidden)[2])
    proxy = empty_bytes(size)
    if not raw.is_meta:
        _pack_proxy(raw, proxy, fmt, hidden, vocab, 2)
    return proxy


@operator
def mtp_head_q2(x, proxy, target, logits, workspace):
    rows, hidden = x.shape
    vocab, fmt = logits.shape[1], target.fmt
    _chk(proxy, "MTP Q2 proxy", st.uint8, mtp_head_q2_bytes(hidden, vocab, fmt))
    _check_refine(x, target, logits, workspace, mtp_head_q2_bytes(hidden, vocab, fmt, workspace=True))
    if not x.is_meta:
        check(lib.snowllm_mtp_head_q2(_p(x), _p(proxy), _p(target.quant), _p(target.meta), _p(logits),
                                      _p(workspace), workspace.nbytes, rows, fmt, hidden, vocab, _stream()),
              "mtp_head_q2")


def _check_refine(x, target, logits, workspace, need):
    rows, hidden = x.shape
    vocab = logits.shape[1]
    fmt = target.fmt
    _chk(x, "MTP head hidden", st.bfloat16, rows, hidden)
    _chk(logits, "MTP head logits", st.float32, rows, vocab)
    codes, metadata, _ = _kquant_sizes(fmt, vocab, hidden)
    _chk(target.quant, "MTP head codes", st.uint8, codes)
    _chk(target.meta, "MTP head scales", st.uint8, metadata)
    _chk(workspace, "MTP head workspace", st.uint8)
    if workspace.nbytes < need:
        raise SnowLLMError("MTP head refinement workspace is too small")


@operator
def mtp_head_refine(x, target, logits, workspace):
    rows, hidden = x.shape
    vocab, fmt = logits.shape[1], target.fmt
    _check_refine(x, target, logits, workspace, mtp_head_refine_bytes(hidden, vocab, fmt))
    if not x.is_meta:
        check(lib.snowllm_mtp_head_refine_kquant(fmt, _p(x), _p(target.quant), _p(target.meta),
                           _p(logits), _p(workspace), workspace.nbytes, rows, hidden, vocab, _stream()),
              "mtp_head_refine")
