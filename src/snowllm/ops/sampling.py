# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .operation import operator, geometry_cache, workspace_capacity
from .allocation import empty
from snowllm import tensor as st

from .. import snow
from .._capi import SnowLLMError, check, lib
from ._common import _chk, _p, _stream


@operator
def uniform_(out, generator):
    n = out.numel()
    _chk(out, "uniform output", st.float32, n)
    if not n:
        return out
    props = st.cuda.get_device_properties(out.device)
    grid = min((n + 255) // 256, props.multi_processor_count * (props.max_threads_per_multi_processor // 256))
    advance = -(-n // (grid * 256 * 4)) * 4
    if st.cuda.is_current_stream_capturing():
        raise RuntimeError("draw random values before graph capture and refresh them before each replay")
    # A generator shared with tensor.rand may be partway through a four-value block.
    offset = generator.get_offset()
    if offset < 0:
        raise ValueError("invalid random stream offset")
    offset = (offset + 3) & ~3
    if offset + advance > 1 << 64:
        raise ValueError("random stream offset overflow")
    check(lib.snowllm_sampling_uniform(_p(out), n, generator.initial_seed(), offset, grid,
                                      _stream()), "sampling_uniform")
    generator.set_offset(offset + advance)
    return out


@geometry_cache
@operator
def sample_workspace_bytes(batch, vocab, width, *, reserve=False):
    return workspace_capacity('sampling', batch, _workspace.sampling,
                              vocab, width, reserve=reserve)


@operator
def sample(logits: st.Tensor, top_k: st.Tensor, top_p: st.Tensor,
           temperature: st.Tensor, width: int, generator: st.Generator | None = None,
           uniform: st.Tensor | None = None, out: st.Tensor | None = None,
           workspace: st.Tensor | None = None) -> st.Tensor:
    B, V = logits.shape
    _chk(logits, "logits", st.float32, B, V)
    _chk(top_k, "top_k", st.int32, B)
    _chk(top_p, "top_p", st.float32, B)
    _chk(temperature, "temperature", st.float32, B)
    width = int(width)
    workspace_bytes = sample_workspace_bytes(B, V, width)
    if workspace is None:
        workspace = empty(workspace_bytes, dtype=st.uint8, device=logits.device)
    _chk(workspace, "sampling workspace", st.uint8)
    if workspace.nbytes < workspace_bytes:
        raise ValueError(f"sampling needs {workspace_bytes} workspace bytes")
    if out is None:
        out = empty(B, dtype=st.int64, device="cuda")
    _chk(out, "sample output", st.int64, B)
    if uniform is None:
        uniform = snow.rand(B, dtype=st.float32, device="cuda", generator=generator)
    _chk(uniform, "uniform", st.float32, B)
    if B == 0:
        return out
    check(lib.snowllm_sampling_sample(_p(logits), _p(top_k), _p(top_p), _p(temperature),
          _p(uniform), _p(out), _p(workspace), workspace.nbytes, B, V, width, _stream()),
          "sampling_sample")
    return out


@operator
def argmax(logits: st.Tensor, *, out: st.Tensor | None = None) -> st.Tensor:
    B, V = logits.shape
    _chk(logits, "logits", st.float32, B, V)
    tok = empty(B, dtype=st.int64, device="cuda") if out is None else out
    _chk(tok, "argmax output", st.int64, B)
    check(lib.snowllm_sampling_argmax(_p(logits), _p(tok), B, V, _stream()), "argmax")
    return tok


@operator
def probabilities(logits, top_k, top_p, temperature, width, out, indices, workspace):
    rows, vocab = logits.shape
    _chk(logits, "logits", st.float32, rows, vocab)
    _chk(top_k, "top_k", st.int32, rows)
    _chk(top_p, "top_p", st.float32, rows)
    _chk(temperature, "temperature", st.float32, rows)
    _chk(out, "probabilities", st.float32, rows, width)
    _chk(indices, "indices", st.int64, rows, width)
    _chk(workspace, "sampling workspace", st.uint8)
    if workspace.nbytes < sample_workspace_bytes(rows, vocab, width):
        raise SnowLLMError("sampling probability workspace is too small")
    dense = workspace.view(st.float32)[:rows * vocab].view(rows, vocab)
    check(lib.snowllm_sampling_softmax(_p(logits), _p(dense), rows, vocab, _p(temperature),
                                      _stream()), "sampling_softmax")
    check(lib.snowllm_sampling_topk_topp(_p(dense), _p(out), _p(indices), rows, vocab, width,
                                        _p(top_k), _p(top_p), _stream()), "sampling_topk_topp")


@operator
def mask_tokens(logits, ids):
    _chk(logits, "logits row", st.float32, logits.numel())
    _chk(ids, "banned token ids", st.int64, ids.numel())
    if not hasattr(lib, "snowllm_sampling_mask_tokens"):
        logits.index_fill_(0, ids, float("-inf"))
        return
    check(lib.snowllm_sampling_mask_tokens(_p(logits), _p(ids), ids.numel(), logits.numel(),
                                          _stream()), "sampling_mask_tokens")


@operator
def penalties(logits, ids, counts, presence, frequency, repetition):
    _chk(logits,"penalty logits",st.float32,logits.numel())
    _chk(ids,"penalty token IDs",st.int64,ids.numel())
    _chk(counts,"penalty counts",st.int32,ids.numel())
    check(lib.snowllm_sampling_penalties(_p(logits),_p(ids),_p(counts),ids.numel(),logits.numel(),
          presence,frequency,repetition,_stream()),"sampling_penalties")
