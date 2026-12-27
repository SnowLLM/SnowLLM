# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from . import _workspace
from .allocation import result_tensor, scratch_buffer
from .operation import operator
from snowllm import tensor as st

from .._capi import SnowLLMError, check, lib
from ._common import geo, _chk, _p, _shuffle, _passthru, _stream


@operator
def mtp_fc_shuffle_w(w: st.Tensor) -> st.Tensor:
    _chk(w, "mtp fc w", st.bfloat16, w.shape[0], 2 * w.shape[0])
    return _shuffle(w, "mtp_fc_shuffle_w")


mtp_fc_scratch_bytes = _passthru("mtp_fc_scratch_bytes", _workspace.mtp_fc)


@operator
def mtp_pre_fc(embed: st.Tensor, hidden: st.Tensor, gamma_embed: st.Tensor,
               gamma_hidden: st.Tensor, out: st.Tensor | None = None, eps: float | None = None, *,
               round_before_weight: bool = False, arena=None) -> st.Tensor:
    """Normalize both inputs and concatenate, optionally rounding before gamma."""
    if eps is None:
        raise TypeError("mtp_pre_fc requires eps")
    M, H = embed.shape
    if H != geo().hidden:
        raise SnowLLMError(f"MTP input width must match the active geometry ({geo().hidden})")
    _chk(embed, "embed", st.bfloat16, M, H)
    _chk(hidden, "hidden", st.bfloat16, M, H)
    _chk(gamma_embed, "gamma_embed", st.bfloat16, H)
    _chk(gamma_hidden, "gamma_hidden", st.bfloat16, H)
    out = result_tensor(out, embed, M, 2 * H, arena=arena)
    _chk(out, "out", st.bfloat16, M, 2 * H)
    check(lib.snowllm_mtp_pre_fc(_p(embed), _p(hidden), _p(gamma_embed), _p(gamma_hidden), _p(out),
                                 M, eps, round_before_weight, _stream()), "mtp_pre_fc")
    return out


@operator
def mtp_fc(x: st.Tensor, w_shuffled: st.Tensor, a_scratch: st.Tensor | None = None,
           out: st.Tensor | None = None, decode: bool = False, *, arena=None) -> st.Tensor:
    M, K = x.shape
    _chk(x, "x", st.bfloat16, M, K)
    out = result_tensor(out, x, M, K // 2, arena=arena)
    _chk(out, "out", st.bfloat16, M, K // 2)
    need = mtp_fc_scratch_bytes(M) if a_scratch is None else 0
    with scratch_buffer(a_scratch, need, x.device, arena) as ws:
        check(lib.snowllm_mtp_fc(_p(x), _p(w_shuffled), _p(ws), _p(out), M, int(decode), _stream()),
              "mtp_fc")
    return out
