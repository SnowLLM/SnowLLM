# SPDX-License-Identifier: Apache-2.0
from array import array
import ctypes
from functools import lru_cache

from .._capi import ABI_VERSION, SnowLLMError, lib


@lru_cache(256)
def _params(values):
    return (ctypes.c_int64 * len(values))(*values) if values else None


class Query:
    __slots__ = ("kind", "mode")

    def __init__(self, kind, mode):
        self.kind = kind
        self.mode = mode

    def __call__(self, rows, *args):
        return self._exact(rows, args, lib.snowllm_active_geometry(), lib.snowllm_active_draft())

    def cache_key(self):
        return self, lib.snowllm_active_geometry(), lib.snowllm_active_draft()

    @lru_cache(4096)
    def _exact(self, rows, args, geometry, draft):
        params = args + self.mode
        return lib.snowllm_workspace_bytes(self.kind, rows, _params(params), len(params), None, 0)

    def extend(self, sizes, rows, args):
        params = args + self.mode
        filled = len(sizes) - 1
        if filled >= rows:
            return
        # Publish only finished entries. ctypes releases the GIL during the native call.
        tail = array("q", [0]) * (rows - filled + 1)
        tail[0] = sizes[-1]
        peak = lib.snowllm_workspace_bytes(self.kind, rows, _params(params), len(params),
                                            tail.buffer_info()[0], filled)
        if peak < 0:
            raise SnowLLMError(f"invalid workspace query {self.kind} for {rows} rows, {params}")
        sizes.extend(tail[len(sizes) - filled:])


def _query(kind, legacy, *mode, swap=False):
    if ABI_VERSION >= 100:
        return Query(kind, mode)
    fn = getattr(lib, "snowllm_" + legacy, None)
    if fn is None or not swap:
        return fn
    return lambda rows, first, *args: fn(first, rows, *args)


gemm_bf16_a = _query(1, "gemm_bf16_a_ws_bytes", 0)
gemm_kquant_a = _query(1, "gemm_kquant_a_ws_bytes", 1)
inference_moe = _query(2, "inference_moe_workspace_bytes")
moe_full = _query(2, "moe_workspace_bytes", -1)
moe_cache = _query(3, "moe_cache_workspace_bytes")
moe_router = _query(4, "moe_router_shuffle_bytes")
vq_moe = _query(5, "vq_moe_workspace_bytes", 0)
vq_moe_normalized = _query(5, "vq_moe_normalized_workspace_bytes", 1)
qkv_proj = _query(6, "qkv_proj_scratch_bytes")
attn_oproj = _query(7, "attn_out_scale_oproj_scratch_bytes")
lm_head = _query(8, "lm_head_scratch_bytes")
fused_mlp = _query(9, "fused_mlp_workspace_bytes")
fused_linear_attn = _query(10, "fused_linear_attn_workspace_bytes")
paged_attention = _query(11, "paged_attention_scratch_bytes")
paged_prepared = _query(12, "paged_attention_prepared_bytes")
paged_decode = _query(13, "paged_decode_workspace_size", 0, swap=True)
draft_paged_attn = _query(13, "draft_paged_attn_workspace_size", 1, swap=True)
draft_projections = _query(14, "draft_projections_workspace_bytes")
draft_select = _query(15, "draft_select_scratch_bytes")
draft_mlp_activation = _query(16, "draft_mlp_activation_workspace_bytes")
dspark_context = _query(17, "dspark_context_workspace_bytes")
dspark_markov = _query(18, "dspark_markov_workspace_bytes")
dspark_mxfp4 = _query(19, "dspark_mxfp4_workspace_bytes")
mtp_fc = _query(20, "mtp_fc_scratch_bytes")
mtp_norm_project = _query(21, "mtp_norm_project_workspace_bytes")
qwen4exp_hc_mix = _query(22, "qwen4exp_hc_mix_ws_bytes")
qwen4exp_hc_qkv = _query(23, "qwen4exp_hc_qkv_ws_bytes")
qwen4exp_hc_linear = _query(24, "qwen4exp_hc_linear_ws_bytes")
qwen4exp_qsa_produce = _query(25, "qwen4exp_qsa_produce_workspace_bytes")
ple_project = _query(26, "ple_project_workspace_bytes")
glm_sparse_attention = _query(27, "glm_sparse_attention_workspace_bytes")
glm_hc_norm_proj = _query(28, "glm_hc_norm_proj_workspace_bytes")
dsv4_norm_proj = _query(29, "dsv4_norm_proj_scratch_bytes", 0, swap=True)
dsv4_norm_proj_kquant = _query(29, "dsv4_norm_proj_kquant_scratch_bytes", 1, swap=True)
dsv4_attn_fanout = _query(30, "dsv4_attn_fanout_scratch_bytes")
dsv4_q_proj = _query(31, "dsv4_q_proj_scratch_bytes")
dsv4_o_proj = _query(32, "dsv4_o_proj_scratch_bytes")
dsv4_proj = _query(33, "dsv4_proj_scratch_bytes", swap=True)
dsv4_partials = _query(34, "dsv4_narrow_proj_partials_bytes", swap=True)
dsv4_mla_split = _query(35, "dsv4_mla_split_workspace_bytes")
dsv4_attention = _query(36, "dsv4_attention_scratch_bytes")
dsv41_projection = _query(37, "dsv41_projection_workspace_bytes", swap=True)
dsv41_attention = _query(38, "dsv41_attention_scratch_bytes")
indexer_select = _query(39, "indexer_select_scratch_bytes")
sampling = _query(40, "sampling_workspace_bytes")
vision_gemm_scratch = _query(41, "vision_gemm_scratch_bytes")
vision_gemm = _query(42, "vision_gemm_workspace_bytes")
vision_projection = _query(43, "vision_projection_workspace_bytes")
auxiliary_gemm_half = _query(44, "auxiliary_gemm_half_workspace_bytes")
gemma4_route = _query(45, "gemma4_route_workspace_bytes")
gemma4_verify = _query(46, "gemma4_verify_workspace", swap=True)
gemma4_prefill_oproj = _query(47, "gemma4_prefill_oproj_workspace")
inkling_logits = _query(48, "inkling_logits_workspace_bytes")
inkling_dense = _query(49, "inkling_dense_workspace_bytes")
inkling_attention = _query(50, "inkling_attention_workspace_bytes")
lfm2_qkv = _query(51, "lfm2_qkv_workspace_bytes")
