# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import ctypes
import glob
import importlib.util
import os
import sys
from ctypes import POINTER, c_char_p, c_float, c_int, c_int64, c_void_p

from ._platform import HIP_RUNTIME_GLOBS, WINDOWS, WINDOWS_PAGEFILE_HINT, hip_runtimes
from ._rocm import profiler_requested
from .errors import SnowLLMError

_PROFILER_ENV = ("SNOWLLM_TRACE", "SNOWLLM_TORCH_PROFILER_DIR", "HSA_TOOLS_LIB", "ROCP_TOOL_LIBRARIES",
                 "ROCPROFILER_REGISTER_LIBRARY", "ROCPROF_KERNEL_TRACE")
# ROCr can spin at idle after rocprofiler registers its queue signals.
if not (profiler_requested(sys.argv)
        or (sys.platform != 'linux' and '--managed-worker' in sys.argv)
        or any(os.environ.get(v) for v in _PROFILER_ENV)):
    os.environ.setdefault("HSA_TOOLS_DISABLE_REGISTER", "1")

os.environ.setdefault("ROCSHMEM_DEBUG_LEVEL", "NONE")

__all__ = ["SnowLLMError", "build_geometry", "draft_count", "draft_name", "draft_shape", "lib",
           "select_draft", "select_geometry", "geometry_id", "geometry_name", "synchronize",
           "assert_single_hip_runtime", "GEO_QWEN36_35B_A3B", "GEO_QWEN36_27B",
           "GEO_DEEPSEEK_V4_FLASH", "GEO_QWEN38_FLASH_NEXT", "GEO_GLM53_FLASH", "GEO_DEEPSEEK_V41_FLASH", "GEO_LFM25_8B_A1B", "GEO_MINERU_12B", "GEO_INKLING2_MINI", "GEO_QWEN4_35B_A3B", "GEO_MINICPM5_MOE"]

GEO_QWEN36_35B_A3B = 0
GEO_QWEN36_27B = 1
GEO_DEEPSEEK_V4_FLASH = 2
GEO_QWEN38_FLASH_NEXT = 3
GEO_GLM53_FLASH = 4
GEO_DEEPSEEK_V41_FLASH = 5
GEO_LFM25_8B_A1B = 6
GEO_MINERU_12B = 7
GEO_INKLING2_MINI = 8
GEO_QWEN4_35B_A3B = 9
GEO_MINICPM5_MOE = 10


class BuildGeometry(ctypes.Structure):
    _fields_ = [
        (n, c_int64)
        for n in (
            "hidden", "num_heads", "num_kv_heads", "head_size", "block_size", "vocab_size",
            "qkv_proj_n", "qkv_q_head_stride", "qkv_off_scale", "qkv_off_k", "qkv_off_v",
            "lin_num_k_heads", "lin_num_v_heads", "lin_head_k", "lin_head_v", "lin_key_dim",
            "lin_value_dim", "lin_conv_dim", "lin_conv_k", "lin_conv_state", "lin_in_proj_n",
            "lin_in_proj_n_pad",
            "lin_in_proj_ba_n_pad", "lin_off_qkv", "lin_off_z", "lin_off_b", "lin_off_a",
            "moe_num_experts", "moe_shared_expert", "moe_num_slabs", "moe_topk", "moe_topk_all",
            "moe_inter", "sampling_max_k", "lm_head_decode_max_m", "mlp_inter",
            "mlp_gate_up_n",
        )
    ]


def build_geometry() -> BuildGeometry:
    g = BuildGeometry()
    lib.snowllm_model_config(ctypes.byref(g))
    return g


DRAFT_SHAPE_FIELDS = ("hidden", "num_layers", "num_heads", "num_kv_heads", "head_size",
                      "intermediate", "num_taps")


class DraftShape(ctypes.Structure):
    _fields_ = [(n, c_int64) for n in DRAFT_SHAPE_FIELDS]


def select_draft(shape: DraftShape) -> int:
    return int(lib.snowllm_select_draft(ctypes.byref(shape)))


def draft_count() -> int:
    return int(lib.snowllm_draft_count())


def draft_shape(i: int) -> DraftShape | None:
    s = DraftShape()
    return None if lib.snowllm_draft_shape(int(i), ctypes.byref(s)) else s


def draft_name(i: int) -> str:
    buf = ctypes.create_string_buffer(64)
    lib.snowllm_draft_name(int(i), buf, 64)
    return buf.value.decode()


def select_geometry(geo: int) -> None:
    if lib.snowllm_select_geometry(int(geo)) != 0:
        raise SnowLLMError(
            f"this build has no geometry {geo}; it carries "
            + ", ".join(f"{i} ({geometry_name(i)})"
                        for i in (GEO_QWEN36_35B_A3B, GEO_QWEN36_27B,
                                  GEO_DEEPSEEK_V4_FLASH, GEO_QWEN38_FLASH_NEXT, GEO_GLM53_FLASH,
                                  GEO_DEEPSEEK_V41_FLASH, GEO_LFM25_8B_A1B, GEO_MINERU_12B, GEO_INKLING2_MINI,
                                  GEO_QWEN4_35B_A3B, GEO_MINICPM5_MOE)
                        if geometry_name(i))
        )


def geometry_id() -> int:
    return int(lib.snowllm_active_geometry())


def geometry_name(geo: int) -> str:
    buf = ctypes.create_string_buffer(64)
    lib.snowllm_geometry_name(int(geo), buf, 64)
    return buf.value.decode()


def _find_lib() -> str:
    from .config import library_path
    try:
        configured, _ = library_path()
    except (OSError, ValueError) as exc:
        raise SnowLLMError(str(exc)) from exc
    if configured:
        return configured
    try:
        import snowllm_kernels
    except ModuleNotFoundError as e:
        if e.name != "snowllm_kernels":
            raise
        raise SnowLLMError(
            "the snowllm-kernels package is not installed, so there are no kernels to call. "
            "`pip install snowllm-kernels` (it carries libsnowllm.so and needs no compiler), or "
            "point SNOWLLM_LIB at a libsnowllm.so you built yourself."
        ) from e
    lib = str(snowllm_kernels.LIB)
    if not os.path.exists(lib):
        raise SnowLLMError(
            f"snowllm-kernels resolved to {os.path.dirname(snowllm_kernels.__file__)} but there is "
            f"no libsnowllm.so at {lib}. Reinstall the wheel, or point SNOWLLM_LIB at a "
            f"libsnowllm.so."
        )
    return lib


def _preload_hip_runtime() -> None:
    for pkg, pattern in HIP_RUNTIME_GLOBS:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.submodule_search_locations:
            continue
        found = sorted(glob.glob(os.path.join(spec.submodule_search_locations[0], pattern)))
        if not found:
            continue
        try:
            ctypes.CDLL(found[0], mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
        return


_preload_hip_runtime()
_lib_path = _find_lib()
try:
    import snowllm_kernels as _kernels
except ModuleNotFoundError as exc:
    if exc.name != "snowllm_kernels":
        raise
    _kernels = None
try:
    lib = getattr(_kernels, "load_library", ctypes.CDLL)(_lib_path)
except OSError as exc:
    raise SnowLLMError(f"cannot load kernel library {_lib_path}: {exc}") from exc
_lib_path = lib._name

ABI_VERSION = 95


def _check_abi() -> int:
    try:
        lib.snowllm_abi_version.restype = c_int
        got = lib.snowllm_abi_version()
    except AttributeError:
        got = 0
    if got != ABI_VERSION:
        raise SnowLLMError(
            f"ABI mismatch: this snowllm expects {ABI_VERSION}, "
            f"{_lib_path} provides {got or 'no version at all'}. Rebuild the one that is stale."
        )
    return got


ABI_VERSION = _check_abi()

class Stream:
    pass


P, S = c_void_p, Stream
_SIGS = [
    ("snowllm_tensor_copy", c_int, [P]*5+[c_int]*3+[S]),
    ("snowllm_copy_from_host", c_int, [P,P,c_int64,S]),
    ("snowllm_sampling_uniform", c_int, [P]+[c_int64]*3+[c_int,S]),
    ("snowllm_dsv41_hc_init", c_int, [P,P,c_int64,c_int64,S]),
    ("snowllm_dsv4_attention_scratch_bytes", c_int64, [c_int64,c_int]),
    ("snowllm_dsv4_attention", c_int, [P,P,P,c_int64,S]),
    ("snowllm_dsv41_fp4_row_bytes", c_int64, [c_int]),
    ("snowllm_dsv41_fp4_pack", c_int, [P,c_int64,P,P,c_int64,c_int64,c_int,P,P,P,S]),
    ("snowllm_dsv41_fp4_unpack", c_int, [P,P,P,c_int64,c_int64,c_int,S]),
    ("snowllm_dsv41_fp8_quant", c_int, [P,c_int64,S]),
    ("snowllm_dsv41_attention", c_int, [P]*11+[c_int64]+[c_int]*5+[S]),
    ("snowllm_dsv41_hc_mixes", c_int, [P]*3+[c_int64,c_int,c_float,S]),
    ("snowllm_dsv41_index_scores", c_int, [P]*9+[c_int64]*3+[c_int,c_int64,c_int,S]),
    ("snowllm_dsv41_candidate_scores", c_int, [P]*7+[c_int64]*3+[c_int,S]),
    ("snowllm_dsv41_engram_unpack", c_int, [P,P,c_int64,S]),
    ("snowllm_dsv41_engram_gate", c_int, [P]*4+[c_int64,c_int,c_float,S]),
    ("snowllm_paged_attention_scratch_bytes", c_int64, [c_int64,c_int64,c_int]),
    ("snowllm_paged_attention_varlen", c_int, [c_int,c_int64,c_int]),
    ("snowllm_paged_attention", c_int, [P,P,c_int64,S]),
    ("snowllm_dsv4_projection_plan", c_int, [c_int64]*4+[P]),
    ("snowllm_attn_output_plan", c_int, [c_int64,c_int,c_int,P]),
    ("snowllm_attn_output_gate", P, [P,c_int,c_int]),
    ("snowllm_attn_output_destination", P, [P,P,c_int64]),
    ("snowllm_attn_output_project", c_int, [P,P,c_int64,P,P,P,P,c_int,P,P,c_int64,c_int,c_int,S]),
    ("snowllm_draft_mlp_activation_workspace_bytes", c_int64, [c_int64,c_int,c_int]),
    ("snowllm_draft_projection_shape", c_int, [c_int,P]),
    ("snowllm_draft_projection_plan", c_int, [c_int,P,c_int64,P]),
    ("snowllm_draft_projections_workspace_bytes", c_int64, [c_int64]),
    ("snowllm_draft_projection", c_int, [c_int,P,P,P,P,c_int64,c_int64,S]),
    ("snowllm_draft_mlp_activation", c_int, [P,P,P,P,c_int,P,P,c_int64,c_int64,S]),
    ("snowllm_glm_dense_projection_workspace_bytes", c_int64, [c_int]*4),
    ("snowllm_glm_dense_projection", c_int, [P]*4+[c_int64]+[c_int]*5+[S]),
    ("snowllm_model_config", None, [POINTER(BuildGeometry)]),
    ("snowllm_select_draft", c_int, [POINTER(DraftShape)]),
    ("snowllm_active_draft", c_int, []),
    ("snowllm_draft_count", c_int64, []),
    ("snowllm_draft_shape", c_int, [c_int, POINTER(DraftShape)]),
    ("snowllm_draft_name", c_int64, [c_int, c_char_p, c_int64]),
    ("snowllm_select_geometry", c_int, [c_int]),
    ("snowllm_active_geometry", c_int, []),
    ("snowllm_geometry_name", c_int64, [c_int, c_char_p, c_int64]),
    ("snowllm_kv_block_sizes", c_int64, [c_void_p, c_int64]),
    ("snowllm_shuffle_bytes", c_int64, [c_int64]),
    ("snowllm_sampling_max_k", c_int64, []),
    ("snowllm_error_string", c_char_p, [c_int]),
    ("snowllm_synchronize", c_int, [S]),

    ("snowllm_qkv_proj_shuffle_w", c_int, [P, P, S]),
    ("snowllm_qkv_proj_index_shuffle_w", c_int, [P, P, S]),
    ("snowllm_qkv_proj_scratch_bytes", c_int64, [c_int64]),
    ("snowllm_qkv_proj_shuffle_w_fp8", c_int, [P, P, S]),
    ("snowllm_attn_out_scale_oproj_shuffle_w", c_int, [P, P, S]),
    ("snowllm_attn_out_scale_oproj_scratch_bytes", c_int64, [c_int64]),
    ("snowllm_attn_out_scale_oproj_shuffle_w_fp8", c_int, [P, P, S]),
    ("snowllm_linear_in_proj_shuffle_w", c_int, [P, P, S]),
    ("snowllm_linear_out_proj_shuffle_w", c_int, [P, P, S]),
    ("snowllm_linear_out_proj_shuffle_w_fp8", c_int, [P, P, S]),
    ("snowllm_linear_in_proj_qz_shuffle_w_fp8", c_int, [P, P, S]),
    ("snowllm_qkv_proj_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_qkv_proj_qk_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_qkv_proj_v_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_qkv_proj_q_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_qkv_proj_kv_shuffle_w", c_int, [P, P, S]),
    ("snowllm_attn_out_scale_oproj_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_linear_in_proj_qz_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_linear_in_proj_qkv_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_linear_in_proj_z_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_linear_out_proj_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_linear_in_proj_ba_shuffle_w", c_int, [P, P, S]),
    ("snowllm_fused_linear_attn_workspace_bytes", c_int64, [c_int64, c_int]),
    ("snowllm_linear_attn_checkpoint_rows", c_int64, [c_int64, c_int64, c_int64]),
    ("snowllm_mtp_fc_shuffle_w", c_int, [P, P, S]),
    ("snowllm_mtp_fc_scratch_bytes", c_int64, [c_int64]),
    ("snowllm_mtp_pre_fc", c_int, [P, P, P, P, P, c_int64, c_float, c_int, S]),
    ("snowllm_mtp_fc", c_int, [P, P, P, P, c_int64, c_int, S]),
    ("snowllm_draft_proj_shuffle_w", c_int, [c_int, P, P, S]),
    ("snowllm_draft_proj_scratch_bytes", c_int64, [c_int, c_int64, c_int]),
    ("snowllm_draft_proj", c_int, [c_int, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_draft_swiglu", c_int, [P, c_int64, P, c_int64, S]),
    ("snowllm_draft_gate_up_swiglu", c_int, [P, P, P, P, c_int, P, c_int64, S]),
    ("snowllm_draft_proj_shuffle_w_kquant", c_int, [c_int, c_int, P, P, P, S]),
    ("snowllm_draft_proj_kquant", c_int, [c_int, c_int, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_draft_dyn_conv", c_int, [P, P, P, P, c_int64, c_int64, c_int, S]),
    ("snowllm_draft_select_scratch_bytes", c_int64, [c_int64]),
    ("snowllm_draft_select", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, S]),
    ("snowllm_draft_sample", c_int, [P]*12 + [c_int64]*4 + [S]),
    ("snowllm_draft_reject", c_int, [P]*10 + [c_int64]*4 + [S]),
    ("snowllm_draft_rope_cos_sin", c_int, [P, P, P, P, c_int64, S]),
    ("snowllm_draft_qk_norm_rope", c_int, [P, c_int64, P, P, P, P, P, P, c_int64, c_float, S]),
    ("snowllm_draft_k_norm_rope", c_int, [P, c_int64, P, P, P, P, c_int64, c_float, S]),
    ("snowllm_draft_norm_rope_store", c_int,
     [P, c_int64, P, P, P, P, P, P, P, P, c_int64, c_float, c_int, c_int64, S]),
    ("snowllm_draft_reshape_and_cache", c_int,
     [P, P, c_int64, c_int64, P, P, P, c_int64, c_int64, S]),
    ("snowllm_draft_paged_attn", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, P, c_float, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_draft_paged_attn_plan", c_int, [P, P, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_draft_paged_attn_workspace_size", c_int64, [c_int64, c_int64]),
    ("snowllm_draft_paged_attn_num_slots", c_int64, [c_int64]),
    ("snowllm_draft_paged_attn_plan_elems", c_int64, [c_int64, c_int64]),
    ("snowllm_gated_delta_rule_advance", c_int,
     [P, P, P, c_int64, P, P, P, P, P, c_int64, c_int64, S]),
    ("snowllm_moe_shuffle_gate_up", c_int, [P, P, P, c_int64, S]),
    ("snowllm_moe_shuffle_down", c_int, [P, P, c_int64, S]),
    ("snowllm_moe_shuffle_gate_up_fused", c_int, [P, P, c_int64, S]),
    ("snowllm_proj_scale_shuffle_fp8", c_int, [P, P, c_int64, c_int64, S]),
    ("snowllm_moe_scale_shuffle_gate_up_fp8", c_int, [P, P, P, c_int64, S]),
    ("snowllm_moe_scale_shuffle_down_fp8", c_int, [P, P, c_int64, S]),
    ("snowllm_moe_shuffle_gate_up_fp8", c_int, [P, P, P, c_int64, S]),
    ("snowllm_moe_shuffle_down_fp8", c_int, [P, P, c_int64, S]),
    ("snowllm_moe_shuffle_router_bytes", c_int64, []),
    ("snowllm_moe_shuffle_router", c_int, [P, P, P, S]),
    ("snowllm_moe_workspace_bytes", c_int64, [c_int64]),

    ("snowllm_lm_head_kquant_gguf_bytes", c_int64, [c_int]),
    ("snowllm_lm_head_kquant_quant_bytes", c_int64, [c_int]),
    ("snowllm_lm_head_kquant_meta_bytes", c_int64, [c_int]),
    ("snowllm_lm_head_kquant_shuffle_weight", c_int, [c_int, P, P, P, S]),
    ("snowllm_lm_head_kquant", c_int, [c_int, P, P, P, P, c_int64, P, S]),

    ("snowllm_kquant_gguf_bytes", c_int64, [c_int, c_int64, c_int64]),
    ("snowllm_kquant_quant_bytes", c_int64, [c_int, c_int64, c_int64]),
    ("snowllm_kquant_meta_bytes", c_int64, [c_int, c_int64, c_int64]),
    ("snowllm_moe_kquant_gate_up_quant_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_kquant_gate_up_meta_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_kquant_down_quant_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_kquant_down_meta_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_kquant_shuffle_gate_up", c_int, [c_int, P, P, P, P, c_int64, S]),
    ("snowllm_moe_kquant_shuffle_down", c_int, [c_int, P, P, P, c_int64, S]),
    ("snowllm_fused_moe_kquant_split", c_int,
     [c_int, c_int, c_int, c_int, P, P, P, P, P, P, P, P, P, P, P, P, c_int64, S]),

    ("snowllm_moe_lowbit_gate_up_p0_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_lowbit_gate_up_p1_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_lowbit_gate_up_p2_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_lowbit_down_p0_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_lowbit_down_p1_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_lowbit_down_p2_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_moe_lowbit_gate_up_stride", c_int64, [c_int64]),
    ("snowllm_moe_lowbit_down_stride", c_int64, [c_int64]),
    ("snowllm_moe_lowbit_shuffle_gate_up", c_int, [c_int, P, P, P, P, P, c_int64, S]),
    ("snowllm_moe_lowbit_shuffle_gate_up_fused", c_int, [c_int, P, P, P, P, c_int64, S]),
    ("snowllm_moe_lowbit_shuffle_down", c_int, [c_int, P, P, P, P, c_int64, S]),
    ("snowllm_fused_moe_lowbit_split", c_int,
     [c_int, c_int, c_int, c_int, P, P, P, P, P, P, P, P, P, P, P, P, P, P, c_int64, S]),
    ("snowllm_fused_moe_lowbit_kquant_down_split", c_int,
     [c_int, c_int, c_int, c_int, P, P, P, P, P, P, P, P, P, P, P, P, P, c_int64, S]),
    ("snowllm_moe_router_tid2eid", c_int, [P, P, P, P, P, P, P, c_int64, S]),
    ("snowllm_moe_router_shuffle_bytes", c_int64, [c_int64]),
    ("snowllm_moe_experts_lowbit_split_tid2eid", c_int,
     [c_int, c_int, c_int, c_int, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, c_int64, S]),
    ("snowllm_lm_head_shuffle_weight", c_int, [P, P, S]),
    ("snowllm_lm_head_scratch_bytes", c_int64, [c_int64]),
    ("snowllm_lm_head", c_int, [P, P, P, c_int64, P, S]),
    ("snowllm_paged_prefill_max_tokens", c_int64, []),
    ("snowllm_paged_decode_workspace_size", c_int64, [c_int64, c_int64]),
    ("snowllm_kv_pool_bytes", None, [c_int64, c_int64, c_int, P, P]),
    ("snowllm_kv_scale_bytes", None, [c_int64, c_int64, P, P]),
    ("snowllm_resolve_slots", c_int, [P, c_int64, P, P, P, c_int64, c_int64, S]),
    ("snowllm_kv_blocks_for", c_int64, [c_int64, c_int64]),
    ("snowllm_linear_state_slots", None, [c_int64, c_int64, c_int64, c_int64, P]),
    ("snowllm_prefill_q_blocks", c_int64, [P, c_int64]),
    ("snowllm_prefill_q_block_map", None, [P, c_int64, P]),
    ("snowllm_moe_variant_force", None, [c_int]),
    ("snowllm_moe_variant_name", c_char_p, [c_int]),
    ("snowllm_paged_window_blocks", c_int64, [c_int64, c_int64, c_int64]),
    ("snowllm_paged_window_view", c_int, [P, c_int64, P, c_int64, c_int64, c_int64, P,
                                          c_int64, P, c_int64, S]),
    ("snowllm_paged_decode_max_q_tokens", c_int64, []),
    ("snowllm_paged_decode_num_slots", c_int64, [c_int64]),
    ("snowllm_paged_decode_plan_elems", c_int64, [c_int64, c_int64]),

    ("snowllm_gather_embedding", c_int, [P, P, P, c_int64, S]),
    ("snowllm_rmsnorm", c_int, [P, P, P, c_int64, c_float, S]),
    ("snowllm_rmsnorm_rows_rounded", c_int,
     [P, P, P, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_dsv4_rmsnorm", c_int,
     [P, P, P, c_int64, c_int64, c_float, c_int64, c_int64, S]),
    ("snowllm_rmsnorm_residual", c_int, [P, P, P, P, c_int64, c_float, S]),
    ("snowllm_qkv_proj", c_int, [P, P, P, c_float, P, P, P, c_int64, c_int, P, P, S]),
    ("snowllm_qkv_proj_fp8", c_int,
     [P, P, P, c_float, P, P, P, P, c_int64, c_int, P, P, S]),
    ("snowllm_qkv_proj_kquant", c_int,
     [c_int, P, P, P, c_float, P, P, P, P, c_int64, c_int, P, P, S]),
    ("snowllm_qkv_proj_q_kv_kquant", c_int,
     [c_int, P, P, P, c_float, P, P, P, P, P, c_int64, c_int, P, P, S]),
    ("snowllm_qkv_proj_pair_kquant", c_int,
     [c_int, c_int, P, P, P, c_float, P, P, P, P, P, P, c_int64, c_int, P, P, S]),
    ("snowllm_qk_norm", c_int, [P, c_int64, P, P, P, P, c_int64, c_float, S]),
    ("snowllm_qk_norm_rope_split_k", c_int,
     [P, c_int64, P, c_int64, P, P, P, P, P, P, c_int64, c_float, S]),
    ("snowllm_qk_norm_rope", c_int, [P, c_int64, P, P, P, P, P, P, c_int64, c_float, S]),
    ("snowllm_latent_norm_store", c_int,
     [P, c_int64, P, P, P, P, P, c_int64, c_int, c_int, c_int, c_float, S]),
    ("snowllm_qk_norm_rope_cache", c_int,
     [P, c_int64, P, c_int64, P, c_int64, P, P, P, P, P, P, P, P, P, P,
      c_int64, c_float, c_int64, S]),
    ("snowllm_attn_out_scale_oproj", c_int, [P, P, c_int64, P, P, P, c_int64, c_int, S]),
    ("snowllm_attn_out_scale_oproj_fp8", c_int, [P, P, c_int64, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_attn_oproj_shuffled_a", c_int, [P, P, P, c_int64, S]),
    ("snowllm_attn_oproj_shuffled_a_fp8", c_int, [P, P, P, P, c_int64, S]),
    ("snowllm_attn_oproj_shuffled_a_kquant", c_int, [c_int, P, P, P, P, c_int64, S]),
    ("snowllm_attn_out_scale_oproj_kquant", c_int,
     [c_int, P, P, c_int64, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_rope_cos_sin_scaled", c_int, [P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_rope_cos_sin", c_int, [P, P, P, P, c_int64, S]),
    ("snowllm_rope_cos_sin_mrope", c_int, [P, P, P, P, c_int64, S]),
    ("snowllm_rope_apply_q", c_int, [P, P, P, c_int64, S]),
    ("snowllm_rope_apply_k", c_int, [P, P, P, c_int64, S]),
    ("snowllm_dsv4_rope_cos_sin", c_int, [P, P, c_float, P, P, c_int64, S]),
    ("snowllm_dsv4_rope_tail", c_int, [P, P, P, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_dsv4_rope_tail_group", c_int,
     [P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_reshape_and_cache", c_int,
     [P, P, c_int64, c_int64, P, P, P, c_int64, c_int64, S]),
    ("snowllm_reshape_and_cache_int8", c_int,
     [P, P, c_int64, c_int64, P, P, P, P, P, c_int64, c_int64, S]),
    ("snowllm_paged_attn_prefill_int8", c_int,
     [P, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_float, c_int64, S, P]),
    ("snowllm_paged_attn_decode_int8", c_int,
     [P, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, P, c_float, c_int64, c_int64, c_int64,
      c_int64, S]),
    ("snowllm_paged_attn_prefill", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_float, c_int64, S, P, P, c_int64,
      c_int64]),
    ("snowllm_dsv4_hc_split_sinkhorn", c_int,
     [P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_dsv4_hc_gate", c_int,
     [P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_dsv4_indexer_weights", c_int,
     [P, P, c_int64, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_dsv4_hc_broadcast", c_int, [P, P, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_dsv4_hc_weighted_sum", c_int,
     [P, P, P, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_dsv4_hc_expand", c_int,
     [P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_qwen4exp_hc_norm", c_int, [P, P, P, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_qwen4exp_hc_up_prepare", c_int, [P, P, P, c_int, c_int, c_int64, c_int64, c_int64, S]),
    ("snowllm_glm_sparse_cache_gather", c_int, [P, P, P, c_int, c_int64, c_int, S]),
    ("snowllm_qwen4exp_hc_mix_ws_bytes", c_int64, [c_int64, c_int64, c_int64, c_int64]),
    ("snowllm_qwen4exp_hc_mix", c_int,
     [P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_float, P, P, S]),
    ("snowllm_qwen4exp_hc_mix_kquant", c_int,
     [c_int, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_float, P, P,
      S]),
    ("snowllm_qwen4exp_hc_lowrank_act", c_int,
     [P, P, c_int64, c_int64, c_int64, c_int, c_int64, S]),
    ("snowllm_qwen4exp_hc_fold", c_int,
     [P, P, P, c_int64, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_qwen4exp_hc_combine", c_int,
     [P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_qwen4exp_hc_combine_norm", c_int,
     [P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int, c_float, S]),
    ("snowllm_qwen4exp_ple_gate", c_int, [P, P, P, P, P, c_int64, c_int64, c_int64, S]),
    ("snowllm_qwen4exp_ple_conv", c_int,
     [P, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_qwen4exp_ple_state_checkpoint", c_int,
     [P, P, P, P, P, P, P, c_int64, P, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_qwen4exp_indexer_pool_norm", c_int,
     [P, P, P, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_qwen4exp_indexer_rope", c_int, [P, P, P, c_int64, c_int64, S]),
    ("snowllm_qwen4exp_qsa_produce", c_int,
     [P, c_int64, P, P, P, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64,
      c_int64, c_float, S]),
    ("snowllm_qwen4exp_qsa_produce_workspace_bytes", c_int64, [c_int64, c_int64, c_int64]),
    ("snowllm_qwen4exp_qsa_produce_snapshot", c_int,
     [P, c_int64, P, P, P, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64,
      c_int64, c_float, P, c_int64, S]),
    ("snowllm_qwen4exp_indexer_q", c_int,
     [P, c_int64, P, P, P, P, c_int64, c_int64, c_int64, c_float, S]),
    ("snowllm_qwen4exp_qsa_attn_prefill", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_float, P, P, c_int64, P, P, c_int64, c_int64, P,
      c_int64, c_int64, S]),
    ("snowllm_qwen4exp_qsa_q_tile", c_int64, []),
    ("snowllm_qwen4exp_qsa_tile_axis", c_int,
     [P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_qwen4exp_qsa_gather", c_int,
     [P, P, P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64,
      S]),
    ("snowllm_dsv4_indexer_topk_mask", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_dsv4_fp8_kv_quantize", c_int, [P, c_int64, c_int64, c_int64, S]),
    ("snowllm_dsv4_indexer_scores", c_int,
     [P, P, P, P, P, P, P, P, c_int, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64,
      c_int64, c_int64, S]),
    ("snowllm_dsv4_compressor_pool", c_int,
     [P, P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_float, P, P, c_int64, P, P,
      c_int, c_int64, P, P, P, c_int64, S]),
    ("snowllm_dsv4_carry_slide", c_int,
     [P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_dsv4_mla_attn_prefill", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_float, P, P, c_int64, c_int64, S]),
    ("snowllm_dsv4_mla_attn_prefill_block", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_float, P, P, c_int64, c_int64, S]),
    ("snowllm_dsv4_mla_attn_prefill_compressed", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_float, P, P, c_int64,
      P, P, P, P, P, c_int64, c_int64, P, P, c_int64, c_int64, S]),
    ("snowllm_dsv4_mla_attn_split_compressed", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, c_float, P, P, c_int64,
      P, P, P, P, P, c_int64, c_int64, P, P, c_int64, P, c_int64, S]),
    ("snowllm_dsv4_mla_split_worth", c_int64, [c_int64]),
    ("snowllm_dsv4_mla_split_workspace_bytes", c_int64, [c_int64]),
    ("snowllm_dsv4_mla_raw_ring_blocks", c_int64, [c_int64, c_int64, c_int64]),
    ("snowllm_paged_attn_decode", c_int,
     [P, P, P, P, P, P, P, c_int64, c_int64, c_int64, P, c_float, c_int64, c_int64, c_int64,
      c_int64, S]),
    ("snowllm_paged_attn_decode_plan", c_int, [P, P, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_fused_linear_attn", c_int,
     [P, P, P, c_float,
      P, P, P, P, P, P,
      P, P, P, P,
      P, P, P, P, c_int, c_int,
      P, P, c_int, P, P, c_int,
      c_int,
      P, P, P, P,
      P, P,
      P, P, c_int64, P, P,
      P, P,
      c_int64, c_int64, c_int, S,
      P, P, P]),
    ("snowllm_qwen4exp_hc_qkv_ws_bytes", c_int64, [c_int64, c_int64]),
    ("snowllm_qwen4exp_hc_linear_ws_bytes", c_int64, [c_int64, c_int64]),
    ("snowllm_qwen4exp_hc_qkv_proj_kquant", c_int,
     [P,
      P, P, P, P, P, c_int, c_int, P, c_int, c_int64, c_int64, c_float,
      P,
      P,
      c_int, P, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_qwen4exp_hc_linear_attn", c_int,
     [P,
      P, P, P, P, P, c_int, c_int, P, c_int, c_int64, c_int64, c_float,
      P,
      P,
      P, P, P, P, P, P,
      P, P, P, P,
      P, P, P, P, c_int, c_int,
      P, P, c_int, P, P, c_int,
      c_int,
      P, P, P, P,
      P, P,
      P, P, c_int64, P, P,
      P, P,
      c_int64, c_int64, c_int, S,
      P, P, P]),
    ("snowllm_linear_attn_retain_bytes", c_int64, [c_int64, c_int]),
    ("snowllm_linear_attn_advance", c_int,
     [P, P, P, P, P, P, P, P, P, c_int64, c_int64, P, S]),
    ("snowllm_fused_moe", c_int, [P, P, P, P, P, P, c_int64, S]),
    ("snowllm_fused_moe_fp8", c_int, [P, P, P, P, P, P, P, P, c_int64, S]),
    ("snowllm_lm_head_gemm_decode", c_int, [P, P, P, c_int64, S]),
    ("snowllm_lm_head_gemm_prefill", c_int, [P, P, P, P, c_int64, S]),
    ("snowllm_glm_projection_plan", c_int, [P]+[c_int]*4+[P]),
    ("snowllm_glm_projection_fanout_workspace_bytes", c_int64, [P]+[c_int]*3),
    ("snowllm_glm_projection_fanout", c_int, [P,P]+[c_int]*3+[P,c_int64,S]),
    ("snowllm_glm_hc_projection_workspace_bytes", c_int64, [P]+[c_int]*4),
    ("snowllm_glm_hc_projection", c_int, [P]*3+[c_float]+[P,P]+[c_int]*4+[P,c_int64,S]),
    ("snowllm_glm_projection", c_int, [P]*4+[c_int64]+[c_int]*4+[S]),
    ("snowllm_latent_norm_store_layout", c_int, [c_int64]*3+[c_int]*3+[P]),
    ("snowllm_draft_norm_rope_store_layout", c_int, [c_int64,c_int,c_int,c_int64,P]),
    ("snowllm_glm_sparse_geometry", c_int, [c_int]*6),
    ("snowllm_sampling_workspace_bytes", c_int64, [c_int64]*3),
    ("snowllm_sampling_sample", c_int, [P]*7+[c_int64]*4+[S]),
    ("snowllm_row_copies_workspace_bytes",c_int64,[P,c_int64]),
    ("snowllm_row_copies",c_int,[P,c_int64,P,c_int64,S]),
    ("snowllm_dspark_weight_bytes",c_int64,[c_int64]*2),
    ("snowllm_dspark_pack_weight",c_int,[P,P,c_int64,c_int64,S]),
    ("snowllm_dspark_tap_mean",c_int,[P,P]+[c_int64]*5+[S]),
    ("snowllm_dspark_context_workspace_bytes",c_int64,[c_int64]*3),
    ("snowllm_dspark_context",c_int,[P]*4+[c_int64]*4+[S]),
    ("snowllm_dspark_markov_workspace_bytes",c_int64,[c_int64]*4),
    ("snowllm_dspark_markov",c_int,[P]*10+[c_int64]*8+[c_int,S]),
    ("snowllm_metadata_ranges",c_int,[P,c_int64,S]),
    ("snowllm_row_copy_workspace_bytes",c_int64,[P]),
    ("snowllm_row_copy",c_int,[P,P,c_int64,S]),
    ("snowllm_causal_compress_mask",c_int,[P]*4+[c_int64]*4+[S]),
    ("snowllm_qsa_metadata",c_int,[P]*9+[c_int64]*7+[c_float,c_int,S]),
    ("snowllm_spec_accept",c_int,[P]*3+[c_int64]*4+[S]),
    ("snowllm_spec_first_metadata",c_int,[P]*7+[c_int64]*5+[S]),
    ("snowllm_spec_step_table_width",c_int64,[c_int64]*3),
    ("snowllm_spec_step_metadata",c_int,[P]*9+[c_int64]*7+[S]),
    ("snowllm_draft_metadata",c_int,[P]*4+[c_int64]*3+[S]),
    ("snowllm_paged_window_view_shifted",c_int,[P,c_int64,P,c_int]+[c_int64]*4+[P,c_int64,P,c_int64,S]),
    ("snowllm_sampling_softmax", c_int, [P, P, c_int64, c_int64, P, S]),
    ("snowllm_sampling_topk_topp", c_int, [P, P, P, c_int64, c_int64, c_int64, P, P, S]),
    ("snowllm_sampling_topk_topp_sample", c_int, [P, P, P, c_int64, c_int64, c_int64, P, P, S]),
    ("snowllm_sampling_multinomial", c_int, [P, P, P, P, c_int64, c_int64, S]),
    ("snowllm_sampling_penalties", c_int, [P, P, P, c_int, c_int, c_float, c_float, c_float, S]),
    ("snowllm_sampling_argmax", c_int, [P, P, c_int64, c_int64, S]),

    ("snowllm_mlp_swiglu", c_int, [P,P,P,c_int64,c_float,c_int,S]),
    ("snowllm_mlp_gate_up_shuffle_w", c_int, [P, P, S]),
    ("snowllm_mlp_gate_up_shuffle_w_fp8", c_int, [P, P, S]),
    ("snowllm_mlp_gate_up_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_mlp_down_shuffle_w", c_int, [P, P, S]),
    ("snowllm_mlp_down_shuffle_w_fp8", c_int, [P, P, S]),
    ("snowllm_mlp_down_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_fused_mlp_workspace_bytes", c_int64, [c_int64]),
    ("snowllm_fused_mlp", c_int, [P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_fused_mlp_fp8", c_int, [P, P, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_fused_mlp_kquant", c_int,
     [c_int, c_int, P, P, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_mlp_gate_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_mlp_up_shuffle_w_kquant", c_int, [c_int, P, P, P, S]),
    ("snowllm_fused_mlp_kquant_split", c_int,
     [c_int, c_int, c_int, P, P, P, P, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_fused_mlp_kquant_bf16_down", c_int,
     [c_int, P, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_fused_mlp_kquant_split_bf16_down", c_int,
     [c_int, c_int, P, P, P, P, P, P, P, P, c_int64, c_int, S]),

    ("snowllm_gemm_bf16_shuffle_b", c_int, [P, P, c_int64, c_int64, S]),
    ("snowllm_gemm_bf16_a_ws_bytes", c_int64, [c_int64, c_int64]),
    ("snowllm_gemm_bf16_a", c_int,
     [P, P, P, c_int64, c_int64, c_int64, c_int, P, S]),
    ("snowllm_gemm_bf16_a2", c_int,
     [P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int, P, S]),
    ("snowllm_gemm_kquant_shuffle_b", c_int, [c_int, P, P, P, c_int64, c_int64, S]),
    ("snowllm_gemm_kquant_a_ws_bytes", c_int64, [c_int64, c_int64]),
    ("snowllm_gemm_kquant_a", c_int,
     [c_int, P, P, P, P, c_int64, c_int64, c_int64, c_int, P, S]),
    ("snowllm_dsv4_norm_proj_scratch_bytes", c_int64, [c_int, c_int64, c_int]),
    ("snowllm_dsv4_norm_proj_bf16", c_int,
     [c_int, P, P, c_float, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_dsv4_norm_proj_kquant_scratch_bytes", c_int64, [c_int, c_int64, c_int]),
    ("snowllm_dsv4_norm_proj_kquant", c_int,
     [c_int, P, P, c_float, c_int, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_dsv4_attn_fanout_scratch_bytes", c_int64, [c_int64, c_int]),
    ("snowllm_dsv4_attn_fanout", c_int,
     [P, P, c_float, c_int, c_int, P, P, P, c_int, P, P, P, P, P, P, P, c_int64, c_int,
      S]),
    ("snowllm_dsv4_q_proj_scratch_bytes", c_int64, [c_int64, c_int]),
    ("snowllm_dsv4_q_proj_kquant", c_int,
     [P, P, c_float, c_int, P, P, P, c_int, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_dsv4_o_proj_scratch_bytes", c_int64, [c_int64, c_int, c_int64]),
    ("snowllm_dsv4_o_proj", c_int,
     [P, P, P, c_int, P, P, c_int, P, P, P, P, c_int64, c_int, P, c_int64, c_int, c_int, S]),
    ("snowllm_dsv4_proj_scratch_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_dsv4_proj_kquant", c_int, [c_int, c_int, P, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_dsv4_proj_bf16", c_int, [c_int, P, P, P, P, c_int64, c_int, S]),
    ("snowllm_dsv4_proj_kquant_grouped", c_int, [c_int, P, P, P, P, c_int64, S]),
    ("snowllm_dsv4_narrow_proj_rows", c_int64, [c_int]),
    ("snowllm_dsv4_narrow_proj_partials_bytes", c_int64, [c_int, c_int64]),
    ("snowllm_dsv4_narrow_proj_bf16", c_int, [c_int, P, P, P, P, c_int64, S]),
    ("snowllm_glm_proj_workspace_bytes", c_int64, [c_int]*5 + [P]),
    ("snowllm_glm_grouped_projection_cols", c_int, [c_int]*3),
    ("snowllm_glm_grouped_projection", c_int, [P]*3 + [c_int]*4 + [S]),
    ("snowllm_glm_proj", c_int, [c_int] + [P]*5 + [c_int]*4 + [c_int64, S]),
    ("snowllm_glm_proj_fanout_workspace_bytes", c_int64, [P,c_int,c_int,c_int]),
    ("snowllm_glm_proj_fanout", c_int, [P,P,c_int,c_int,c_int,P,c_int64,S]),
    ("snowllm_vision_layernorm", c_int, [P, P, P, P, c_int64, c_int64, c_float, S]),
    ("snowllm_vision_gemm_scratch_bytes", c_int64, [c_int64, c_int64]),
    ("snowllm_auxiliary_affine_activation", c_int, [P,P,P,P,c_int64,c_int64,c_int64,c_int,c_int,S]),
    ("snowllm_vision_gemm_workspace_bytes", c_int64, [c_int64, c_int64, c_int64]),
    ("snowllm_auxiliary_gemm_half_workspace_bytes", c_int64, [c_int64,c_int64,c_int64]),
    ("snowllm_auxiliary_gemm_half", c_int, [P,P,P,P,P,c_int64,c_int64,c_int64,S]),
    ("snowllm_auxiliary_depthwise", c_int, [P,P,P,P,P,P,c_int,c_int,c_int,c_int,c_int,c_int,c_int,c_int,S]),
    ("snowllm_auxiliary_pointwise_f32", c_int, [P,P,P,P,P,P,c_int,c_int,c_int,c_int,c_int,c_int,S]),
    ("snowllm_auxiliary_pointwise_64_8_f32", c_int, [P,P,P,P,c_int,c_int,S]),
    ("snowllm_auxiliary_transpose_f32", c_int, [P,P,c_int,c_int,c_int,c_int64,S]),
    ("snowllm_vision_bias_act", c_int, [P, P, P, P, c_int64, c_int64, c_int, S]),
    ("snowllm_vision_gemm_bias_act", c_int,
     [P, P, P, P, P, P, c_int64, c_int64, c_int64, c_int, S]),
    ("snowllm_vision_rope_qk", c_int, [P, P, P, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_vision_attn", c_int, [P, P, P, P, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_vision_pos_embed_add", c_int, [P, P, P, P, c_int64, c_int64, c_int64, S]),
    ("snowllm_vision_attention", c_int, [P, P, P, P, P, c_int64, c_int64, c_int64, c_int64, c_int64, S]),
    ("snowllm_vision_merge_norm", c_int, [P, P, P, P, P, P, c_int64, c_int64, c_float, S]),
    ("snowllm_vision_supported_head_dims", c_int64, [P, c_int64]),
    ("snowllm_vision_supported_ln_hidden", c_int64, [P, c_int64]),

    ("snowllm_file_reader_create", P, [c_int, c_int64, c_int]),
    ("snowllm_file_reader_destroy", None, [P]),
    ("snowllm_file_reader_read", c_int, [P, c_char_p, c_int64, c_int64, P, S]),
]
_SIGS += [
 ("snowllm_qsa_job_plan", c_int64, [P,P,c_int64,P]),
 ("snowllm_qsa_group_rows", c_int64, []),
 ("snowllm_qsa_decode_rows", c_int64, [c_int64]),
 ("snowllm_qsa_attention_scratch_bytes", c_int64, [P]),
 ("snowllm_qsa_attention", c_int, [P,P,c_int64,S]),
 ("snowllm_ple_step_scratch_bytes", c_int64, [P]),
 ("snowllm_ple_step", c_int, [P,P,c_int64,S]),
]
_SIGS += [
 ("snowllm_inference_qkv_layout", None, [P,c_int64,P]),
 ("snowllm_inference_qkv", c_int, [P,P,P,P,c_float,P,P,c_int64,c_int,P,P,S]),
 ("snowllm_inference_mlp", c_int, [P,P,P,P,c_int64,c_int,S]),
 ("snowllm_inference_moe_workspace_bytes", c_int64, [c_int64,c_int64]),
 ("snowllm_inference_moe", c_int, [P]*7+[c_int64]*3+[S]),
 ("snowllm_inference_head", c_int, [P,P,P,P,c_int64,S]),
 ("snowllm_inference_hc", c_int, [P,P,P,P,P,c_int64,c_int64,c_int64,c_int64,c_int64,c_float,P,P,P,c_int,S]),
]
_SIGS += [
 ("snowllm_indexer_select_scratch_bytes", c_int64, [c_int64,c_int64]),
 ("snowllm_indexer_select", c_int, [P,P,c_int64,S]),
]
_SIGS += [
    ("snowllm_layernorm_rows", c_int, [P,P,P,P,c_int64,c_int64,c_float,S]),
    ("snowllm_rmsnorm_gated_rows", c_int, [P,P,P,P,c_int64,c_int64,c_float,c_int,S]),
    ("snowllm_glm_pack_qkv", c_int, [P, P, P, P, c_int, c_int, S]),
    ("snowllm_glm_hc_mean", c_int, [P, P, P, c_int, c_int, S]),
    ("snowllm_glm_group_major", c_int, [P, P, c_int, c_int, S]),
    ("snowllm_glm_rms_f32", c_int, [P, P, c_int, c_int, c_float, S]),
    ("snowllm_glm_hc_weighted_norm", c_int, [P, P, P, P, c_int, c_float, S]),
]
_SIGS += [
    ("snowllm_glm_prepare_embedding", c_int, [P]*10+[c_int]*2+[S]),
    ("snowllm_glm_kda", c_int, [P]*12+[c_int]*3+[c_float,S]),
    ("snowllm_glm_kda_checkpoint", c_int, [P]*16+[c_int]*4+[c_float,S]),
    ("snowllm_glm_kda_spec", c_int, [P]*12+[c_int]*3+[c_float,S]),
    ("snowllm_glm_sparse_produce_step", c_int, [P]*12+[c_int]*5+[S]),
    ("snowllm_glm_sparse_produce_accepted", c_int, [P]*13+[c_int]*5+[S]),
    ("snowllm_glm_sparse_attention", c_int, [P]*15+[c_int]*5+[c_float,c_int64,S]),
    ("snowllm_glm_hc_norm_proj", c_int, [P]*4+[c_int,c_float,S]),
]
_SIGS += [
    ("snowllm_gather_embedding_q4_k", c_int, [P]*3 + [c_int64]*3 + [S]),
    ("snowllm_mtp_tail_rows", c_int64, [c_int64, c_int]),
    ("snowllm_dsv41_projection_decode_rows", c_int64, []),
    ("snowllm_dsv41_projection_workspace_bytes", c_int64, [c_int, c_int64, c_int64, c_int, c_int]),
    ("snowllm_dsv41_projection", c_int, [c_int]*2 + [P]*5 + [c_int64]*3 + [c_int, S]),
    ("snowllm_dsv41_projection_path", c_int, [c_int64, c_int]),
    ("snowllm_vision_projection_workspace_bytes", c_int64, [c_int64]*3 + [c_int]),
    ("snowllm_vision_projection", c_int, [P]*5 + [c_int64]*3 + [S]),
    ("snowllm_auxiliary_gemm_half_preferred", c_int, [c_int64]*3),
    ("snowllm_auxiliary_transpose_preferred", c_int, [P, P, c_int]),
    ("snowllm_convolution_plan", c_char_p, [P]*5),
    ("snowllm_convolution_execute", c_char_p, [P]*8 + [S]),
    ("snowllm_convolution_destroy", None, [P]),
    ("snowllm_vq_moe_normalized_supported", c_int, [c_int64]*3),
    ("snowllm_vq_moe_workspace_bytes", c_int64, [c_int64]*5),
    ("snowllm_vq_moe_normalized_workspace_bytes", c_int64, [c_int64]*5),
    ("snowllm_vq_moe_normalized", c_int, [P]*10 + [c_int64, P, S]),
    ("snowllm_vq_moe", c_int, [P]*10 + [c_int64, S]),
]
_SIGS += [sig for sig in (
    # Allocator callbacks accept stream pointers but are not kernel launches.
    ("snowllm_configure_memory_guard", c_int, [P]),
    ("snowllm_take_memory_failure", c_int, [P]),
    ("snowllm_device_workspace_bytes", c_int64, []),
    ("snowllm_prepare_device_workspace", c_int, [c_int]),
    ("snowllm_device_alloc", P, [c_int64, c_int, P]),
    ("snowllm_device_free", None, [P, c_int64, c_int, P]),
    ("snowllm_host_alloc", P, [c_int64, c_int, P]),
    ("snowllm_host_free", None, [P, c_int64, c_int, P]),
    ("snowllm_host_allocated_bytes", c_int64, []),
    ("snowllm_host_set_limit", c_int, [c_int64]),
    ("snowllm_host_contains", c_int, [P]),
    ("snowllm_use_host_alloc", None, [c_int]),
    ("snowllm_qwen4exp_qsa_produce_snapshot_scaled", c_int,
     [P, c_int64] + [P]*12 + [c_int64]*5 + [c_float, P, c_int64, S]),
    ("snowllm_file_reader_readv", c_int, [P]*5 + [c_int64, S]),
    ("snowllm_file_reader_create_host", P, [c_int, c_int64, c_int]),
    ("snowllm_file_reader_prepare_rows", c_int, [P, c_char_p, c_int64]),
    ("snowllm_file_reader_readv_workspace_bytes", c_int64, [c_int64]),
    ("snowllm_file_reader_readv_host", c_int, [P]*5 + [c_int64]),
    ("snowllm_file_reader_read_rows_host", c_int,
     [P, P, P, c_int64, c_int64, P, P, c_int64, P, c_int64]),
    ("snowllm_disk_proxy_graph_buffers", c_int, [P, P, c_int, P]),
    ("snowllm_disk_proxy_graph_status", c_int, [P]),
    ("snowllm_disk_weight_plane", c_int, [c_int]*3 + [c_int64]*4 + [P]),
    ("snowllm_disk_proxy_create", P, [c_int, c_int, P, P, c_int64, P, P, c_int64, P]),
    ("snowllm_disk_proxy_layer", c_int, [P, P, P, c_int, P, c_int, P, c_int, c_int64]),
    ("snowllm_disk_proxy_layer_slots", c_int, [P, P, P, c_int, P, c_int, P, c_int, c_int64, c_int]),
    ("snowllm_disk_proxy_overflow", c_int, [P, c_int, P, c_int, c_int, P]),
    ("snowllm_disk_proxy_materialize", c_int, [P, c_int, c_int, P, P, c_int, S]),
    ("snowllm_disk_proxy_submit", c_int, [P, c_int, c_int, c_int, S]),
    ("snowllm_disk_proxy_stats", c_int, [P, c_int, P, P]),
    ("snowllm_disk_proxy_destroy", None, [P]),
    ("snowllm_moe_disk_batch_rows", c_int64, [P]),
    ("snowllm_moe_disk_graph_rows", c_int64, [P, c_int64, c_int]),
    ("snowllm_moe_disk_batch", c_int, [P, c_int] + [P]*9 + [c_int64, c_int64, S]),
    ("snowllm_moe_disk_batch_down", c_int, [P, c_int] + [P]*9 + [c_int64, c_int64, S]),
    ("snowllm_moe_disk_execute", c_int, [P]*5 + [c_int64, c_int64, c_int, S]),
    ("snowllm_vq_moe_disk", c_int, [P]*10 + [c_int64, P, P, c_int, S]),
    ("snowllm_moe_cache_route", c_int, [P]*6 + [c_int64, S]),
    ("snowllm_moe_cache_gate_up", c_int, [P]*3 + [c_int64, S]),
    ("snowllm_moe_cache_down", c_int, [P]*4 + [c_int64, c_int64, c_int, S]),
    ("snowllm_moe_cache_copy", c_int, [P, P, c_int, c_int64, c_int64, S]),
    ("snowllm_moe_cache_execute", c_int, [P]*5 + [c_int64, c_int64, c_int, S]),
    ("snowllm_moe_cache_execute_phase", c_int, [P]*5 + [c_int64, c_int64, c_int, S]),
    ("snowllm_moe_cache_workspace_bytes", c_int64, [c_int64]),
) if hasattr(lib, sig[0])]

if hasattr(lib, "snowllm_dsv41_attention_reference"):
    _SIGS.append(("snowllm_dsv41_attention_reference", c_int,
                  [P]*11+[c_int64]+[c_int]*5+[S]))
if hasattr(lib, "snowllm_dsv41_attention_split"):
    _SIGS.extend((("snowllm_dsv41_attention_scratch_bytes", c_int64, [c_int64, c_int]),
                  ("snowllm_dsv41_attention_split", c_int,
                   [P]*11+[c_int64]+[c_int]*5+[P, c_int64, S])))

_SIGS.append(("snowllm_rmsnorm_residual_rounded", c_int, [P,P,P,P,c_int64,c_int64,c_float,S]))

_SIGS.append(("snowllm_rmsnorm_rows_rounded_supported", c_int, [c_int64,c_int]))

if hasattr(lib, "snowllm_lfm2_qkv_project"):
    _SIGS.extend((("snowllm_lfm2_qkv_workspace_bytes", c_int64, [c_int,c_int]),
                  ("snowllm_lfm2_qkv_project", c_int, [P,P,c_int,P,c_int64,S])))
if hasattr(lib, "snowllm_sampling_mask_tokens"):
    _SIGS.append(("snowllm_sampling_mask_tokens", c_int, [P, P, c_int, c_int, S]))

if hasattr(lib, "snowllm_gather_embedding_packed"):
    _SIGS.extend([
        ("snowllm_packed_embedding_supported", c_int, [c_int, c_int64, c_int64]),
        ("snowllm_gather_embedding_packed", c_int, [c_int] + [P]*4 + [c_int64]*5 + [c_float, S]),
    ])

if hasattr(lib, "snowllm_gemma4_route_bf16"):
    _SIGS.extend([
        ("snowllm_gemma4_route_workspace_bytes", c_int64, [c_int]),
        ("snowllm_gemma4_route_bf16", c_int, [P]*6 + [c_int, S]),
    ])

if hasattr(lib, "snowllm_gemma4_pack_expert_weights"):
    _SIGS.extend([
        ("snowllm_gemma4_packed_expert_bytes", ctypes.c_size_t, [c_int]),
        ("snowllm_gemma4_pack_expert_weights", c_int, [P, P, c_int, S]),
    ])

if hasattr(lib, "snowllm_gemma4_cached_experts"):
    _SIGS.extend([
        ("snowllm_gemma4_expert_planes", c_int, [c_int, P]),
        ("snowllm_gemma4_cached_experts", c_int, [P] * 10 + [c_int] * 2 + [S]),
    ])

if hasattr(lib, "snowllm_gemma4_grouped_experts"):
    _SIGS.extend([
        ("snowllm_gemma4_expert_plan_ints", c_int, [c_int] * 5),
        ("snowllm_gemma4_grouped_experts", c_int, [P] * 7 + [c_int] * 2 + [S]),
    ])
if hasattr(lib, "snowllm_rmsnorm_f32_rows"):
    _SIGS.extend([
        ("snowllm_rmsnorm_f32_rows", c_int, [P]*3 + [c_int, c_int, c_float, S]),
        ("snowllm_residual_add_scaled", c_int, [P]*4 + [c_int64, S]),
        ("snowllm_moe_topk_scaled", c_int, [P]*4 + [c_int]*3 + [S]),
        ("snowllm_mlp_geglu", c_int, [P]*3 + [c_int64, S]),
        ("snowllm_rope_cos_sin_half", c_int, [P]*4 + [c_int64, c_int, S]),
    ])

if hasattr(lib, "snowllm_gemma4_post_norm_residual"):
    _SIGS.append(("snowllm_gemma4_post_norm_residual", c_int, [P]*7 + [c_int, c_int, c_float, S]))

if hasattr(lib, "snowllm_gemma4_verify_attention"):
    _SIGS.extend([
        ("snowllm_gemma4_verify_workspace", c_int64, [c_int]*3),
        ("snowllm_gemma4_verify_attention", c_int, [P]*8 + [c_int]*6 + [S]),
    ])

if hasattr(lib, "snowllm_gemma4_image_prefill_oproj"):
    _SIGS.extend([
        ("snowllm_gemma4_image_prefill_oproj", c_int, [P]*11 + [c_int]*7 + [P, S]),
        ("snowllm_gemma4_image_attention", c_int, [P]*9 + [c_int]*5 + [P, S]),
    ])

if hasattr(lib, "snowllm_gemma4_prefill_oproj"):
    _SIGS.extend([
        ("snowllm_gemma4_prefill_oproj_workspace", c_int64, [c_int, c_int]),
        ("snowllm_gemma4_prefill_oproj", c_int, [P]*11 + [c_int]*7 + [S]),
    ])

for _store in ("snowllm_qk_norm_rope_cache_nvfp4", "snowllm_qk_norm_rope_cache_qsa_int8"):
    if hasattr(lib, _store):
        _SIGS.append((_store, c_int,
                      [P, c_int64, P, c_int64, P, c_int64] + [P]*8 + [c_int64, c_float, c_int64, S]))

if hasattr(lib, "snowllm_gemma4_attention_layout"):
    _SIGS.extend([
        ("snowllm_gemma4_heads", c_int, [P]*11 + [c_int]*4 + [c_int64, c_float, S]),
        ("snowllm_gemma4_attention", c_int, [P]*9 + [c_int]*5 + [S]),
        ("snowllm_gemma4_attention_layout", c_int, [c_int, c_int, P]),
        ("snowllm_gemma4_decode_plan", c_int, [P]*2 + [c_int]*3 + [S]),
        ("snowllm_prefill_q_map_for", c_int64, [P, c_int64, c_int64, P]),
        ("snowllm_paged_ring_window_view", c_int, [P,c_int64,P,P,c_int64,c_int64,P,c_int64,P,P,c_int64,S]),
    ])

if hasattr(lib, "snowllm_inkling_norm_rows"):
    _SIGS.extend([
        ("snowllm_inkling_norm_rows", c_int, [P]*5 + [c_int]*7 + [c_float]*3 + [S]),
        ("snowllm_inkling_gate", c_int, [P]*3 + [c_int64, S]),
        ("snowllm_inkling_add", c_int, [P]*3 + [c_int64, c_int, c_int, S]),
        ("snowllm_inkling_softcap", c_int, [P]*2 + [c_int]*3 + [c_float, S]),
        ("snowllm_inkling_select", c_int, [P]*4 + [c_int]*5 + [c_float, S]),
        ("snowllm_inkling_metadata", c_int, [P]*9 + [c_int]*4 + [S]),
    ])

if hasattr(lib, "snowllm_inkling_small_router"):
    _SIGS.extend([
        ("snowllm_inkling_small_router", c_int, [c_int]*3),
        ("snowllm_inkling_router_scores", c_int, [P]*5 + [c_int]*3 + [S]),
        ("snowllm_inkling_router_gather", c_int, [P]*4 + [c_int]*3 + [c_float, S]),
        ("snowllm_inkling_capped_swiglu", c_int, [P]*2 + [c_int]*2 + [c_float]*2 + [S]),
        ("snowllm_inkling_combine_experts", c_int, [P]*3 + [c_int]*3 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_qkv_controller"):
    _SIGS.extend([
        ("snowllm_inkling_qkv_controller_supported", c_int, [c_int]*3),
        ("snowllm_inkling_qkv_controller", c_int, [P]*8 + [c_int]*4 + [c_float, S]),
    ])
if hasattr(lib, "snowllm_inkling_controller_gemm"):
    _SIGS.append(("snowllm_inkling_controller_gemm", c_int, [P]*8 + [c_int]*4 + [c_float, c_int, S]))
if hasattr(lib, "snowllm_inkling_controller_prefill_supported"):
    _SIGS.extend([
        ("snowllm_inkling_controller_prefill_inputs", c_int, [P]*3 + [c_int]*4 + [c_float, S]),
        ("snowllm_inkling_controller_prefill_supported", c_int, [c_int]*2),
        ("snowllm_inkling_controller_blend", c_int, [P]*5 + [c_int]*4 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_controller_supported"):
    _SIGS.extend([
        ("snowllm_inkling_controller_supported", c_int, [c_int]*3),
        ("snowllm_inkling_controller_inputs", c_int, [P]*3 + [c_int]*4 + [c_float, S]),
        ("snowllm_inkling_controller_output", c_int, [P]*6 + [c_int]*4 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_mix_workspace_floats"):
    _SIGS.append(("snowllm_inkling_mix_workspace_floats", c_int64, [c_int]*4))
if hasattr(lib, "snowllm_inkling_mix_blocks"):
    _SIGS.extend([
        ("snowllm_inkling_mix_blocks_supported", c_int, [c_int]*2),
        ("snowllm_inkling_mix_blocks", c_int, [POINTER(P), P, P] + [c_int]*5 + [c_float, S]),
    ])
if hasattr(lib, "snowllm_inkling_mix"):
    _SIGS.append(("snowllm_inkling_mix", c_int, [P]*4 + [c_int]*5 + [c_float, S]))
if hasattr(lib, "snowllm_inkling_conv"):
    _SIGS.append(("snowllm_inkling_conv", c_int, [P]*9 + [c_int]*4 + [c_int64]*2 + [S]))
if hasattr(lib, "snowllm_inkling_prepare_heads"):
    _SIGS.extend([
        ("snowllm_inkling_prepare_heads_supported", c_int, [c_int]*5),
        ("snowllm_inkling_prepare_heads", c_int, [P]*19 + [c_int]*5 + [c_int64]*2 + [c_float]*5 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_combine_post_conv_supported"):
    _SIGS.extend((("snowllm_inkling_combine_post_conv_supported", c_int, [c_int]*4),
                  ("snowllm_inkling_combine_post_conv", c_int, [P]*8 + [c_int]*2 + [c_int64]*2 + [S])))
if hasattr(lib, "snowllm_inkling_dspark_mix"):
    _SIGS.extend([
        ("snowllm_inkling_dspark_mix", c_int, [P]*4 + [c_int]*2 + [c_float, S]),
        ("snowllm_inkling_dspark_gates", c_int, [P]*4 + [c_int]*3 + [S]),
        ("snowllm_inkling_dspark_scores", c_int, [P]*4 + [c_int]*4 + [c_float, S]),
        ("snowllm_inkling_history_commit", c_int, [P]*5 + [c_int]*4 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_post_conv"):
    _SIGS.append(("snowllm_inkling_post_conv", c_int, [P]*9 + [c_int]*3 + [c_int64]*2 + [c_int, S]))
if hasattr(lib, "snowllm_inkling_route_packed"):
    _SIGS.extend([
        ("snowllm_inkling_router_splits", c_int, [c_int]*5),
        ("snowllm_inkling_route_packed", c_int, [P]*6 + [c_int]*5 + [c_float, S]),
    ])
if hasattr(lib, "snowllm_inkling_candidate_tiles"):
    _SIGS.extend([
        ("snowllm_inkling_candidate_tiles", c_int, [c_int]*5),
        ("snowllm_inkling_compact_rows", c_int, [c_int]*2),
        ("snowllm_inkling_pack_search", c_int, [P]*3 + [c_int]*3 + [S]),
        ("snowllm_inkling_search_logits", c_int, [P]*6 + [c_int]*3 + [S]),
        ("snowllm_inkling_selected_logits", c_int, [P]*5 + [c_int]*5 + [S]),
        ("snowllm_inkling_pack_compact", c_int, [P]*3 + [c_int]*3 + [S]),
        ("snowllm_inkling_compact_project", c_int, [P]*6 + [c_int]*3 + [S]),
        ("snowllm_inkling_compact_inputs", c_int, [P]*6 + [c_int]*2 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_q8_logits"):
    _SIGS.extend([
        ("snowllm_inkling_q8_logits", c_int, [P]*4 + [c_int]*3 + [S]),
        ("snowllm_inkling_mixed_input_projections", c_int, [P]*4 + [c_int]*3 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_input_projections"):
    _SIGS.extend([
        ("snowllm_inkling_inputs_supported", c_int, [c_int, P, c_int]),
        ("snowllm_inkling_input_projections", c_int, [P]*3 + [c_int]*3 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_dense"):
    _SIGS.extend([
        ("snowllm_inkling_relative_projection", c_int, [P]*3 + [c_int]*2 + [S]),
        ("snowllm_inkling_float_projection", c_int, [P]*3 + [c_int]*3 + [S]),
        ("snowllm_inkling_logits_workspace_bytes", c_int64, [c_int]*3),
        ("snowllm_inkling_logits", c_int, [P]*4 + [c_int]*3 + [S]),
        ("snowllm_inkling_dense_workspace_bytes", c_int64, [c_int]*4),
        ("snowllm_inkling_dense", c_int, [P]*4 + [c_int]*4 + [S]),
    ])
if hasattr(lib, "snowllm_inkling_attention_project"):
    _SIGS.append(("snowllm_inkling_attention_project", c_int, [P]*13 + [c_int]*11 + [S]))
if hasattr(lib, "snowllm_inkling_attention_with_workspace"):
    _SIGS.append(("snowllm_inkling_attention_workspace_bytes", c_int64, [c_int]*7))
    _SIGS.append(("snowllm_inkling_attention_with_workspace", c_int, [P]*10 + [c_int]*10 + [S]))
if hasattr(lib, "snowllm_inkling_normalize_qkv"):
    _SIGS.append(("snowllm_inkling_normalize_qkv", c_int, [P]*7 + [c_int]*6 + [c_float, S]))
if hasattr(lib, "snowllm_inkling_attention_bf16_bias"):
    _SIGS.append(("snowllm_inkling_attention_bf16_bias", c_int, [P]*9 + [c_int]*9 + [S]))
if hasattr(lib, "snowllm_inkling_attention"):
    _SIGS.append(("snowllm_inkling_attention", c_int, [P]*9 + [c_int]*9 + [S]))
if hasattr(lib, "snowllm_inkling_kquant_project"):
    _SIGS += [
        ("snowllm_inkling_kquant_shuffle", c_int, [P]*3 + [c_int, c_int, S]),
        ("snowllm_inkling_kquant_project", c_int, [P]*6 + [c_int, c_int, c_int, S]),
    ]
if hasattr(lib, "snowllm_inkling_grouped_project"):
    _SIGS.append(("snowllm_inkling_grouped_project", c_int, [P]*5 + [c_int, c_int, S]))
if hasattr(lib, "snowllm_inkling_bf16_plan_ints"):
    _SIGS.extend([
        ("snowllm_inkling_bf16_plan_ints", c_int, [c_int]*6),
        ("snowllm_inkling_bf16_sort", c_int, [P, P, c_int, S]),
        ("snowllm_inkling_bf16_project", c_int, [P]*4 + [c_int, c_int, S]),
    ])
if hasattr(lib, "snowllm_inkling_expert_tiled"):
    _SIGS.append(("snowllm_inkling_expert_tiled", c_int, [P]*5 + [c_int]*7 + [S]))
for name in ("snowllm_inkling_expert_linear", "snowllm_inkling_expert_prefill"):
    if hasattr(lib, name):
        _SIGS.append((name, c_int, [P]*5 + [c_int]*6 + [S]))
if hasattr(lib, "snowllm_lfm2_short_conv"):
    _SIGS.extend((("snowllm_lfm2_short_conv", c_int, [P]*10+[c_int64]*5+[S]),
                  ("snowllm_lfm2_rope", c_int, [P]*3+[c_int64]*2+[S])))

if hasattr(lib, "snowllm_lfm2_short_conv_spec"):
    _SIGS.extend((("snowllm_lfm2_short_conv_spec", c_int, [P]*8+[c_int64]*4+[S]),
                  ("snowllm_lfm2_conv_advance", c_int, [P]*4+[c_int64]*3+[S])))

if hasattr(lib, "snowllm_mtp_prefill_suffix_rows"):
    _SIGS.append(("snowllm_mtp_prefill_suffix_rows", c_int64, [c_int64, c_int, c_int]))

if hasattr(lib, "snowllm_mtp_hc_qkv_proj_kquant"):
    _qkv_args = next(args for name, _, args in _SIGS if name == "snowllm_qwen4exp_hc_qkv_proj_kquant")
    _SIGS.append(("snowllm_mtp_hc_qkv_proj_kquant", c_int, _qkv_args[:-1] + [c_int64, S]))

_missing = []
if hasattr(lib, 'snowllm_linear_commit'):
    _SIGS.extend((
        ('snowllm_linear_defer_snapshots', c_int, [c_int64]),
        ('snowllm_linear_commit', c_int, [P, c_int64, P, P, c_int64, c_int64, c_int, P, S]),
    ))
if hasattr(lib, 'snowllm_hc_combine_mix'):
    _linear_args=next(args for name,_,args in _SIGS if name=='snowllm_qwen4exp_hc_linear_attn')
    _SIGS.extend((
        ('snowllm_hc_combine_mix_workspace_bytes', c_int64, [P]),
        ('snowllm_hc_combine_mix', c_int, [P,P,P,c_int64,S]),
        ('snowllm_hc_output_project_workspace_bytes', c_int64, [P,c_int,c_int]),
        ('snowllm_hc_output_project', c_int, [P,P,P,c_int64]+[P]*4+[c_int,P,P,c_int64,c_int,c_int,S]),
        ('snowllm_hc_linear_step_workspace_bytes', c_int64, [P,c_int64,c_int,c_int]),
        ('snowllm_hc_linear_step', c_int, [P,P,c_int64,c_int64]+_linear_args),
    ))
_SIGS.extend((
    ('snowllm_hc_activation_plan', c_int, [c_int64,c_int64,c_int,P]),
    ('snowllm_hc_mixed_qkv', c_int, [P,P,c_int64,P,P,c_int64,c_int,P,P,S]),
))
if hasattr(lib, 'snowllm_kquant_supported'):
    _SIGS.append(('snowllm_kquant_supported', c_int, [c_int]))
if hasattr(lib, 'snowllm_flash_prepare_weight'):
    _SIGS.extend((
        ('snowllm_flash_layout_bytes', c_int64, [c_int]*3+[c_int64]*2),
        ('snowllm_flash_prepare_weight', c_int, [c_int]*2+[P]*4+[c_int64]*2+[S]),
    ))
_SIGS.append(('snowllm_attention_projection_rows',c_int,[P,c_int64,c_int64,P,c_int,c_int64,P,S]))
if hasattr(lib, 'snowllm_mtp_head_q2_bytes'):
    _SIGS.extend((
        ('snowllm_mtp_head_q2_bytes', c_int64, [c_int]*4),
        ('snowllm_mtp_head_proxy_q2', c_int, [P, P, c_int, c_int, c_int, S]),
        ('snowllm_mtp_head_q2', c_int, [P]*6+[c_int64]+[c_int]*4+[S]),
    ))
if hasattr(lib, 'snowllm_glm_hc_norm_proj_workspace_bytes'):
    _SIGS.append(('snowllm_glm_hc_norm_proj_workspace_bytes', c_int64, [c_int]))
if hasattr(lib, 'snowllm_mtp_head_proxy_q4'):
    _SIGS.extend((
        ('snowllm_mtp_head_proxy_q4', c_int, [P, P, c_int, c_int, S]),
        ('snowllm_mtp_head_refine_bytes', c_int64, [c_int]*2),
        ('snowllm_mtp_head_refine', c_int, [P]*5+[c_int64]+[c_int]*3+[S]),
    ))
if hasattr(lib, 'snowllm_mtp_head_proxy_q4_kquant'):
    _SIGS.extend((
        ('snowllm_mtp_head_proxy_q4_kquant', c_int, [c_int, P, P, c_int, c_int, S]),
        ('snowllm_mtp_head_refine_bytes_kquant', c_int64, [c_int]*3),
        ('snowllm_mtp_head_refine_kquant', c_int, [c_int]+[P]*5+[c_int64]+[c_int]*3+[S]),
    ))
if hasattr(lib, 'snowllm_mtp_norm_project'):
    _SIGS.append(('snowllm_mtp_norm_project', c_int, [P]*5+[c_int64,c_int64,c_int,c_float,S]))
if hasattr(lib,'snowllm_mtp_norm_project_step'):
    _SIGS.extend((
        ('snowllm_mtp_norm_project_workspace_bytes',c_int64,[c_int64,c_int,c_int64,c_int]),
        ('snowllm_mtp_norm_project_step',c_int,[P]*5+[c_int64,c_int64,c_int,c_int64,c_float,c_int,S]),
    ))
if hasattr(lib, 'snowllm_disk_iq_supported'):
    _SIGS.append(('snowllm_disk_iq_supported', c_int, [c_int, c_int]))
if hasattr(lib, 'snowllm_disk_pack_iq'):
    _SIGS.append(('snowllm_disk_pack_iq', c_int, [c_int, c_int, P, c_int64, P, c_int64, P, S]))
if hasattr(lib, 'snowllm_dspark_mxfp4'):
    _SIGS.extend([
        ('snowllm_dspark_mxfp4_workspace_bytes', c_int64, [c_int64]),
        ('snowllm_dspark_mxfp4', c_int, [c_int64] + [P]*11 + [c_int64, S]),
    ])
if hasattr(lib, 'snowllm_moe_compact_iq_role_bytes'):
    _SIGS.append(('snowllm_moe_compact_iq_role_bytes', c_int64, [c_int, c_int64, c_int]))
if hasattr(lib, 'snowllm_moe_compact_iq_bytes'):
    _SIGS.append(('snowllm_moe_compact_iq_bytes', c_int64, [c_int, c_int64]))
if hasattr(lib, 'snowllm_ple_iq4nl_to_bf16'):
    _SIGS.append(('snowllm_ple_iq4nl_to_bf16', c_int, [P, c_int64, P, c_int64, S]))
if hasattr(lib,'snowllm_ple_plan'):
    _SIGS.append(('snowllm_ple_plan',c_int,[c_int64,c_int64,c_int,c_int,c_int,P]))
if hasattr(lib,'snowllm_ple_project'):
    _SIGS.extend((
        ('snowllm_ple_prepared_bytes',c_int64,[c_int64]),
        ('snowllm_ple_project_workspace_bytes',c_int64,[c_int64]),
        ('snowllm_ple_pack_fp32',c_int,[P,P]+[c_int64]*4+[S]),
        ('snowllm_ple_project',c_int,[P,c_int64]+[P]*5+[c_int64,c_int64,c_int,S]),
    ))
if hasattr(lib, 'snowllm_hc_moe_activation_plan') and hasattr(lib, 'snowllm_inference_hc_moe'):
    _SIGS.extend((
        ('snowllm_hc_moe_activation_plan', c_int, [P, c_int64, c_int]),
        ('snowllm_inference_hc_moe', c_int, [P]*5 + [c_int64, c_int64, c_int, S]),
    ))
if hasattr(lib, 'snowllm_inference_moe_norm'):
    _SIGS.append(('snowllm_inference_moe_norm', c_int,
                  [c_void_p]*4+[c_float]+[c_void_p]*4+[c_int64,c_int64,S]))
if hasattr(lib, 'snowllm_paged_attention_prepare'):
    _SIGS += [
        ('snowllm_paged_attention_prepared_bytes', c_int64, [c_int64,c_int64,c_int64,c_int]),
        ('snowllm_paged_attention_prepare', c_int, [P,P,c_int64,c_int64,c_int64,c_int64,S]),
    ]
if hasattr(lib, 'snowllm_mlp_geglu_rows'):
    _SIGS.append(('snowllm_mlp_geglu_rows', c_int, [P]*3 + [c_int64]*4 + [S]))
if hasattr(lib, 'snowllm_gemm_kquant_fanout'):
    _SIGS.append(('snowllm_gemm_kquant_fanout', c_int, [P, P, c_int, c_int, c_int, P, c_int64, S]))
if hasattr(lib, 'snowllm_qsa_prefill_metadata'):
    _SIGS.append(('snowllm_qsa_prefill_metadata', c_int, [P]*9+[c_int64]*7+[c_float,P,P,S]))
if hasattr(lib, 'snowllm_gemma4_vision_attention'):
    _SIGS.append(('snowllm_gemma4_vision_attention', c_int, [P]*4 + [c_int64, S]))

if hasattr(lib, 'snowllm_vision_attention_mapped'):
    _SIGS += [
        ('snowllm_vision_attention_tile_count', c_int64, [c_int64,c_int64]),
        ('snowllm_vision_attention_tile_map', c_int, [P,P,c_int64,c_int64,S]),
        ('snowllm_vision_attention_mapped', c_int, [P]*6+[c_int64]*5+[S]),
    ]
for _name, _res, _args in _SIGS:
    try:
        _fn = getattr(lib, _name)
    except AttributeError:
        _missing.append(_name)
        continue
    _fn.restype = _res
    _fn.argtypes = [c_void_p if _a is S else _a for _a in _args]
if _missing:
    raise SnowLLMError(f"{_lib_path} is missing {len(_missing)} entry points this binding needs:\n  "
                       + "\n  ".join(_missing))


LAUNCHES = frozenset(_n for _n, _, _a in _SIGS if _a and S in _a)


def check(status: int, what: str) -> None:
    if status != 0:
        msg = lib.snowllm_error_string(status).decode()
        if WINDOWS and status == 2:  # hipErrorOutOfMemory
            msg += f"\n{WINDOWS_PAGEFILE_HINT}"
        raise SnowLLMError(f"{what}: hip status {status}: {msg}")


def synchronize(stream: int = 0) -> None:
    check(lib.snowllm_synchronize(stream), "synchronize")


def assert_single_hip_runtime() -> None:
    paths = hip_runtimes()
    if len(paths) > 1:
        raise SnowLLMError(
            "two HIP runtimes are loaded in this process -- torch's device pointers are not valid "
            "in snowllm's kernels:\n  " + "\n  ".join(sorted(paths))
        )
