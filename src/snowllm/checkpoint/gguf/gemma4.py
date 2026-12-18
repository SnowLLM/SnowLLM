# SPDX-License-Identifier: Apache-2.0
from ...errors import SnowLLMError
from .tokenizer import stop_token_ids

ARCH = "gemma4"


def config(g):
    def need(key):
        return g.need("{arch}." + key)

    n = need("block_count")
    sliding = need("attention.sliding_window_pattern")
    kv = need("attention.head_count_kv")
    if (not isinstance(sliding, list) or len(sliding) != n or
            not isinstance(kv, list) or len(kv) != n):
        raise SnowLLMError("Gemma 4 requires a sliding-window flag and KV head count for each layer")
    local_kv = {v for v, local in zip(kv, sliding) if local}
    global_kv = {v for v, local in zip(kv, sliding) if not local}
    if len(local_kv) != 1 or len(global_kv) != 1:
        raise SnowLLMError("Gemma 4 requires consistent KV heads within each attention type")

    local_dim, global_dim = need("attention.key_length_swa"), need("attention.key_length")
    for suffix, dim in (("_swa", local_dim), ("", global_dim)):
        if need("attention.value_length" + suffix) != dim or need("rope.dimension_count" + suffix) != dim:
            raise SnowLLMError("Gemma 4 requires matching query, value and RoPE widths per layer")
    if need("embedding_length_per_layer_input") or need("attention.shared_kv_layers"):
        raise SnowLLMError("Gemma 4 text support requires the 26B-A4B MoE checkpoint")

    tokens = g.need("tokenizer.ggml.tokens")

    return dict(
        architectures=["Gemma4ForConditionalGeneration"], model_type=ARCH,
        hidden_size=need("embedding_length"), vocab_size=len(tokens),
        num_hidden_layers=n, layer_types=["sliding_attention" if local else "full_attention" for local in sliding],
        num_attention_heads=need("attention.head_count"), num_key_value_heads=local_kv.pop(),
        num_global_key_value_heads=global_kv.pop(), head_dim=local_dim, global_head_dim=global_dim,
        max_position_embeddings=need("context_length"), sliding_window=need("attention.sliding_window"),
        rms_norm_eps=need("attention.layer_norm_rms_epsilon"), final_logit_softcapping=need("final_logit_softcapping"),
        rope_parameters={
            "sliding_attention": dict(rope_type="default", rope_theta=need("rope.freq_base_swa")),
            "full_attention": dict(rope_type="proportional", rope_theta=need("rope.freq_base")),
        },
        intermediate_size=need("feed_forward_length"), moe_intermediate_size=need("expert_feed_forward_length"),
        num_experts=need("expert_count"), num_experts_per_tok=need("expert_used_count"),
        tie_word_embeddings="output.weight" not in g, bos_token_id=g.need("tokenizer.ggml.bos_token_id"),
        eos_token_id=list(stop_token_ids(g)),
    )
