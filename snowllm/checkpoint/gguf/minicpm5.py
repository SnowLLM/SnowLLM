# SPDX-License-Identifier: Apache-2.0
from ...errors import SnowLLMError
from .tokenizer import stop_token_ids

ARCH = "minicpm5_moe"


def config(g):
    def need(key):
        return g.need("{arch}." + key)

    head_dim = need("attention.key_length")
    if need("attention.value_length") != head_dim or need("rope.dimension_count") != head_dim:
        raise SnowLLMError("MiniCPM5 requires full-width RoPE and equal query, key and value head sizes")
    if need("expert_gating_func") != 2 or not need("expert_weights_norm"):
        raise SnowLLMError("MiniCPM5 requires normalized sigmoid routing")
    cfg = dict(
        architectures=["MiniCPM5MoEForCausalLM"], model_type=ARCH,
        hidden_size=need("embedding_length"), vocab_size=len(g.need("tokenizer.ggml.tokens")),
        num_hidden_layers=need("block_count"), num_attention_heads=need("attention.head_count"),
        num_key_value_heads=need("attention.head_count_kv"), head_dim=head_dim,
        rms_norm_eps=need("attention.layer_norm_rms_epsilon"), rope_theta=need("rope.freq_base"),
        max_position_embeddings=need("context_length"), use_gated_attention="blk.0.attn_gate.weight" in g,
        intermediate_size=need("feed_forward_length"), first_k_dense_replace=need("leading_dense_block_count"),
        moe_intermediate_size=need("expert_feed_forward_length"), n_routed_experts=need("expert_count"),
        num_experts_per_tok=need("expert_used_count"), n_shared_experts=need("expert_shared_count"),
        routed_scaling_factor=need("expert_weights_scale"), tie_word_embeddings="output.weight" not in g,
        bos_token_id=g.need("tokenizer.ggml.bos_token_id"), eos_token_id=list(stop_token_ids(g)),
        pad_token_id=g.need("tokenizer.ggml.padding_token_id"),
    )

    hidden, vocab = cfg["hidden_size"], cfg["vocab_size"]
    heads, kv = cfg["num_attention_heads"] * head_dim, cfg["num_key_value_heads"] * head_dim
    dense, inter, experts = cfg["intermediate_size"], cfg["moe_intermediate_size"], cfg["n_routed_experts"]
    def check(name, shape):
        if name not in g or g[name].shape != shape:
            raise SnowLLMError(f"MiniCPM5 requires {name} with shape {shape}")

    check("token_embd.weight", (vocab, hidden))
    check("output.weight", (vocab, hidden))
    check("output_norm.weight", (hidden,))
    for i in range(cfg["num_hidden_layers"]):
        prefix = f"blk.{i}."
        for op, shape in (("q", (heads, hidden)), ("k", (kv, hidden)), ("v", (kv, hidden)),
                          ("gate", (heads, hidden)), ("output", (hidden, heads))):
            check(prefix + "attn_" + op + ".weight", shape)
        for norm in ("attn_norm.weight", "ffn_norm.weight"):
            check(prefix + norm, (hidden,))
        if i < cfg["first_k_dense_replace"]:
            for op, shape in (("gate", (dense, hidden)), ("up", (dense, hidden)), ("down", (hidden, dense))):
                check(prefix + "ffn_" + op + ".weight", shape)
        else:
            check(prefix + "ffn_gate_inp.weight", (experts, hidden))
            check(prefix + "exp_probs_b.bias", (experts,))
            for op, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
                check(prefix + "ffn_" + op + "_exps.weight", (experts, *shape))
                check(prefix + "ffn_" + op + "_shexp.weight", shape)
    return cfg
