# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import json
from typing import TYPE_CHECKING, NamedTuple

from ...errors import SnowLLMError
from . import GGUF
from . import minicpmv

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast

NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5

NFC = {"type": "NFC"}
NO_NORM = {"type": "Sequence", "normalizers": []}


class Pre(NamedTuple):
    normalizer: dict | None
    splits: tuple[str, ...]


PRE_TOKENIZER = {
    "minicpm5": Pre(None, (
        r"\p{N}{1,3}",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+"
        r"[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    )),
    "inkling2": Pre(NO_NORM, (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",)),
    "glm4": Pre(NO_NORM, (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+"
        r"[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",)),
    "qwen35": Pre(NFC, (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}"
        r"\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",)),
    "qwen2": Pre(NFC, (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+"
        r"[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",)),
    "joyai-llm": Pre(NO_NORM, (
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+'''
        r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    )),
}

PRE_TOKENIZER["qwen4"] = Pre(NO_NORM, PRE_TOKENIZER["qwen35"].splits)
PRE_TOKENIZER["lfm2"] = PRE_TOKENIZER["glm4"]

BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
              "use_regex": False}


def _gemma4_json(g: GGUF, vocab: dict[str, int], added: list[dict]) -> dict:
    tokens = g.need("tokenizer.ggml.tokens")
    a = {"Sequence": {"id": "A", "type_id": 0}}
    b = {"Sequence": {"id": "B", "type_id": 1}}
    prefix, specials = [], {}
    if g.get("tokenizer.ggml.add_bos_token", True):
        bos_id = g.need("tokenizer.ggml.bos_token_id")
        bos = tokens[bos_id]
        prefix.append({"SpecialToken": {"id": bos, "type_id": 0}})
        specials[bos] = {"id": bos, "ids": [bos_id], "tokens": [bos]}
    return {
        "version": "1.0", "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                          "behavior": "MergedWithPrevious", "invert": False},
        "post_processor": {"type": "TemplateProcessing", "single": [*prefix, a],
                           "pair": [*prefix, a, b], "special_tokens": specials},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "unk_token": tokens[g.need("tokenizer.ggml.unknown_token_id")],
                  "fuse_unk": True, "byte_fallback": True, "vocab": vocab,
                  "merges": g.need("tokenizer.ggml.merges")},
    }


def tokenizer_json(g: GGUF) -> dict:
    model = g.need("tokenizer.ggml.model")
    if model not in ("gpt2", "gemma4"):
        raise SnowLLMError(f"{g.path.name} uses the {model!r} tokenizer; SnowLLM's GGUF reader "
                           "supports 'gpt2' and 'gemma4'")

    tokens = g.need("tokenizer.ggml.tokens")
    types = g.get("tokenizer.ggml.token_type")
    if types is None and g.get("{arch}.variant") == "v41_flash":
        # This converter omits token types; these ranges match V4.1's tokenizer.json.
        types = [NORMAL] * len(tokens)
        for i in (0, 1, 2, *range(128000, len(tokens))):
            types[i] = USER_DEFINED if 128799 <= i <= 128845 or 129264 <= i <= 129270 else CONTROL
    types = types or [NORMAL] * len(tokens)
    if len(types) != len(tokens):
        raise SnowLLMError(f"{g.path.name} has {len(tokens)} tokens but {len(types)} token types")
    if g.get("tokenizer.ggml.pre") == "qwen4":
        tokens = [f"<|reserved_token_{i}|>" if kind == UNUSED else token
                  for i, (token, kind) in enumerate(zip(tokens, types))]
        types = [USER_DEFINED if kind == UNUSED else kind for kind in types]

    if len(set(tokens)) != len(tokens):
        raise SnowLLMError(f"{g.path.name} repeats a token in its vocabulary, so one of the two "
                           f"ids for it could never be produced")
    normal = [i for i, k in enumerate(types) if k == NORMAL]
    if not normal:
        raise SnowLLMError(f"{g.path.name} marks no token as normal, so it has no BPE vocabulary")
    vocab = {t: i for i, t in enumerate(tokens if model == "gemma4" else tokens[:normal[-1] + 1])}

    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": k == CONTROL}
             for i, (t, k) in enumerate(zip(tokens, types)) if k in (CONTROL, USER_DEFINED)]

    if model == "gemma4":
        return _gemma4_json(g, vocab, added)

    pre = str(g.get("tokenizer.ggml.pre", ""))
    rule = PRE_TOKENIZER.get("qwen2" if pre == "qwen35" and minicpmv.is_model(g) else pre)
    if rule is None:
        raise SnowLLMError(
            f"{g.path.name} declares the {pre!r} pre-tokenizer, whose splitting rule SnowLLM does "
            f"not know. Guessing one would tokenize most text correctly and some of it silently "
            f"wrong, so it will not; known ones are {', '.join(sorted(PRE_TOKENIZER))}.")

    byte_level = BYTE_LEVEL
    post_processor = decoder = BYTE_LEVEL
    unk_token = None
    if pre == "minicpm5":
        bos_id = g.need("tokenizer.ggml.bos_token_id")
        bos = tokens[bos_id]
        unk_token = tokens[g.need("tokenizer.ggml.unknown_token_id")]
        def sequence(name, type_id):
            return [{"SpecialToken": {"id": bos, "type_id": type_id}},
                    {"Sequence": {"id": name, "type_id": type_id}}]
        post_processor = {"type": "TemplateProcessing", "single": sequence("A", 0),
                          "pair": sequence("A", 0) + sequence("B", 1),
                          "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}}}
        byte_level = dict(BYTE_LEVEL, trim_offsets=True)
        decoder = dict(byte_level, add_prefix_space=True, use_regex=True)
        for token in added:
            if token["content"].startswith("<unused_token_"):
                token.update(special=False, normalized=True)

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": rule.normalizer,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            *({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False}
              for r in rule.splits),
            byte_level,
        ]},
        "post_processor": post_processor,
        "decoder": decoder,
        "model": {
            "type": "BPE", "dropout": None, "unk_token": unk_token,
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": False, "byte_fallback": False,
            "ignore_merges": pre in ("inkling2", "lfm2", "qwen4") or (pre == "glm4" and g.arch == "glm5-next"),
            "vocab": vocab, "merges": list(g.need("tokenizer.ggml.merges")),
        },
    }


def build(g: GGUF) -> "PreTrainedTokenizerFast":
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    tokens = g.need("tokenizer.ggml.tokens")

    def named(key: str) -> str | None:
        i = g.get(key)
        return None if i is None else tokens[int(i)]

    extras = {}
    if g.get("tokenizer.ggml.pre") == "minicpm5":
        extras["unk_token"] = named("tokenizer.ggml.unknown_token_id")
    if g.get("tokenizer.ggml.model") == "gemma4":
        extras["unk_token"] = named("tokenizer.ggml.unknown_token_id")
        extras["mask_token"] = named("tokenizer.ggml.mask_token_id")
    if minicpmv.is_model(g):
        extras["extra_special_tokens"] = minicpmv.SPECIAL_TOKENS
    cls = PreTrainedTokenizerFast
    if g.get("tokenizer.ggml.pre") == "qwen4":
        from ..tokenizer.qwen4 import Qwen4Tokenizer
        cls = Qwen4Tokenizer
    elif g.arch == "deepseek41" or g.get("{arch}.variant") == "v41_flash":
        from ..tokenizer.deepseek_v41 import DeepSeekV41Tokenizer
        cls = DeepSeekV41Tokenizer
    tok = cls(
        tokenizer_object=Tokenizer.from_str(json.dumps(tokenizer_json(g))),
        chat_template=g.get("tokenizer.chat_template"),
        eos_token=named("tokenizer.ggml.eos_token_id"),
        bos_token=named("tokenizer.ggml.bos_token_id"),
        pad_token=named("tokenizer.ggml.padding_token_id"),
        add_bos_token=bool(g.get("tokenizer.ggml.add_bos_token", False)),
        model_max_length=int(g.get("{arch}.context_length", 1 << 30)),
        clean_up_tokenization_spaces=False,
        **extras,
    )
    if g.arch == "deepseek41":
        tok.literal_inputs = True
    if g.get("tokenizer.ggml.model") == "gemma4":
        tok.reasoning_tags = ("<|channel>thought\n", "<channel|>")
    return tok


EXTRA_STOPS = ("<|endoftext|>",)


IMAGE_TOKEN = "<|image_pad|>"


def image_token_id(g: GGUF) -> int | None:
    tokens = g.need("tokenizer.ggml.tokens")
    marker = {"inkling2_loop": "<|unused_200054|>", "glm5-next": "<|image|>", "gemma4": "<|image|>"}.get(g.arch, IMAGE_TOKEN)
    if g.arch == "deepseek41" or (g.arch == "deepseek4" and g.get("{arch}.variant") == "v41_flash"):
        marker = "<｜deepseek_image｜>"
    try:
        return tokens.index(marker)
    except ValueError:
        return None


def stop_token_ids(g: GGUF) -> tuple[int, ...]:
    tokens = g.need("tokenizer.ggml.tokens")
    out = []
    eos = g.get("tokenizer.ggml.eos_token_id")
    if eos is not None:
        out.append(int(eos))
    for key in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"):
        if (i := g.get(key)) is not None and int(i) not in out:
            out.append(int(i))
    index = {t: i for i, t in enumerate(tokens)}
    extra = {"minicpm5_moe": ("<|im_end|>",), "inkling2_loop": (), "gemma4": ("<turn|>", "<|tool_response>")}.get(g.arch, EXTRA_STOPS)
    for name in extra:
        if (i := index.get(name)) is not None and i not in out:
            out.append(i)
    if not out:
        raise SnowLLMError(f"{g.path.name} names no eos token, so generation would never stop")
    return tuple(out)
