# SPDX-License-Identifier: Apache-2.0
import struct

import torch

from ...errors import SnowLLMError
from .ple_io import SplitPleRows


def _metadata(rd, key, dtype, count):
    path, stored, shape, offset, size = rd.file_range(key)
    if stored != dtype or shape != (count,) or size != count * dtype.itemsize:
        raise SnowLLMError(f"{key}: expected {count} {dtype} values, got {shape} {stored}")
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read(size)
    if len(data) != size:
        raise SnowLLMError(f"{key}: incomplete checkpoint metadata")
    return data


def _ple_prefix(cfg):
    return f"model.language_model.layers.{cfg['ple_layers'][0]}.ple.ple_embedding."


def text_config(rd, cfg, quant):
    if quant.get("quant_method") != "fp8" or quant.get("weight_block_size") != [128, 128]:
        raise SnowLLMError("Qwen4 safetensors require 128x128 block-scaled FP8 experts")
    layers = [i - 1 for i in cfg["ple_layer_ids"]]
    if len(layers) != 1 or not 0 <= layers[0] < cfg["num_hidden_layers"]:
        raise SnowLLMError(f"expected one Qwen4 PLE embedding layer, got {layers}")
    heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    if heads <= 0 or cfg["ple_embed_dim"] % heads:
        raise SnowLLMError("Qwen4 PLE embedding width must be divisible by its number of heads")
    cfg = dict(cfg, ple_layers=layers, ple_eos_token_id=cfg["eos_token_id"],
               ngram_head_dim=cfg["ple_embed_dim"] // heads,
               attn_output_gate=cfg["output_gate_type"] == "sigmoid")
    prefix = _ple_prefix(cfg)
    for field, name, n in (("ngram_multipliers", "layer_multipliers", cfg["ngram_size"]),
                           ("ngram_head_offsets", "ngram_heads_offsets", heads),
                           ("ngram_head_vocab_sizes", "ngram_heads_vocab_sizes", heads)):
        cfg[field] = struct.unpack(f"<{n}q", _metadata(rd, prefix + name, torch.int64, n))
    # A file can hold both ordinary experts and part of the disk-resident embedding.
    for i in range(cfg["split_ngram_parts"]):
        key = f"{prefix}ngram_embedding.shard_{i}.weight"
        rd.uncached_shards.add(rd.weight_map[key])
    return cfg


def ple_storage(rd, cfg):
    prefix = _ple_prefix(cfg) + "ngram_embedding."
    scale = _metadata(rd, prefix + "weight_scale", torch.bfloat16, 1)
    scale, = struct.unpack("<f", b"\0\0" + scale)
    width = cfg["ngram_head_dim"]
    ranges = []
    rows = 0
    for i in range(cfg["split_ngram_parts"]):
        key = f"{prefix}shard_{i}.weight"
        path, dtype, shape, offset, size = rd.file_range(key)
        if dtype != torch.uint8 or len(shape) != 2 or shape[1] != width or size != shape[0] * width:
            raise SnowLLMError(f"{key}: invalid FP8 embedding shard {dtype} {shape}")
        if ranges and ranges[-1][0] == path and ranges[-1][1] + ranges[-1][2] == offset:
            last_path, start, length = ranges[-1]
            ranges[-1] = last_path, start, length + size
        else:
            ranges.append((path, offset, size))
        rows += shape[0]
    return rows, scale, SplitPleRows(None, prefix, ranges, width)
