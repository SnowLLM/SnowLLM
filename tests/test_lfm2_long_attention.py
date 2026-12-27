# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import sys

import numpy as np

import _harness
from _tensor_reference import array, softmax
from snowllm import cli, tensor as st
from snowllm.engine import SamplingParams

TEST_TAGS = ('gpu', 'e2e', 'checkpoint', 'numerical', 'slow')


def cache_rows(pool, pages, heads, dim, page, *, key):
    x = array(pool.view(st.bfloat16))
    if key:
        x = x.reshape(-1, heads, dim // 16, page, 16)[pages].transpose(0, 3, 1, 2, 4)
    else:
        x = x.reshape(-1, heads, page // 4, dim, 4)[pages].transpose(0, 2, 4, 1, 3)
    return x.reshape(-1, heads, dim)


def attention_reference(query, keys, values):
    rows, num_heads, dim = query.shape
    length, heads, _ = keys.shape
    query = query.reshape(rows, heads, num_heads // heads, dim)
    scores = np.einsum("bghd,tgd->bght", query, keys) * np.float32(dim**-.5)
    ends = np.arange(length - rows + 1, length + 1)
    mask = np.arange(length) >= ends[:, None]
    scores = np.where(mask[:, None, None, :], -np.inf, scores)
    return np.einsum("bght,tgd->bghd", softmax(scores), values).reshape(rows, num_heads, dim)


def main():
    root = _harness.checkpoint("LFM2.5-8B-A1B-Q4_K_M", env="SNOWLLM_LFM_DIR")
    length = int(os.environ.get("SNOWLLM_LFM_ATTENTION_TOKENS", "8192"))
    state = cli.build(str(root), max_num_seqs=1, max_model_len=length+32,
        num_kv_blocks=None, default_max_tokens=1, profile_dir=None, seed=0,
        prefill_chunk=512, num_spec=0, prefix_memory_ratio=0)
    engine, tok = state.engine.engine, state.tokenizer
    check = _harness.Checks(55)
    checked = []
    for i, layer in enumerate(state.model.layers):
        if not hasattr(layer.attn, "geo"):
            continue
        original = layer.attn._attend

        def attend(ctx, q, pools, *, original=original, layer=i, geo=layer.attn.geo):
            out = original(ctx, q, pools)
            b = ctx.batch
            if not b.is_prefill or b.host_seq_lens[0] != length:
                return out
            page = ctx.block_size
            pages = array(b.block_tables[0, : (length+page-1)//page])
            heads, dim = geo.num_kv_heads, geo.head_size
            k = cache_rows(pools[0], pages, heads, dim, page, key=True)[:length].astype(np.float32)
            v = cache_rows(pools[1], pages, heads, dim, page, key=False)[:length].astype(np.float32)
            rows = min(3, len(q))
            query = array(q[-rows:]).astype(np.float32).reshape(rows, geo.num_heads, dim)
            expected = attention_reference(query, k, v)
            error = _harness.rel(out[-rows:], expected)
            check(f"layer {layer} long attention versus FP32", error < .005, f"relL2={error:.6f}")
            checked.append(layer)
            return out

        layer.attn._attend = attend
    unit = tok.encode("这是一条普通的仓库记录，内容为日常库存更新。\n", add_special_tokens=False)
    ids = (unit * (1+length//len(unit)))[:length]
    r = engine.add(ids, SamplingParams(temperature=0, max_new_tokens=1))
    engine.run()
    check("all six attention layers checked", len(checked) == 6, checked)
    check("long prefill finishes", r.done and len(r.out) == 1)
    asyncio.run(state.engine.close())
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
