# SPDX-License-Identifier: Apache-2.0
import argparse
import os
from pathlib import Path

TEST_TAGS = ('gpu', 'e2e', 'checkpoint', 'slow')


def main():
    import _harness
    from snowllm.checkpoint import loader
    from snowllm.engine import Engine, SamplingParams

    parser = argparse.ArgumentParser()
    parser.add_argument("--dspark", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    draft_enabled = args.dspark or args.adaptive
    root = Path(os.environ.get("SNOWLLM_MINICPM5_DIR", Path.home() / "models/MiniCPM5-15B-A2.5B-Q4_K_M"))
    draft = root / "dspark"
    if not any(root.glob("*.gguf")) or (draft_enabled and not any(draft.glob("*.gguf"))):
        _harness.skip(f"MiniCPM5 checkpoint missing at {root}")
    tokenizer, stops = loader.load_tokenizer(root)
    model = loader.load(root, mtp=False, vision=False, kv=dict(ctx=256, slots=2, chunk=32))
    engine = Engine(model, max_num_seqs=2, max_model_len=256, prefill_chunk=32, batch_prefill=True,
                    stop_token_ids=stops, prefix_memory_ratio=.08, dspark_adaptive=args.adaptive,
                    dflash_path=str(draft) if draft_enabled else None)
    cases = [
        ("What is the capital of France? Answer in one word.", "Paris"),
        ("Write the numbers from one to ten in English, separated by commas.",
         "one, two, three, four, five, six, seven, eight, nine, ten"),
    ]
    greedy = SamplingParams(temperature=0, max_new_tokens=32)
    requests = []
    for prompt, answer in cases:
        ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)], enable_thinking=False,
                                            add_generation_prompt=True, return_dict=True)["input_ids"]
        requests.append((engine.add(ids, greedy), answer))
    engine.run()
    checks = _harness.Checks()
    for req, answer in requests:
        expected = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.convert_tokens_to_ids("<|im_end|>")]
        checks(answer, req.out == expected and req.finish_reason == "stop", repr(tokenizer.decode(req.out)))
    # Batched prefill does not publish snapshots. Run a single request twice to exercise page reuse.
    prompt = requests[-1][0].prompt
    engine.batch_prefill = False
    first = engine.add(prompt, greedy)
    engine.run()
    repeat = engine.add(prompt, greedy)
    engine.run()
    checks("prefix cache hit", repeat.cached_tokens > 0)
    checks("cache replay matches fresh decode", repeat.out == first.out == requests[-1][0].out)
    checks("target graph replay", engine.runner.n_graph_replays > 0)
    if draft_enabled:
        checks("draft graph replay", engine.runner.n_draft_replays > 0)
        checks("draft acceptance", engine.stats().accounting["accept_len"] > 1)
    if args.adaptive:
        hist = engine.dflash.verify_hist
        print("Verified candidate counts (0 through 7):", hist, flush=True)
        checks("adaptive cost profile", bool(engine.dflash.costs))
        checks("adaptive verification", engine.dflash.adaptive and any(hist[:-1]))
    return checks.done()


if __name__ == "__main__":
    raise SystemExit(main())
