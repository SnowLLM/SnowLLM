# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import unittest

import torch

from snowllm._capi import lib
from snowllm.checkpoint import loader
from snowllm.engine import Engine, SamplingParams

TEST_TAGS = ('gpu', 'e2e', 'checkpoint', 'slow')


@unittest.skipUnless(os.getenv("SNOWLLM_GEMMA4_GGUF"), "requires the Gemma 4 26B-A4B IT Q4_K_M GGUF")
class Gemma4ServingTest(unittest.TestCase):
    @torch.inference_mode()
    def test_batched_prefill_decode_graphs_and_ring_restore(self):
        path = Path(os.environ["SNOWLLM_GEMMA4_GGUF"])
        root = path.parent if path.is_file() else path
        tokenizer, stops = loader.load_tokenizer(root)
        cfg = dict(ctx=2560, chunk=128, slots=2, prefix_ratio=.08)
        model = loader.load(root, mtp=False, vision=False, kv=cfg)
        engine = Engine(model, max_model_len=cfg["ctx"], max_num_seqs=cfg["slots"],
                        prefill_chunk=cfg["chunk"], batch_prefill=True, stop_token_ids=stops,
                        prefix_memory_ratio=cfg["prefix_ratio"], enforce_eager=False)
        self.addCleanup(engine.runner._discard_pools)
        self.assertEqual(engine.graph_sizes, [1, 2])

        def prompt(text):
            chat = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return tokenizer.encode(chat, add_special_tokens=False)

        def run(*prompts):
            params = SamplingParams(temperature=0, max_new_tokens=3)
            requests = [engine.add(ids, params) for ids in prompts]
            engine.run()
            return requests

        asks = [prompt(f"What is the capital of {country}? Answer in the format City, Country.")
                for country in ("France", "Germany")]
        replays = engine.runner.n_graph_replays
        france, germany = run(*asks)
        self.assertEqual(engine.n_batched_prefills, 1)
        self.assertGreater(engine.runner.n_graph_replays, replays)
        self.assertEqual(tokenizer.decode(france.out), "Paris, France")
        self.assertEqual(tokenizer.decode(germany.out), "Berlin, Germany")

        ring = engine.runner.ring_pages * engine.runner.block_size
        self.assertGreater(ring, 0)
        long_prompt = prompt(" apple" * (ring + 32) + " Name the capital of France.")
        cold, = run(long_prompt)
        warm, = run(long_prompt)
        self.assertGreaterEqual(warm.cached_tokens, ring)
        self.assertEqual(warm.out, cold.out)


    def test_assistant_matches_greedy_target_with_two_requests(self):
        self._check_assistant()

    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_refine_kquant"), "needs kquant draft heads")
    def test_shortlist_matches_greedy_target_with_two_requests(self):
        self._check_assistant(quant="q4")

    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_q2"), "requires Q2 MTP kernels")
    def test_q2_matches_greedy_target_with_two_requests(self):
        self._check_assistant(quant="q2")

    @torch.inference_mode()
    def _check_assistant(self, *, quant=None):
        path = Path(os.environ["SNOWLLM_GEMMA4_GGUF"])
        root = path.parent if path.is_file() else path
        if not any(root.glob("mtp-*.gguf")):
            self.skipTest("requires the matching 26B-A4B assistant GGUF")
        tokenizer, stops = loader.load_tokenizer(root)
        prompts = []
        for text in ("Write the numbers from 1 to 30 separated by commas, starting with 1.",
                     "Give me a Python function that returns the Fibonacci number at index n."):
            chat = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append(tokenizer.encode(chat, add_special_tokens=False))
        cfg = dict(ctx=512, chunk=128, slots=2, num_spec=3, prefix_ratio=0.)
        model = loader.load(root, mtp=True, vision=False, kv=cfg,
                            mtp_head_shortlist=quant is not None, mtp_head_shortlist_quant=quant)
        self.assertEqual(model.mtp.shortlist_head is not None, quant == "q4")
        self.assertEqual(model.mtp.shortlist_q2 is not None, quant == "q2")
        reference = None
        for depth, adaptive in ((0, False), (3, False), (3, True)):
            engine = Engine(model, max_model_len=cfg["ctx"], max_num_seqs=cfg["slots"],
                            prefill_chunk=cfg["chunk"], stop_token_ids=stops, prefix_memory_ratio=0.,
                            num_spec=depth, mtp_adaptive=adaptive, enforce_eager=False)
            try:
                requests = [engine.add(ids, SamplingParams(temperature=0, max_new_tokens=32))
                            for ids in prompts]
                engine.run()
                result = [r.out for r in requests]
                self.assertEqual([len(row) for row in result], [32, 32])
                if depth == 0:
                    reference = result
                    continue
                self.assertEqual(result, reference)
                self.assertGreater(engine.runner.n_graph_replays, 0)
                self.assertGreater(engine.runner.n_draft_replays, 0)
                self.assertGreater(sum(engine.spec.accept_hist[1:]), 0)
                if adaptive:
                    self.assertGreater(sum(count > 0 for count in engine.spec.verify_hist), 1)
            finally:
                engine.runner._discard_pools()


if __name__ == "__main__":
    unittest.main()
