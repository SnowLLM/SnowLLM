# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from snowllm import ops
from snowllm._capi import SnowLLMError, lib
from snowllm.ops.moe import KQuantExpertWeight


class DraftHeadTests(unittest.TestCase):
    def test_proxy_uses_requested_vocabulary(self):
        hidden, vocab = 2048, 4096
        raw = torch.zeros(lib.snowllm_kquant_gguf_bytes(8, vocab, hidden), device="cuda", dtype=torch.uint8)
        q4 = ops.mtp_head_proxy_q4(raw, hidden, vocab)
        self.assertEqual(q4.nbytes, lib.snowllm_kquant_gguf_bytes(4, vocab, hidden))
        self.assertEqual(q4.count_nonzero().item(), 0)

    def test_refine_checks_the_packed_target(self):
        hidden, vocab = 2048, 4096
        def buffer(n):
            return torch.zeros(n, dtype=torch.uint8, device="cuda")
        codes = buffer(lib.snowllm_kquant_quant_bytes(8, vocab, hidden))
        scales = buffer(lib.snowllm_kquant_meta_bytes(8, vocab, hidden))
        workspace = buffer(ops.mtp_head_refine_bytes(hidden, vocab))
        x = torch.zeros((1, hidden), dtype=torch.bfloat16, device="cuda")
        logits = torch.arange(vocab, dtype=torch.float32, device="cuda").reshape(1, -1)
        target = KQuantExpertWeight(codes, scales, 8)
        for weights, ws in [
            (KQuantExpertWeight(codes, scales, 4), workspace),
            (KQuantExpertWeight(codes[:-1], scales, 8), workspace),
            (KQuantExpertWeight(codes, scales[:-1], 8), workspace),
            (target, workspace[:-1]),
        ]:
            with self.assertRaises(SnowLLMError):
                ops.mtp_head_refine(x, weights, logits, ws)
        ops.mtp_head_refine(x, target, logits, workspace)
        kept = logits.isfinite()
        self.assertGreater(kept.sum().item(), 0)
        self.assertTrue(torch.all(logits[kept] == 0).item())
        self.assertTrue(torch.isneginf(logits[~kept]).all().item())
