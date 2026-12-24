# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from snowllm import ops
from snowllm._capi import SnowLLMError, lib
from snowllm.ops.moe import KQuantExpertWeight

TEST_TAGS = ('gpu', 'unit', 'numerical')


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

    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_refine_kquant"), "needs kquant draft heads")
    def test_rerank_packed_rows(self):
        from snowllm.checkpoint.gguf.dequant import dequantize
        from snowllm.models.projection import pack_kquant

        vocab = 8192
        rng = torch.Generator(device="cuda").manual_seed(42)
        for fmt, hidden in ((6, 2048), (6, 2560), (6, 5120), (8, 1024), (8, 2048)):
            with self.subTest(fmt=fmt, hidden=hidden):
                size = lib.snowllm_kquant_gguf_bytes(fmt, vocab, hidden)
                raw = torch.randint(256, (size,), dtype=torch.uint8, device="cuda", generator=rng)
                if fmt == 6:
                    raw.view(-1, 210)[:, -2:].view(torch.float16).fill_(0.00001)
                else:
                    raw.view(-1, 34)[:, :2].view(torch.float16).fill_(0.0005)
                proxy = ops.mtp_head_proxy_q4(raw, hidden, vocab, fmt)
                if fmt == 6:
                    src = dequantize(raw[:210 * 64], "Q6_K", 256 * 64, torch.float32)
                    approx = dequantize(proxy[:144 * 64], "Q4_K", 256 * 64, torch.float32)
                    self.assertLess((src - approx).norm().item(), 0.1 * src.norm().item())
                x = torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda", generator=rng)

                def project(w):
                    out = torch.empty(2, vocab, dtype=torch.float32, device="cuda")
                    size = ops.projection_workspace_bytes(w, len(x), hidden)
                    scratch = torch.empty(size, dtype=torch.uint8, device="cuda")
                    ops.project_packed(x, w, out, vocab, hidden, scratch)
                    return out

                target = pack_kquant(raw, fmt, vocab, hidden)
                reference = project(target)
                scores = project(pack_kquant(proxy, 4, vocab, hidden))
                top = scores.argmax(dim=1, keepdim=True)
                size = ops.mtp_head_refine_bytes(hidden, vocab, fmt)
                ws = torch.empty(size, dtype=torch.uint8, device="cuda")
                ops.mtp_head_refine(x, target, scores, ws)
                kept = scores.isfinite()
                self.assertTrue((kept.sum(1) < vocab).all().item())
                self.assertTrue(kept.gather(1, top).all().item())
                self.assertTrue(torch.isneginf(scores[~kept]).all().item())
                torch.testing.assert_close(scores[kept], reference[kept])

    def test_q2_rejects_unsupported_head_before_allocating(self):
        for fmt, hidden, vocab in ((6, 1024, 248320), (4, 4096, 248320), (8, 1024, 248320), (8, 2048, 4096)):
            with self.assertRaises(SnowLLMError):
                ops.mtp_head_q2_bytes(hidden, vocab, fmt)

    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_q2"), "requires Q2 MTP kernels")
    def test_q2_head_plans(self):
        for fmt, hidden, vocab in ((8, 1024, 262144), (8, 2048, 248320), (6, 2048, 248320),
                                   (6, 2560, 248320), (6, 5120, 248320), (4, 4096, 154880)):
            with self.subTest(fmt=fmt, hidden=hidden):
                self.assertGreater(ops.mtp_head_q2_bytes(hidden, vocab, fmt), 0)
                self.assertGreater(ops.mtp_head_q2_bytes(hidden, vocab, fmt, workspace=True), 0)

    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_q2"), "requires Q2 MTP kernels")
    def test_q2_rescores_k_quant_rows(self):
        from snowllm.models.projection import pack_kquant

        for fmt, hidden, vocab, block in ((6, 2048, 248320, 210), (4, 4096, 154880, 144)):
            with self.subTest(fmt=fmt):
                raw = torch.zeros((vocab, hidden // 256, block), dtype=torch.uint8, device="cuda")
                tail = raw[-1:]
                tail.fill_(255)
                if fmt == 6:
                    tail[:, :, -2:].view(torch.float16).fill_(1.)
                    tail[:, :, -18:-2].fill_(1)
                else:
                    tail[:, :, :4].view(torch.float16).fill_(1.)
                proxy = ops.mtp_head_proxy_q2(raw.flatten(), hidden, vocab, fmt)
                target = pack_kquant(raw.flatten(), fmt, vocab, hidden)
                x = torch.ones(1, hidden, dtype=torch.bfloat16, device="cuda")
                logits = torch.empty(1, vocab, dtype=torch.float32, device="cuda")
                reference = torch.empty_like(logits)
                size = max(ops.mtp_head_q2_bytes(hidden, vocab, fmt, workspace=True),
                           ops.projection_workspace_bytes(target, 1, hidden))
                ws = torch.empty(size, dtype=torch.uint8, device="cuda")
                ops.project_packed(x, target, reference, vocab, hidden, ws)
                ops.mtp_head_q2(x, proxy, target, logits, ws)
                kept = logits.isfinite()
                self.assertEqual(kept.sum().item(), 512)
                self.assertTrue(logits[~kept].isneginf().all().item())
                self.assertGreater(reference[0, -1].item(), 0)
                self.assertEqual(logits.argmax().item(), vocab - 1)
                torch.testing.assert_close(logits[kept], reference[kept])

    @unittest.skipUnless(hasattr(lib, "snowllm_mtp_head_q2"), "requires Q2 MTP kernels")
    def test_q2_rescores_q8_rows_and_checks_workspace(self):
        from snowllm.models.projection import pack_kquant

        hidden, vocab = 2048, 248320
        raw = torch.zeros((vocab, hidden // 32, 34), dtype=torch.uint8, device="cuda")
        raw[:, :, :2].view(torch.float16).fill_(1.)
        raw[:, :, 2:] = 1
        best = vocab // 2
        raw[best, :, 2:] = 2
        raw = raw.flatten()
        proxy = ops.mtp_head_proxy_q2(raw, hidden, vocab, 8)
        self.assertEqual(proxy.numel(), ops.mtp_head_q2_bytes(hidden, vocab, 8))
        target = pack_kquant(raw, 8, vocab, hidden)
        x = torch.ones(2, hidden, dtype=torch.bfloat16, device="cuda")
        x[1].zero_()
        logits = torch.empty(2, vocab, dtype=torch.float32, device="cuda")
        size = ops.mtp_head_q2_bytes(hidden, vocab, 8, workspace=True)
        ws = torch.empty(size, dtype=torch.uint8, device="cuda")
        with self.assertRaisesRegex(SnowLLMError, "workspace"):
            ops.mtp_head_q2(x, proxy, target, logits, ws[:-1])
        ops.mtp_head_q2(x, proxy, target, logits, ws)
        kept = logits.isfinite()
        self.assertEqual(kept.sum(dim=1).tolist(), [512, 512])
        self.assertTrue(logits[~kept].isneginf().all().item())
        self.assertEqual(logits[0].argmax().item(), best)
        self.assertEqual(logits[0, best].item(), 2 * hidden)
        kept[0, best] = False
        self.assertTrue((logits[0, kept[0]] == hidden).all().item())
        self.assertTrue((logits[1, kept[1]] == 0).all().item())

    def test_unsupported_formats_and_shapes(self):
        for fmt, hidden, vocab in ((4, 2048, 4096), (6, 1024, 4096), (8, 2048, 64)):
            with self.assertRaises(SnowLLMError):
                ops.mtp_head_refine_bytes(hidden, vocab, fmt)

    def test_first_draft_only_projects_accepted_rows(self):
        from snowllm.engine.qwen_runner import QwenRunner

        x = torch.randn(6, 2048, device="cuda", dtype=torch.bfloat16)
        runner = Mock()
        runner.model.mtp.return_value = x
        runner.mtp_h = torch.empty_like(x[:2])
        rows = torch.tensor([2, 3], device="cuda")
        ctx = SimpleNamespace(batch=SimpleNamespace(last_row=rows, is_prefill=False))
        head, state = QwenRunner._draft_hidden(runner, ctx, None, None)
        self.assertIs(head, state)
        self.assertEqual(state.data_ptr(), runner.mtp_h.data_ptr())
        self.assertTrue(torch.equal(head, x[rows]))
        ctx.batch.last_row = None
        head, state = QwenRunner._draft_hidden(runner, ctx, None, None)
        self.assertIs(head, x)
        self.assertIs(state, x)

    def test_selected_first_draft_has_a_separate_activation_plan(self):
        from snowllm.engine.forward_context import PLAN_MTP_DECODE, PLAN_MTP_SELECTED
        from snowllm.engine.qwen_runner import QwenRunner

        runner = Mock(num_spec=2, plan_activations=True, _plan_short_drafts=False)
        runner._probe_batch.side_effect = lambda n, prefill: SimpleNamespace(
            input_ids=torch.empty(n), tokens_per_req=n // 2, last_row=None)
        seen = {}
        for probe in QwenRunner._activation_cases(runner, 16, 6):
            if probe.key in (PLAN_MTP_DECODE, PLAN_MTP_SELECTED):
                probe.run()
                batch = runner.mtp_draft.call_args.args[-1]
                self.assertTrue(batch.greedy_draft)
                seen[probe.key] = batch.last_row
        self.assertIsNone(seen[PLAN_MTP_DECODE])
        self.assertEqual(seen[PLAN_MTP_SELECTED].tolist(), [0, 3])

    def test_qwen_requires_mtp_and_compatible_head(self):
        from snowllm.models.qwen3_5.qwen3_5_weights import load_lm_head

        for mtp, fmt in ((None, 8), (Mock(), 4), (Mock(), None)):
            weights = Mock()
            weights.kquant_format.return_value = fmt
            with self.assertRaises(SnowLLMError):
                load_lm_head(weights, geo=Mock(), mtp=mtp, shortlist=True)
            weights.blocks.assert_not_called()

    def test_gemma_requires_assistant(self):
        from snowllm.models.gemma4.weights import load_gguf_weights

        with self.assertRaisesRegex(SnowLLMError, "assistant"):
            load_gguf_weights(None, {}, [], mtp=True, mtp_head_shortlist=True)
