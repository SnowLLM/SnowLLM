# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from snowllm import _capi as capi, ops, tensor as st
from snowllm.errors import SnowLLMError
from snowllm.ops import moe

TEST_TAGS = ('gpu', 'unit')


@unittest.skipUnless(hasattr(capi.lib, "snowllm_moe_compact_iq_role_bytes"), "requires role-aware IQ kernels")
class CompactIQ(unittest.TestCase):
    def setUp(self):
        previous = capi.geometry_id()
        if previous >= 0:
            self.addCleanup(ops.select_geometry, previous)

    def test_projection_sizes(self):
        role = capi.lib.snowllm_moe_compact_iq_role_bytes
        legacy = getattr(capi.lib, "snowllm_moe_compact_iq_bytes", None)
        for geo in (capi.GEO_QWEN36_35B_A3B, capi.GEO_DEEPSEEK_V4_FLASH, capi.GEO_QWEN38_FLASH_NEXT,
                    capi.GEO_GLM53_FLASH, capi.GEO_DEEPSEEK_V41_FLASH, capi.GEO_LFM25_8B_A1B,
                    capi.GEO_QWEN4_35B_A3B, capi.GEO_MINICPM5_MOE):
            if not capi.geometry_name(geo):
                continue
            ops.select_geometry(geo)
            g = capi.build_geometry()
            for fmt, block in ((moe.IQ1_S, 50), (moe.IQ2_XS, 74)):
                with self.subTest(geo=geo, fmt=fmt):
                    size = g.hidden * g.moe_inter // 256 * block
                    self.assertGreater(size, 0)
                    self.assertEqual(role(fmt, g.moe_num_experts, 0), size * g.moe_num_experts)
                    down = 0 if geo == capi.GEO_QWEN38_FLASH_NEXT else size
                    self.assertEqual(role(fmt, 1, 1), down)
                    if legacy is not None:
                        self.assertEqual(legacy(fmt, 1), down)
                    self.assertEqual(role(fmt, 0, 0), 0)
                    self.assertEqual(role(fmt, g.moe_num_experts + 1, 0), 0)
                    self.assertEqual(role(fmt, 1, 2), 0)
                    self.assertEqual(role(moe.IQ2_XXS, 1, 0), 0)

    def test_incompatible_geometries(self):
        for geo in (capi.GEO_QWEN36_27B, capi.GEO_MINERU_12B, capi.GEO_INKLING2_MINI):
            if capi.geometry_name(geo):
                ops.select_geometry(geo)
                for down in (0, 1):
                    self.assertEqual(capi.lib.snowllm_moe_compact_iq_role_bytes(moe.IQ1_S, 1, down), 0)

    def test_flash_roles_and_legacy_binding(self):
        if not capi.geometry_name(capi.GEO_QWEN38_FLASH_NEXT):
            self.skipTest("requires Flash Next")
        ops.select_geometry(capi.GEO_QWEN38_FLASH_NEXT)
        data = st.empty(2560 * 640 // 256 * 74, dtype=st.uint8)
        moe._check_compact_iq(moe.IQ2_XS, 1, data, data)
        with self.assertRaisesRegex(SnowLLMError, "invalid compact"):
            moe._check_compact_iq(moe.IQ2_XS, 1, data, fused=True)
        with self.assertRaisesRegex(SnowLLMError, "compatible SnowLLM"):
            moe.moe_lowbit_shuffle_down(data, moe.IQ2_XS, 1)
        with patch.object(capi.lib, "snowllm_moe_compact_iq_role_bytes", None):
            with self.assertRaisesRegex(SnowLLMError, "compatible SnowLLM"):
                moe._check_compact_iq(moe.IQ2_XS, 1, data, data)


class RoutedExpertFormats(unittest.TestCase):
    def test_loader_formats_and_transient_capacity(self):
        from types import SimpleNamespace
        from snowllm.checkpoint.gguf.source import GGUFWeightSource, routed_formats, routed_staging_bytes

        keys = [f"blk.0.ffn_{op}_exps.weight" for op in ("gate", "up", "down")]
        tensors = {k: SimpleNamespace(quant=SimpleNamespace(name=fmt), nbytes=size)
                   for k, fmt, size in zip(keys, ("IQ1_S", "IQ1_S", "Q8_0"), (50, 50, 272))}
        rd = SimpleNamespace(gguf=tensors)
        self.assertEqual(routed_staging_bytes(rd, [0]), 272)
        self.assertEqual(routed_formats(rd, *keys), (("lowbit", moe.IQ1_S), ("kquant", 8)))
        w = GGUFWeightSource.__new__(GGUFWeightSource)
        w._rd = lambda name: rd
        w._names = lambda key: (keys[:2] if "gate_up" in key else keys[2:], "")
        self.assertTrue(w.kquant_experts("layer."))
        self.assertEqual(w.routed_format("gate_up"), ("lowbit", moe.IQ1_S))
        self.assertEqual(w.routed_format("down"), ("kquant", 8))
        tensors[keys[1]].quant.name = "IQ2_XS"
        self.assertFalse(w.kquant_experts("layer."))
        with self.assertRaisesRegex(SnowLLMError, "mismatched"):
            routed_formats(rd, *keys)

    def test_iq1_requires_raw_expert_input(self):
        from pathlib import Path
        from types import SimpleNamespace
        from snowllm.checkpoint.gguf.source import GGUFWeightSource

        tensor = SimpleNamespace(quant=SimpleNamespace(name="IQ1_S"))
        gguf = SimpleNamespace(path=Path("test.gguf"), tensors={"blk.1.ffn_down_exps.weight": tensor})
        rd = SimpleNamespace(gguf=gguf)
        GGUFWeightSource._check_formats(rd)
        gguf.tensors["token_embd.weight"] = tensor
        with self.assertRaisesRegex(SnowLLMError, "IQ1_S"):
            GGUFWeightSource._check_formats(rd)
