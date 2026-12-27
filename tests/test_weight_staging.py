# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm import ops, tensor as st
from snowllm.models.qwen3_5.weights import Staging

TEST_TAGS = ('gpu', 'unit', 'planner')


class WeightStagingTests(unittest.TestCase):
    def test_quantized_projection_only_uses_ba(self):
        geo = SimpleNamespace(hidden=2048, lin_in_proj_n_pad=12416, lin_in_proj_ba_n_pad=128,
                              qkv_proj_n=9216, is_moe=True, moe_inter=512, moe_num_slabs=257)

        def build():
            stage = Staging(geo, kquant=True)
            self.assertFalse(hasattr(stage, 'gate8'))
            self.assertIs(stage.ba, stage.ba)
            return stage

        with ops.dry_load() as dry:
            probe = build()
            self.assertTrue(probe.ba.is_meta)
            self.assertEqual(dry.peak_device, 512 << 10)
        with patch.object(st.cuda, 'malloc', wraps=st.cuda.malloc) as malloc:
            stage = build()
        self.assertEqual([call.args[0] for call in malloc.call_args_list], [dry.peak_device])
        self.assertFalse(stage.ba.cpu().numpy().any())

    def test_dense_and_moe_formats_select_independent_buffers(self):
        geo = SimpleNamespace(hidden=256, lin_in_proj_n_pad=384, lin_in_proj_ba_n_pad=128,
                              qkv_proj_n=512, lin_qz_n=384, is_moe=True, moe_inter=128,
                              moe_num_experts=8, moe_num_slabs=9, mlp_inter=512)
        with ops.dry_load() as dry:
            split = Staging(geo, split_fp8=True)
            self.assertEqual(dry.device, 0)
            self.assertTrue(hasattr(split, 'gate8'))
            self.assertEqual(dry.device, 8 * 128 * 256)
            self.assertEqual(split.gate_s.dtype, st.float32)
            self.assertIsNot(split.gate8, split.up8)
            self.assertFalse(hasattr(split, 'qkv8'))
            fp8 = Staging(geo, fp8=True)
            self.assertEqual(fp8.down_s.shape, (9, 2, 1))
            self.assertEqual(fp8.down_s.dtype, st.bfloat16)
            self.assertEqual(Staging(geo, kquant=True).gate_up.shape, (1, 256, 256))
            self.assertEqual(Staging(geo).down.shape, (9, 256, 128))
            geo.is_moe = False
            self.assertEqual(Staging(geo, fp8=True).gu_s.shape, (8, 2))
            self.assertEqual(Staging(geo).gate_up.shape, (1024, 256))
