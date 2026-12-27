# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from dataclasses import replace

import numpy as np

from snowllm import tensor as st

from snowllm.engine import _check_dflash_target, draft_block
from snowllm.errors import SnowLLMError
from snowllm.models.geometry import DFlashGeometry
from snowllm.checkpoint.gguf.dflash import NeoXSource

TEST_TAGS = ('hip_shim', 'unit')


class LfmDraftTests(unittest.TestCase):
    def geometry(self, **overrides):
        return DFlashGeometry.from_config(dict(
            architectures=['Lfm2DSparkDraftModel'], hidden_size=2048,
            num_hidden_layers=5, num_attention_heads=32, num_key_value_heads=8,
            head_dim=64, intermediate_size=6144, vocab_size=128000,
            rms_norm_eps=1e-5, rope_theta=5000000, rope_is_neox_style=False,
            markov_rank=256, markov_head_type='vanilla', block_size=9,
            dflash_config=dict(mask_token_id=125017, target_layer_ids=[2,6,10,14,18],
                               num_target_layers=24), **overrides))

    def test_official_metadata_and_block(self):
        g=self.geometry()
        self.assertTrue(g.dspark)
        self.assertEqual((g.qkv_proj_n,g.ctx_kv_proj_n),(3072,5120))
        self.assertEqual(g.tap_layers,(2,6,10,14,18))
        self.assertEqual((g.num_target_layers,g.rope_theta),(24,5000000))
        self.assertFalse(g.rope_is_neox_style)
        self.assertEqual(draft_block(g,0),9)
        self.assertEqual(draft_block(g,9),9)
        with self.assertRaises(SnowLLMError):
            draft_block(g,15)

    def test_other_target_families_are_rejected(self):
        with self.assertRaisesRegex(SnowLLMError,'lfm2_moe'):
            _check_dflash_target(SimpleNamespace(geo=None,config={'model_type':'qwen3_5_moe'}),
                                 self.geometry())

    def test_declared_target_depth_still_requires_valid_tap_layers(self):
        draft = self.geometry()
        model = SimpleNamespace(geo=SimpleNamespace(num_layers=24, hidden=2048),
                                config={'model_type': 'lfm2_moe', 'vocab_size': draft.vocab_size})
        for depth in (0, 24):
            with self.subTest(depth=depth):
                _check_dflash_target(model, replace(draft, num_target_layers=depth))
                for layer in (-1, 24, draft.tap_layers[0]):
                    with self.assertRaisesRegex(SnowLLMError, 'tap'):
                        _check_dflash_target(model, replace(draft, num_target_layers=depth,
                                                           tap_layers=(*draft.tap_layers[:-1], layer)))

    def test_interleaved_attention_uses_the_configured_layer_order(self):
        types = ['full_attention', 'sliding_attention', 'full_attention', 'sliding_attention', 'full_attention']
        g = self.geometry(sliding_window=32, layer_types=types)
        self.assertEqual(g.num_sliding_layers, 2)
        self.assertEqual([i for i in range(5) if g.sliding(i)], [1, 3])
        self.assertEqual([i for i in range(5) if g.causal(i)], [1, 3])

    def test_safetensors_permutation_preserves_rotary_attention(self):
        gen = np.random.default_rng(181)
        qweight = gen.standard_normal((128, 12), dtype=np.float32)
        gamma = gen.standard_normal(64, dtype=np.float32)
        weights = {'layers.0.self_attn.q_proj.weight': st.from_numpy(qweight),
                   'layers.0.self_attn.q_norm.weight': st.from_numpy(gamma)}
        src = NeoXSource(SimpleNamespace(dense=weights.__getitem__), 64)
        x = gen.standard_normal((3, 12), dtype=np.float32)
        angle = gen.standard_normal((3, 1, 32), dtype=np.float32)

        def project(w, norm):
            q = (x @ w.T).reshape(3, 2, 64)
            return q / np.sqrt((q*q).mean(-1, keepdims=True) + 1e-5) * norm

        def rotate(a, b):
            return np.stack((a*np.cos(angle) - b*np.sin(angle),
                             b*np.cos(angle) + a*np.sin(angle)), -1)

        q = project(qweight, gamma)
        ref = rotate(q[..., ::2], q[..., 1::2])
        z = project(src.dense('layers.0.self_attn.q_proj.weight').numpy(),
                    src.dense('layers.0.self_attn.q_norm.weight').numpy())
        np.testing.assert_allclose(rotate(*np.split(z, 2, axis=-1)), ref, atol=1e-5, rtol=1.3e-6)


if __name__=='__main__':
    unittest.main()
