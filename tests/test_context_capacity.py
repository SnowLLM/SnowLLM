# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

from snowllm.context import ContextCapacity
from snowllm.errors import SnowLLMError

from _test_tags import tags

TEST_TAGS = ('cpu', 'unit', 'planner')


class ContextCapacityTests(unittest.TestCase):
    def test_two_million_tokens_are_shared_with_one_million_per_request(self):
        model = SimpleNamespace(config={'max_position_embeddings': 1 << 20})
        plan = ContextCapacity.for_model(model, 2 << 20)
        self.assertEqual((plan.tokens, plan.per_request), (2 << 20, 1 << 20))
        self.assertEqual(plan.rope_factor, 1.)

    def test_official_yarn_limits_cap_scaling_without_shrinking_the_pool(self):
        for kind, limit in (('qwen3_5_text', 1_010_000),
                            ('qwen3_5_moe_text', 1_010_000),
                            ('qwen4_exp_text', 1_000_000)):
            model = SimpleNamespace(config=dict(model_type=kind, max_position_embeddings=262144))
            for total in (131072, 524288, 2 << 20, 4 << 20):
                with self.subTest(kind=kind, total=total):
                    plan = ContextCapacity.for_model(model, total)
                    self.assertEqual(plan.tokens, total)
                    self.assertEqual(plan.per_request, min(total, limit))
                    self.assertEqual(plan.rope_factor, max(1., min(total, limit)/262144))

    def test_checkpoint_yarn_origin_is_distinct_from_its_supported_context(self):
        model = SimpleNamespace(config=dict(model_type='qwen4_exp_text',
            max_position_embeddings=1_000_000,
            rope_parameters={'original_max_position_embeddings': 262144}))
        plan = ContextCapacity.for_model(model, 2 << 20)
        self.assertEqual(plan.per_request, 1_000_000)
        self.assertEqual(plan.original, 262144)
        self.assertEqual(plan.rope_factor, 1_000_000/262144)
        model.config['max_position_embeddings'] = 2 << 20
        self.assertEqual(ContextCapacity.for_model(model, 2 << 20).per_request, 1_000_000)

    def test_qwen4_35b_uses_its_full_native_context(self):
        model = SimpleNamespace(config=dict(model_type='qwen4_moe_text', max_position_embeddings=1 << 20))
        plan = ContextCapacity.for_model(model, 2 << 20)
        self.assertEqual((plan.per_request, plan.original, plan.rope_factor), (1 << 20, 1 << 20, 1.))

    def test_other_models_keep_their_configured_context_and_rope(self):
        for kind in ('deepseek_v4', 'glm5_next', 'other'):
            model = SimpleNamespace(config=dict(model_type=kind, max_position_embeddings=65536,
                rope_parameters={'original_max_position_embeddings': 4096}))
            plan = ContextCapacity.for_model(model, 131072)
            self.assertEqual((plan.per_request, plan.original, plan.rope_factor), (65536, 65536, 1.))
        model.config['model_type'] = 'qwen3_5_moe_text'
        model.multimodal_type = 'minicpmv4_7'
        self.assertEqual(ContextCapacity.for_model(model, 131072).per_request, 65536)

    @tags('hip_shim')
    def test_engine_rejects_empty_prompts_and_nonpositive_generation_budgets_before_queueing(self):
        from collections import deque
        from snowllm.engine import Engine, SamplingParams

        engine = Engine.__new__(Engine)
        engine.max_model_len = engine._rope_orig_max = 16
        engine.default_rope_factor = 1.
        engine.waiting = deque()
        valid = engine.add([1], SamplingParams(max_new_tokens=1))
        for prompt, limit in (([], 1), ([1], 0), ([1], -1)):
            for queue in (True, False):
                with self.subTest(prompt=prompt, limit=limit, queue=queue), self.assertRaises(ValueError):
                    engine.add(prompt, SamplingParams(max_new_tokens=limit), queue=queue)
        self.assertEqual(list(engine.waiting), [valid])

    @tags('hip_shim')
    def test_unsupported_rope_factor_is_rejected_before_other_requests_are_scheduled(self):
        from collections import deque
        from snowllm.engine import Engine, SamplingParams
        import asyncio
        from snowllm.engine.async_engine import AsyncEngine
        from snowllm.execution import ExecutionScheduler

        engine = object.__new__(Engine)
        engine.max_model_len = engine._rope_orig_max = 16
        engine.default_rope_factor = 1.
        engine.runner = SimpleNamespace(supports_scaled_rope=False, model=object())
        engine.waiting, engine.running = deque(), []
        params = SamplingParams(max_new_tokens=2)
        first = engine.add([1], params)
        with self.assertRaisesRegex(SnowLLMError, "rope_factor"):
            engine.add([2], params, rope_factor=2.)
        self.assertEqual(list(engine.waiting), [first])
        scheduler = ExecutionScheduler()
        self.addCleanup(scheduler.shutdown)
        api = AsyncEngine(engine, scheduler=scheduler)
        try:
            second = api.submit([3], params)
            with self.assertRaisesRegex(SnowLLMError, "rope_factor"):
                api.submit([4], params, rope_factor=2.)
            self.assertEqual(api._inbox, [second])
            self.assertEqual(api._live, [second])
        finally:
            asyncio.run(api.close())

    def test_invalid_context_lengths_fail(self):
        for total, native in ((0, 16), (-1, 16), (16, 0)):
            with self.subTest(total=total, native=native), self.assertRaises(SnowLLMError):
                ContextCapacity.for_model(SimpleNamespace(config={'max_position_embeddings': native}), total)


if __name__ == '__main__':
    unittest.main()
