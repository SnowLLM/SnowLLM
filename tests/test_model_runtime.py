# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import _capi, models, ops, tensor as st
from snowllm.engine.forward_context import PLAN_DECODE, ForwardContext, with_forward_context
from snowllm.engine.inputs import synthetic_batch
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.runner import Runner
from snowllm.models.deepseek_v4.model import DeepSeekV4ForCausalLM
from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
from snowllm.models.deepseek_v4.v41 import DeepSeekV41ForCausalLM
from snowllm.models.gemma4.model import Gemma4TextModel
from snowllm.models.gemma4.runtime import GemmaRuntime
from snowllm.models.glm5_next.model import Glm5NextForConditionalGeneration
from snowllm.models.glm5_next.runtime import GlmRuntime
from snowllm.models.inkling2.model import InklingTextModel
from snowllm.models.inkling2.runtime import InklingRuntime
from snowllm.models.lfm2.layers import ShortConv
from snowllm.models.lfm2.model import Lfm2MoeForCausalLM
from snowllm.models.minicpm5 import MiniCPM5MoEForCausalLM
from snowllm.models.qwen3_5.model import Qwen3_5MoeForCausalLM
from snowllm.models.qwen4exp.model import Qwen4ExpForConditionalGeneration, Qwen4MoeForConditionalGeneration
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime

TEST_TAGS = ('hip_shim', 'unit', 'planner')


def target(cls):
    model = object.__new__(cls)
    model.geo = SimpleNamespace(index_topk=0, engram_layer_ids=(), v41=cls is DeepSeekV41ForCausalLM, kv_source_layers=(0,))
    model.mtp = None
    with patch.object(Runner, '_initialize'):
        return Runner(model, 8, 8, 1, max_prefill_tokens=16)


class ModelRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = ops.geometry_id()
        if previous >= 0:
            cls.addClassCleanup(ops.select_geometry, previous)
        ops.select_geometry(_capi.GEO_QWEN36_35B_A3B)

    def test_forward_context_closes_once_on_return_and_failure(self):
        class Model(st.nn.Module):
            @with_forward_context
            def forward(self, ctx, *, fail=False):
                if fail:
                    raise RuntimeError("layer failed")
                return ctx.batch.input_ids

        arena = Mock()
        arena.activate.return_value = nullcontext()
        batch = SimpleNamespace(input_ids=st.ones(1, 4))
        ctx = ForwardContext(batch, 1, 1e-6, ops.Path.DECODE, arena, PLAN_DECODE)
        model = Model()
        with patch.object(arena, "reset", side_effect=RuntimeError("open failed")):
            with self.assertRaisesRegex(RuntimeError, "open failed"):
                model(ctx)
        with self.assertRaisesRegex(RuntimeError, "layer failed"):
            model(ctx, fail=True)
        self.assertIs(model(ctx=ctx), batch.input_ids)
        self.assertEqual(arena.planner.begin.call_count, 3)
        self.assertEqual(arena.end_plan.call_count, 3)

    def test_paged_plan_stays_open_until_the_output_head_finishes(self):
        class Model(st.nn.Module):
            @with_forward_context
            def forward(self, ctx, *, out):
                return out

        runner = target(Model)
        batch = SimpleNamespace(is_prefill=False)
        arena = Mock()
        arena.activate.return_value = nullcontext()
        runner.x = st.ones(1, 4)
        ctx = ForwardContext(batch, 1, 1e-6, ops.Path.DECODE, arena, PLAN_DECODE)

        def run(runner, ctx):
            runner.runtime._model_hidden(runner, ctx)
            arena.end_plan.assert_not_called()
            raise RuntimeError("head failed")

        with patch.object(runner.runtime, "context", return_value=ctx), \
             patch.object(runner.runtime, "forward", run):
            with self.assertRaisesRegex(RuntimeError, "head failed"):
                runner._forward_eager(batch)
        self.assertFalse(ctx.defer_end)
        arena.end_plan.assert_called_once_with()

    def test_language_model_registry_exposes_weight_loaders(self):
        for arch in models.supported():
            if models._MODELS[arch][0].startswith("mineru."):
                continue
            with self.subTest(arch=arch):
                package, loader = models.resolve([arch])
                self.assertIs(package.validate_config, package.weights.validate_config)
                if loader is None:
                    self.assertIs(package.load_gguf_weights, package.weights.load_gguf_weights)
                else:
                    self.assertIs(loader, package.weights.load_weights)

    def test_expert_cache_policy_belongs_to_the_resolved_model(self):
        deepseek, _ = models.resolve(["DeepseekV4ForCausalLM"])
        qwen, _ = models.resolve(["Qwen3_5ForCausalLM"])
        cfg = dict(variant="v41_flash", kv_source_layers=[2, 8, 14, 20], sliding_window=128)
        ratio = dict(dsv41_expert_cache_ratio=0.8)
        self.assertEqual(models.expert_cache_policy(deepseek, cfg, ratio),
                         deepseek.ExpertCachePolicy(20, 128, 0.8))
        self.assertIsNone(models.expert_cache_policy(deepseek, {}, None))
        self.assertIsNone(models.expert_cache_policy(qwen, cfg, None))
        with self.assertRaisesRegex(_capi.SnowLLMError, "DeepSeek V4.1 Flash"):
            models.expert_cache_policy(qwen, cfg, ratio)

    def test_legacy_expert_cache_excludes_v41_and_vq_weights(self):
        deepseek, _ = models.resolve(["DeepseekV4ForCausalLM"])
        cfg = dict(num_experts_per_tok=6)
        rd = SimpleNamespace(gguf=SimpleNamespace(arch="deepseek4", tensors={}))
        self.assertTrue(deepseek.use_legacy_expert_cache(rd, cfg, 2))
        rd.gguf.tensors["blk.0.ffn_exps_vq.blob"] = None
        self.assertFalse(deepseek.use_legacy_expert_cache(rd, cfg, 2))
        rd.gguf.tensors.clear()
        rd.gguf.arch = "deepseek41"
        self.assertFalse(deepseek.use_legacy_expert_cache(rd, cfg, 2))

    def test_models_select_their_runtime_without_config_dispatch(self):
        for cls, expected, rope in (
            (Qwen3_5MoeForCausalLM, PagedRuntime, True),
            (MiniCPM5MoEForCausalLM, PagedRuntime, False),
            (Lfm2MoeForCausalLM, PagedRuntime, False),
            (Gemma4TextModel, GemmaRuntime, False),
            (InklingTextModel, InklingRuntime, False),
            (Glm5NextForConditionalGeneration, GlmRuntime, False),
            (DeepSeekV4ForCausalLM, DeepSeekRuntime, False),
            (DeepSeekV41ForCausalLM, DeepSeekRuntime, False),
            (Qwen4ExpForConditionalGeneration, Qwen4ExpRuntime, True),
            (Qwen4MoeForConditionalGeneration, Qwen4ExpRuntime, True),
        ):
            with self.subTest(model=cls.__name__):
                runner = target(cls)
                self.assertIs(type(runner), Runner)
                self.assertIs(type(runner.runtime), expected)
                self.assertIs(runner.tunable_rope, rope)

    def test_paged_forward_replay_and_runtime_isolation(self):
        class Model(st.nn.Module):
            eps = 1e-6

            def forward(self, ctx, *, out):
                self.key = ctx.plan_key
                return out

        model = Model()
        model.geo = SimpleNamespace(index_topk=0)
        model.layers, model.lm_head = [], Mock()
        with patch.object(Runner, '_initialize', Runner._setup_resources):
            runner = Runner(model, 8, 8, 1, max_prefill_tokens=16)
        self.assertIs(type(runner.runtime), PagedRuntime)
        self.assertFalse(runner.drafting)
        other = target(Model)
        runner.x = st.ones(1, 4)
        runner.logits = st.zeros(1, 8)
        runner.model.lm_head.return_value = runner.logits
        runner.taps, runner.d_mscale = None, None
        runner.decode_plan = None
        runner.decode_ws_bytes = 0
        runner._plan_short_drafts = False
        batch = synthetic_batch([1], 1, need_logits=False,
                                tensor=lambda _, v, dtype: st.tensor(v, dtype=dtype))
        with patch.object(ops, "paged_decode_num_slots", return_value=1):
            runner.forward(batch)
        self.assertEqual(runner.model.key, PLAN_DECODE)
        runner.model.lm_head.assert_not_called()
        self.assertEqual(runner.last_hidden.data_ptr(), runner.x.data_ptr())
        graph = Mock()
        runner.graphs[1, 1] = graph
        self.assertIs(runner.forward(batch), graph.replay.return_value)
        self.assertIs(runner.last_hidden, graph.hidden)
        self.assertEqual((runner.n_eager_forwards, runner.n_graph_replays), (1, 1))
        self.assertFalse(other.graphs)
        self.assertIsNone(other.last_hidden)

    def test_prefix_pages_are_retained_only_without_window_snapshots(self):
        for cls, ring, expected in ((MiniCPM5MoEForCausalLM, 0, 2), (Lfm2MoeForCausalLM, 0, 5),
                                    (Gemma4TextModel, 0, 2), (Gemma4TextModel, 4, 5)):
            runner = target(cls)
            runner.ring_pages, runner.prefix_slots, runner.prefix_memory_ratio = ring, 5, .25
            runner.model._startup_storage = object()
            runner.num_kv_blocks = 8
            self.assertEqual(runner.finish_pools(), 8)
            self.assertEqual(runner.prefix_slots, expected)

    def test_short_conv_rejects_incompatible_draft(self):
        runner = target(Lfm2MoeForCausalLM)
        runner.model.layers = st.nn.ModuleList([ShortConv(None, None, None)])
        runner.model.lm_head = st.nn.Module()
        runner.num_spec = 2
        runner.draft_geo = SimpleNamespace(dspark=False)
        with ops.dry_load(), self.assertRaisesRegex(ops.SnowLLMError, 'matching DSpark'):
            runner._setup_resources()

    def test_prefill_failure_waits_for_ple_read_before_releasing_slot(self):
        runtime = Qwen4ExpRuntime()
        stream = Mock(error=None)
        slot = stream.take.return_value
        slot.device = [0]
        runner = SimpleNamespace(ple_mods=[object()], ple_table=SimpleNamespace(file_stream=stream, row_ids=Mock()),
                                 geo=object(), _input_scope=nullcontext)
        batch = SimpleNamespace(is_prefill=True, host_ids=[1], host_cu_seqlens=[0, 1],
                                prev_ids=None, ple_ready=None, ple_lookahead=None)
        events = []
        stream.release.side_effect = lambda slot: events.append(('release', slot))
        main = Mock()
        main.wait_event.side_effect = lambda ready: events.append(('wait', ready))
        with patch.object(runtime, '_ple_layout', return_value=(False, 0, 0)), \
             patch('snowllm.models.qwen4exp.runtime.ngram_rows'), \
             patch.object(st.cuda, 'current_stream', return_value=main), \
             patch.object(st.cuda, 'stream', return_value=nullcontext()), \
             patch.object(runtime, '_gather', side_effect=ValueError('gather failed')):
            with self.assertRaisesRegex(ValueError, 'gather failed'), runtime.batch_scope(runner, batch):
                self.fail('forward must not start')
        self.assertEqual(events, [('wait', stream.stream.record_event.return_value), ('release', slot)])
        self.assertIsNone(batch.ple_ready)

    def test_conv_state_belongs_to_layer_and_does_not_leak_into_minicpm(self):
        runner = target(Lfm2MoeForCausalLM)
        conv = ShortConv(None, None, None)
        runner.model.layers = st.nn.ModuleList([conv])
        runner.model.lm_head = st.nn.Module()
        runner.geo.hidden = 8
        runner.roll_forward = True
        with ops.dry_load():
            runner._setup_resources()
            self.addCleanup(runner.resources.close)
            runner.resources.states.allocate()
            self.assertEqual(conv.state[0].shape, (1, 2, 8))
            self.assertEqual(conv.retain.shape, (1, 3, 8))
            runner.resources.checkpoints.allocate(2)
            residue = runner.runtime.prefix_residue(runner)
            self.assertEqual(residue.bytes_each(), conv.state[0].nbytes)
            self.assertEqual(residue.prefill_rows(0, 17), 17)
            with patch.object(conv, 'advance') as advance:
                runner.runtime.linear_advance(runner, [0, 1], [1, 0], 1, 1)
                advance.assert_called_once_with([0], [1])
        self.assertIs(type(target(MiniCPM5MoEForCausalLM).runtime), PagedRuntime)
