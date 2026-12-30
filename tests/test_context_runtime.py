# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm import tensor as st

import _harness
from _test_tags import tags
from snowllm import ops
from snowllm.engine.runner import Runner
from snowllm.checkpoint.loader import yarn_rope_table
from snowllm.engine import Engine, SamplingParams, carve_out_need
from snowllm.engine.paged import PagedRuntime
from snowllm.models.glm5_next.runtime import GlmRuntime
from snowllm.models.deepseek_v4.runtime import DeepSeekRuntime
from snowllm.engine.resources import ResourceSet
from snowllm.errors import SnowLLMError

import _tensor_reference as reference


TEST_TAGS = ('gpu', 'unit', 'planner')


class TinyRuntime(PagedRuntime):
    def _activation_cases(self, runner, chunk, decode):
        return runner._activation_cases(chunk, decode)


class TinyRunner(Runner):
    def _configure(self):
        self.slots_per_request = 1

    def _setup_resources(self):
        self.arena = None
        self.resources = ResourceSet()
        self.resources.cache = self.resources.add(
            lambda slabs, blocks: slabs.take(blocks*self.block_size).span())
        self.resources.checkpoints = self.resources.add(lambda slabs, rows: None)
        self.resources.support = ()
        self.resources.prepare = lambda rows: None
        self.resources.probe_units = lambda: 1

    def fixed_bytes(self, rows):
        return self._cache_bytes(self._cache_blocks())

    def act_bytes_for(self, rows):
        return 0

    def set_rope(self, inv_freq, mscale):
        if not hasattr(self.model, 'inv_freq'):
            self.model.inv_freq = st.empty_like(inv_freq, device='cuda')
            self.d_mscale = st.empty(1, device='cuda')
        super().set_rope(inv_freq, mscale)


def model(native, kind='other'):
    return SimpleNamespace(geo=SimpleNamespace(vocab_size=8), runtime=TinyRuntime, tunable_rope=True, config=dict(
        model_type=kind, max_position_embeddings=native, head_dim=64,
        rope_parameters=dict(rope_theta=10000., partial_rotary_factor=1.)))


class ContextRuntimeTests(unittest.TestCase):
    @tags('hip_shim', 'planner')
    def test_disk_candidates_and_retries_share_one_additional_layout(self):
        from snowllm.checkpoint import loader
        from snowllm.cli import _start_with_placement_retry
        from snowllm.engine.resources import ActivationProbe, plan_activations
        from snowllm.errors import CapacityError
        from snowllm.models.moe import ResidentMoE
        from snowllm.ops import disk_moe

        traces, plans = [], []
        kv = dict(ctx=128, chunk=16, slots=2, memory_auto=True, max_disk_bytes=4096, util=1.)

        class Planned(TinyRunner):
            act_bytes_for = Runner.act_bytes_for

            def _setup_resources(self):
                super()._setup_resources()
                self.arena = ops.Arena()
                self.decode_rows = self.max_num_seqs

            def _plan_activations(self, rows, allocation):
                traces.append(disk_moe.planning_disk())
                plan_activations(self.arena, allocation.groups)

            def _activation_cases(self, chunk, decode):
                def walk():
                    return tuple(self.arena.flat(backend.workspace_bytes(chunk), st.uint8)
                                 for backend in self.model.backends)
                yield ActivationProbe(('moe',), chunk, walk, lifetimes='uses')

        def build(index, limit):
            target = model(64)
            target.config['num_experts_per_tok'] = 2
            target.backends = [ResidentMoE(None, None) for _ in range(2)]
            if index is not None:
                cache = disk_moe.OffloadMoE.__new__(disk_moe.OffloadMoE)
                cache.rows = limit
                target.backends[index] = cache
                target.moe_offload_plan = SimpleNamespace(active=True, adaptive_layout=True,
                    disk_saved_bytes=128, disk_weight_bytes=192, host_staging_bytes=limit, close=lambda: None)
            return target

        def load():
            options = loader._with_activation_layouts(kv)
            for index, limit in ((None, 0), (0, 2), (1, 16)):
                result = loader._plan_load(lambda: build(index, limit), {}, options, False)
                self.assertEqual(result.staging, limit)
                self.assertIsNone(result.activation_layout.buffer)
                plans.append(result.activation_layout.plans[('moe',)])
            return build(1, 16)

        def start(target):
            if len(plans) == 3:
                raise CapacityError('GPU', gpu_shortfall=16)
            return target

        with (patch('snowllm.engine.Runner', Planned),
              patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0),
              patch.object(disk_moe, 'inference_moe_workspace_bytes', side_effect=lambda n: 4*n),
              patch.object(disk_moe, '_cache_workspace_bytes', side_effect=lambda n: 12*n)):
            _start_with_placement_retry(load, start, kv)
        self.assertEqual(traces, [False, True])
        self.assertEqual(len(plans), 6)
        for i, plan in enumerate(plans):
            self.assertIs(plan, plans[int(i % 3 != 0)])
            self.assertEqual(list(plan.sizes.values()), [192 if i % 3 else 64] * 2)
            self.assertFalse(plan.overlaps())
        self.assertFalse(disk_moe.planning_disk())
        self.assertNotIn('_load_placement', kv)

    @tags('hip_shim')
    def test_loading_transfers_offsets_once_and_rechecks_the_runtime_shape(self):
        import gc
        import weakref
        from snowllm.checkpoint import loader
        from snowllm.context import ContextCapacity
        from snowllm.engine.resources import ActivationProbe, plan_activations
        from snowllm.models import placement
        probes, dry_refs, builds, scratch = [], [], [], []

        class Planned(TinyRunner):
            act_bytes_for = Runner.act_bytes_for

            def _setup_resources(self):
                super()._setup_resources()
                self.arena = ops.Arena()
                self.decode_rows = self.max_num_seqs
                self.resources.output_bytes = lambda rows: 64

            def _plan_activations(self, rows, allocation):
                probes.append((rows, ops.drying() is not None))
                allocation.extra_bytes = 128
                plan_activations(self.arena, allocation.groups, after=128)

            def _freeze_arena(self, extra=0):
                size = super()._freeze_arena(extra)
                if ops.drying() is not None:
                    dry_refs.extend(map(weakref.ref, (self, self.arena, self.arena.buf)))
                return size

            def _activation_cases(self, chunk, decode):
                def walk():
                    return self.arena.new(chunk)
                if ops.drying() is not None:
                    dry_refs.append(weakref.ref(walk))
                yield ActivationProbe(('test',), chunk, walk, lifetimes='uses')

        def build(dmap):
            builds.append(ops.drying() is not None)
            target = model(64)
            with placement.place(dmap, 'dense', 0):
                target.weight = ops.empty_bytes(64)
            tmp = ops.empty_bytes(64)
            if ops.drying() is not None:
                dry_refs.append(weakref.ref(target.weight))
            else:
                scratch.append(tmp.data_ptr())
            return target

        def start(target, rows):
            capacity = ContextCapacity.for_model(target, 128)
            width = ops.kv_blocks_for(capacity.per_request, ops.KV_BLOCK_SIZES[0])
            with patch.object(st.cuda, 'memset') as clear:
                runner = Planned(target, None, width, 2, max_prefill_tokens=rows, context_capacity=capacity)
            clear.assert_any_call(runner.arena.buf.data_ptr(), 0, runner.arena.buf.nbytes)
            self.addCleanup(runner.resources.close)
            return runner

        kv = dict(ctx=128, chunk=16, slots=2, memory_auto=True, host_offload_allowed=True,
                  util=1., aux_host_peak=0)
        with patch('snowllm.engine.Runner', Planned), \
             patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0), \
             patch.object(Planned, '_measure_activations', side_effect=AssertionError('duplicate budget walk')):
            target = loader._place_model(build, {}, kv, 'auto', None, 0, 'all', None)
        self.assertEqual(builds, [True, False])
        gc.collect()
        self.assertTrue(dry_refs and all(ref() is None for ref in dry_refs))
        layout = target._activation_layout
        runner = start(target, 16)
        self.assertEqual(probes, [(16, True)])
        self.assertFalse(hasattr(target, '_activation_layout'))
        self.assertIs(runner.arena.planner.buf, runner.arena.buf)
        self.assertEqual(scratch, [runner.arena.buf.data_ptr()])
        self.assertFalse(runner.arena.buf.is_meta)
        self.assertEqual(runner.arena_bytes, runner.arena.tail_high + 128)
        self.assertTrue(runner.arena.planner.begin(('test',)))
        self.assertEqual(runner.arena.new(8).data_ptr(), runner.arena.buf.data_ptr())
        runner.arena.end_plan()
        other = model(64)
        other._activation_layout = layout
        changed = start(other, 32)
        self.assertNotEqual(changed.arena.buf.data_ptr(), scratch[0])
        self.assertEqual(probes, [(16, True), (32, False)])
        self.assertEqual(changed.arena.planner.plans[('test',)].rows, 32)

        probes.clear()
        builds.clear()
        with patch('snowllm.engine.Runner', Planned), \
             patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0), \
             patch.object(placement, 'auto_budget', return_value=1 << 24), \
             patch.object(loader, '_load_placed') as load:
            loader._place_model(build, {}, dict(kv, minimum_host_savings=64), 'auto', None, 0, 'all', None)
        self.assertEqual(load.call_args.args[3].host_bytes, 64)
        self.assertEqual(load.call_args.kwargs['planned'].weights.device, 0)
        self.assertEqual(builds, [True])
        self.assertEqual(probes, [(16, True)])
        from snowllm.ops._common import _host_buffer_size
        self.assertEqual(load.call_args.kwargs['planned'].mapped, _host_buffer_size(64))

    def start(self, target, total):
        with patch('snowllm.engine.Runner', TinyRunner):
            engine = Engine(target, max_model_len=total, max_num_seqs=2,
                            prefill_chunk=16, enforce_eager=True)
        self.addCleanup(engine.runner.resources.close)
        return engine

    def test_two_full_context_requests_share_one_pool_and_api_keeps_the_limit(self):
        engine = self.start(model(64), 128)
        self.assertEqual((engine.kv_capacity_tokens, engine.max_model_len), (128, 64))
        self.assertEqual(engine.blocks.total*engine.runner.block_size, 128)
        self.assertEqual(engine.tables([[], []]).shape[1], ops.kv_blocks_for(64, engine.runner.block_size))
        first, second = [engine.add([1]*63, SamplingParams(max_new_tokens=1)) for _ in range(2)]
        self.assertTrue(engine._admit(first))
        self.assertTrue(engine._admit(second))
        self.assertEqual(len(engine.blocks.free), 0)
        with self.assertRaises(SnowLLMError):
            engine.add([1]*64, SamplingParams(max_new_tokens=1))
        from fastapi import HTTPException
        from snowllm.serve.generation import max_new
        from snowllm.serve.state import Alias
        state = SimpleNamespace(model_name='test', aliases={'test': Alias(1., 64)}, default_max_tokens=None)
        request = SimpleNamespace(model='test', max_tokens=1)
        with patch('snowllm.serve.generation.serving', return_value=state):
            self.assertEqual(max_new(request, 63), 1)
            with self.assertRaises(HTTPException) as error:
                max_new(request, 64)
            self.assertEqual(error.exception.status_code, 400)

    def test_yarn_and_request_limits_stop_growing_when_shared_capacity_grows(self):
        for total in (2 << 20, 4 << 20):
            target = model(262144, 'qwen4_exp_text')
            engine = self.start(target, total)
            self.assertEqual(engine.max_model_len, 1_000_000)
            self.assertEqual(engine.default_rope_factor, 1_000_000/262144)
            self.assertEqual(engine.blocks.total*engine.runner.block_size, total)
            expected, mscale = yarn_rope_table(target.config, 1_000_000/262144)
            reference.assert_close(target.inv_freq.cpu(), expected)
            self.assertAlmostEqual(engine.runner.d_mscale.item(), mscale, places=6)
            engine.add([1], SamplingParams(max_new_tokens=999999), queue=False)
            with self.assertRaises(SnowLLMError):
                engine.add([1], SamplingParams(max_new_tokens=1_000_000), queue=False)

    def test_yarn_switch_updates_the_captured_rope_kernel(self):
        target = model(262144, 'qwen3_5_moe_text')
        engine = self.start(target, 409600)
        runner = engine.runner
        engine._activate_rope(1.)
        pos = st.full((3, 1), 127, dtype=st.int64, device='cuda')
        cos = st.empty((1, 64), device='cuda')
        sin = st.empty_like(cos)
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            ops.rope_cos_sin(pos, target.inv_freq, cos, sin, mscale=runner.d_mscale)

        for factor in (1., 2., 1_000_000/262144, engine.default_rope_factor, 1.):
            engine._activate_rope(factor)
            graph.replay()
            inv, scale = yarn_rope_table(target.config, factor, orig_max_pos=262144)
            angles = (127 * inv).repeat(2)
            reference.assert_close(cos[0].cpu(), scale * angles.cos())
            reference.assert_close(sin[0].cpu(), scale * angles.sin())

    def test_all_pool_layouts_accept_shared_capacity_above_one_context(self):
        for cls in (PagedRuntime, GlmRuntime, DeepSeekRuntime):
            runner = object.__new__(Runner)
            runner.runtime = cls()
            runner.max_blocks_per_seq, runner.ctx_cap, runner.block_size = 4, 64, 16
            runner.total_kv_blocks, runner._want_blocks = 8, None
            runner.max_num_seqs, runner.prefix_memory_ratio = 1, 0.
            runner.plan_activations = True
            runner._cache_bytes = lambda n: n*16
            plan = runner._pool_plan(0)
            expected = 128 if cls is DeepSeekRuntime else 8
            self.assertEqual(plan.choose(1 << 20, 0)[0], expected)

    def test_recapturing_graphs_preserves_serving_counters(self):
        from snowllm.engine.forward_context import DecodeShape
        from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime

        for kind in (GlmRuntime, Qwen4ExpRuntime):
            with self.subTest(kind=kind.__name__):
                runner = object.__new__(Runner)
                runner.runtime = kind()
                runner._init_stats()
                runner._init_graphs()
                runner.inputs = None
                runner.plan_activations = True
                engine = object.__new__(Engine)
                engine.runner, engine.dflash, engine.cache = runner, None, None
                engine.tables = SimpleNamespace(updates=None)
                engine.stage = None
                engine._capture_enabled, engine._profile_after_capture = True, False
                engine._capture_shapes = (DecodeShape(1, 2),)
                def walk():
                    runner.n_eager_forwards += 1
                    runner.n_draft_eager += 1
                def cases(shape):
                    for draft in (False, True):
                        yield SimpleNamespace(key=(shape, draft), label="mock graph", run=walk,
                                              inputs=SimpleNamespace(tensors={}), draft=draft)
                runner._graph_cases = cases
                runner._try_capture = lambda label, run: (None, run())
                runner._report = lambda: None
                for counts in ((0, 0, 0, 0), (7, 3, 8, 4)):
                    runner.n_eager_forwards, runner.n_graph_replays, runner.n_draft_eager, runner.n_draft_replays = counts
                    engine.invalidate_graphs()
                    engine.capture_graphs()
                    self.assertEqual(len(runner.graphs), 2)
                    self.assertEqual((runner.n_eager_forwards, runner.n_graph_replays,
                                      runner.n_draft_eager, runner.n_draft_replays), counts)

    @tags('hip_shim', 'planner')
    def test_context_suggestion_uses_tokens_for_deepseek(self):
        target = model(128)
        runner = object.__new__(Runner)
        runner.runtime = DeepSeekRuntime()
        runner.max_blocks_per_seq, runner.block_size = 8, 16
        runner.max_num_seqs, runner.max_prefill_tokens = 1, 16
        runner._want_blocks = None
        runner.prefix_memory_ratio, runner.plan_activations = 0, True
        runner.minimum_bytes = lambda rows: 128 * 4 + 32
        runner.act_bytes_for = lambda rows: 0
        runner._cache_bytes = lambda tokens: tokens * 4
        memory = SimpleNamespace(total=1024, allowance=lambda *args, **kw: 64 * 4 + 32)
        with patch('snowllm.engine.Runner', return_value=runner), \
             patch('snowllm.engine.gpu_memory_snapshot', return_value=memory), \
             patch('snowllm.engine.capacity.auxiliary_bytes', return_value=0), \
             patch('snowllm.engine.capacity.suggest_context') as suggest:
            self.assertEqual(carve_out_need(target, target.config, dict(ctx=128), 0, 0), 256)
        _, plan, fits, maximum = suggest.call_args.args
        self.assertEqual((plan.units, maximum), (128, 127))
        self.assertTrue(fits(64))
        self.assertFalse(fits(65))

    def test_loading_plan_keeps_shared_bytes_and_per_request_table_width(self):
        target = model(64)
        planned = {}

        def make_runner(*args, **kwargs):
            runner = TinyRunner(*args, **kwargs)
            planned.update(capacity=runner.context_capacity, width=runner.max_blocks_per_seq,
                           cache=runner._cache_bytes(runner._cache_blocks()))
            return runner

        with patch('snowllm.engine.Runner', make_runner), ops.dry_load():
            carve_out_need(target, target.config, dict(ctx=128, chunk=16, slots=2), 0, 0)
        engine = self.start(target, 128)
        self.assertEqual(planned['capacity'].tokens, 128)
        self.assertEqual(planned['capacity'].per_request, engine.max_model_len)
        self.assertEqual(planned['width'], engine.runner.max_blocks_per_seq)
        self.assertEqual(planned['cache'], engine.runner.kv_bytes)


if __name__ == '__main__':
    unittest.main()
