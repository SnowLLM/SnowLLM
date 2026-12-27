# SPDX-License-Identifier: Apache-2.0
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from snowllm import tensor as st

import _harness
from snowllm import _capi, ops, snow
from snowllm.engine.runner import Runner
from snowllm.ops import _workspace
from snowllm.engine.inputs import synthetic_batch
from snowllm.engine.paged import PagedRuntime
from snowllm.engine.resources import ActivationProbe, ActivationReservation, ProbeGroup, plan_activations

from _test_tags import tags

import _tensor_reference as reference


TEST_TAGS = ('gpu', 'unit', 'planner')


@tags('hip_shim')
class WorkspaceBoundTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(_capi.select_geometry, _capi.geometry_id())
        bounds = patch('snowllm.ops.operation._workspace_bounds', {})
        bounds.start()
        self.addCleanup(bounds.stop)

    def test_static_allocations_do_not_create_workspace_traces(self):
        from snowllm.ops.trace import Trace
        arena = ops.Arena()
        with patch('snowllm.ops.trace.Trace', wraps=Trace) as records:
            with ops.dry_load() as static:
                with ops.dry_load():
                    self.assertTrue(ops.planning())
                    self.assertIsNone(ops.tracing())
                buf = st.empty(256, device='cuda', dtype=st.uint8)
                self.assertEqual(static.device, buf.nbytes)
                records.assert_not_called()
                plan_activations(arena, [ProbeGroup([
                    ActivationProbe((i,), 8, lambda: arena.new(8)) for i in range(3)])])
                records.assert_called_once()
                self.assertEqual(static.device, buf.nbytes)
                self.assertIsNone(ops.tracing())
        self.assertFalse(ops.planning())

    def test_activation_paths_share_one_trace_and_replay_only_their_own_ids(self):
        from snowllm.ops.trace import PlanMismatch

        arena = ops.Arena()
        main, decode = ('main',), ('decode',)
        held = []

        def walk(rows, flag=None):
            out = arena.new(snow.rows(rows))
            if flag is not None:
                snow.when(flag, arena.workspace, 0)
                arena.workspace(0)
            if ops.tracing() is not None:
                held.append(out)
            return out

        groups = [
            ProbeGroup([ActivationProbe(main, 256, lambda: walk(256), lifetimes='uses')]),
            ProbeGroup([ActivationProbe(decode, 128, lambda: walk(128, False), lifetimes='uses'),
                        ActivationProbe(('post',), 128, lambda: arena.workspace(1024), retain_inputs=True)]),
        ]
        with (patch.object(arena, 'trace', wraps=arena.trace) as trace,
              patch('snowllm.ops.arena.pack', wraps=ops.pack) as pack):
            plan_activations(arena, groups)
        trace.assert_called_once()
        pack.assert_called_once()
        self.assertEqual([t.nbytes for t in held], [512, 256])
        self.assertTrue(all(t.is_meta for t in held))
        self.assertCountEqual(arena.planner.plans, [main, decode])
        first, second = (arena.planner.plans[key] for key in (main, decode))
        self.assertIs(first.offset, second.offset)
        self.assertIs(first.sizes, second.sizes)
        self.assertIs(first.ranges, second.ranges)
        self.assertEqual((first.control.start, first.control.stop), (0, 1))
        self.assertEqual((second.control.start, second.control.stop), (1, 4))
        self.assertEqual(first.sizes, {0: 512, 1: 256, 2: 0, 3: 0})
        self.assertIn(0, first.retained)
        self.assertIn(1, second.retained)
        self.assertLess(first.ranges[0][1], second.ranges[1][0])
        self.assertEqual(first.offset[0], second.offset[1])
        self.assertFalse(first.overlaps())
        self.assertEqual(arena.tail_high, 512)
        self.assertEqual(arena.bytes_after(), 512 + 1024)

        arena.planner.buf = st.empty(arena.bytes_after(), dtype=st.uint8, device='meta')
        with arena.activate():
            for flag in (False, True):
                self.assertTrue(arena.planner.begin(decode))
                self.assertEqual(arena.planner.seq, second.control.start)
                self.assertEqual(walk(64, flag).nbytes, 128)
                self.assertEqual(arena.planner.seq, second.control.stop)
                arena.end_plan()
            self.assertTrue(arena.planner.begin(main))
            walk(256)
            # The following ID exists and matches this request, but belongs to decode.
            with self.assertRaises(PlanMismatch):
                arena.new(128)
            arena.end_plan()

    def test_activation_probes_advance_lazily_and_reset_patience_on_growth(self):
        arena = ops.Arena()
        key = ('decode',)
        events = []

        def probes(widths):
            for rows in widths:
                events.append(('probe', rows))
                def walk():
                    events.append(('run', rows))
                    return arena.new(rows)
                yield ActivationProbe(key, rows, walk, lifetimes='uses')
            self.fail('probe iterator advanced beyond its patience')

        groups = [ProbeGroup(probes(widths), patience=2) for widths in ((2, 2, 4, 4, 3), (4, 8, 8, 7))]
        plan_activations(arena, groups)
        self.assertEqual(events, [
            ('probe', 2), ('run', 2), ('probe', 2), ('probe', 4), ('run', 4), ('probe', 4), ('probe', 3),
            ('probe', 4), ('probe', 8), ('run', 8), ('probe', 8), ('probe', 7)])
        plan = arena.planner.plans[key]
        self.assertEqual(plan.rows, 8)
        with patch.object(arena, 'trace', side_effect=AssertionError('cached path retraced')):
            plan_activations(arena, [ProbeGroup([ActivationProbe(key, 4, self.fail, lifetimes='uses')])])
        self.assertIs(arena.planner.plans[key], plan)
        arena.planner.buf = st.empty(plan.high, dtype=st.uint8, device='meta')
        self.assertTrue(arena.planner.begin(key))
        self.assertEqual(arena.new(8).nbytes, 16)
        arena.end_plan()

    def check_capacity(self, query, limit, *tails):
        arena = ops.Arena()
        sizes = {n: query(n) for n in (limit, *tails)}
        arena.plan(('probe',), limit, lambda: arena.workspace(query(limit)))
        self.assertEqual(arena.planner.plans[('probe',)].sizes[0],
                         max(query(n) for n in range(1, limit + 1)))
        arena.planner.buf = st.empty(arena.planner.high, device='meta', dtype=st.uint8)
        for n, size in sizes.items():
            with self.subTest(rows=n):
                self.assertTrue(arena.planner.begin(('probe',)))
                self.assertEqual(arena.workspace(query(n)).nbytes, size)
                arena.end_plan()

    def test_qwen4_mtp_prefill(self):
        _capi.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        for count in (1, 4):
            with self.subTest(streams=count):
                self.check_capacity(lambda m: ops.mtp_norm_project_workspace_bytes(
                    m, count, 2048, prefill=True), 8192, 7216, 7232, 8191)

    def test_qwen4_mtp_short_prefills_fit_each_projection_in_the_same_plan(self):
        from snowllm.engine.forward_context import PLAN_MTP, Qwen4ExpContext
        from snowllm.models.qwen4exp.mtp import Qwen4ExpMTP
        from snowllm.ops import gemm

        _capi.select_geometry(_capi.GEO_QWEN4_35B_A3B)
        arena = ops.Arena()
        geo = SimpleNamespace(hidden=2048, hc_count=4, index_ratio=4, index_n_heads=4, index_head_dim=128)

        def bf(*shape):
            return st.empty(*shape, dtype=st.bfloat16, device='meta')

        projection = SimpleNamespace(weight=bf(2048, 2048))
        mtp = SimpleNamespace(eh_hidden=projection, eh_embed=projection, hnorm=bf(8192), enorm=bf(2048),
                              layer=lambda ctx, x, rope, **kwargs: (x, False, None), head_fold=lambda ctx, x, xn: x)
        parent = SimpleNamespace(geo=geo, model=SimpleNamespace(embed_tokens=lambda ids: arena.new(ids.numel(), geo.hidden)),
                                 inv_freq=None)

        def walk(rows):
            batch = synthetic_batch([rows], 1, is_prefill=True, greedy_draft=True)
            jobs = [(at, n, r, first, batch.cu_seqlens, batch.seq_lens, total, None)
                    for at, n, r, first, total in ops.qsa_job_plan([0, rows], [rows])]
            ctx = Qwen4ExpContext(batch, rows, 1e-6, ops.Path.PREFILL, arena, PLAN_MTP, geo=geo,
                                  max_prefill_seqs=1, qsa_lens=jobs,
                                  qsa_format=ops.KV_NVFP4)
            return Qwen4ExpMTP.forward(mtp, ctx, parent, bf(rows, 4, 2048), batch.input_ids,
                                        out=bf(rows, 4, 2048))

        # Simulate the old partial-tile temporary even on kernels that no longer need it.
        def native(rows, streams, hidden, prefill):
            size = rows * streams * hidden * 2
            return size if prefill and rows * streams % 256 == 0 else 2 * size

        def exact(key, rows, query, *args):
            return query(rows, *args)

        with patch.object(_workspace, 'mtp_norm_project', native), \
                patch.object(ops, 'rope_cos_sin', return_value=(None, None)):
            arena.plan(PLAN_MTP, 8192, lambda: walk(8192), lifetimes='uses')
            plan = arena.planner.plans[PLAN_MTP]
            self.assertFalse(plan.overlaps())
            arena.planner.buf = st.empty(plan.high, device='meta', dtype=st.uint8)
            for rows in (7216, 7232, 8191, 8192):
                with self.subTest(rows=rows), patch.object(gemm, 'workspace_capacity', exact):
                    trace, _ = arena.trace(lambda: walk(rows), lifetimes='uses')
                    self.assertEqual(len(trace.owned), len(plan.sizes))
                    self.assertEqual([size for _, _, size, _ in trace.owned[-2:]],
                                     [native(rows, h, geo.hidden, True) for h in (4, 1)])
                    self.assertTrue(arena.planner.begin(PLAN_MTP))
                    for _, _, size, sig in trace.owned:
                        self.assertEqual(arena.planner.take(size, sig).nbytes, size)
                    arena.end_plan()

    def test_workspace_prefix_cache_is_incremental_and_isolated_by_geometry(self):
        from snowllm.ops import gemm

        calls = []

        def native(rows, width):
            calls.append(rows)
            return (1 << 32) + _capi.geometry_id() * 1024 + width if rows == 5 else rows

        geometries = sorted(value for name, value in vars(_capi).items() if name.startswith('GEO_'))
        with patch.object(_workspace, 'gemm_kquant_a', native):
            for geometry in geometries:
                with self.subTest(geometry=geometry):
                    _capi.select_geometry(geometry)
                    calls.clear()
                    with ops.dry_load():
                        peak = (1 << 32) + geometry * 1024 + 2048
                        self.assertEqual(gemm.gemm_kquant_a_ws_bytes(6, 2048), peak)
                        self.assertEqual(gemm.gemm_kquant_a_ws_bytes(4, 2048), 4)
                        self.assertEqual(gemm.gemm_kquant_a_ws_bytes(9, 2048), peak)
                        self.assertEqual(calls, list(range(1, 10)))
                        self.assertEqual(gemm.gemm_kquant_a_ws_bytes(6, 2560), peak + 512)
                    self.assertEqual(gemm.gemm_kquant_a_ws_bytes(9, 2048), 9)

    def test_gemma_decode_plan_and_scratch_peak_at_different_batches(self):
        from snowllm.ops import gemma4_attention

        def layout(dim, batch):
            return 0, batch, 128 if batch == 2 else batch, 4096 if batch == 3 else 0

        with patch.object(gemma4_attention, 'layout', layout), ops.dry_load():
            lengths = st.empty(4, dtype=st.int32, device='meta')
            plan = gemma4_attention.make_plan(None, lengths, None, 256, None, 0)
            self.assertEqual(plan.blocks.numel(), 128)
            self.assertEqual(plan.scratch.nbytes, 4096)
            self.assertEqual(plan.units, 4)

    def test_hc_meta_weight_presence_is_query_only(self):
        from snowllm.ops import hyper
        from snowllm.ops.flash import PACKED_WEIGHT

        def query(ptr, *args):
            step = ptr._obj
            self.assertIsNone(step.inject)
            down_meta, up_meta, inject = (bool(step.weights[i]) for i in (2, 4, 5))
            return 8 + down_meta + 2 * up_meta + 4 * inject

        with (ops.dry_load(), patch.object(hyper, 'lib') as native,
              patch.object(hyper, '_stream', return_value=0)):
            native.snowllm_hc_combine_mix_workspace_bytes.side_effect = query
            native.snowllm_hc_output_project_workspace_bytes.side_effect = query
            native.snowllm_hc_linear_step_workspace_bytes.side_effect = query
            w = st.empty(10240, device='meta', dtype=st.bfloat16)
            injection = st.empty(4, 10240, device='meta', dtype=st.float32)
            base = ops.HcMixWeights(w, w, None, w, None, 0, 384, 320, 1e-6)
            for down, up, inject, size in ((None, None, None, 8), (w, None, None, 9),
                                           (w, w, None, 11), (w, w, injection, 15)):
                hc = ops.HcMixWeights(w, w, down, w, up, PACKED_WEIGHT | 23, 384, 320, 1e-6, 8, inject)
                self.assertEqual(ops.hc_combine_mix_workspace_bytes(2, hc, 4, 2560), size)
                self.assertEqual(ops.hc_output_project_workspace_bytes(2, hc, 4, 2560, True, False), size)
                self.assertEqual(ops.hc_linear_step_workspace_bytes(
                    2, base, hc, 4, 2560, None, ops.Path.PREFILL), size)

            native.snowllm_hc_combine_mix.return_value = 0
            streams = st.empty(2, 4, 2560, device='meta', dtype=st.bfloat16)
            lo = st.empty(2, 384, device='meta', dtype=st.bfloat16)
            block = st.empty(2, 2560, device='meta', dtype=st.bfloat16)
            ws = st.empty(size, device='meta', dtype=st.uint8)
            ops.hc_combine_mix(streams, block, lo[:, 320:324], hc, lo, st.empty_like(block), ws)
            post = native.snowllm_hc_combine_mix.call_args.args[0]._obj
            self.assertFalse(any(post.weights))

    def test_flash_hc_workspace_matches_materialized_weights(self):
        from snowllm.ops.flash import PACKED_WEIGHT

        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)

        def weights(device, separate):
            w = st.empty(10240, device=device, dtype=st.bfloat16)
            inject = st.empty(4, 10240, device=device, dtype=st.float32) if separate else None
            return ops.HcMixWeights(w, w, w, w, w, PACKED_WEIGHT | 23, 384, 320, 1e-6, 8, inject)

        with patch.dict('os.environ', SNOWLLM_HC_PREFILL='1'):
            for separate in (False, True):
                with self.subTest(separate=separate):
                    real = weights('cuda', separate)
                    with ops.dry_load():
                        meta = weights('meta', separate)
                        expected = ops.hc_output_project_workspace_bytes(2048, real, 4, 2560, True, False)
                        planned = ops.hc_output_project_workspace_bytes(2048, meta, 4, 2560, True, False)
                    self.assertEqual(planned, expected)

    def test_flash_next_linear(self):
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        with ops.dry_load():
            weight = st.empty(10240, device='meta', dtype=st.bfloat16)
            hc = ops.HcMixWeights(weight, weight, None, weight, None, 0, 384, 320, 1e-6)
        self.check_capacity(lambda m: ops.qwen4exp_hc_linear_ws_bytes(m, 320), 17, 16)
        for path in (ops.Path.DECODE, ops.Path.PREFILL):
            with self.subTest(path=path):
                self.check_capacity(lambda m: ops.fused_linear_attn_workspace_bytes(m, path), 17, 16)
                for mixed in (None, ops.HcActivation(weight, path)):
                    self.check_capacity(lambda m: ops.hc_linear_step_workspace_bytes(
                        m, hc, hc, 4, 2560, mixed, path), 17, 16)

    def test_qwen36_linear_decode(self):
        _capi.select_geometry(_capi.GEO_QWEN36_35B_A3B)
        self.check_capacity(lambda m: ops.fused_linear_attn_workspace_bytes(m, ops.Path.DECODE),
                            4097, 4096)

    def test_deepseek_split_k(self):
        _capi.select_geometry(_capi.GEO_DEEPSEEK_V4_FLASH)
        for limit in (2561, 5121):
            with self.subTest(limit=limit):
                self.check_capacity(lambda m: ops.dsv4_attn_fanout_scratch_bytes(
                    m, ops.Path.PREFILL), limit, limit - 1)
                self.check_capacity(lambda m: ops.dsv4_norm_proj_scratch_bytes(
                    ops.Dsv4Proj.INDEX_PROJ, m, ops.Path.PREFILL), limit, limit - 1)

    def test_inkling_dense_prefill(self):
        from snowllm.ops import inkling
        _capi.select_geometry(_capi.GEO_INKLING2_MINI)
        for n, k, limit in ((2304, 3072, 257), (384, 2304, 257), (1024, 2304, 257), (128, 2304, 1281)):
            with self.subTest(n=n, k=k):
                self.check_capacity(lambda m: inkling._dense_workspace_bytes(m, n, k, True), limit, limit - 1)

    def test_glm_planning_and_execution_do_not_share_cached_sizes(self):
        from snowllm.ops import glm5_next
        with patch.object(_workspace, 'glm_hc_norm_proj',
                          side_effect=lambda n: 8192 if n == 7 else n * 4):
            self.check_capacity(glm5_next.hc_norm_proj_workspace_bytes, 8, 7)
            with ops.dry_load():
                self.assertEqual(glm5_next.hc_norm_proj_workspace_bytes(9), 8192)
            self.assertEqual(glm5_next.hc_norm_proj_workspace_bytes(9), 36)

    def test_glm_storage_and_live_projections_reserve_the_same_peak(self):
        from snowllm.ops import glm5_next as glm

        def native(*args):
            if _capi.ABI_VERSION >= 102:
                jobs, count, rows, k, mode, heads, plan = args
                self.assertEqual((count, mode, heads), (1, 0, 0))
                n = jobs[0].n
            else:
                weight, rows, n, k, output, plan = args
            plan[:] = (n, k, 1024 if rows == 3 else 0, rows)
            return 0

        p = SimpleNamespace(n=4, k=8, dense=st.empty(4, 8, dtype=st.bfloat16, device='cuda'))
        glm._projection_plan.cache_clear()
        self.addCleanup(glm._projection_plan.cache_clear)
        with patch.object(_capi.lib, 'snowllm_glm_projection_plan', side_effect=native):
            storage = glm.projection_storage_plan(4, p.n, p.k, weight_dtype=p.dense.dtype)
            self.assertEqual(storage, (4, 8, 1024, 4))
            with ops.dry_load():
                self.assertEqual(glm.projection_plan(p, 4, p.dense.dtype), storage)
            self.assertEqual(glm.projection_plan(p, 4, p.dense.dtype), (4, 8, 0, 4))

    def test_cached_draft_query_separates_geometry_format_and_phase(self):
        from snowllm.ops import dflash
        query = dflash._activation_workspace_bytes
        query.cache_clear()
        self.addCleanup(query.cache_clear)

        def native(rows, packed, fmt):
            return dflash._G.hidden + fmt if rows == 3 else rows

        with patch.object(dflash, '_G', _capi.DraftShape()), \
                patch.object(_workspace, 'draft_mlp_activation', side_effect=native):
            for hidden in (2048, 2560):
                dflash._G.hidden = hidden
                self.assertEqual(query(4, True, 6), 4)
                with ops.dry_load():
                    self.assertEqual(query(4, True, 6), hidden + 6)
                    self.assertEqual(query(4, True, 8), hidden + 8)
                    self.assertEqual(query(2, True, 8), 2)
                self.assertEqual(query(4, True, 8), 4)

    def test_reservation_outside_trace_uses_bounds_without_changing_execution(self):
        from snowllm.ops.sampling import sample_workspace_bytes
        sample_workspace_bytes.cache_clear()
        self.addCleanup(sample_workspace_bytes.cache_clear)
        with patch.object(_workspace, 'sampling',
                          side_effect=lambda m, v, k: v if m == 3 else m):
            self.assertEqual(sample_workspace_bytes(4, 128, 8, reserve=True), 128)
            self.assertEqual(sample_workspace_bytes(4, 128, 8), 4)
            with ops.dry_load():
                self.assertEqual(sample_workspace_bytes(4, 128, 8), 128)

    def test_adaptive_paged_attention_bounds_batch_and_width(self):
        from snowllm.ops.attention_full import _paged_capacity

        def query(batch, width, slots, varlen):
            return slots if (batch, width) == (2, 3) else batch * width

        with ops.dry_load():
            self.assertEqual(_paged_capacity('probe', query, 4, 5, False, 64), 64)
            self.assertEqual(_paged_capacity('probe', query, 1, 5, False, 64), 5)
            self.assertEqual(_paged_capacity('probe', query, 4, 2, False, 64), 8)
        self.assertEqual(_paged_capacity('probe', query, 4, 5, False, 64), 20)

    def test_qsa_single_request_prefill_bounds_the_partial_job(self):
        import ctypes
        from snowllm.ops import ple
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)

        def scratch(rows):
            jobs = ops.qsa_job_plan([0, rows], [rows])
            descriptors = (ple._QsaJob * len(jobs))(*(ple._QsaJob(*j) for j in jobs))
            step = ple._QsaStep(rows=rows, n_comp=65536, heads=4, dim=128, ratio=4, topk=512,
                                prefill=1, has_row_map=2, jobs=ctypes.addressof(descriptors), job_count=len(jobs))
            a = step.attention
            a.batch, a.tokens, a.page_size, a.gate_stride, a.scale = 1, rows, 16, 13312, .0625
            a.inputs[9] = ctypes.addressof(descriptors)
            return ple._qsa_workspace(step, descriptors)

        required = max(scratch(8191), scratch(8192))
        with ops.dry_load():
            self.assertGreaterEqual(scratch(8192), required)

    def test_descriptor_queries_keep_decode_width_and_live_dimensions(self):
        from snowllm.ops import ple
        qsa = ple._QsaStep(rows=12)
        qsa.attention.batch, qsa.attention.tokens = 4, 3
        conv = ple._PleStep(B=4, M=12, slot_count=12, C=2560, kernel=3, dilation=1)

        def attention(ptr):
            step = ptr._obj
            self.assertEqual(step.rows, step.attention.batch * 3)
            return 1024 if step.rows == 9 else step.rows

        def convolution(ptr):
            step = ptr._obj
            self.assertEqual((step.M, step.slot_count), (step.B * 3, step.B * 3))
            return 2048 if step.M == 9 else step.M

        with patch.object(_capi.lib, 'snowllm_qsa_attention_scratch_bytes', side_effect=attention), \
                patch.object(_capi.lib, 'snowllm_ple_step_scratch_bytes', side_effect=convolution):
            with ops.dry_load():
                self.assertEqual(ple._qsa_workspace(qsa, None), 1024)
                self.assertEqual(ple._ple_workspace(conv), 2048)
            self.assertEqual(ple._qsa_workspace(qsa, None), 12)
            self.assertEqual(ple._ple_workspace(conv), 12)

    def test_split_attention_does_not_inherit_another_plans_scratch(self):
        with patch.object(_workspace, 'dsv4_attention',
                          side_effect=lambda m, compressed: (0, 100, 50, 0)[m]), ops.dry_load():
            self.assertEqual(ops.dsv4_attention_scratch_bytes(2, True), 100)
            self.assertEqual(ops.dsv4_attention_scratch_bytes(3, True), 0)

    def test_workspace_queries_are_accounted_for(self):
        import ast
        from pathlib import Path

        # Keep dispatch, tensor views and launch-time checks at their exact sizes.
        exact = {
            ('attention_full', 'paged_attention_uses_prepared', 'paged_attention'),
            ('attention_full', 'dsv4_o_proj', 'dsv4_o_proj'),
            ('glm5_next', 'projection_fanout', 'glm_projection_fanout_workspace_bytes'),
            ('glm5_next', 'hc_projection', 'glm_hc_projection_workspace_bytes'),
            ('gemma4_attention', 'supports_verify', 'gemma4_verify'),
            # The cache constructor only checks whether the workspace query is available.
            ('expert_cache', '__init__', 'moe_cache'),
            ('inkling', 'expert_linear', 'inkling_bf16_plan_ints'),
            ('inkling', 'kquant_expert_linear', 'inkling_bf16_plan_ints'),
            ('gemm', 'ple_prepared_bytes', 'ple_prepared_bytes'),
            # Windows reserves a fixed workspace once per worker, independent of batch shape.
            ('device_alloc', 'configure', 'device_workspace_bytes'),
            # Host readv storage is a fixed-size Range array indexed by the read count.
            ('reader', 'readv_host', 'file_reader_readv_workspace_bytes'),
            ('reader', 'row_workspace_bytes', 'file_reader_readv_workspace_bytes'),
        }
        exact.update({('_workspace', '_exact', 'workspace_bytes'), ('_workspace', 'extend', 'workspace_bytes')})
        suffixes = ('_scratch_bytes', '_workspace_bytes', '_workspace_size', '_ws_bytes', '_workspace_floats',
                    '_plan_ints', '_plan_elems', '_prepared_bytes', '_partials_bytes', '_retain_bytes',
                    '_verify_workspace', '_oproj_workspace')
        missing = set()
        for path in Path(ops.__file__).parents[1].rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            # Include nested query callbacks in the function which consumes them.
            bodies = [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]
            for scope in bodies:
                for fn in scope.body:
                    if not isinstance(fn, ast.FunctionDef):
                        continue
                    if any(isinstance(n, ast.Name) and n.id in ('workspace_capacity', '_hc_workspace', '_paged_capacity')
                           for n in ast.walk(fn)):
                        continue
                    for n in ast.walk(fn):
                        if isinstance(n, ast.Attribute):
                            if isinstance(n.value, ast.Name) and n.value.id == '_workspace':
                                missing.add((path.stem, fn.name, n.attr))
                                continue
                            symbol = n.attr
                        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                              and n.func.id == 'getattr' and isinstance(n.args[1], ast.Constant)):
                            symbol = n.args[1].value
                        else:
                            continue
                        if symbol == 'snowllm_workspace_bytes' or (symbol.startswith('snowllm_') and symbol.endswith(suffixes)):
                            missing.add((path.stem, fn.name, symbol.removeprefix('snowllm_')))
        self.assertEqual(missing, exact)


class ActivationWorkspaceTests(unittest.TestCase):
    def test_dspark_short_and_ragged_blocks_use_the_unprepared_plan(self):
        runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        runner.model = SimpleNamespace(mtp=None)
        runner._plan_short_drafts = runner.plan_activations = True
        runner._forward_eager = lambda batch: batch

        def batch(widths, prefill=False):
            return synthetic_batch(widths, 1, is_prefill=prefill, chunk_decode=True,
                                   tensor=lambda _, values, dtype: st.tensor(values, dtype=dtype))

        runner.runtime._probe_batch = lambda r, rows, prefill: batch([rows // 2] * 2, prefill)
        with patch.object(ops, 'paged_attention_uses_prepared',
                          side_effect=lambda b, width, varlen: width > 4 and not varlen):
            plans = {}
            for probe in runner.runtime._activation_cases(runner, 32, 18):
                planned = probe.run()
                if not planned.is_prefill:
                    self.assertEqual(probe.key, runner.runtime._decode_plan_key(runner, planned))
                    plans[planned.varlen_decode] = probe.key
            self.assertNotEqual(plans[True], plans[False])
            self.assertEqual(runner.runtime._decode_plan_key(runner, batch([1])), plans[True])
            self.assertEqual(runner.runtime._decode_plan_key(runner, batch([9])), plans[False])
            ragged = batch([3, 9])
            ragged.varlen_decode = True
            self.assertEqual(runner.runtime._decode_plan_key(runner, ragged), plans[True])
            runner._plan_short_drafts = False
            self.assertEqual(runner.runtime._decode_plan_key(runner, batch([1])), plans[False])

    def check_workspace(self, retain, planned, graph, post_bytes):
        arena = ops.Arena()
        external = st.empty(256, dtype=st.bfloat16, device='cuda')
        key = ('workspace',)

        def forward():
            arena.planner.begin(key)
            arena.reset()
            value = arena.new(256)
            with arena.frame():
                scratch = arena.flat(4096, st.uint8)
                scratch.fill_(3)
            value.fill_(7)
            if not retain:
                ops.copy_rows(external.view(1, -1), value.view(1, -1))
            arena.end_plan()
            return value if retain else external

        arena.plan(key, 256, forward)
        plan = arena.planner.plans[key]
        peak = max(arena.high, plan.high)
        runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        runner.arena, runner.plan_activations = arena, planned
        allocated = runner._freeze_arena(post_bytes)
        if retain:
            self.assertGreaterEqual(allocated, plan.live_high + post_bytes)
        elif post_bytes == 1024:
            self.assertEqual(allocated, peak)
        output = None

        def step():
            nonlocal output
            output = forward()
            with arena.frame():
                post = arena.flat(post_bytes, st.uint8)
                post.fill_(29)

        step()
        st.cuda.synchronize()
        if graph:
            capture = st.cuda.CUDAGraph()
            with st.cuda.graph(capture):
                step()
            arena.buf.zero_()
            capture.replay()
            st.cuda.synchronize()
        reference.assert_close(output, reference.full_like(output, 7), atol=0, rtol=0)
        arena.release()

    def test_transient_workspace_can_be_reused(self):
        for planned in (False, True):
            for graph in (False, True):
                for post_bytes in (1024, 8192):
                    with self.subTest(planned=planned, graph=graph, post_bytes=post_bytes):
                        self.check_workspace(False, planned, graph, post_bytes)

    def test_retained_outputs_survive_postprocessing(self):
        for planned in (False, True):
            for graph in (False, True):
                for post_bytes in (1024, 8192):
                    with self.subTest(planned=planned, graph=graph, post_bytes=post_bytes):
                        self.check_workspace(True, planned, graph, post_bytes)

    def check_replanning(self, retain):
        arena = ops.Arena()
        external = st.empty(256, dtype=st.bfloat16, device='cuda')
        key = ('replan',)

        def forward():
            arena.planner.begin(key)
            arena.reset()
            value = arena.new(256)
            with arena.frame():
                arena.flat(4096, st.uint8).fill_(3)
            value.fill_(7)
            if not retain:
                ops.copy_rows(external.view(1, -1), value.view(1, -1))
            arena.end_plan()
            return value if retain else external

        arena.plan(key, 1, forward)
        arena.freeze(max(arena.high, arena.planner.high))
        arena.planner.buf = arena.buf
        changed = arena.plan(key, 2, forward, after=1024)
        self.assertTrue(changed)
        if changed:
            output = forward()
            arena.flat(1024, st.uint8).fill_(29)
            reference.assert_close(output, reference.full_like(output, 7), atol=0, rtol=0)

    def test_replanning_reuses_transient_space(self):
        self.check_replanning(False)

    def test_replanning_places_retained_output_below_postprocessing(self):
        self.check_replanning(True)

    def test_registered_phases_preserve_inputs_and_release_their_temporaries(self):
        for retain in (False, True):
            for graph in (False, True):
                with self.subTest(retain=retain, graph=graph):
                    arena = ops.Arena()
                    external = st.empty(256, dtype=st.bfloat16, device='cuda')
                    key = ('registered',)

                    def forward():
                        arena.planner.begin(key)
                        arena.reset()
                        value = arena.new(256)
                        with arena.frame():
                            arena.flat(4096, st.uint8).fill_(3)
                        value.fill_(7)
                        if not retain:
                            ops.copy_rows(external.view(1, -1), value.view(1, -1))
                        arena.end_plan()
                        return value if retain else external

                    def stage(size):
                        with arena.frame():
                            arena.flat(size, st.uint8).fill_(29)

                    plan_activations(arena, [ProbeGroup([ActivationProbe(key, 256, forward)])])
                    tail, plans = arena.tail_high, dict(arena.planner.plans)
                    stages = [ActivationProbe(('post', n), 256, lambda n=n: stage(n), retain_inputs=True)
                              for n in (1024, 8192)]
                    plan_activations(arena, [ProbeGroup(stages)])
                    self.assertEqual(arena.tail_high, tail)
                    self.assertEqual(arena.planner.plans, plans)
                    runner = object.__new__(Runner)
                    runner.runtime = PagedRuntime()
                    runner.arena, runner.plan_activations = arena, True
                    runner._freeze_arena()
                    output = None

                    def run():
                        nonlocal output
                        output = forward()
                        stage(1024)
                        stage(8192)

                    run()
                    if graph:
                        capture = st.cuda.CUDAGraph()
                        with st.cuda.graph(capture):
                            run()
                        arena.buf.zero_()
                        capture.replay()
                    st.cuda.synchronize()
                    reference.assert_close(output, reference.full_like(output, 7), atol=0, rtol=0)

    def test_budget_probe_preserves_runtime_state(self):
        runner = object.__new__(Runner)
        runner.runtime = PagedRuntime()
        original = runner.arena = ops.Arena()
        hidden = runner.last_hidden = st.ones(256, dtype=st.bfloat16, device='cuda')
        runner.n_eager_forwards, runner.n_draft_eager = 7, 9
        runner.draft_workspace = None
        runner.max_num_seqs,runner.T = 1,1
        runner.geo = SimpleNamespace(vocab_size=8)
        runner._act = {}
        runner.resources = SimpleNamespace(output_bytes=lambda rows: 0)

        @contextlib.contextmanager
        def scope(rows):
            def forward():
                runner.arena.planner.begin(('budget',))
                runner.arena.reset()
                runner.last_hidden = runner.arena.new(rows)
                with runner.arena.frame():
                    runner.arena.flat(4096, st.uint8)
                runner.n_eager_forwards += 1
                runner.n_draft_eager += 1
                runner.arena.end_plan()
                return runner.last_hidden
            yield ActivationReservation([ProbeGroup([ActivationProbe(('budget',), rows, forward)])])

        runner.runtime._activation_scope = lambda r, rows: scope(rows)
        before = st.cuda.memory_allocated()
        self.assertGreater(runner.act_bytes_for(256), 0)
        self.assertIs(runner.arena, original)
        self.assertIs(runner.last_hidden, hidden)
        self.assertEqual((runner.n_eager_forwards, runner.n_draft_eager), (7, 9))
        self.assertEqual(before, st.cuda.memory_allocated())
        self.assertIsNone(ops.drying())


if __name__ == '__main__':
    unittest.main()
