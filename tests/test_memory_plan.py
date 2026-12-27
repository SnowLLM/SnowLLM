# SPDX-License-Identifier: Apache-2.0
import random
from types import SimpleNamespace
import unittest

from snowllm import tensor as st

import _harness
from snowllm import ops
from snowllm.ops._common import dry_alloc
from snowllm.memory_plan import Buffer, allocate, live_peak
from snowllm.ops.trace import dummy_run, pack

from _test_tags import tags

import _tensor_reference as reference


normal = reference.normal_factory(2026)

TEST_TAGS = ('gpu', 'unit', 'planner')


def legacy(buffers):
    placed = []
    offsets = {}
    for b in sorted(buffers,key=lambda x:(-x.size,x.first,x.key)):
        taken = sorted((o,o+p.size) for p,o in placed
                       if p.first<=b.last and b.first<=p.last and p.size)
        at = 0
        for lo,hi in taken:
            if at+b.size <= lo:
                break
            at = max(at,(hi+b.alignment-1)//b.alignment*b.alignment)
        offsets[b.key] = at if b.size else 0
        placed.append((b,offsets[b.key]))
    return offsets


class MemoryPlanTests(unittest.TestCase):
    def test_prefill_gather_plan_covers_the_request_slots(self):
        from snowllm.engine.paged import PagedRuntime
        x=st.arange(6*64,device='cuda',dtype=st.float32).to(st.bfloat16).view(6,64)
        runner=SimpleNamespace(model=lambda ctx, *, out:out, x=x, max_num_seqs=3, geo=SimpleNamespace(hidden=64))
        ctx=SimpleNamespace(M=x.shape[0],arena=ops.Arena(),batch=SimpleNamespace(is_prefill=True,
            last_row=st.tensor([5],device='cuda',dtype=st.int64)))
        walk=lambda:PagedRuntime()._model_hidden(runner,ctx)[0]
        reference.assert_close(ctx.arena.execute(('prefill',),6,walk),x[5:6])
        ctx.batch.last_row=st.tensor([0,3,5],device='cuda',dtype=st.int64)
        reference.assert_close(ctx.arena.execute(('prefill',),6,walk),x.cpu().numpy()[[0,3,5]])

    @tags('hip_shim')
    def test_layout_alignment_interference_and_legacy_bound(self):
        rng = random.Random(740)
        for _ in range(100):
            buffers = [Buffer(i,rng.randrange(17),first:=rng.randrange(16),
                first+rng.randrange(8),1<<rng.randrange(3),rng.random()<.2) for i in range(16)]
            after = rng.randrange(16)
            offsets,high,tail = allocate(buffers,after=after)
            old = legacy(buffers)
            old_high = max(old[b.key]+b.size for b in buffers)
            old_tail = max((old[b.key]+b.size for b in buffers if b.retained),default=0)
            self.assertLessEqual(max(high,tail+after),max(old_high,old_tail+after))
            self.assertGreaterEqual(high,live_peak(buffers))
            for b in buffers:
                self.assertEqual(offsets[b.key]%b.alignment,0)
                self.assertLessEqual(offsets[b.key]+b.size,high)
                for c in buffers:
                    if b.key<c.key and b.size and c.size and b.first<=c.last and c.first<=b.last:
                        self.assertTrue(offsets[b.key]+b.size<=offsets[c.key]
                                        or offsets[c.key]+c.size<=offsets[b.key])

    @tags('hip_shim')
    def test_empty_and_invalid_inputs(self):
        self.assertEqual(allocate([]),({},0,0))
        with self.assertRaises(ValueError):Buffer(0,1,2,1)
        with self.assertRaises(ValueError):Buffer(0,1,0,1,3)
        with self.assertRaises(ValueError):allocate([Buffer(0,1,0,1)]*2)

    @tags('hip_shim')
    def test_multiple_orders_reach_the_live_bound_on_fragmented_case(self):
        buffers = [Buffer(i,n,a,b,1) for i,n,a,b in (
            (0,3,3,4),(1,3,0,1),(2,1,0,4),(3,6,3,7),(4,6,0,2),(5,7,7,11))]
        self.assertEqual(allocate(buffers)[1],live_peak(buffers))

    @tags('hip_shim')
    def test_workspace_capacity_covers_nonmonotonic_query(self):
        from snowllm.ops.operation import workspace_capacity
        query = lambda rows:8192 if rows==7 else rows*4
        with dummy_run():
            self.assertEqual(workspace_capacity(('unit-nonmonotonic',),128,query),8192)
            self.assertEqual(workspace_capacity(('unit-nonmonotonic',),3,query),12)
        self.assertEqual(workspace_capacity(('unit-nonmonotonic',),128,query),512)

    @tags('hip_shim')
    def test_nested_tracing_restores_the_outer_annotation(self):
        with dummy_run(lifetimes='uses') as outer:
            with outer.operation('outer'):
                with dummy_run() as inner:
                    self.assertIsNot(outer,inner)
                from snowllm.ops.trace import tracing
                self.assertIs(tracing(),outer)

    @tags('hip_shim')
    def test_nested_output_survives_native_use_in_parent(self):
        from snowllm.ops.operation import operator
        arena = ops.Arena()

        @operator
        def combine():
            return arena.new(512).view(16, 32)

        @operator
        def convolution():
            source = combine()
            target = arena.new(16, 32)
            # Native reads inside an operator don't pass through Tensor methods.
            inputs.append(source)
            return target

        inputs = []
        with dummy_run(lifetimes='uses') as trace, dry_alloc():
            output = convolution()
        plan = pack(trace)
        src, = trace._tags(inputs[0])
        dst, = trace._tags(output)
        self.assertGreaterEqual(plan.ranges[src][1], plan.ranges[dst][0])
        self.assertNotEqual(plan.offset[src], plan.offset[dst])

    @tags('hip_shim')
    def test_inkling_post_conv_cannot_overwrite_combined_experts(self):
        from unittest.mock import patch
        from snowllm.ops import inkling

        def meta(*shape, dtype=st.bfloat16):
            return st.empty(shape, dtype=dtype, device='meta')

        rows, topk, width = 1024, 8, 2304
        kernels = SimpleNamespace(snowllm_inkling_post_conv=None,
                                  snowllm_inkling_combine_post_conv_supported=lambda *args: False)
        arena = ops.Arena()
        with patch.object(inkling, 'lib', kernels), dummy_run(lifetimes='uses') as trace, \
                dry_alloc(), arena.activate():
            inkling.short_conv(
                meta(rows, topk, width), meta(width, 4, dtype=st.float32), None, meta(1, 3, width),
                meta(rows, dtype=st.int32), meta(rows, dtype=st.int32), meta(2, dtype=st.int32),
                meta(1, dtype=st.int32), residual=meta(rows, width, dtype=st.float32),
                out_dtype=st.bfloat16, expert_weights=meta(rows, topk, dtype=st.float32), prefill=True)
        plan = pack(trace)
        source, target = plan.offset.values()
        self.assertGreaterEqual(abs(source - target), rows * width * st.bfloat16.itemsize)

    @tags('hip_shim')
    def test_native_packers_keep_inputs_live_until_all_outputs_exist(self):
        from unittest.mock import patch
        from snowllm.ops import gemma4, inkling

        quant = SimpleNamespace(name='Q4_K', nbytes=lambda columns: columns // 256 * 144)
        cases = (
            (inkling.converted, (32, 256), st.bfloat16, (st.float32,), 1),
            (inkling.pack_search, (32, 256), st.bfloat16, (32,), 2),
            (inkling.pack_compact, (32, 256), st.bfloat16, (32, 256), 2),
            (inkling.pack_kquant_experts, (4096,), st.uint8, (5, 128, 2304, 2304), 2),
            (gemma4.pack_expert_weights, (128 * 1408 * quant.nbytes(2816),), st.uint8, (quant,), 1),
        )
        sizes = SimpleNamespace(snowllm_gemma4_packed_expert_bytes=lambda fmt: 4096)
        for fn, shape, dtype, args, count in cases:
            arena = ops.Arena()
            with self.subTest(fn=fn.__name__), patch.object(gemma4, 'lib', sizes), \
                    patch.object(inkling, '_kquant_expert_sizes', return_value=(3072, 1024, 4096)):
                with dummy_run(lifetimes='uses') as trace, dry_alloc(), arena.activate():
                    with trace.operation('source'):
                        source = arena.new(*shape, dtype=dtype)
                    outputs = fn(source, *args)
                    trace.retain(outputs)
                plan = pack(trace)
                src, = trace._tags(source)
                targets = trace._tags(outputs)
                self.assertEqual(len(targets), count)
                for dst in targets:
                    self.assertGreaterEqual(plan.ranges[src][1], plan.ranges[dst][0])
                    self.assertNotEqual(plan.offset[src], plan.offset[dst])

    @tags('hip_shim')
    def test_native_weight_read_keeps_all_packed_planes_live(self):
        from snowllm.ops._common import KQuantProjWeight
        from snowllm.ops.moe import KQuantExpertWeight, LowBitExpertWeight
        from snowllm.ops.operation import operator

        @operator
        def consume(weight):
            return arena.new(1024)

        for cls, count in ((KQuantProjWeight, 2), (KQuantExpertWeight, 2),
                           (LowBitExpertWeight, 2), (LowBitExpertWeight, 3)):
            arena = ops.Arena()
            with self.subTest(cls=cls.__name__, count=count):
                with dummy_run(lifetimes='uses') as trace, dry_alloc():
                    with trace.operation('pack'):
                        planes = [arena.new(2048, dtype=st.uint8) for _ in range(count)]
                        if cls is LowBitExpertWeight:
                            weight = cls(*planes[:2], planes[2] if count == 3 else None, 256, 1)
                        else:
                            weight = cls(*planes, 4)
                    output = consume(weight)
                plan = pack(trace)
                dst, = trace._tags(output)
                self.assertEqual(trace._tags(weight), trace._tags(planes))
                for src in trace._tags(planes):
                    self.assertGreaterEqual(plan.ranges[src][1], plan.ranges[dst][0])
                    self.assertNotEqual(plan.offset[src], plan.offset[dst])

    @tags('hip_shim')
    def test_view_alias_last_use_and_retained_output(self):
        arena = ops.Arena()
        with dummy_run(lifetimes='uses') as trace, dry_alloc():
            parent = arena.new(32)
            view = parent[4:]
            out = arena.new(28)
            with arena.operation('copy',reads=(view,),writes=(out,),workspace=4096):
                ops.copy_rows(out.view(1,-1),view.view(1,-1))
            other = arena.new(2048)
            with arena.operation('fill',writes=(other,)):
                other.fill_(29)
            trace.retain(out)
        plan = pack(trace)
        parent_tag, = trace._tags(parent)
        output_tag, = trace._tags(out)
        other_tag, = trace._tags(other)
        self.assertLess(plan.ranges[parent_tag][1],plan.ranges[other_tag][0])
        self.assertEqual(plan.ranges[output_tag][1],trace.tick)
        self.assertFalse(plan.overlaps())
        report = plan.report()
        self.assertIn('copy',[op['name'] for op in report['operations']])
        self.assertIn('metadata.copy_rows',[op['name'] for op in report['operations']])
        self.assertTrue(any(b.get('kind')=='workspace' for b in report['buffers']))

    @tags('hip_shim')
    def test_unmarked_native_calls_are_rejected(self):
        with self.assertRaisesRegex(ops.SnowLLMError,'no operation lifetime annotation'):
            with dummy_run(lifetimes='uses'), dry_alloc():
                _ = st.empty(2,4,device='cuda')
                from snowllm._capi import lib
                lib.snowllm_tensor_copy(0,0,None,None,None,0,0,0,0)

    @tags('hip_shim')
    def test_native_copy_query_preserves_meta_aliases_and_index_presence(self):
        import ctypes
        from snowllm._capi import lib
        from snowllm.ops.metadata import _copy_descriptor
        with dry_alloc():
            x = st.empty(8,4,dtype=st.float32,device='cuda')
            y = st.empty_like(x)
            ids = st.empty(8,dtype=st.int32,device='cuda')
            def need(dst,src,**kwargs):
                step = _copy_descriptor(dst,src,**kwargs)
                return lib.snowllm_row_copy_workspace_bytes(ctypes.byref(step))
            self.assertEqual(need(x,x),0)
            self.assertEqual(need(y,x),0)
            self.assertEqual(need(x[1:],x[:-1]),7*4*4)
            self.assertEqual(need(x,x,src_index=ids),x.nbytes)

    def test_public_operator_allocations_share_the_arena_and_replay(self):
        arena = ops.Arena()
        source = st.arange(32,dtype=st.float32,device='cuda').view(8,4)
        ids = st.tensor([7,1,5],dtype=st.int32,device='cuda')
        destination = st.empty(3,4,dtype=st.float32,device='cuda')
        def forward():
            selected = ops.gather_rows(source,ids)
            ops.copy_rows(destination,selected)
            return destination
        arena.execute(('public-ops',),3,forward)
        plan = arena.planner.plans[('public-ops',)]
        self.assertFalse(plan.unmarked)
        self.assertTrue(any(m['kind']=='workspace' for m in plan.metadata.values()))
        capture = st.cuda.CUDAGraph()
        with st.cuda.graph(capture):
            arena.execute(('public-ops',),3,forward)
        arena.buf.zero_()
        capture.replay()
        reference.assert_close(destination,source[ids.long()],atol=0,rtol=0)

    def test_sampling_workspace_preserves_the_live_tail(self):
        from snowllm.engine import SamplingParams
        from snowllm.engine.sampler import Sampler
        arena = ops.Arena()
        def forward():
            arena.planner.begin(('tail',))
            arena.reset()
            tail = arena.new(256,dtype=st.float32)
            with arena.operation('tail',writes=(tail,)):
                tail.fill_(77)
            arena.end_plan()
            return tail
        baseline = Sampler((),seed=13)
        planned = Sampler((),seed=13)
        baseline.reserve_device(2,64)
        planned.reserve_device(2,64,arena=arena)
        arena.plan(('tail',),256,forward,after=planned._workspace_bytes,lifetimes='uses')
        arena.freeze(arena.bytes_after(planned._workspace_bytes))
        arena.planner.buf = arena.buf
        tail = forward()
        logits = normal(2,64,device='cuda')
        rows = [SimpleNamespace(params=SamplingParams(temperature=.7,top_k=32,top_p=.9))]*2
        expected = st.empty(2,dtype=st.int64,device='cuda')
        actual = st.empty_like(expected)
        baseline.sample(logits,rows,out=expected)
        before = st.cuda.memory_allocated()
        planned.sample(logits,rows,out=actual)
        self.assertEqual(st.cuda.memory_allocated(),before)
        reference.assert_close(actual,expected,atol=0,rtol=0)
        reference.assert_close(tail,reference.full_like(tail,77),atol=0,rtol=0)

    def test_post_workspace_starts_at_an_aligned_address(self):
        arena = ops.Arena()
        def forward():
            arena.planner.begin(('unaligned-tail',))
            arena.reset()
            value = arena.new(3,dtype=st.float32)
            with arena.operation('fill',writes=(value,)):
                value.fill_(7)
            arena.end_plan()
            return value
        arena.plan(('unaligned-tail',),3,forward,after=4096,lifetimes='uses')
        arena.freeze(arena.bytes_after(4096))
        arena.planner.buf = arena.buf
        value = forward()
        scratch = arena.workspace(4096)
        self.assertEqual(scratch.data_ptr()%arena.ALIGN,0)
        scratch.fill_(255)
        reference.assert_close(value,reference.full_like(value,7),atol=0,rtol=0)

    @tags('hip_shim')
    def test_retained_nested_outputs_and_cycles(self):
        arena = ops.Arena()
        with dummy_run(lifetimes='uses') as trace, dry_alloc():
            x = arena.new(16)
            with arena.operation('fill',writes=(x,)):
                x.fill_(1)
            output = SimpleNamespace(value={'hidden':x.view(4,4)})
            output.self = output
            trace.retain(output)
        tag, = trace._tags(x)
        self.assertIn(tag,trace._retained)

    @tags('hip_shim')
    def test_attribute_escape_requires_explicit_retention(self):
        arena = ops.Arena()
        state = SimpleNamespace()
        retain = False
        def forward():
            value = arena.new(16,name='hidden')
            with arena.operation('fill',writes=(value,)):
                value.fill_(1)
            state.hidden = value
            if retain:arena.retain(value)
        with self.assertRaisesRegex(ops.SnowLLMError,'Arena.retain'):
            arena.plan(('escape',),16,forward,lifetimes='uses')
        retain = True
        self.assertTrue(arena.plan(('escape',),16,forward,lifetimes='uses'))

    @tags('hip_shim')
    def test_unmarked_tensor_math_stays_conservative(self):
        arena = ops.Arena()
        with dummy_run(lifetimes='uses') as trace, dry_alloc():
            x = arena.new(16)
            with arena.operation('fill',writes=(x,)):
                x.fill_(1)
            st.add(x,x)
            y = arena.new(16)
            with arena.operation('later',writes=(y,)):
                y.fill_(2)
        tag, = trace._tags(x)
        self.assertIn(tag,trace.live())
        self.assertEqual(trace.ranges()[tag][1],trace.tick)

    @tags('hip_shim')
    def test_reshape_copy_is_not_treated_as_a_view(self):
        arena = ops.Arena()
        with dummy_run(lifetimes='uses') as trace, dry_alloc():
            x = arena.new(4,4)
            with arena.operation('fill',writes=(x,)):
                x.fill_(1)
            copied = x.transpose(0,1).reshape(16)
            self.assertFalse(trace._tags(copied))
        tag, = trace._tags(x)
        self.assertIn(tag,trace._conservative)

    @tags('hip_shim')
    def test_scratch_escape_and_cross_stream_use_are_rejected(self):
        arena = ops.Arena()
        with dummy_run(lifetimes='uses'), dry_alloc():
            with arena.operation('scratch',workspace=64) as scratch:
                scratch.fill_(1)
            with self.assertRaisesRegex(ops.SnowLLMError,'scratch scope ended'):
                arena.retain(scratch)
            with self.assertRaisesRegex(ops.SnowLLMError,'scratch scope ended'):
                st.add(scratch,1)
            with self.assertRaisesRegex(ops.SnowLLMError,'one ordered stream'):
                with arena.operation('other stream',stream=1):pass

    def test_semantic_plan_runs_eager_and_graph_with_live_python_references(self):
        for graph in (False,True):
            with self.subTest(graph=graph):
                arena = ops.Arena()
                key = ('semantic',)
                def forward():
                    arena.planner.begin(key)
                    arena.reset()
                    value = arena.new(256,name='input')
                    with arena.operation('fill',writes=(value,),workspace=4096) as scratch:
                        value.fill_(3)
                        scratch.fill_(11)
                    out = arena.new(256,name='output')
                    with arena.operation('add',reads=(value,),writes=(out,)):
                        st.add(value,7,out=out)
                    other = arena.new(2048)
                    with arena.operation('later',writes=(other,),workspace=8192) as scratch:
                        other.fill_(29)
                        scratch.fill_(31)
                    arena.end_plan()
                    return out
                arena.plan(key,256,forward)
                reference_bytes = arena.planner.plans[key].high
                arena = ops.Arena()
                arena.plan(key,256,forward,lifetimes='uses')
                self.assertLess(arena.planner.plans[key].high,reference_bytes)
                arena.freeze(arena.planner.high)
                self.assertEqual(arena.buf.numel(),arena.planner.plans[key].high)
                arena.planner.buf = arena.buf
                with self.assertRaisesRegex(ops.SnowLLMError,'rebuilding'):
                    arena.plan(key,256,forward)
                out = forward()
                if graph:
                    capture = st.cuda.CUDAGraph()
                    with st.cuda.graph(capture):out = forward()
                    arena.buf.zero_()
                    capture.replay()
                reference.assert_close(out,reference.full_like(out,10),atol=0,rtol=0)


if __name__ == '__main__':
    unittest.main()
