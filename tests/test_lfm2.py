# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import numpy as np

from snowllm import tensor as st

from _tensor_reference import array, assert_close, randn

from snowllm import ops
from snowllm._capi import GEO_LFM25_8B_A1B, lib
from snowllm.engine.forward_context import i32
from snowllm.ops.lfm2 import short_conv, rope

TEST_TAGS = ('gpu', 'unit', 'numerical')


def _causal_conv(history, weight, gate):
    windows = np.lib.stride_tricks.sliding_window_view(history.astype(np.float32), 3, axis=0)
    filtered = (windows * array(weight).astype(np.float32)).sum(axis=-1)
    return filtered.astype(st.bfloat16) * array(gate)


@unittest.skipUnless(hasattr(lib, 'snowllm_lfm2_short_conv'), 'LFM native kernels are required')
class Lfm2Tests(unittest.TestCase):
    def setUp(self):
        ops.select_geometry(GEO_LFM25_8B_A1B)
        self.rng = np.random.default_rng(183)

    def randn(self, *shape, **kwargs):
        return randn(*shape, generator=self.rng, **kwargs)

    def batch(self, lengths, slots, *, fresh=True, marks=None):
        cu = [0]
        for n in lengths:
            cu.append(cu[-1]+n)
        return SimpleNamespace(batch_size=len(lengths), cu_seqlens=i32(cu),
            state_indices=i32(slots), has_state=None, is_prefill=fresh, roll_forward=False,
            ckpt_at=i32(marks) if marks else None,
            ckpt_slots=i32([[i*len(marks[0])+j for j in range(len(marks[0]))]
                            for i in range(len(lengths))]) if marks else None,
            ckpt_n=len(marks[0]) if marks else 0)

    @unittest.skipUnless(hasattr(lib, 'snowllm_lfm2_qkv_project'), 'requires fused LFM attention')
    def test_rounded_norm_rope_cache(self):
        rows, width = 73, 64
        block = ops.geo().block_size
        slots = (st.arange(rows, device='cuda', dtype=st.int32) * 13) % 97
        slots[::7] = -1
        q, k, v = [self.randn(rows, n, width, device='cuda', dtype=st.bfloat16)
                   for n in (32, 8, 8)]
        qg, kg = (self.randn(width, device='cuda', dtype=st.bfloat16) for _ in range(2))
        angles = self.randn(rows, 64, device='cuda')
        cos, sin = angles.cos(), angles.sin()
        def normalized(x, gamma):
            out = st.empty_like(x)
            ops.dsv4_rmsnorm(x.flatten(0, 1), None, out.flatten(0, 1), 1e-5)
            out.mul_(gamma)
            rope(out, cos, sin)
            return out
        qr, kr = normalized(q, qg), normalized(k, kg)
        size = ((97 + block - 1) // block) * block * 8 * width
        for quant in (False, True):
            with self.subTest(int8=quant):
                dtype = st.int8 if quant else st.bfloat16
                pools = [st.full((size,), 3, device='cuda', dtype=dtype) for _ in range(2)]
                scales = [st.full((size//d,), 3, device='cuda', dtype=st.bfloat16)
                          for d in (32, width)] if quant else []
                ref = [t.clone() for t in pools + scales]
                store = ops.reshape_and_cache_int8 if quant else ops.reshape_and_cache
                store(kr, v, *ref, slots, 512, 512, block)
                out = st.empty_like(q)
                ks, vs = scales if quant else (None, None)
                ops.qk_norm_rope_cache(q.flatten(1), qg, kg, cos, sin, out, v.flatten(1),
                                       *pools, slots, 1e-5, block, k_proj=k.flatten(1),
                                       k_scale=ks, v_scale=vs)
                for actual, expected in zip([out, *pools, *scales], [qr, *ref], strict=True):
                    assert_close(actual, expected, rtol=0, atol=0)

    def test_rounded_hidden_norm_in_place(self):
        x = self.randn(257, 2048, dtype=st.bfloat16, device='cuda')
        gamma = self.randn(2048, dtype=x.dtype, device=x.device)
        expected = st.empty_like(x)
        ops.dsv4_rmsnorm(x, None, expected, 1e-5)
        expected.mul_(gamma)
        ops.rmsnorm_rows(x, gamma, x, 1e-5, round_before_weight=True)
        assert_close(x, expected, rtol=0, atol=0)

    def test_residual_norm_preserves_both_outputs(self):
        delta = self.randn(257, 2048, dtype=st.bfloat16, device='cuda')
        residual = self.randn(delta.shape, dtype=delta.dtype, device=delta.device)
        gamma = self.randn(2048, dtype=delta.dtype, device=delta.device)
        expected_residual = residual + delta
        expected_norm = st.empty_like(delta)
        ops.dsv4_rmsnorm(expected_residual, None, expected_norm, 1e-5)
        expected_norm.mul_(gamma)
        norm = st.empty_like(delta)
        ops.rmsnorm_residual(delta, residual, gamma, norm, 1e-5, round_before_weight=True)
        assert_close(residual, expected_residual, rtol=0, atol=0)
        assert_close(norm, expected_norm, rtol=0, atol=0)

    @unittest.skipUnless(ops.residual_io_available, "requires separate residual output")
    def test_residual_norm_strided_rows(self):
        rows, width = 17, 2048
        x = self.randn(rows, width, dtype=st.bfloat16, device='cuda')
        gamma = self.randn(width, dtype=x.dtype, device=x.device)
        src = self.randn(rows, 2 * width + 3, dtype=x.dtype, device=x.device)
        before = src.clone()
        dst = st.full((rows, 3 * width + 2), -99., dtype=x.dtype, device=x.device)
        tap = dst[:, 1:1 + width]
        residual = src[:, width:2 * width]
        norm = ops.rmsnorm_residual(x, residual, gamma, eps=1e-5, residual_out=tap,
                                    round_before_weight=True)
        expected = residual.contiguous()
        reference = ops.rmsnorm_residual(x, expected, gamma, eps=1e-5, round_before_weight=True)
        assert_close(norm, reference, rtol=0, atol=0)
        assert_close(tap, expected, rtol=0, atol=0)
        assert_close(src, before, rtol=0, atol=0)
        self.assertTrue((array(dst)[:, :1] == -99).all())
        self.assertTrue((array(dst)[:, width + 1:] == -99).all())
        for invalid in (tap[:, :-1], tap.T, tap[:1].expand(rows, width)):
            with self.assertRaises(ops.SnowLLMError):
                ops.rmsnorm_residual(x, residual, gamma, eps=1e-5, residual_out=invalid,
                                      round_before_weight=True)

    @unittest.skipUnless(hasattr(lib, 'snowllm_lfm2_qkv_project'), 'requires fused LFM projections')
    def test_qkv_mixed_dense_and_q8(self):
        from snowllm.models.projection import Linear
        from snowllm.ops.lfm2 import project_qkv

        arena = ops.Arena()
        arena.freeze(max(ops.gemm_bf16_a_ws_bytes(m, 2048) for m in (1, 32, 33)))
        ctx = SimpleNamespace(arena=arena)
        quantized = []
        for width in (2048, 512, 512):
            blocks = st.from_numpy(self.rng.integers(0, 256, (width*2048//32, 34), dtype=np.uint8)).cuda()
            blocks[:, :2] = st.tensor([0, 40], device='cuda', dtype=st.uint8)
            quantized.append(Linear.from_kquant(blocks.flatten(), 8, width, 2048))
        dense = Linear.from_bf16(self.randn(512, 2048, dtype=st.bfloat16, device='cuda'))
        for rows in (1, 32, 33):
            x = self.randn(rows, 2048, dtype=st.bfloat16, device='cuda')
            for weights in (quantized, [*quantized[:2], dense]):
                expected = [st.empty(rows, p.n, dtype=x.dtype, device=x.device) for p in weights]
                actual = [st.empty_like(y) for y in expected]
                for p, y in zip(weights, expected):
                    p(ctx, x, y)
                project_qkv(x, weights, actual, arena)
                for new, old in zip(actual, expected):
                    assert_close(new, old, rtol=0, atol=0)

        planned = ops.Arena()
        def walk(m):
            outputs = [planned.new(m, p.n) for p in quantized]
            project_qkv(x[:m], quantized, outputs, planned)
            return outputs, planned.new(m, 32, 64)
        for m in (33, 1):
            outputs, _ = planned.execute(('qkv',), m, lambda: walk(m))
            for proj, actual in zip(quantized, outputs):
                expected = st.empty_like(actual)
                proj(ctx, x[:m], expected)
                assert_close(actual, expected, rtol=0, atol=0)

    def test_conv_chunking_state_reset_checkpoints_and_graph(self):
        H = 2048
        x = self.randn(14, 3*H, device='cuda', dtype=st.bfloat16)*.2
        weight = self.randn(H, 3, device='cuda', dtype=st.bfloat16)*.2
        state = st.full((3, 2, H), float('nan'), device='cuda', dtype=st.bfloat16)
        ckpt = st.empty(6, 2, H, device='cuda', dtype=st.bfloat16)
        b = self.batch([7,7],[2,0],marks=[[1,3,7],[1,3,7]])
        out = st.empty(14,H,device='cuda',dtype=st.bfloat16)
        short_conv(x,weight,state,out,b,ckpt)
        for i,slot in enumerate([2,0]):
            B,C,X = x[i*7:(i+1)*7].chunk(3,dim=-1)
            bx = B*X
            ref = _causal_conv(np.pad(array(bx), ((2, 0), (0, 0))), weight, C)
            assert_close(out[i*7:(i+1)*7],ref,atol=.001,rtol=.016)
            assert_close(state[slot],bx[-2:],atol=0,rtol=0)
            for j,n in enumerate([1,3,7]):
                hist = np.pad(array(bx[:n]), ((max(0, 2-n), 0), (0, 0)))[-2:]
                assert_close(ckpt[i*3+j],hist,atol=0,rtol=0)
        chunk_state = st.empty_like(state)
        chunked=[]
        for lo,hi in [(0,1),(1,4),(4,7)]:
            inp=st.cat((x[lo:hi],x[7+lo:7+hi]))
            y=st.empty(2*(hi-lo),H,device='cuda',dtype=st.bfloat16)
            short_conv(inp,weight,chunk_state,y,self.batch([hi-lo]*2,[2,0],fresh=lo==0))
            chunked.append(y.view(2,hi-lo,H))
        assert_close(st.cat(chunked,1).reshape(14,H),out,atol=0,rtol=0)
        assert_close(array(chunk_state)[[2,0]], array(state)[[2,0]], atol=0, rtol=0)
        inp=x[:2].contiguous()
        y=st.empty(2,H,device='cuda',dtype=st.bfloat16)
        b=self.batch([1,1],[2,0],fresh=False)
        before=chunk_state.clone()
        short_conv(inp,weight,chunk_state,y,b)
        expected=y.clone()
        chunk_state.copy_(before)
        graph=st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            short_conv(inp,weight,chunk_state,y,b)
        chunk_state.copy_(before)
        graph.replay()
        assert_close(y,expected,atol=0,rtol=0)

    def test_speculative_convolution_keeps_only_the_accepted_prefix(self):
        from snowllm.ops.lfm2 import conv_advance
        H,T=2048,5
        x=self.randn(8,3*H,device='cuda',dtype=st.bfloat16)*.2
        w=self.randn(H,3,device='cuda',dtype=st.bfloat16)*.2
        initial=self.randn(3,2,H,device='cuda',dtype=st.bfloat16)*.2
        state=initial.clone()
        retained=st.empty(3,T+2,H,device='cuda',dtype=st.bfloat16)
        out=st.empty(8,H,device='cuda',dtype=st.bfloat16)
        b=self.batch([5,3],[2,0],fresh=False)
        b.roll_forward=True
        short_conv(x,w,state,out,b,retain=retained)
        assert_close(state,initial,atol=0,rtol=0)
        histories=[]
        for start,end,slot in [(0,5,2),(5,8,0)]:
            B,C,X=x[start:end].chunk(3,dim=-1)
            hist=st.cat((initial[slot],B*X))
            histories.append(hist)
            ref = _causal_conv(array(hist), w, C)
            assert_close(out[start:end],ref,atol=.001,rtol=.016)
            assert_close(retained[slot,:end-start+2],hist,atol=0,rtol=0)
        for kept in [(0,0),(1,1),(2,3),(5,2)]:
            conv_advance(retained,state,b.state_indices,i32(kept))
            for j,slot in enumerate([2,0]):
                assert_close(state[slot],histories[j][kept[j]:kept[j]+2],atol=0,rtol=0)
        state.copy_(initial)
        graph=st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            short_conv(x,w,state,out,b,retain=retained)
        graph.replay()
        assert_close(state,initial,atol=0,rtol=0)
        conv_advance(retained,state,b.state_indices,i32([1,3]))
        assert_close(state[2],histories[0][1:3],atol=0,rtol=0)
        assert_close(state[0],histories[1][3:5],atol=0,rtol=0)

    def test_split_half_rope_matches_bf16_operations(self):
        M,heads=7,32
        x=self.randn(M,heads,64,device='cuda',dtype=st.bfloat16)
        original=x.clone()
        angle=self.randn(M,32,device='cuda')
        cos=st.cat((angle.cos(),angle.cos()),-1)
        sin=st.cat((angle.sin(),angle.sin()),-1)
        rotated=st.cat((-original[...,32:],original[...,:32]),-1)
        ref=original*cos[:,None].to(st.bfloat16)+rotated*sin[:,None].to(st.bfloat16)
        rope(x,cos,sin)
        assert_close(x,ref,atol=0,rtol=0)


if __name__ == '__main__':
    unittest.main()
