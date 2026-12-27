# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import _harness
from _tensor_reference import array, equal, normal_factory
from snowllm import _capi, ops, tensor as st
from snowllm.ops.disk_moe import OffloadMoE
from snowllm.engine.forward_context import ForwardContext, Qwen4ExpContext
from snowllm.models.embedding import VocabEmbedding
from snowllm.models.moe import FusedMoE
from snowllm.models.norm import RMSNorm
from snowllm.models.qwen3_5.layers import GatedDeltaNet, QKVProj
from snowllm.models.qwen3_5.model import Qwen3_5DecoderLayer, Qwen3_5Model
from snowllm.models.qwen4exp.model import Qwen4ExpModel

TEST_TAGS = ('gpu', 'unit', 'numerical')


class TapContext(Qwen4ExpContext):
    def open(self):
        ForwardContext.open(self)


def check_qwen35_taps(ck):
    width = _capi.build_geometry().hidden
    signs = np.random.default_rng(132).choice([-1, 1], (8, width)).astype(st.bfloat16)
    norm = RMSNorm(st.ones(width, device='cuda', dtype=st.bfloat16))

    def attention(ctx, x, *, out, rope, norm):
        residual, gamma, eps, dst = norm
        if residual is None:
            return ops.rmsnorm(x, gamma, out=out, eps=eps)
        return ops.rmsnorm_residual(x, residual, gamma, out=out, eps=eps, residual_out=dst)

    def moe_norm(x, residual, gamma, eps, hidden, router, gate, down, shared_gate, shared_down,
                 out, *args, residual_out=None, **kwargs):
        return ops.rmsnorm_residual(x, residual, gamma, out=out, eps=eps, residual_out=residual_out)

    class Disk:
        forward_norm = OffloadMoE.forward_norm

        def workspace_bytes(self, rows):
            return 0

        def forward(self, x, *args, out, **kwargs):
            return ops.rmsnorm(x, norm.gamma, out=out, eps=1e-6)

    resident = FusedMoE(norm.gamma, norm.gamma, norm.gamma)
    disk = FusedMoE(norm.gamma, norm.gamma, norm.gamma)
    disk.backend = Disk()
    layers = [Qwen3_5DecoderLayer(attention, mlp, norm, norm, True)
              for mlp in (norm, resident, disk, norm, norm)]
    model = Qwen3_5Model(layers, VocabEmbedding(st.from_numpy(signs).cuda()), norm,
                         st.ones(32, device='cuda'), 1e-6)
    slots = {0: 2, 1: 0, 2: 3, 4: 1}
    for rows in (1, 17):
        arena = ops.Arena()
        ids = np.arange(rows, dtype=np.int64) % len(signs)
        batch = SimpleNamespace(input_ids=st.from_numpy(ids).cuda(), is_prefill=rows > 1,
                                positions=st.zeros(3, rows, device='cuda', dtype=st.int64),
                                embeds=None)
        taps = st.full((rows, len(slots) * width + 2), -123., dtype=st.bfloat16, device='cuda')
        ctx = ForwardContext(batch, rows, model.eps, ops.Path.PREFILL if rows > 1 else ops.Path.DECODE,
                             arena, ('qwen35-tap', rows), taps=taps[:, 1:-1], tap_at=slots)
        out = st.empty(rows, width, device='cuda', dtype=st.bfloat16) if rows > 1 else None

        def run():
            with patch('snowllm.models.moe.inference_moe_norm', moe_norm), \
                    patch.object(ops, 'inference_moe_norm_available', True), \
                    patch.object(ops, 'copy_rows', wraps=ops.copy_rows) as copy:
                result = model(ctx, out=out)
                if ops.residual_io_available:
                    copy.assert_not_called()
                return result

        expected = array(taps).copy()
        ck(f'Qwen3.5 {rows} rows: planning preserves tap storage',
           arena.plan(ctx.plan_key, rows, run) and equal(taps, expected))
        arena.freeze(arena.planner.high)
        arena.planner.buf = arena.buf
        # Every attention and MLP contributes the original signed unit vector.
        for i, j in slots.items():
            expected[:, 1 + j * width:1 + (j + 1) * width] = (3 + 2 * i) * signs[ids].astype(np.float32)
        result = run()
        ck(f'Qwen3.5 {rows} rows: activations stay local',
           {'x', 'residual', 'blk', 'cos', 'sin'}.isdisjoint(vars(ctx)))
        ck(f'Qwen3.5 {rows} rows: supplied output is reused', out is None or result is out)
        ck(f'Qwen3.5 {rows} rows: consecutive taps, final residual and normalized output',
           equal(taps, expected) and equal(result, signs[ids]))
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            run()
        taps.fill_(-123.)
        graph.replay()
        ck(f'Qwen3.5 {rows} rows: graph preserves tap slots and padding', equal(taps, expected))
        del graph
        arena.release()


def check_qwen35_projection_taps(ck):
    g = ops.geo()
    normal = normal_factory(229)

    def bf16(*shape):
        return normal(*shape, dtype=st.bfloat16, device='cuda') * .0625

    qkv = QKVProj(ops.qkv_proj_shuffle_w(bf16(g.qkv_proj_n, g.hidden)))
    linear = GatedDeltaNet(ops.LinearAttnWeights(
        ops.linear_in_proj_shuffle_w(bf16(g.lin_in_proj_n_pad, g.hidden)),
        bf16(g.lin_conv_dim, g.lin_conv_k), st.zeros(g.lin_num_v_heads, device='cuda'),
        st.zeros(g.lin_num_v_heads, device='cuda'), bf16(g.lin_head_v),
        ops.linear_out_proj_shuffle_w(bf16(g.hidden, g.lin_value_dim))))
    gamma = bf16(g.hidden)
    slot = st.zeros(1, device='cuda', dtype=st.int32)
    for rows, path in ((1, ops.Path.DECODE), (17, ops.Path.PREFILL)):
        batch = SimpleNamespace(cu_seqlens=st.tensor([0, rows], device='cuda', dtype=st.int32),
                                state_indices=slot, linear_start=None, roll_forward=False, ckpt_n=0,
                                batch_size=1, has_state=slot, num_accepted=None)
        ctx = SimpleNamespace(batch=batch, arena=None, path=path)
        x, initial = bf16(rows, g.hidden), bf16(rows, g.hidden)
        for layer in (qkv, linear):
            def run(residual, dst):
                norm = residual, gamma, 1e-6, dst
                if layer is qkv:
                    return (qkv(ctx, x, norm=norm),)
                linear.state = (st.zeros(1, g.lin_conv_state, g.lin_conv_dim, device='cuda', dtype=st.bfloat16),
                                st.zeros(1, g.lin_num_v_heads, g.lin_head_k, g.lin_head_v, device='cuda'))
                return linear(ctx, x, rope=(), norm=norm), *linear.state

            reference, source = initial.clone(), initial.clone()
            expected = run(reference, None)
            taps = st.full((rows, 3 * g.hidden), -123., dtype=st.bfloat16, device='cuda')
            actual = run(source, taps[:, g.hidden:2 * g.hidden])
            values = array(taps)
            ck(f'Qwen3.5 {rows} rows: {type(layer).__name__} direct tap matches in-place path',
               all(equal(a, b) for a, b in zip(actual, expected)) and equal(source, initial)
               and equal(values[:, g.hidden:2 * g.hidden], reference)
               and np.all(values[:, :g.hidden] == -123.) and np.all(values[:, 2 * g.hidden:] == -123.))


def check_qwen35_moe_taps(ck):
    g = ops.geo()
    rng = np.random.default_rng(4)
    normal = normal_factory(23)

    def bf16(*shape):
        return normal(*shape, dtype=st.bfloat16, device='cuda') * .0625

    def packed(fmt, count):
        block, size = {4: (256, 144), 5: (256, 176), 8: (32, 34)}[fmt]
        data = rng.integers(256, size=(count * g.moe_inter * g.hidden // block, size), dtype=np.uint8)
        # Set finite GGUF block scales while varying the quantized values.
        if fmt == 8:
            data[:, :2] = (0, 12)
        else:
            data[:, :4] = (0, 2, 0, 12)
        return st.from_numpy(data.ravel()).cuda()

    def gate(fmt, count):
        raw = packed(fmt, count)
        return ops.moe_kquant_shuffle_gate_up(raw, raw, fmt, count)

    n = g.moe_num_experts
    layer = FusedMoE(ops.moe_shuffle_router(bf16(n + 1, g.hidden)),
                     gate(4, n), ops.moe_kquant_shuffle_down(packed(5, n), 5, n),
                     shared_gate_up_w=gate(8, 1), shared_down_w=ops.moe_kquant_shuffle_down(packed(8, 1), 8, 1))
    gamma = bf16(g.hidden)
    for rows in (1, 769):
        ctx = SimpleNamespace(M=rows, arena=ops.Arena(), eps=1e-6)
        taps = bf16(rows, 3 * g.hidden)
        initial = taps.clone()
        tap = taps[:, g.hidden:2 * g.hidden]
        reference = tap.contiguous().clone()
        x = bf16(rows, g.hidden)
        expected, out = x.clone(), x.clone()
        hidden, dst = st.empty_like(x), st.empty_like(x)
        layer(ctx, expected, out=expected, norm=(reference, gamma, hidden))
        layer(ctx, out, out=out, norm=(tap, gamma, hidden), residual_out=dst)
        ck(f'Qwen3.5 {rows} rows: MoE reads strided taps without changing them',
           equal(out, expected) and equal(dst, reference) and equal(taps, initial))


def main():
    ck = _harness.Checks()
    check_qwen35_taps(ck)
    if ops.residual_io_available:
        check_qwen35_projection_taps(ck)
        check_qwen35_moe_taps(ck)
    rng = np.random.default_rng(8)
    hidden, hc, capacity = 32, 4, 37
    geo = SimpleNamespace(hidden=hidden, hc_count=hc)
    values = [st.from_numpy(rng.integers(-128, 128, (capacity, hc, hidden)).astype(st.bfloat16)).cuda()
              for _ in range(3)]
    seen = []

    def layer(source):
        def run(ctx, streams, rope, mixed, lo, prepared, *, xn, norm_out):
            seen.append(streams.device.type)
            ops.copy_rows(streams.view(ctx.M, hc * hidden),
                          source[:ctx.M].view(ctx.M, hc * hidden))
            return streams, False, None
        return run

    model = SimpleNamespace(geo=geo, layers=[layer(v) for v in values],hc_columns=4,
        embed_tokens=lambda ids: arena.new(ids.numel(), hidden).zero_(),
        head_fold=lambda ctx, streams, xn: streams[:, 0, :],
        inv_freq=st.ones(32, dtype=st.float32, device='cuda'))

    for rows, prefill in ((1, False), (17, True), (33, True)):
        arena = ops.Arena()
        storage = st.full((capacity, 2 * hidden + 2), -123.,
                             dtype=st.bfloat16, device='cuda')
        taps = storage[:rows, 1:-1]
        batch = SimpleNamespace(input_ids=st.zeros(rows, dtype=st.int64, device='cuda'),
            positions=st.zeros(3, rows, dtype=st.int64, device='cuda'),
            embeds=None, last_row=None, is_prefill=prefill)
        ctx = TapContext(batch=batch, M=rows, eps=1e-6, geo=geo, arena=arena,
            plan_key=('tap', rows), path=ops.Path.PREFILL if prefill else ops.Path.DECODE,
            tap_at={0: 1, 2: 0}, taps=taps)
        out = st.empty(rows, hc, hidden, device='cuda', dtype=st.bfloat16) if rows == 17 else None
        forward = lambda: Qwen4ExpModel.forward(model, ctx, out=out)
        seen.clear()
        before = storage.clone()
        ck(f'{rows} rows: activation planning accepts real tap buffers',
           arena.plan(ctx.plan_key, rows, forward) and seen == ['meta' if out is None else 'cuda'] * 3)
        ck(f'{rows} rows: planning preserves tap contents and device',
           equal(storage, before) and ctx.taps is taps and taps.is_cuda)
        arena.freeze(arena.planner.high)
        arena.planner.buf = arena.buf
        expected = array(before).copy()
        for i, j in ctx.tap_at.items():
            source = array(values[i])[:rows].astype(np.float32)
            expected[:rows, 1 + j * hidden:1 + (j + 1) * hidden] = source.mean(axis=1)
        seen.clear()
        head, streams = forward()
        ck(f'{rows} rows: Qwen4 activations stay local',
           {'x', 'residual', 'blk', 'cos', 'sin', 'hc_xn', 'xn_live', 'stream_buf'}.isdisjoint(vars(ctx)))
        ck(f'{rows} rows: Qwen4 returns all residual streams and the head projection',
           (out is None or streams is out) and equal(streams, values[-1][:rows])
           and equal(head, values[-1][:rows, 0]))
        ck(f'{rows} rows: eager taps match means at the requested layer slots',
           seen == ['cuda'] * 3 and equal(storage, expected))
        storage.fill_(-123.)
        st.cuda.synchronize()
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            forward()
        storage.fill_(-123.)
        graph.replay()
        ck(f'{rows} rows: graph replay writes strided taps without touching padding',
           equal(storage, expected))
        del graph
        arena.release()
    return ck.done()


if __name__ == '__main__':
    sys.exit(main())
