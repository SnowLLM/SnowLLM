# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

import _harness
from _tensor_reference import array, equal, randn
from snowllm import _capi, ops, tensor as st
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.models.projection import Linear
from snowllm.models.qwen4exp.weights import pack_hc_down, pack_hc_up

TEST_TAGS = ('gpu', 'unit', 'numerical')


FORMATS = ((21, 'IQ3_S', 256, 110), (50, 'Q5_0', 32, 22), (51, 'Q5_1', 32, 24),
           (20, 'IQ4_NL', 32, 18), (23, 'IQ4_XS', 256, 136), (8, 'Q8_0', 32, 34))


def blocks(name, n, k, rng):
    block, size, offset = {'IQ3_S': (256, 110, 0), 'Q5_0': (32, 22, 0),
                           'Q5_1': (32, 24, 0), 'IQ4_NL': (32, 18, 0),
                           'IQ4_XS': (256, 136, 0), 'Q8_0': (32, 34, 0)}[name]
    source_k = -(-k // block) * block
    raw = rng.integers(256, size=(n * source_k // block, size), dtype=np.uint8)
    scales = rng.uniform(-.003, .003, (len(raw), 1)).astype(np.float16)
    raw[:, offset:offset + 2] = scales.view(np.uint8)
    if name == 'Q5_1':
        raw[:, 2:4] = (-scales.astype(np.float32) * 16).astype(np.float16).view(np.uint8)
    return st.from_numpy(raw.ravel()).cuda()


def main():
    ck = _harness.Checks()
    from snowllm.checkpoint.gguf.source import find_gguf, models_in
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model = root / 'checkpoint.GGUF'
        for name in (model.name, 'mmproj-Test.GGUF', 'mtp-Test.GGUF', 'checkpoint.vision.GGUF',
                     'a.vision-00001-of-00002.GGUF', 'a.vision-00002-of-00002.GGUF',
                     'b.vision.gguf.part01-of-02', 'b.vision.gguf.part02-of-02'):
            (root / name).touch()
        ck('uppercase GGUF discovery excludes sidecars', models_in(root) == [model])
        ck('uppercase GGUF directory resolves the requested model', find_gguf(root) == model)
        (root / 'other.gguf').touch()
        try:
            find_gguf(root)
        except _capi.SnowLLMError:
            ambiguous = True
        else:
            ambiguous = False
        ck('mixed-case GGUF ambiguity is rejected', ambiguous)
    from snowllm.checkpoint.gguf import dflash
    from snowllm.checkpoint.gguf.source import find_dspark_gguf, find_mmproj, find_mtp_gguf
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        side = root / 'DSpark-Model.GgUf'
        side.touch()
        ck('mixed-case DSpark sidecar is found by directory', find_dspark_gguf(root) == side)
        dflash_path = root / 'Model-DFlash.GGUF'
        dflash_path.touch()
        ck('mixed-case DFlash directory excludes its DSpark sidecar', dflash.find_gguf(root) == dflash_path)
        vision = root / 'mmproj-model.GGUF'
        vision.touch()
        ck('uppercase vision tower is discovered', find_mmproj(root) == vision)
        quant = root / 'quant'
        quant.mkdir()
        parts = [quant / f'MTP-model-{i:05}-of-00002.GGUF' for i in (1, 2)]
        for p in parts:
            p.touch()
        ck('nested split MTP sidecar resolves to the first part', find_mtp_gguf(root) == parts[0])
    rng = np.random.default_rng(42)
    _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
    for fmt, name, block, size in FORMATS:
        for k in (320, 640, 1024):
            n = 384
            raw = blocks(name, n, k, rng)
            source_k = -(-k // block) * block
            ref = dequantize(raw, name, n*source_k, st.bfloat16).view(n, source_k)[:, :k]
            ref = array(ref).astype(np.float32)
            matrix = Linear.from_kquant(raw, fmt, n, k, dtype=st.float32)
            ck(f'{name}: logical/packed width {k}/{source_k}', (matrix.columns, matrix.k) == (k, source_k))
            if k % 256 == 0:
                quant, meta = matrix.weight_tensors()
                ck(f'{name}: packed bytes preserve GGUF size',
                   quant.numel() - 4 + meta.numel() == raw.numel())
            for m in (1, 17, 257):
                x = randn(m, k, generator=rng, dtype=st.bfloat16, device='cuda')
                out = matrix(None, x)
                ck.close(f'{name} M={m} K={k}', out, array(x).astype(np.float32) @ ref.T, .003)

    geo = SimpleNamespace(hc_count=4, hidden=2560, hc_dim=10240, hc_lowrank=320)
    gamma = st.ones(geo.hc_dim, dtype=st.bfloat16, device='cuda')
    injection = randn(4, geo.hc_dim, generator=rng, device='cuda') * .004
    for down_fmt, down_name, up_fmt, up_name in ((21, 'IQ3_S', 50, 'Q5_0'),
                                               (51, 'Q5_1', 20, 'IQ4_NL'),
                                               (23, 'IQ4_XS', 51, 'Q5_1'),
                                               (20, 'IQ4_NL', 8, 'Q8_0'),
                                               (8, 'Q8_0', 50, 'Q5_0')):
        dn_raw, up_raw = blocks(down_name, 384, 10240, rng), blocks(up_name, 10240, 320, rng)
        down = pack_hc_down(down_fmt, dn_raw, 384, 10240)
        up = pack_hc_up(up_raw, geo, up_fmt)
        dn = dequantize(dn_raw, down_name, 384*10240, st.bfloat16).view(384, 10240)
        uw = dequantize(up_raw, up_name, 10240*320, st.bfloat16).view(10240, 320)
        dense_down, dense_up = Linear.from_bf16(dn), pack_hc_up(uw, geo)
        for m in (1, 17, 257):
            x = randn(m, 4, 2560, generator=rng, dtype=st.bfloat16, device='cuda')
            lo, ref_lo = [st.empty(m, 384, dtype=st.bfloat16, device='cuda') for _ in range(2)]
            out, ref = [st.empty(m, 2560, dtype=st.bfloat16, device='cuda') for _ in range(2)]
            ws = ops.empty_bytes(ops.qwen4exp_hc_mix_ws_bytes(m, 4, 2560, 320))
            ops.inference_hc(x, gamma, down, up, lo, out, 320, 1e-6, ws, inject=injection)
            ops.inference_hc(x, gamma, dense_down, dense_up, ref_lo, ref, 320, 1e-6, ws)
            ck.close(f'HC {down_name}/{up_name} M={m}', out, ref, .006)
            ck.close(f'HC low rank M={m}', lo[:, :320], ref_lo[:, :320], .006)
            inputs = array(x).astype(np.float32)
            normed = inputs / np.sqrt(np.square(inputs).mean(-1, keepdims=True) + 1e-6)
            rounded = normed.astype(st.bfloat16).astype(np.float32)
            want = rounded.reshape(m, -1) @ array(injection).T
            ck.close(f'HC FP32 injection M={m}', lo[:, 320:324], want, .004)
            bf16_injection = injection.bfloat16()
            ops.inference_hc(x, gamma, down, up, lo, out, 320, 1e-6, ws,
                             inject=bf16_injection.float())
            fp32_lo, fp32_out = lo.clone(), out.clone()
            ops.inference_hc(x, gamma, down, up, lo, out, 320, 1e-6, ws,
                             inject=bf16_injection)
            ck(f'HC BF16 injection equals widened weights M={m}',
               equal(lo, fp32_lo) and equal(out, fp32_out))
    return ck.done()


if __name__ == '__main__':
    sys.exit(main())
