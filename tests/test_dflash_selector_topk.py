# SPDX-License-Identifier: Apache-2.0
import sys

import numpy as np

from _tensor_reference import array, softmax
from test_dflash_sampling import Checks, geometry
from snowllm import ops, tensor as st

TEST_TAGS = ('gpu', 'unit', 'numerical')


def main():
    rng = np.random.default_rng(1743)
    ck = Checks(70)
    geo = geometry()
    ops.dflash.select(geo)
    for vocab in [67, 248320]:
        pred = st.zeros(vocab, 256, dtype=st.bfloat16, device='cuda')
        succ = st.zeros_like(pred)
        for rows in ([1, 3] if vocab == 67 else [1, 2, 3, 12, 16, 17]):
            hidden = st.zeros(rows, 256, dtype=st.bfloat16, device='cuda')
            logits = st.empty(rows, vocab, device='cuda')
            anchor = st.zeros(1, dtype=st.int64, device='cuda')
            temp = st.zeros(1, device='cuda')
            uniform = st.full((1, rows), .371, device='cuda')
            slots = st.tensor([1], dtype=st.int32, device='cuda')
            path_alloc = st.full((rows + 128,), -73, dtype=st.int64, device='cuda')
            path = path_alloc[:rows].view(1, rows)
            ids_alloc = st.full((3 * rows * 16 + 128,), -99, dtype=st.int64, device='cuda')
            ids = ids_alloc[:3 * rows * 16].view(3, rows, 16)
            q_alloc = st.full((3 * rows * 16 + 128,), -99., device='cuda')
            q = q_alloc[:3 * rows * 16].view(3, rows, 16)
            need = ops.dflash.select_scratch_bytes(rows)
            scratch = st.full((need + 256,), 123, dtype=st.uint8, device='cuda')

            def run():
                ops.dflash.select_path(hidden, logits, pred, succ, anchor, path, scratch[:need],
                    temperature=temp, uniform=uniform, slots=slots, candidate_ids=ids,
                    probabilities=q)

            for pattern in ['random', 'ties', 'nan-mix']:
                values = rng.standard_normal((rows, vocab), dtype=np.float32)
                if pattern == 'ties':
                    values.fill(0.)
                    values[:, ::2] = -0.
                elif pattern == 'nan-mix':
                    values[:, ::257] = np.nan
                logits.copy_(st.from_numpy(values))
                clean = np.nan_to_num(values, nan=-np.inf)
                expected_ids = np.argsort(-clean, axis=-1, kind='stable')[:, :16]
                expected_values = np.take_along_axis(clean, expected_ids, axis=1)
                for temperature in [0., .7]:
                    temp.fill_(temperature)
                    if temperature:
                        expected_q = softmax(expected_values / np.float32(temperature))
                    else:
                        expected_q = np.zeros((rows, 16), dtype=np.float32)
                        expected_q[:, 0] = 1.
                    picked = np.minimum((np.float32(.371) >= expected_q.cumsum(-1)).sum(-1), 15)
                    expected_path = expected_ids[np.arange(rows), picked][None]
                    run()
                    ck.exact(f'V={vocab} M={rows} {pattern} T={temperature}: candidate order', ids[1], expected_ids)
                    ck.close('selector probabilities preserve the top16 scores', q[1], expected_q, 1e-6)
                    ck.exact('selector path matches independent stable-sort reference', path, expected_path)
                    graph = st.cuda.CUDAGraph()
                    with st.cuda.graph(graph):
                        run()
                    graph.replay()
                    ck.exact('selector graph replay preserves the path', path, expected_path)
                    guards = ((scratch[need:], 123), (path_alloc[rows:], -73),
                              (ids_alloc[3*rows*16:], -99), (q_alloc[3*rows*16:], -99),
                              (ids[0], -99), (ids[2], -99), (q[0], -99), (q[2], -99))
                    ck('selector preserves workspace, output and unused-slot bounds',
                       all(np.all(array(buf) == mark) for buf, mark in guards))
                    del graph
        del pred, succ
    return ck.done()


if __name__ == '__main__':
    sys.exit(main())
