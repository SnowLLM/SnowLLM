# SPDX-License-Identifier: Apache-2.0
import sys

import numpy as np

import _harness
from snowllm import ops, tensor as st

TEST_TAGS = ('gpu', 'unit', 'numerical')


def main():
    rng = np.random.default_rng(1743)
    ck = _harness.Checks(65)
    for rows, vocab, offset in [(b, 248320, 0) for b in (1, 3, 5, 8, 9, 16, 17)] + [
            (1, 262144, 0), (9, 262144, 0), (3, 248320, 1), (3, 1027, 0),
            (3, 31, 0), (0, 248320, 0)]:
        values = rng.standard_normal(rows * vocab + offset, dtype=np.float32)
        host = st.from_numpy(values)
        reference = values[offset:].reshape(rows, vocab)
        storage = st.empty_like(host, device='cuda')
        logits = storage[offset:].view(rows, vocab)
        allocation = st.full((rows + 32,), -73, dtype=st.int64, device='cuda')
        output = allocation[:rows]
        for pattern in ('random', 'ties', 'nan', 'negative-inf'):
            if pattern == 'ties':
                reference.fill(-1)
                reference[:, [min(vocab - 1, 31), min(vocab - 1, 1024), vocab - 1]] = 5
            elif pattern == 'nan':
                reference.fill(float('nan'))
                if rows:
                    reference[0, vocab - 1] = 7
            elif pattern == 'negative-inf':
                reference.fill(float('-inf'))
            storage.copy_(host)
            expected = np.where(np.isnan(reference), -np.inf, reference).argmax(-1)
            for capture in (False, True):
                output.fill_(-73)
                if capture:
                    graph = st.cuda.CUDAGraph()
                    with st.cuda.graph(graph):
                        ops.argmax(logits, out=output)
                    graph.replay()
                else:
                    ops.argmax(logits, out=output)
                st.cuda.synchronize()
                label = f'{rows}x{vocab} offset={offset} {pattern} graph={capture}'
                ck.exact(label, output, expected)
                ck(f'{label} output bounds', np.all(allocation[rows:].cpu().numpy() == -73))
    return ck.done()


if __name__ == '__main__':
    sys.exit(main())
