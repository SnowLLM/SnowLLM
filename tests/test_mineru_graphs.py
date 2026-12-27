# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

TEST_TAGS = ('gpu', 'unit')


def main():
    import numpy as np
    from _tensor_reference import assert_close, normal_factory
    from snowllm import tensor as st
    from snowllm._platform import DeviceMemory
    from snowllm.models.vision import VisionModel
    from snowllm.mineru.graphs import GraphCache
    from snowllm.ops.allocation import add_into, empty
    from snowllm.engine.graphs import GraphInputs
    from snowllm.ops import image as op

    class Model(VisionModel):
        def __init__(self, cache):
            self._cache = {}
            self._memory_admit = cache.admit

        def execute(self, x, position, out, *, arena=None, admit=True):
            def walk():
                value = op.activation(add_into(empty(x.shape, dtype=x.dtype, device=x.device), x, position), "relu")
                return op.copy(out, value)

            return self.execute_plan(
                ("native-test", tuple(x.shape), x.dtype),
                x.shape[0],
                walk,
                arena=arena,
                admit=admit,
            )

    randn = normal_factory(19)
    cache = GraphCache(lambda: 12 << 30)
    model = Model(cache)
    for dtype in (st.float32, st.float16):
        x = randn(2, 32, device="cuda", dtype=dtype)
        position = st.zeros(x.shape, device="cuda", dtype=dtype)
        previous = snapshot = None
        for index in range(4):
            x.copy_(randn(*x.shape, dtype=x.dtype, device=x.device))
            position.fill_(index)
            out = st.empty_like(x)
            actual = cache.native(model.execute, (x, position), out)
            expected = np.maximum(x.cpu().numpy() + index, 0)
            assert_close(
                actual,
                expected,
                atol=2e-6 if dtype == st.float32 else 0,
                rtol=1e-5 if dtype == st.float32 else 0,
            )
            if previous is not None:
                assert_close(previous, snapshot, atol=0, rtol=0)
            previous, snapshot = actual, actual.clone()
    assert cache.captures == 2 and cache.replays == 6, cache.status()
    print(
        "PASS: native Arena graphs refresh FP16, FP32 inputs; outputs stay independent",
        flush=True,
    )
    old_pool = cache.pools[model.execute]

    def memory():
        occupied = (8 << 30) if cache.cases else 0
        return DeviceMemory(16 << 30, occupied, 0, 16 << 30, occupied)

    cache.limit = lambda: 1 << 30
    with patch("snowllm.mineru.graphs.device_memory_snapshot", side_effect=memory):
        cache.admit(64 << 20)
    assert not cache.cases and not cache.pools
    cache.limit = lambda: 12 << 30
    cache.native(model.execute, (x, position), st.empty_like(x))
    assert cache.pools[model.execute] != old_pool
    cache.clear()
    print(
        "PASS: evicted graphs release their pool and can be captured again",
        flush=True,
    )
    refused = GraphCache(lambda: 12 << 30)
    denied_model = Model(refused)
    with patch.object(refused.budget, "room", return_value=False):
        result = refused.native(
            denied_model.execute, (x, position), st.empty_like(x)
        )
    assert_close(
        result, expected, atol=0, rtol=0
    )
    assert refused.fallbacks == 1 and not refused.cases
    print(
        "PASS: a graph that does not fit falls back to the same Arena plan",
        flush=True,
    )
    for dtype in (st.float32, st.float16):
        source = st.empty((1, 3, 19, 17), dtype=dtype, device="cuda").transpose(-1, -2)
        target = st.empty_like(source.transpose(2, 3)).transpose(2, 3)
        copied = st.empty_like(target)
        graph = st.cuda.CUDAGraph()
        with st.cuda.graph(graph):
            copied.copy_(target)
        inputs = GraphInputs({0: target}, batch_copies=False)
        for _ in range(3):
            source.copy_(randn(*source.shape, device=source.device, dtype=source.dtype))
            source[..., 0, :5] = st.tensor(
                [0.0, -0.0, float("inf"), -float("inf"), float("nan")],
                dtype=dtype, device="cuda",
            )
            inputs.replay(graph, {0: source})
            bits = st.int16 if dtype == st.float16 else st.int32
            assert_close(copied.view(bits), source.view(bits), atol=0, rtol=0)
    print("PASS: direct graph input copies preserve strided image data and floating-point bits", flush=True)


if __name__ == "__main__":
    main()
