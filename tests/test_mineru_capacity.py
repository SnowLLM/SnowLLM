# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

TEST_TAGS = ('gpu', 'unit', 'checkpoint', 'planner')


def main():
    import numpy as np
    from _tensor_reference import assert_close, normal_factory
    from snowllm import tensor as st

    from snowllm.mineru.graphs import GraphCache
    from snowllm.models.vision import VisionModel
    from snowllm.ops import image as op
    from snowllm.ops.allocation import active_arena

    randn = normal_factory(131)

    class Model(VisionModel):
        def __init__(self):
            self._native_eager = True

        def forward(self, x, out, *, arena=None, admit=True):
            def walk():
                a = op.activation(x, "relu")
                scratch = active_arena()
                with scratch.frame():
                    scratch.workspace(1024 if x.shape[-1] % 2 else 0).zero_()
                return op.copy(out, op.activation(a, "relu"))

            return self.execute_plan(
                ("capacity-test", tuple(x.shape)),
                x.shape[0],
                walk,
                arena=arena,
                admit=admit,
                family=("capacity-test",),
            )

    for dtype in (st.float32, st.float16):
        model = Model()
        shapes = ((8, 1200), (6, 613), (6, 618), (6, 630), (4, 1094))
        saved = []
        for shape in (*shapes, *reversed(shapes)):
            x = randn(*shape, dtype=dtype, device="cuda")
            out = st.empty_like(x)
            actual = model.forward(x, out)
            a = np.maximum(x.cpu().numpy(), 0)
            assert_close(actual, a, atol=0, rtol=0)
            for previous, snapshot in saved:
                assert_close(previous, snapshot, atol=0, rtol=0)
            saved.append((actual, actual.clone()))
        capacity = model._eager_arena
        assert capacity.probes == 1, capacity.probes
        assert capacity.rebuilds == 1, capacity.rebuilds
        assert capacity.scratch_bytes >= 1024
        for plan in capacity.capacities.values():
            assert not plan.overlaps(), plan.overlaps()[:3]
        print(
            "PASS: capacity reuse, non-monotone workspace, FP16/FP32 outputs",
            dtype,
            flush=True,
        )

    model = Model()
    model._native_graph_after = 3
    cache = GraphCache(lambda: 12 << 30)
    model._memory_admit = cache.admit
    x = randn(4, 65, device="cuda")
    for _ in range(5):
        x.copy_(randn(*x.shape, dtype=x.dtype, device=x.device))
        actual = cache.native(model.forward, (x,), st.empty_like(x))
        a = np.maximum(x.cpu().numpy(), 0)
        assert_close(actual, a, atol=0, rtol=0)
    assert cache.captures == 1 and cache.replays == 2, cache.status()
    assert cache.eager_forwards == 2, cache.status()
    cache.clear()
    assert not hasattr(model, "_eager_arena")
    print(
        "PASS: repeated shapes promote to graphs and refresh their inputs",
        flush=True,
    )

    model = Model()
    x = randn(4, 64, device="cuda")
    out = st.empty_like(x).fill_(float("nan"))
    with patch.object(
        model,
        "_memory_admit",
        side_effect=MemoryError("capacity denied"),
        create=True,
    ):
        try:
            model.forward(x, out)
        except MemoryError:
            pass
        else:
            raise AssertionError(
                "capacity allocation must respect the shared budget"
            )
    assert model._eager_arena.buf is None
    assert np.isnan(out.cpu().numpy()).all()
    print(
        "PASS: insufficient budget fails before allocation and GPU execution",
        flush=True,
    )

    import os
    from pathlib import Path

    root = Path(
        os.environ.get("SNOWLLM_MINERU_DIR", "~/models/MinerU-4.1-ONNX")
    ).expanduser()
    from snowllm.checkpoint import loader

    main_model = loader.load(
        root, mtp=False, kv=dict(ctx=2048, slots=1, util=0.9, chunk=128)
    )
    visual = main_model.visual
    cache = GraphCache(lambda: 12 << 30)
    visual._memory_admit = cache.admit
    for grid in (
        [[1, 16, 16]],
        [[1, 8, 64]],
        [[1, 8, 16], [1, 8, 16]],
        [[1, 78, 58]],
        [[1, 16, 16]],
    ):
        rows = sum(t * h * w for t, h, w in grid)
        pixels = (
            randn(
                rows, visual.geo.patch_in, dtype=st.bfloat16, device="cuda"
            )
            * 0.1
        )
        grid = st.tensor(grid, dtype=st.int64)
        visual._native_eager, visual._native_graph_cache = False, None
        expected = visual.forward(pixels, grid)
        visual._native_eager, visual._native_graph_cache = True, cache
        actual = visual.forward(pixels, grid)
        assert_close(actual, expected, atol=0, rtol=0)
    assert cache.captures == 0
    print(
        "PASS: capacity vision preserves ragged-image and long-image BF16 outputs",
        cache.status(),
        flush=True,
    )
    cache.clear()


if __name__ == "__main__":
    main()
