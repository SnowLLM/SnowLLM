# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

TEST_TAGS = ('gpu', 'unit', 'planner')


def main():
    from snowllm import tensor as st
    from snowllm._platform import DeviceMemory
    from snowllm.models.vision import VisionModel
    from snowllm.mineru.graphs import GraphCache
    from snowllm import snow

    class Large(VisionModel):
        def __init__(self, cache):
            self._cache = {}
            self._memory_admit = cache.admit

        def __call__(self):
            return self.execute_plan(
                ("oversized",),
                1,
                lambda: snow.full((5 << 30,), 0, device="cuda", dtype=st.uint8),
            )

    for limit, occupied in ((12, 8), (10, 7), (6, 2)):
        cache = GraphCache(lambda: limit << 30, enabled=False)
        memory = DeviceMemory(16 << 30, occupied << 30, 0, 16 << 30, occupied << 30)
        with patch("snowllm.mineru.graphs.device_memory_snapshot", return_value=memory):
            cache.admit((limit - occupied) << 30)
            before = st.cuda.memory_allocated()
            try:
                Large(cache)()
            except MemoryError:
                pass
            else:
                raise AssertionError(
                    "static plans must use the remaining shared budget"
                )
            assert st.cuda.memory_allocated() == before
    print(
        "PASS: Arena rejects an oversized forward before allocation, including eager mode",
        flush=True,
    )


if __name__ == "__main__":
    main()
