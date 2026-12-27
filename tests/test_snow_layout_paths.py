# SPDX-License-Identifier: Apache-2.0
import random
import unittest
from unittest.mock import patch

from snowllm.snow import layout

TEST_TAGS = ("cpu", "unit", "planner")


def capacity(result, after, alignment):
    _, high, tail, *_ = result
    return max(high, -(-tail // alignment) * alignment + after)


class LayoutPathTests(unittest.TestCase):
    def test_competing_placement_orders(self):
        # Using one heuristic for both paths requires 21 blocks instead of 15.
        spans = [(6, 3, 7), (7, 8, 8), (6, 7, 10), (10, 15, 17), (7, 19, 20), (5, 15, 19)]
        records = sorted((t, i, n * 512, 512) for i, (n, lo, hi) in enumerate(spans) for t in {lo, hi})
        for backend in (None, layout._backend()):
            with self.subTest(backend=backend), patch.object(layout, "_backend", return_value=backend):
                result = layout.place(records, stops=[0, 3, 3, 6, 6], retained={2}, after=9*512, alignment=512)
                self.assertEqual(capacity(result, 9*512, 512), 15*512)
                self.assertEqual(set(result[0]), set(range(6)))
                self.assertEqual(result[2], 6*512)

    @unittest.skipUnless(layout._backend(), "MiniMalloc is optional")
    def test_joint_bound_excludes_post_stage_buffers_from_offsets_and_height(self):
        records = [(1, 4, 1088, 512), (1, 5, 11, 512), (2, 6, 513, 512), (2, 7, 1, 512), (3, 6, 513, 512),
                   (3, 7, 1, 512), (4, 9, 0, 512)]
        with patch.object(layout, "_place", side_effect=AssertionError("unexpected fallback")):
            offsets, high, tail, solver, _ = layout.place(
                records, stops=(6, 8, 10), retained={5, 6, 7}, after=73, alignment=512)
        self.assertEqual(solver, "minimalloc")
        self.assertEqual(set(offsets), {4, 5, 6, 7, 9})
        self.assertEqual(offsets[9], 0)
        self.assertEqual(high, max(offsets[i] + n for _, i, n, _ in records))
        self.assertEqual(tail, max(offsets[i] + n for _, i, n, _ in records if i in {5, 6, 7}))
        self.assertEqual((tail + 511) // 512, 3)

    def test_capacity_never_exceeds_separate_paths(self):
        rng = random.Random(168)
        for _ in range(30):
            paths, stops, retained = [], [], set()
            tid = 0
            for tick in (0, 16, 32):
                path = []
                for _ in range(rng.randrange(8)):
                    start = tick + rng.randrange(8)
                    end = rng.randint(start, tick + 8)
                    if end == tick + 8:
                        retained.add(tid)
                    size, align = rng.randrange(25), 1 << rng.randrange(4)
                    path.extend((t, tid, size, align) for t in {start, end})
                    tid += 1
                stops.append(tid)
                paths.append(sorted(path))
            after, alignment = rng.randrange(25), 1 << rng.randrange(4)
            options = dict(retained=retained, after=after, alignment=alignment)
            records = sum(paths, [])
            spans = layout.lifetimes(records)
            for backend in (None, layout._backend()):
                with patch.object(layout, "_backend", return_value=backend):
                    old = max(capacity(layout.place(path, **options), after, alignment) for path in paths)
                    result = layout.place(records, stops=stops, **options)
                    self.assertLessEqual(capacity(result, after, alignment), old)
                    offsets, high, tail, *_ = result
                    self.assertEqual(set(offsets), set(spans))
                    self.assertEqual(tail, max((offsets[i] + spans[i][2] for i in retained), default=0))
                    for i, (a, b, n, align) in spans.items():
                        self.assertEqual(offsets[i] % align, 0)
                        self.assertLessEqual(offsets[i] + n, high)
                        for j, (c, d, m, _) in spans.items():
                            if i < j and n and m and a <= d and c <= b:
                                self.assertTrue(offsets[i] + n <= offsets[j] or offsets[j] + m <= offsets[i])

    def test_path_boundaries(self):
        self.assertEqual(layout.place([], stops=[0, 0], after=32)[:3], ({}, 0, 0))
        records = [(0, 0, 3, 1), (1, 0, 3, 1), (1, 1, 2, 1)]
        for stops in ([1], [1, 2], [2, 1], [-1, 2], [1.5, 2]):
            with self.subTest(stops=stops), self.assertRaises(layout.PlanError):
                layout.place(records, stops=stops)
