# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from snowllm import tensor as st

from snowllm.engine.block_manager import TableMirror
from snowllm.engine.graphs import GraphBlockTable, GraphInputs
from snowllm.engine.host_io import HostArena, SchedulerInputs

import _tensor_reference as reference


TEST_TAGS = ('gpu', 'unit')


class GraphBlockTableTests(unittest.TestCase):
    def test_shared_rows_and_alternate_inputs(self):
        for mapped in (False, True):
            with self.subTest(mapped=mapped):
                provider = SchedulerInputs(2, 8) if mapped else TableMirror(2, 8)
                tables = provider.tables if mapped else provider
                messages = HostArena() if mapped else None
                target = (messages.tensor("table", [0]*16, st.int32).view(2, 8)
                          if mapped else st.zeros(2, 8, dtype=st.int32, device="cuda"))
                single, batch = (GraphInputs({"block_tables": target[:b]}, messages) for b in (1, 2))
                GraphBlockTable.bind([SimpleNamespace(inputs=i) for i in (single, batch)], provider.updates)
                self.assertIs(single.block_table, batch.block_table)
                graph = Mock()

                def replay(inputs, src):
                    inputs.replay(graph, {"block_tables": src})
                    reference.assert_close(target[:len(src), :src.size(1)], src)
                    if messages is not None:
                        messages.begin()

                a, b = [9, 3], [2]
                replay(single, tables([a]))
                with patch.object(st.Tensor, "copy_", autospec=True, side_effect=AssertionError):
                    single.replay(graph, {"block_tables": tables([a])})
                replay(batch, tables([a, b]))
                a.append(7)
                src = tables([a, b])
                sizes = []
                copy = st.Tensor.copy_
                def checked(dst, *args, **kwargs):
                    sizes.append(dst.numel())
                    return copy(dst, *args, **kwargs)
                with patch.object(st.Tensor, "copy_", checked):
                    batch.replay(graph, {"block_tables": src})
                self.assertEqual(sizes, [1])
                replay(batch, tables([b, a]))
                replay(single, st.full((1, 3), 13, device="cuda", dtype=st.int32))
                replay(batch, tables([b, a]))
                a.extend([1, 4])
                tables([b, a])
                a.append(8)
                src = tables([b, a])
                sizes.clear()
                with patch.object(st.Tensor, "copy_", checked):
                    batch.replay(graph, {"block_tables": src})
                self.assertEqual(sizes, [len(a)])
                reference.assert_close(target, src)
                replay(single, tables([[4, 5]]))
                if not mapped:
                    provider.dev[:, -1].fill_(6)
                    provider.forget()
                    replay(batch, tables([b, a]))

    def test_overlapping_offsets_do_not_cache_independently(self):
        base = st.zeros(3, 8, dtype=st.int32)
        inputs = [GraphInputs({"block_tables": base[:2]}), GraphInputs({"block_tables": base[1:]})]
        GraphBlockTable.bind([SimpleNamespace(inputs=i) for i in inputs], None)
        self.assertTrue(all(i.block_table is None for i in inputs))


if __name__ == "__main__":
    unittest.main()
