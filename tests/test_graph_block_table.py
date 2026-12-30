# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from snowllm import ops, tensor as st

from snowllm.engine.block_manager import TableMirror
from snowllm.engine.graphs import GraphBlockTable, GraphInputs
from snowllm.engine.host_io import HostArena, SchedulerInputs, copy_message

import _tensor_reference as reference


TEST_TAGS = ('gpu', 'unit')


class GraphBlockTableTests(unittest.TestCase):
    def test_only_identical_mapped_views_skip_input_copy(self):
        messages = HostArena()
        packed = messages.tensor('packed', [1, 2, 3, 4, 5, 6])
        inputs = GraphInputs({'input_ids': packed[:2]}, messages)
        graph = Mock()
        with patch("snowllm.engine.graphs.copy_message", wraps=copy_message) as copy:
            inputs.replay(graph, {'input_ids': packed[:2]})
            copy.assert_not_called()
            inputs.replay(graph, {'input_ids': packed[2:4]})
            copy.assert_called_once()
            self.assertEqual(packed[:2].tolist(), [3, 4])
            inputs.replay(graph, {'input_ids': packed[::4]})
            self.assertEqual(copy.call_count, 2)
            self.assertEqual(packed[:2].tolist(), [3, 5])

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

                operation = "snowllm.engine.graphs.copy_message" if mapped else "snowllm.ops.copy_tensor"
                copy = copy_message if mapped else ops.copy_tensor
                a, b = [9, 3], [2]
                replay(single, tables([a]))
                with patch(operation, side_effect=AssertionError):
                    single.replay(graph, {"block_tables": tables([a])})
                replay(batch, tables([a, b]))

                def check_update(rows, size):
                    sizes = []

                    def update(dst, src):
                        sizes.append(dst.numel())
                        copy(dst, src)

                    with (patch(operation, update),
                          patch.object(st.cuda, 'memcpy', side_effect=AssertionError('unexpected HIP copy'))):
                        source = tables(rows)
                        batch.replay(graph, {"block_tables": source})
                    self.assertEqual(sizes, [size])
                    reference.assert_close(target, source)

                a.append(7)
                check_update([a, b], 1)
                replay(batch, tables([b, a]))
                replay(single, st.full((1, 3), 13, device="cuda", dtype=st.int32))
                replay(batch, tables([b, a]))
                a.extend([1, 4])
                tables([b, a])
                a.append(8)
                check_update([b, a], len(a))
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
