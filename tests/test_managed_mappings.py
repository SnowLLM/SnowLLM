# SPDX-License-Identifier: Apache-2.0
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from snowllm import _hip_memory, cli, ops
from snowllm.errors import CapacityError
from snowllm.ops import _common
from snowllm.serve.registry import ModelRegistry

TEST_TAGS = ('hip_shim', 'unit', 'planner')


class ManagedMappings(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.worker = object.__new__(ModelRegistry)
        self.worker.runtime_overhead = 0
        self.worker.scheduler = self.worker.process_config = None
        self.worker.records = {}
        args = cli.parser().parse_args(['fixture'])
        stack.enter_context(patch.object(cli, 'prepare', return_value=(None, args, 'fixture', None)))
        stack.enter_context(patch.multiple(_common, _mapped=[], _ranges=[], _host_pinned=0))
        stack.enter_context(patch('snowllm.capacity.check_host'))
        stack.enter_context(patch('snowllm._platform.release_device_cache'))
        stack.enter_context(patch('snowllm.device_alloc.trim'))
        stack.enter_context(patch.object(torch.cuda, 'get_rng_state'))
        self.restore = stack.enter_context(patch.object(torch.cuda, 'set_rng_state'))
        stack.enter_context(patch.object(torch.cuda, 'current_stream'))
        self.sync = stack.enter_context(patch.object(torch.cuda, 'synchronize'))
        self.unregister = stack.enter_context(patch.object(_hip_memory, 'unregister'))
        self.size = _common._host_buffer_size(32)

    def weight(self, base):
        with patch.object(_common, '_host_buffer', return_value=(Mock(), base, self.size)), \
             patch.object(_hip_memory, 'register', return_value=base), \
             patch.object(torch, 'as_tensor', side_effect=lambda *a, **kw: torch.empty(32, dtype=torch.uint8)), \
             _common.mapped_weights():
            return ops.empty_bytes(32)[1:]

    def build(self, load, start=lambda model: None, **kv):
        def prepared(*args, **kwargs):
            model, _ = cli._start_with_placement_retry(load, start, kv)
            budget = SimpleNamespace(retained_bytes=0, driver_bytes=0)
            engine = SimpleNamespace(runner=SimpleNamespace(budget=budget))
            return SimpleNamespace(model=model, engine=SimpleNamespace(engine=engine, memory={}))
        with patch.object(cli, 'build_prepared', prepared):
            return self.worker._build('fixture', [], None)

    def test_disposal_only_releases_the_unloaded_models_mappings(self):
        first = self.build(lambda: self.weight(65536))
        second = self.build(lambda: self.weight(196608))
        self.assertEqual(_common._host_pinned, 2 * self.size)
        self.worker._dispose(first)
        self.unregister.assert_called_once_with(65536)
        self.assertEqual(_common._host_pinned, self.size)
        self.worker._dispose(second)
        self.assertEqual(self.unregister.call_args_list, [call(65536), call(196608)])
        self.assertEqual((_common._host_pinned, _common._mapped, _common._ranges), (0, [], []))

    def test_terminal_failure_drops_traceback_before_unregistering(self):
        def fail(weight):
            raise CapacityError('shared budget exhausted')
        with self.assertRaisesRegex(CapacityError, 'shared budget'):
            self.build(lambda: self.weight(65536), fail)
        self.unregister.assert_called_once_with(65536)
        self.assertEqual(_common._host_pinned, 0)

    def test_retry_does_not_transfer_dead_mappings_to_the_new_model(self):
        bases = iter((65536, 196608))
        def load():
            base = next(bases)
            if base == 196608:
                self.unregister.assert_called_once_with(65536)
            return SimpleNamespace(weight=self.weight(base), base=base, _automatic_placement=True,
                                   _initial_host_bytes=0, device_map=SimpleNamespace(host_bytes=0))
        def start(model):
            if model.base == 65536:
                raise CapacityError('GPU', gpu_shortfall=16)
        with patch('snowllm.models.placement.host_budget', lambda model: 100):
            state = self.build(load, start, memory_auto=True, host_offload_allowed=True)
        self.worker._dispose(state)
        self.assertEqual(self.unregister.call_args_list, [call(65536), call(196608)])
        self.assertEqual(_common._host_pinned, 0)

    def test_launch_failure_skips_gpu_cleanup(self):
        def load():
            with _common.mapped_weights():
                self.weight(65536)
                raise RuntimeError('HIP error 719')
        with self.assertRaisesRegex(RuntimeError, 'HIP error 719'):
            self.build(load)
        self.unregister.assert_not_called()
        self.sync.assert_not_called()
        self.restore.assert_not_called()


if __name__ == '__main__':
    unittest.main()
