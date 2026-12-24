# SPDX-License-Identifier: Apache-2.0
import ctypes
import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import _harness
from snowllm import _hip_memory, ops
from snowllm.engine import host_io
from snowllm.ops import _common

TEST_TAGS = ('gpu', 'unit')


class MappingTests(unittest.TestCase):
    def test_weight_buffer_tracks_the_gpu_range_and_cpu_owner(self):
        owner, base, mapped, size = Mock(), 0x123401000, 0x987650000, 131072
        skip = -base % _common.HOST_ALIGN
        tensor = SimpleNamespace(data_ptr=lambda: mapped + skip)
        def wrap(source, **kwargs):
            self.assertEqual(source.__cuda_array_interface__['data'][0], mapped + skip)
            return tensor
        with patch.object(_common, '_host_buffer', return_value=(owner, base, size)), \
             patch.object(_hip_memory, 'register', return_value=mapped) as register, \
             patch.object(torch, 'as_tensor', side_effect=wrap), \
             patch.object(_common, '_mapped', []), patch.object(_common, '_ranges', []):
            self.assertIs(_common._register(32), tensor)
            register.assert_called_once_with(base, size)
            self.assertEqual(_common._mapped, [(owner, base)])
            self.assertEqual(_common._ranges, [(mapped + skip, mapped + skip + 32)])
            self.assertTrue(ops.host_mapped(tensor))
            self.assertFalse(ops.host_mapped(SimpleNamespace(data_ptr=lambda: base + skip)))
        owner.close.assert_not_called()

    def test_failed_tensor_creation_releases_the_cpu_registration(self):
        owner, base, mapped = Mock(), 0x123400000, 0x987600000
        with patch.object(_common, '_host_buffer', return_value=(owner, base, 131072)), \
             patch.object(_hip_memory, 'register', return_value=mapped), \
             patch.object(_hip_memory, 'unregister') as unregister, \
             patch.object(torch, 'as_tensor', side_effect=RuntimeError('tensor failed')):
            with self.assertRaisesRegex(RuntimeError, 'tensor failed'):
                _common._register(32)
        unregister.assert_called_once_with(base)
        owner.close.assert_called_once()

    def test_failed_registration_releases_the_cpu_buffer(self):
        owner = Mock()
        with patch.object(_common, '_host_buffer', return_value=(owner, 65536, 131072)), \
             patch.object(_hip_memory, 'register', side_effect=ops.SnowLLMError('register failed')):
            with self.assertRaisesRegex(ops.SnowLLMError, 'register failed'):
                _common._register(32)
        owner.close.assert_called_once()

    def test_discarded_load_releases_only_dead_owned_mappings(self):
        start = ops.host_pinned_bytes()
        size = _common._host_buffer_size(4096)
        with ops.host_memory(), _common.capture_host_mappings() as first:
            weight = ops.empty_bytes(4096)
            view = weight[1:]
        with ops.host_memory(), _common.capture_host_mappings() as second:
            dropped = ops.empty_bytes(4096)
        del weight, dropped
        _common.release_unused_host_mappings(first)
        self.assertTrue(ops.host_mapped(view))
        self.assertEqual(ops.host_pinned_bytes(), start + 2 * size)
        _common.release_unused_host_mappings(second)
        self.assertEqual(ops.host_pinned_bytes(), start + size)
        del view
        _common.release_unused_host_mappings(first)
        self.assertEqual(ops.host_pinned_bytes(), start)

    @torch.inference_mode()
    def test_trunk_relocation_excludes_mtp_allocations(self):
        from snowllm.models import placement
        from snowllm.models.qwen3_5 import qwen3_5_weights as qwen

        geo = SimpleNamespace(num_layers=1, is_moe=False)
        reader = SimpleNamespace(read=lambda name: torch.ones(4))
        def attention(*args):
            module = torch.nn.Module()
            module.w = ops.empty_bytes(128)
            return module
        with patch.object(qwen, 'load_full_attn', attention), \
             patch.object(qwen, 'load_mlp_kquant', return_value=torch.nn.Module()), \
             placement.capture_allocations() as refs:
            main = qwen.load_decoder_layer(reader, 'main.', None, geo, True, False, 0)
            mtp = qwen.load_decoder_layer(reader, 'mtp.', None, geo, True, False, 'mtp')
        mapping = placement.parse('dense:1', {'dense': 128}, per_layer={'dense': {0: 128}})
        placement.apply_device_map([main, mtp], refs, mapping)
        self.assertTrue(ops.host_mapped(main.attn.w))
        self.assertFalse(ops.host_mapped(mtp.attn.w))

    @torch.inference_mode()
    def test_host_placement_releases_packing_scratch_and_keeps_retry_ownership(self):
        from snowllm.models import placement

        start = ops.host_pinned_bytes()
        mapping = placement.DeviceMap(frozenset(('dense',)), {})
        with _common.capture_host_mappings() as retry:
            with placement.place(mapping, 'dense', 0):
                scratch = ops.zero_bytes(256)
                view = ops.empty_bytes(128)[16:]
                view.copy_(scratch[:len(view)])
                del scratch
                tail = ops.empty_bytes(64)
                self.assertEqual(ops.host_pinned_bytes(),
                                 start + _common._host_buffer_size(128) + _common._host_buffer_size(64))
                del tail
            self.assertEqual(ops.host_pinned_bytes(), start + _common._host_buffer_size(128))
            self.assertTrue(ops.host_mapped(view))
            self.assertEqual(view.count_nonzero().item(), 0)
        del view
        _common.release_unused_host_mappings(retry)
        self.assertEqual(ops.host_pinned_bytes(), start)

    def test_scheduler_slice_offset_is_relative_to_the_gpu_storage(self):
        host = torch.arange(16, dtype=torch.float32)
        base = 0x987600000
        view = SimpleNamespace(is_cuda=True, dtype=host.dtype,
            untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: base),
            data_ptr=lambda: base + 8, element_size=lambda: 4,
            shape=(2, 3), stride=lambda: (4, 1), numel=lambda: 6)
        with patch.object(host_io, '_mapped_hosts', {base: weakref.ref(host)}):
            actual = host_io.host_view(view)
        torch.testing.assert_close(actual, torch.tensor([[2., 3., 4.], [6., 7., 8.]]))

    def test_dlpack_gpu_view_uses_the_queried_alias(self):
        host = torch.empty(16, dtype=torch.int64, pin_memory=True)
        mapped = 0x987600000
        expected = object()
        def consume(capsule):
            tensor = host_io._DLTensorPrefix.from_address(host_io._capsule_pointer(capsule, b'dltensor'))
            self.assertEqual(tensor.data, mapped)
            self.assertEqual(tensor.device_type, 10 if torch.version.hip else 2)
            return expected
        with patch.object(host_io, 'device_pointer', return_value=mapped) as query, \
             patch.object(torch, 'from_dlpack', side_effect=consume):
            self.assertIs(host_io._mapped_view(host), expected)
        query.assert_called_once_with(host.data_ptr())

    def test_registered_host_memory_accepts_gpu_writes_and_views(self):
        with ops.host_memory():
            tensor = ops.empty_bytes(65536)
        owner, base = _common._mapped[-1]
        skip = -base % _common.HOST_ALIGN
        self.assertEqual(tensor.data_ptr(), _hip_memory.device_pointer(base) + skip)
        self.assertTrue(ops.host_mapped(tensor[16:]))
        tensor.fill_(0x5a)
        torch.cuda.synchronize()
        self.assertEqual(ctypes.string_at(base + skip, tensor.numel()), b'\x5a' * tensor.numel())

    @torch.inference_mode()
    def test_relocate_shaped_weight_and_strided_view(self):
        from snowllm.models import placement

        expected = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
        with placement.capture_allocations() as allocations, placement.place(None, "experts.down", 0):
            weight = ops.empty_shaped(expected.shape, expected.dtype)
            weight.copy_(expected)
            model = {"weight": weight, "slice": weight[1::2, 2:]}
        mapping = placement.DeviceMap(frozenset(("experts.down",)), {})
        placement.apply_device_map(model, allocations, mapping)
        self.assertTrue(ops.host_mapped(model["weight"]))
        self.assertEqual(model["slice"].untyped_storage().data_ptr(), model["weight"].data_ptr())
        torch.testing.assert_close(model["weight"].cpu(), expected)
        torch.testing.assert_close(model["slice"].cpu(), expected[1::2, 2:])

    @torch.inference_mode()
    def test_dense_relocation_refreshes_cached_kernel_arguments(self):
        from snowllm.models import placement

        with placement.capture_allocations() as allocations, placement.place(None, 'dense', 0):
            gamma = ops.empty_shaped((16,), torch.bfloat16)
            scale = ops.empty_shaped((4,), torch.float32)
            inject = ops.empty_shaped((4, 16), torch.bfloat16)
            q = ops.KQuantProjWeight(ops.empty_bytes(128), ops.empty_bytes(16), 8)
            hc = ops.HcMixWeights(gamma, q.quant, q.meta, gamma, None, 8, 16, 12, 1e-6, 0, inject)
            linear = ops.LinearAttnWeights(None, gamma, scale, scale, gamma, None,
                                          in_proj_ba=gamma, out_proj_kq=q, in_proj_qkv_kq=q,
                                          in_proj_z_kq=q, out_proj_v_stored_order=True)
        model = dict(hc=hc, linear=linear, q=q, gamma=gamma, scale=scale, inject=inject)
        mapping = placement.DeviceMap(frozenset(('dense',)), {})
        placement.apply_device_map(model, allocations, mapping)
        tensors = (model['gamma'], model['scale'], model['inject'], q.quant, q.meta)
        self.assertTrue(all(ops.host_mapped(t) for t in tensors))
        g, s, i, a, m = (t.data_ptr() for t in tensors)
        self.assertEqual(hc.args, [g, a, m, g, 0, 8, 0, i, 1, 16, 12, 1e-6])
        self.assertEqual(linear.args, [0, g, s, s, g, 0, 0, 0, g, 0, 0, 0, a, m,
                                       0, 8, a, m, 8, a, m, 8, 1])

    @torch.inference_mode()
    def test_cached_experts_follow_moved_shared_weights(self):
        from snowllm.models import placement
        from snowllm.ops import expert_cache

        def weight(*args):
            return ops.KQuantExpertWeight(ops.empty_bytes(128), ops.empty_bytes(16), 8)
        store = SimpleNamespace(rows=1, mode='all', host_ids=None, host_map=None, capacity=1, experts=2,
                                spill=None, specs=[(None, None, None)])
        with patch.object(expert_cache, 'allocate_weight', weight):
            cache = expert_cache.CachedExperts(store, 0)
        with placement.capture_allocations() as refs, placement.place(None, 'shared.down', 0):
            shared = weight()
        other, buf = weight(), ops.empty_bytes(16).view(1, 16)
        seen = []
        def execute(weights, *args):
            seen.append(tuple(weights[3].data)[:2])
            return 0
        lib = SimpleNamespace(snowllm_moe_cache_route=lambda *args: 0,
                              snowllm_moe_cache_execute=execute,
                              snowllm_moe_cache_workspace_bytes=lambda rows: 0)
        with patch.object(expert_cache, 'tracing', return_value=True), patch.object(expert_cache, 'lib', lib):
            cache.forward(buf, buf, other, shared, buf, buf)
            mapping = placement.DeviceMap(frozenset(('shared.down',)), {})
            placement.apply_device_map([cache, shared], refs, mapping)
            cache.forward(buf, buf, other, shared, buf, buf)
        self.assertNotEqual(seen[0], seen[1])
        self.assertEqual(seen[1], (shared.quant.data_ptr(), shared.meta.data_ptr()))

    def test_scheduler_cpu_gpu_aliases_survive_slices_and_graph_replay(self):
        buffer = host_io.MappedBuffer(torch.int64)
        device = buffer.write([1, 2, 3, 4])
        self.assertEqual(device.data_ptr(), _hip_memory.device_pointer(buffer.host.data_ptr()))
        torch.testing.assert_close(host_io.host_view(device[1::2]), torch.tensor([2, 4]))
        device.add_(2)
        torch.cuda.synchronize()
        self.assertEqual(buffer.host[:4].tolist(), [3, 4, 5, 6])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = device * 3
        buffer.write([5, 6, 7, 8])
        graph.replay()
        torch.testing.assert_close(output.cpu(), torch.tensor([15, 18, 21, 24]))


if __name__ == '__main__':
    unittest.main()
