# SPDX-License-Identifier: Apache-2.0
from email.message import Message
import importlib.metadata
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import _rocm

TEST_TAGS = ('cpu', 'unit')


class WindowsCacheTests(unittest.TestCase):
    def test_pal_cache_is_windows_only_and_preserves_overrides(self):
        import snowllm
        for platform, initial, expected in (('linux', None, None), ('win32', None, '0'), ('win32', '64', '64')):
            with self.subTest(platform=platform, initial=initial), patch.dict(os.environ), \
                 patch.object(sys, 'platform', platform), patch.object(_rocm, 'configure_kpack_search'):
                os.environ.pop('GPU_RESOURCE_CACHE_SIZE', None)
                if initial is not None:
                    os.environ['GPU_RESOURCE_CACHE_SIZE'] = initial
                importlib.reload(snowllm)
                self.assertEqual(os.environ.get('GPU_RESOURCE_CACHE_SIZE'), expected)


class KpackSearchTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ('ROCM_KPACK_PATH', 'ROCM_KPACK_PATH_PREFIX'):
            os.environ.pop(key, None)
        platform = patch.object(sys, 'platform', 'win32')
        platform.start()
        self.addCleanup(platform.stop)
        self.temp = tempfile.TemporaryDirectory(prefix='snowllm kpack ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.locations = {}
        discovery = patch.object(_rocm.PathFinder, 'find_spec', side_effect=self.find_spec)
        self.discovery = discovery.start()
        self.addCleanup(discovery.stop)

    def find_spec(self, name):
        paths = self.locations.get(name)
        return SimpleNamespace(submodule_search_locations=paths) if paths else None

    def archive(self, package, filename, subdir='.kpack'):
        root = self.root/package
        self.locations[package] = [str(root)]
        path = root/subdir/filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return str(path.resolve())

    def test_all_installed_torch_architectures_are_searchable_without_mixing_libraries(self):
        paths = [self.archive('torch', 'torch_gfx1103.kpack'),
                 self.archive('torch', 'torch_gfx1151.kpack'),
                 self.archive('torch', 'torch_gfx11-generic.kpack'),
                 self.archive('torch', 'torch_gfx1201.kpack', 'lib/.kpack'),
                 self.archive('torch', 'torch_gfx90a.kpack', 'bin/.kpack')]
        self.archive('torchvision', 'vision_gfx1151.kpack')
        self.archive('_rocm_sdk_libraries', 'blas_lib_gfx1151.kpack')
        self.archive('torch', 'unrelated_gfx1151.kpack')
        _rocm.configure_kpack_search()
        self.assertEqual(os.environ['ROCM_KPACK_PATH_PREFIX'].split(os.pathsep), sorted(paths))
        self.assertNotIn('ROCM_KPACK_PATH', os.environ)

    def test_explicit_user_configuration_is_preserved_even_when_empty(self):
        for key in ('ROCM_KPACK_PATH', 'ROCM_KPACK_PATH_PREFIX'):
            for value in ('', 'custom-search-path'):
                with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                    _rocm.configure_kpack_search()
                    self.assertEqual(os.environ[key], value)
        self.discovery.assert_not_called()

    def test_no_torch_or_no_archives_keeps_environment_unchanged(self):
        for locations in ({}, {'torch': [str(self.root/'torch')]}):
            self.locations = locations
            _rocm.configure_kpack_search()
            self.assertNotIn('ROCM_KPACK_PATH_PREFIX', os.environ)

    def test_non_windows_does_not_probe_or_change_environment(self):
        with patch.object(sys, 'platform', 'linux'):
            _rocm.configure_kpack_search()
        self.discovery.assert_not_called()
        self.assertNotIn('ROCM_KPACK_PATH_PREFIX', os.environ)

    def test_missing_or_mocked_package_spec_does_not_break_import(self):
        for error in (ValueError('torch.__spec__ is None'), ModuleNotFoundError('torch')):
            self.discovery.side_effect = error
            _rocm.configure_kpack_search()
            self.assertNotIn('ROCM_KPACK_PATH_PREFIX', os.environ)

    def test_repeated_setup_preserves_the_same_paths(self):
        self.archive('torch', 'torch_gfx1151.kpack')
        _rocm.configure_kpack_search()
        original = os.environ['ROCM_KPACK_PATH_PREFIX']
        self.discovery.reset_mock()
        _rocm.configure_kpack_search()
        self.assertEqual(os.environ['ROCM_KPACK_PATH_PREFIX'], original)
        self.discovery.assert_not_called()


class TorchDeviceTests(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.torch.cuda.current_device.return_value = 1
        self.torch.cuda.get_device_properties.return_value = SimpleNamespace(
            name='AMD Radeon 780M', gcnArchName='gfx1103:xnack-')
        self.wheel = Message()
        self.wheel['Version'] = '2.12.0+rocm7.14.0'
        self.wheel['Provides-Extra'] = 'device-gfx1103'
        self.archives = {'torch_gfx1151.kpack'}
        for ctx in (patch.dict(sys.modules, torch=self.torch),
                    patch.dict(os.environ, SNOWLLM_SANDBOX_CHILD='0'),
                    patch.object(_rocm, '_torch_archives', return_value=self.archives),
                    patch.object(importlib.metadata, 'metadata', return_value=self.wheel)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_wrong_target_reports_selected_gpu_and_exact_install_command(self):
        self.torch.ones.side_effect = RuntimeError('CUDA error: device kernel image is invalid')
        error = _rocm.torch_device_error()
        self.torch.cuda.get_device_properties.assert_called_once_with(1)
        self.assertIn('AMD Radeon 780M requires gfx1103', error)
        self.assertIn('gfx1151', error)
        self.assertIn('python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ '
                      '"torch[device-gfx1103]==2.12.0+rocm7.14.0"', error)
        self.assertEqual(len(error.splitlines()), 1)

    def test_multiple_installed_targets_include_current_gpu(self):
        self.archives.add('torch_gfx1103.kpack')
        self.assertIsNone(_rocm.torch_device_error())
        self.torch.ones.assert_not_called()

    def test_missing_archives_and_invalid_kernel_file(self):
        self.archives.clear()
        self.torch.ones.return_value.item.side_effect = RuntimeError('hipErrorInvalidKernelFile')
        self.assertIn('torch[device-gfx1103]', _rocm.torch_device_error())

    def test_custom_kernels_can_work_without_an_exact_archive(self):
        self.assertIsNone(_rocm.torch_device_error())
        self.torch.ones.assert_called_once()

    def test_unrelated_error_is_preserved(self):
        self.torch.ones.side_effect = RuntimeError('out of memory')
        with self.assertRaisesRegex(RuntimeError, 'out of memory'):
            _rocm.torch_device_error()

    def test_no_probe_for_other_torch_builds(self):
        del self.wheel['Provides-Extra']
        self.assertIsNone(_rocm.torch_device_error())
        self.torch.ones.assert_not_called()


if __name__ == '__main__':
    unittest.main()
