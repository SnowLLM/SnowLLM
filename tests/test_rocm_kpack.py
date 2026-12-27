# SPDX-License-Identifier: Apache-2.0
import importlib
import os
import sys
import unittest
from unittest.mock import patch

TEST_TAGS = ('cpu', 'unit')


class WindowsCacheTests(unittest.TestCase):
    def test_pal_cache_is_windows_only_and_preserves_overrides(self):
        import snowllm
        for platform, initial, expected in (('linux', None, None), ('win32', None, '0'), ('win32', '64', '64')):
            with self.subTest(platform=platform, initial=initial), patch.dict(os.environ), \
                 patch.object(sys, 'platform', platform):
                os.environ.pop('GPU_RESOURCE_CACHE_SIZE', None)
                if initial is not None:
                    os.environ['GPU_RESOURCE_CACHE_SIZE'] = initial
                importlib.reload(snowllm)
                self.assertEqual(os.environ.get('GPU_RESOURCE_CACHE_SIZE'), expected)


if __name__ == "__main__":
    unittest.main()
