# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('runtime_index', ROOT / 'scripts/build-runtime-index.py')
index = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(index)


class RuntimeIndexTests(unittest.TestCase):
    def test_index_only_published_abi_releases(self):
        versions = ('0.4.7', '0.4.8.dev1', '0.4.8', '0.4.9', '0.5.0', '0.5.1')
        files = {v: [dict(filename=f'snowllm-{v}-py3-none-any.whl', yanked=v == '0.4.9')] for v in versions}
        files['0.5.1'][0]['filename'] = 'snowllm-0.5.1.tar.gz'

        def show(command, **kwargs):
            version = command[2].split('refs/tags/v')[1].split(':')[0]
            text = f'__version__ = "{version}"\n'
            if version != '0.4.7':
                text += f'SANDBOX_ABI = {2 if version == "0.5.0" else 1}\n'
            return subprocess.CompletedProcess(command, 0, text)

        with patch.object(subprocess, 'run', side_effect=show):
            self.assertEqual(index.build(files, '0.4.8'), {
                '1': {'stable': ['0.4.8'], 'dev': ['0.4.8.dev1']},
                '2': {'stable': ['0.5.0'], 'dev': []},
            })
            for unavailable in ('0.4.7', '0.4.9', '0.5.1', '0.5.2'):
                with self.assertRaises(ValueError):
                    index.build(files, unavailable)

    def test_current_declaration(self):
        source = (ROOT / 'src/snowllm_common/_version.py').read_text()
        values = runpy.run_path(str(ROOT / 'src/snowllm_common/_version.py'))
        with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, source)):
            self.assertEqual(index.tagged_abi(values['__version__']), str(values['SANDBOX_ABI']))
            with self.assertRaises(ValueError):
                index.tagged_abi('999.0.0')
