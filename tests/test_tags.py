# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TEST_TAGS = ('cpu', 'unit')


class TagSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tests = self.root / 'tests'
        shim = self.tests / 'hip_shim'
        shim.mkdir(parents=True)
        (self.root / 'scripts').mkdir()
        source = Path(__file__).resolve().parent
        shutil.copy(source / '_test_tags.py', self.tests)
        shutil.copy(source.parent / 'scripts/run-job.py', self.root / 'scripts')
        for file, kind in [('suite', 'unit'), ('model_requests', 'e2e'), ('recipe_startup', 'e2e')]:
            (shim / f'{file}.py').write_text(f"TEST_TAGS = ('hip_shim', '{kind}')\n")
        self.sample = self.tests / 'test_sample.py'

    def invoke(self, *args, status=0):
        result = subprocess.run([sys.executable, 'tests/_test_tags.py', *args], cwd=self.root,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_listing_does_not_import_and_overrides_are_scoped(self):
        self.sample.write_text("""raise AssertionError('discovery imported this module')
TEST_TAGS = ('gpu', 'unit', 'planner')
@tags('hip_shim')
class Mixed:
    async def test_plan(self): pass
    @tags('gpu', 'e2e', 'checkpoint')
    def test_request(self): pass
""")
        self.assertEqual(self.invoke('--list', '--tag', 'planner', '--tag', 'hip_shim').splitlines(),
                         ['test_sample.Mixed.test_plan hip_shim planner unit'])
        self.assertEqual(self.invoke('--list', '--exclude', 'hip_shim', 'absent', 'test_sample.py').splitlines(),
                         ['test_sample.Mixed.test_request checkpoint e2e gpu planner'])
        self.assertIn('no matching tests', self.invoke('--list', '--tag', 'cpu', status=2))

    def test_unclassified_and_invalid_tags_fail(self):
        for source in ['', "TEST_TAGS = ('cpu',)", "TEST_TAGS = ('unit',)"]:
            with self.subTest(source=source):
                self.sample.write_text(source)
                self.assertIn('test_sample', self.invoke('--untagged', status=1))
        for name in ['gpu', 'typo']:
            self.sample.write_text(f"TEST_TAGS = ('cpu', 'unit', '{name}')")
            self.assertIn('test_sample', self.invoke('--untagged', status=2))

    def test_runs_only_selected_methods(self):
        self.sample.write_text("""import unittest
from _test_tags import tags
TEST_TAGS = ('cpu', 'unit')
class Mixed(unittest.TestCase):
    def test_selected(self): print('selected method ran')
    @tags('gpu')
    def test_excluded(self): self.fail()
""")
        self.assertIn('selected method ran', self.invoke('--tag', 'cpu'))

    def test_standalone_failure_is_reported(self):
        self.sample.write_text("TEST_TAGS = ('cpu', 'unit')\nraise SystemExit(7)\n")
        self.assertIn('Failed: test_sample', self.invoke('--tag', 'cpu', status=1))

    def test_shim_receives_only_selected_names(self):
        (self.tests / 'hip_shim/run.py').write_text("import sys\nprint(*sys.argv[1:])\n")
        output = self.invoke('--tag', 'hip_shim', '--tag', 'e2e')
        self.assertIn('--selected hip_shim.model_requests', output)
        self.assertNotIn('hip_shim.suite', output)


if __name__ == '__main__':
    unittest.main()
