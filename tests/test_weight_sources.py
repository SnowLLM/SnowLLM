# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from snowllm.errors import SnowLLMError
from snowllm.hub import recipes
from snowllm.hub.weight_sources import inspect_hub, inspect_local

TEST_TAGS = ('cpu', 'unit')


class WeightSourceTests(unittest.TestCase):
    def inspect(self, files, config=None, index=None):
        sha = 'a' * 40
        payloads = {'/api/models/org/model/revision/v1': {'sha': sha},
                    f'/org/model/resolve/{sha}/config.json': config,
                    f'/org/model/resolve/{sha}/model.safetensors.index.json': index}
        tree = [dict(type='file', path=p, size=1) for p in files]
        with patch.object(recipes, 'tree', return_value=tree) as get_tree, patch.object(
                recipes, '_fetch_json', side_effect=lambda url, **kw: (payloads[url.removeprefix(recipes.endpoint())], None)):
            result = inspect_hub('https://huggingface.co/org/model/tree/v1')
        get_tree.assert_called_once_with('org/model', sha, base=recipes.endpoint(), config_path=None)
        self.assertEqual(result['revision'], sha)
        return result

    def test_shards_and_optional_files(self):
        parts = [f'Q4/model-MTP-UD-IQ1_S-{i:05}-of-00002.gguf' for i in (1, 2)]
        result = self.inspect(parts + ['mmproj-BF16.gguf', 'mtp-tiny.gguf', 'dspark/dspark-tiny.gguf',
                                       'other-00002-of-00002.gguf', 'README.md'])
        main, = result['weights']
        self.assertEqual((main['precision'], main['files'], main['bytes']), ('UD-IQ1_S', parts, 2))
        self.assertEqual(set(result['vision']), {'mmproj-BF16'})
        self.assertEqual({d['kind'] for d in result['drafts']}, {'mtp', 'dspark'})
        self.assertIn('other-00001-of-00002.gguf', result['warnings'][0])

    def test_original_uses_index_and_config(self):
        files = ['config.json', 'tokenizer-compat/tokenizer.json', 'model.safetensors.index.json', 'a.safetensors']
        result = self.inspect(files + ['unused.safetensors', 'train.py', 'test.json', 'notes.txt'],
                              {'architectures': ['UnknownModel'], 'torch_dtype': 'bfloat16'},
                              {'weight_map': {'one': files[-1], 'two': files[-1]}})
        row, = result['weights']
        self.assertFalse(row['supported'])
        self.assertEqual((row['precision'], row['files']), ('BF16', sorted(files)))
        bad = self.inspect(files, {}, {'weight_map': {'one': 'missing.safetensors'}})
        self.assertFalse(bad['weights'])
        self.assertTrue(bad['warnings'])

    def test_separate_draft_repository(self):
        for arch, kind in [('DFlash2DraftModel', 'dflash'), ('DSparkDraftModel', 'dspark')]:
            result = self.inspect(['model.safetensors', 'config.json', 'tokenizer.json'],
                                  {'architectures': [arch], 'dflash_config': {}})
            self.assertFalse(result['weights'])
            draft, = result['drafts']
            self.assertEqual(draft['kind'], kind)
            self.assertEqual(set(draft['files']), {'model.safetensors', 'config.json'})

    def test_reject_untrusted_url_or_revision(self):
        with patch.object(recipes, '_fetch_json') as fetch:
            for repo, ref in [('https://example.org/a/b', ''), ('org/repo', '../x'), ('org/../repo', '')]:
                with self.assertRaises(ValueError):
                    inspect_hub(repo, ref)
            fetch.assert_not_called()

    def test_local_parts_and_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            part = root / 'test-Q4_K_M-00001-of-00002.gguf'
            part.touch()
            with self.assertRaises(SnowLLMError):
                inspect_local(str(part))
            (root / 'test-Q4_K_M-00002-of-00002.gguf').touch()
            (root / 'mmproj-F16.gguf').touch()
            row = inspect_local(str(root))
            self.assertEqual((row['parts'], row['precision']), (2, 'Q4_K_M'))
            self.assertEqual(row['resources'][0]['path'], str(root / 'mmproj-F16.gguf'))
            self.assertEqual(inspect_local(str(root / 'mmproj-F16.gguf'))['resource']['kind'], 'vision')
            (root / 'config.json').write_text(json.dumps({'dtype': 'bfloat16'}))
            (root / 'model.safetensors').touch()
            self.assertEqual(inspect_local(str(root))['precision'], 'BF16')
