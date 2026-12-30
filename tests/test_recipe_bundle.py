# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snowllm.errors import SnowLLMError
from snowllm.hub import recipes

TEST_TAGS = ('cpu', 'unit')


class BundledRecipeTests(unittest.TestCase):
    def test_lemonade_gguf_presets_select_the_matching_sidecars(self):
        book = recipes.catalogue(bundle=True)
        for model, preset, vision, draft_file, total in (
            ('qwen3.8-flash-next', 'ud-q4-k-xl:mtp-adaptive', 'BF16', 'MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf', 115028766753),
            ('qwen4-35b-a3b', 'ud-q4-k-xl:mtp-adaptive', 'F16', None, 37138648531),
            ('gemma-4-26b-a4b-it', 'ud-q4-k-m:mtp-adaptive', 'F16', 'mtp-google_gemma-4-26B-A4B-it-Q8_0.gguf', 18602386112),
            ('inkling-2-mini', 'ud-q4-k-xl:dspark', 'F16', 'dspark-Inkling-2-Mini-Q8_0.gguf', 18772998848),
        ):
            with self.subTest(model=model):
                entry = recipes.find(f'b/{model}:{preset}', book)
                self.assertEqual(entry.raw['preset'], preset)
                self.assertEqual(entry.raw['vision_file'], f'mmproj-{vision}.gguf')
                self.assertEqual(entry.bytes, total)
                self.assertTrue({'max_model_len', 'max_num_seqs', 'max_num_batched_tokens'}.isdisjoint(entry.defaults))
                variant = entry.raw['variant']
                plain = recipes.find(f'b/{model}:{variant}:none', book)
                if draft_file:
                    source, = [s for s in entry.sources if draft_file in s.include]
                    self.assertFalse(any(draft_file in s.include for s in plain.sources))
                    if model == 'gemma-4-26b-a4b-it':
                        self.assertEqual(source.repo, 'bartowski/google_gemma-4-26B-A4B-it-GGUF')
                else:
                    self.assertEqual(recipes.source_digest(entry), recipes.source_digest(plain))

    def test_flash_next_iq2_uses_shared_mtp_and_engine_capacity(self):
        book = recipes.catalogue(bundle=True)
        base = 'b/qwen3.8-flash-next:ud-iq2-xs-ud3.1'
        adaptive = recipes.find('b/qwen3.8-flash-next:iq2-mtp-adaptive', book)
        self.assertEqual(adaptive.raw['variant'], 'ud-iq2-xs-ud3.1')
        plain = recipes.find(base + ':none', book)
        self.assertEqual(plain.dir, adaptive.dir)
        self.assertEqual(plain.raw['include'], ['UD-IQ2_XS/*.gguf', 'mmproj-BF16.gguf'])
        self.assertEqual(adaptive.raw['include'], plain.raw['include'] + [
            'MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf'])
        self.assertEqual((plain.bytes, adaptive.bytes), (76739637057, 79526205313))
        self.assertEqual(plain.defaults['num_spec'], 0)
        self.assertEqual(adaptive.defaults['num_spec'], 7)
        self.assertTrue(adaptive.defaults['mtp_adaptive'])
        for entry in (plain, adaptive):
            self.assertEqual(entry.raw['vision_file'], 'mmproj-BF16.gguf')
            self.assertTrue({'max_model_len', 'max_num_seqs', 'max_num_batched_tokens'}.isdisjoint(entry.defaults))

    def test_qwen4_fp8_draft_modes_share_official_weights_and_vision(self):
        book = recipes.catalogue(bundle=True)
        presets = {r.raw["preset"] for r in book if r.raw.get("variant") == "fp8"
                   and r.raw.get("model_id") == "qwen4-35b-a3b" and "preset" in r.raw}
        self.assertEqual(presets, {"fp8:mtp-adaptive"})
        for suffix, depth in ((":none", 0), (":mtp", 2), (":mtp-adaptive", 31)):
            recipe = recipes.find("b/qwen4-35b-a3b:fp8" + suffix, book)
            self.assertEqual(recipe.repo, "Qwen/Qwen4-35B-A3B-FP8")
            self.assertEqual(recipe.defaults["num_spec"], depth)
            self.assertEqual(recipe.raw["modalities"], ["text", "image"])
            self.assertEqual(recipe.bytes, 60201790802)
            self.assertEqual(len(recipe.sources), 1)
            self.assertNotIn("vision_head", recipe.defaults)

    def test_qwen4_nvfp4_preset_only_changes_kv_storage(self):
        book = recipes.catalogue(bundle=True)
        base = recipes.find('b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive', book)
        packed = recipes.find(base.ref + '-nvfp4-kv', book)
        self.assertIs(recipes.find('b/qwen4-35b-a3b', book), base)
        self.assertEqual(packed.defaults, {**base.defaults, 'kv_cache_dtype': 'nvfp4'})
        self.assertEqual(recipes.source_digest(packed), recipes.source_digest(base))
        self.assertEqual(packed.requires, '0.4.5.dev2')

    def test_qwen4_shortlist_reuses_the_adaptive_checkpoint(self):
        book = recipes.catalogue(bundle=True)
        base = 'b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive'
        dense, shortlist = (recipes.find(name, book) for name in (base, base + '-shortlist'))
        self.assertIs(recipes.find('b/qwen4-35b-a3b', book), dense)
        flash = recipes.find('b/qwen3.8-flash-next:iq4-mtp-adaptive', book)
        for recipe in (dense, shortlist):
            self.assertEqual(recipe.raw['parameters'].keys(), flash.raw['parameters'].keys())
            self.assertEqual(recipe.defaults['num_spec'], 31)
            self.assertFalse({'max_num_seqs', 'max_model_len', 'max_num_batched_tokens'} & recipe.defaults.keys())
        self.assertEqual(shortlist.defaults, {**dense.defaults, 'mtp_head_shortlist': True})
        self.assertEqual(shortlist.path(Path('/models')), dense.path(Path('/models')))
        self.assertEqual(shortlist.raw['include'], dense.raw['include'])
        self.assertIn('approximate', shortlist.summary)

    def test_qwen4_dflash2_installs_alongside_sharded_target(self):
        from snowllm.checkpoint.gguf.files import find_gguf
        from snowllm.cli import prepare

        recipe = recipes.find('b/qwen4-35b-a3b:ud-q4-k-m:dflash2', recipes.catalogue(bundle=True))
        draft = recipe.sources[-1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'UD-Q4_K_M' / 'Qwen4-35B-A3B-00001-of-00002.gguf'
            sidecar = root / draft.subdir / draft.include[0]
            for file in (target, sidecar):
                file.parent.mkdir(parents=True)
                file.touch()
            self.assertEqual(find_gguf(root), target)
            (target.parent / 'another.gguf').touch()
            _, args, model, _ = prepare(['--model', str(target), '--processor-dir', str(root),
                                         '--chat-template', 'chat_template.jinja'], managed=True)
            self.assertEqual((model, args.processor_dir, args.chat_template),
                             (str(target), str(root), 'chat_template.jinja'))
            self.assertEqual(find_gguf(target), target)
            with self.assertRaisesRegex(SnowLLMError, 'holds 2 GGUFs'):
                find_gguf(root)
            self.assertEqual(recipe.defaults['dflash'], '@model/' + draft.subdir)

    def test_bundle_ignores_server_config_cache_and_refresh(self):
        stderr = io.StringIO()
        with patch.object(recipes, 'recipes_source', side_effect=AssertionError('config')), \
             patch.object(recipes, 'cache_dir', side_effect=AssertionError('cache')), \
             patch.object(recipes, '_fetch_json', side_effect=AssertionError('network')), \
             contextlib.redirect_stderr(stderr):
            book = recipes.catalogue('https://invalid.example/catalogue', True, bundle=True)
        self.assertTrue(book)
        self.assertTrue(all(r.ref == f'b/{r.id}' for r in book))
        self.assertIs(recipes.find(book[0].ref, book), book[0])
        self.assertIn(recipes.BUNDLE_HELP, stderr.getvalue().splitlines()[0])

    def test_gemma4_sidecars_match_draft_and_vision_selection(self):
        book = recipes.catalogue(bundle=True)
        base = 'b/gemma-4-26b-a4b-it:q4-k-m'
        for suffix, width, adaptive in (('', 0, False), (':mtp', 3, False), (':mtp-adaptive', 15, True)):
            recipe = recipes.find(base + suffix, book)
            image = recipes.find(base + suffix + ':vision=bf16', book)
            self.assertTrue({'max_model_len', 'max_num_seqs', 'max_num_batched_tokens', 'kv_cache_dtype'}.isdisjoint(recipe.defaults))
            if adaptive:
                for key in ('mtp_adaptive', 'mtp_prompt_lookup', 'mtp_tool_draft'):
                    self.assertEqual(recipe.raw['parameters'][key]['values'], [False, True])
            self.assertEqual(recipe.defaults['num_spec'], width)
            self.assertEqual(bool(recipe.defaults.get('mtp_adaptive')), adaptive)
            if width:
                self.assertEqual(recipe.raw['parameters']['num_spec']['max'], 15)
            self.assertEqual(bool(recipe.defaults.get('mtp_prompt_lookup')), adaptive)
            self.assertEqual(bool(recipe.defaults.get('mtp_tool_draft')), adaptive)
            self.assertEqual(len([f for f in recipe.raw['include'] if f.startswith('mtp-')]), int(width > 0))
            self.assertEqual(image.bytes - recipe.bytes, 1194828000)
            self.assertEqual(recipe.raw['vision_file'], 'none')
            self.assertEqual(image.raw['vision_file'], 'vision/mmproj-google_gemma-4-26B-A4B-it-bf16.gguf')

    def test_json_output_stays_parseable_and_has_the_same_canonical_ids(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as root, \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = recipes.main('recipes', ['--bundle', '--json', '--models-dir', root])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(stdout.getvalue()))
        self.assertNotIn('b/', json.loads(stdout.getvalue())[0]['id'])
        self.assertIn('--bundle', stderr.getvalue().splitlines()[0])

    def test_pull_accepts_flag_prefix_and_interactive_bundle_reference(self):
        entry = recipes.catalogue(bundle=True)[0]
        for args in (['--bundle', entry.id], [entry.ref], ['--bundle'], []):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as root, \
                 patch.object(recipes, 'pull') as pull, \
                 patch.object(recipes, '_fetch_json', side_effect=AssertionError('network')), \
                 patch('builtins.input', return_value=entry.ref), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                # The unprefixed interactive list may itself come from a configured local file.
                catalog = Path(root) / 'catalogue.json'
                catalog.write_text(json.dumps({'recipes': [entry.raw]}))
                code = recipes.main('pull', [*args, '--catalogue', str(catalog), '--models-dir', root])
                self.assertEqual(code, 0)
                selected, dest = pull.call_args.args
                self.assertTrue(selected.bundle)
                self.assertEqual(selected.ref, entry.ref)
                self.assertEqual(dest, entry.path(Path(root)))

    def test_serving_bundle_uses_the_same_checkpoint_directory(self):
        entry = next(r for r in recipes.catalogue(bundle=True) if r.servable)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entry.path(root).mkdir()
            (entry.path(root) / 'model.gguf').touch()
            with patch.object(recipes, 'models_roots', return_value=[root]), \
                 patch.object(recipes, '_fetch_json', side_effect=AssertionError('network')):
                for name, bundle in ((entry.ref, False), (entry.id, True)):
                    dest, selected = recipes.locate(name, bundle=bundle)
                    self.assertEqual(dest, entry.path(root))
                    self.assertEqual(selected.defaults, entry.defaults)
                    self.assertEqual(selected.ref, entry.ref)

    def test_custom_download_hint_selects_the_pulled_profile_from_its_receipt(self):
        from snowllm.cli import prepare
        from snowllm.term import shell_command
        target = 'Inkling-2-Mini-UD-Q4_K_M.gguf'
        draft = 'dspark-Inkling-2-Mini-Q8_0.gguf'
        tree = [dict(path=name, type='file', size=4) for name in (target, draft)]
        with tempfile.TemporaryDirectory() as folder, patch.object(recipes, 'tree', return_value=tree):
            dest = Path(folder).resolve() / 'model with spaces'
            (dest / 'dspark').mkdir(parents=True)
            (dest / target).write_bytes(b'test')
            (dest / 'dspark' / draft).write_bytes(b'test')
            for method in ('none', 'dspark'):
                ref = 'b/inkling-2-mini:ud-q4-k-m-' + method
                argv = [ref, '--dir', str(dest)]
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(recipes.main('pull', argv), 0)
                self.assertTrue(output.getvalue().rstrip().endswith(shell_command(['snowllm', *argv])))
                with patch.object(recipes, 'catalogue', side_effect=AssertionError('catalogue lookup')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    _, args, model, selected = prepare(argv)
                self.assertEqual((Path(model), selected.ref, selected.serve_as),
                                 (dest, ref, 'Inkling-2-Mini'))
                self.assertEqual(args.max_num_batched_tokens, 4096 if method == 'dspark' else 8192)
                if method == 'dspark':
                    self.assertEqual(Path(args.dflash), dest / 'dspark')
                else:
                    self.assertIsNone(args.dflash)

    def test_old_cli_shorthand_pulls_and_serves_the_same_profile(self):
        from snowllm.cli import prepare
        short = 'Q3-K-XL-UD3.1'
        full = 'qwen3.8-flash-next-q3-k-xl-ud3.1'
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(recipes, 'models_roots', return_value=[Path(folder)]), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with patch.object(recipes, 'pull') as pull:
                self.assertEqual(recipes.main('pull', ['--bundle', short]), 0)
            entry, dest = pull.call_args.args
            self.assertEqual(entry.id, full)
            dest.mkdir()
            (dest / 'model.gguf').touch()
            for argv in ([f'b/{short}'], ['--model', full, '--bundle']):
                _, args, path, selected = prepare([*argv, '--max-model-len', '8k'])
                self.assertEqual((selected.ref, path), (entry.ref, str(dest)))
                self.assertEqual(args.num_spec, 2)
                self.assertFalse(args.mtp_adaptive)
                self.assertEqual(args.max_model_len, 8192)
            with self.assertRaisesRegex(SnowLLMError, 'Did you mean'):
                recipes.find('q3-k-xl', recipes.catalogue(bundle=True))

    def test_weight_and_draft_overrides_keep_preset_capacity_and_explicit_cli_settings(self):
        from snowllm.cli import prepare
        book = recipes.catalogue(bundle=True)
        entry = recipes.find('minicpm-v-4.7-35b-a3b:q4-k-m-none', book)
        with tempfile.TemporaryDirectory() as folder, patch.object(recipes, 'models_roots', return_value=[Path(folder)]):
            dest = entry.path(Path(folder))
            dest.mkdir()
            (dest / 'model.gguf').touch()
            with contextlib.redirect_stdout(io.StringIO()):
                _, args, path, selected = prepare([entry.ref, '--recipe-preset', 'mix-q3gud-im-dspark-32g',
                                                  '--max-num-batched-tokens', '2048'])
            self.assertEqual(Path(path), dest)
            self.assertEqual(selected.ref, entry.ref)
            self.assertEqual(args.max_num_seqs, 1)
            self.assertEqual(args.max_model_len, 135168)
            self.assertEqual(args.max_num_batched_tokens, 2048)
            self.assertEqual(args.max_host_mem_gib, 7)
            self.assertEqual(args.num_spec, 0)
            self.assertIsNone(args.dflash)

    def test_no_preset_keeps_only_variant_and_draft_defaults(self):
        from snowllm.cli import prepare
        entry = recipes.find('minicpm-v-4.7-35b-a3b:mix-q3gud-im-dspark-32g', recipes.catalogue(bundle=True))
        with tempfile.TemporaryDirectory() as folder, patch.object(recipes, 'models_roots', return_value=[Path(folder)]):
            dest = entry.path(Path(folder))
            dest.mkdir()
            (dest / 'model.gguf').touch()
            with contextlib.redirect_stdout(io.StringIO()):
                _, args, _, selected = prepare([entry.ref, '--no-recipe-preset', '--max-model-len', '8192'])
            self.assertEqual(selected.defaults, entry.raw['base_defaults'])
            self.assertNotIn('dflash_block', selected.defaults)
            self.assertIsNone(args.max_host_mem_gib)
            self.assertEqual(args.max_model_len, 8192)
            self.assertTrue(args.dspark_adaptive)

    def test_dspark_presets_enable_adaptive_verification_for_tool_drafting(self):
        from snowllm.cli import prepare

        book = recipes.catalogue(bundle=True)
        entries = [r for r in book if 'model_id' in r.raw and r.defaults.get('dspark_adaptive')]
        self.assertIn('minicpm5-15b-a2.5b', {r.raw['model_id'] for r in entries})
        for recipe in entries:
            with self.subTest(recipe=recipe.id):
                self.assertEqual(recipe.raw['parameters']['dspark_adaptive']['values'], [False, True])
                with patch.object(recipes, 'locate', return_value=(Path('/example'), recipe)), contextlib.redirect_stdout(io.StringIO()):
                    _, args, _, _ = prepare([recipe.ref], managed=True)
                    self.assertTrue(args.dspark_adaptive and args.mtp_tool_draft and args.mtp_prompt_lookup)
                    for flag, tool, lookup in (('--no-spec-tool-draft', False, True),
                                               ('--no-mtp-prompt-lookup', True, False)):
                        _, args, _, _ = prepare([recipe.ref, flag], managed=True)
                        self.assertTrue(args.dspark_adaptive)
                        self.assertEqual((args.mtp_tool_draft, args.mtp_prompt_lookup), (tool, lookup))
                    _, args, _, _ = prepare([recipe.ref, '--no-dspark-adaptive'], managed=True)
                    self.assertFalse(args.dspark_adaptive)

    def test_named_dflash_heads_apply_their_own_caps_in_the_cli(self):
        from snowllm.cli import prepare
        prefix = 'b/qwen3.8-flash-next:ud-q3-k-xl-ud3.1:'
        book = recipes.catalogue(bundle=True)
        with tempfile.TemporaryDirectory() as folder, patch.object(recipes, 'models_roots', return_value=[Path(folder)]), \
             patch.object(recipes, 'catalogue', return_value=book), contextlib.redirect_stdout(io.StringIO()):
            for label, cap, width in [('DFlash2@incoai', 8, 6), ('DFlash2@san-digital', 16, 12)]:
                ref = prefix + label
                entry = recipes.find(ref, book)
                dest = entry.path(Path(folder))
                dest.mkdir(exist_ok=True)
                (dest / 'model.gguf').touch()
                for flags, expected in [([], cap), (['--dflash-block', str(width)], width)]:
                    _, args, _, selected = prepare([ref, *flags], managed=True)
                    self.assertEqual(args.dflash, str(dest / selected.sources[-1].subdir))
                    self.assertEqual(args.dflash_block, expected)
                    self.assertTrue(args.dflash_adaptive)
                with self.assertRaisesRegex(ValueError, 'outside the recipe range'):
                    prepare([ref, '--dflash-block', str(cap + 1)], managed=True)

    def test_missing_bundle_checkpoint_suggests_a_bundle_pull(self):
        entry = next(r for r in recipes.catalogue(bundle=True) if r.servable)
        with tempfile.TemporaryDirectory() as root, \
             patch.object(recipes, 'models_roots', return_value=[Path(root)]), \
             self.assertRaisesRegex(SnowLLMError, f'snowllm pull {entry.ref}'):
            recipes.locate(entry.ref)

    def test_default_still_uses_the_configured_catalogue(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'catalogue.json'
            path.write_text(json.dumps({'recipes': [{'id': 'server-only', 'repo': 'a/b'}]}))
            with patch.object(recipes, 'recipes_source', return_value=(str(path), 'config')):
                entry, = recipes.catalogue()
        self.assertEqual(entry.ref, 'server-only')
        self.assertFalse(entry.bundle)


if __name__ == '__main__':
    unittest.main()
