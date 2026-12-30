# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import ctypes
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from suite import hip, ops, st, _capi
from checkpoint import checkpoint, safetensors
from snowllm import cli, _platform
from snowllm.checkpoint import vision_cache
from snowllm.checkpoint.gguf.sequential import DirectFiles
from snowllm.engine.forward_context import PLAN_MAIN, PLAN_MTP
from snowllm.hub import model_recipes, recipes
from snowllm.serve import api, state

TEST_TAGS = ('hip_shim', 'e2e', 'planner', 'slow')

hip.shim_model.argtypes = [ctypes.c_void_p]
hip.shim_model.restype = None
hip.shim_model(_capi.lib.snowllm_abi_version)
hip.shim_readback.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
hip.shim_readback.restype = None
hip.shim_clear_readbacks.restype = None


def readback(device, value):
    host = st.full(device.shape, value, dtype=device.dtype, device='cpu')
    hip.shim_readback(device.data_ptr(), host.data_ptr(), host.nbytes)


def read_rows(reader, path, ids, count, rows, offsets, widths, columns, destination, gap):
    indices = np.ctypeslib.as_array(ids)
    if len(indices) != count or indices.min() < 0 or indices.max() >= rows:
        raise ValueError('PLE row outside the table')
    if len(destination) != count * sum(widths):
        raise ValueError('invalid PLE read size')
    ctypes.memset(destination, 0, len(destination))
    return 0


def write_cache(path, size, build):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        build(lambda weight: f.seek(weight.nbytes, 1))
        if f.tell() != size:
            raise ValueError('incomplete vision cache')
        f.truncate()


def read_window(files, spans, bank):
    for span in spans:
        if not (0 <= span.start < span.stop <= span.path.stat().st_size and span.offset + span.length <= bank.nbytes):
            raise ValueError(span)


def read_weights(reader, paths, offsets, sizes, destinations, count, stream):
    for i in range(count):
        read_weight(reader, paths[i], offsets[i], sizes[i], destinations[i], stream)
    return 0


def read_weight(reader, path, offset, size, ptr, stream):
    if not (ptr and size > 0 and 0 <= offset <= Path(path.decode()).stat().st_size - size):
        raise ValueError(path, offset, size)
    return 0


@contextlib.contextmanager
def model_io():
    with (patch.object(_platform, 'host_total', lambda: 32 << 30),
          patch.object(_capi.lib, 'snowllm_file_reader_prepare_rows', lambda *a: 0),
          patch.object(DirectFiles, 'read', read_window),
          patch.object(vision_cache, 'write_cache', write_cache),
          patch.object(_capi.lib, 'snowllm_file_reader_create', lambda *a: 1),
          patch.object(_capi.lib, 'snowllm_file_reader_destroy', lambda r: None),
          patch.object(_capi.lib, 'snowllm_file_reader_readv', read_weights),
          patch.object(_capi.lib, 'snowllm_file_reader_create_host', lambda *a: 1),
          patch.object(_capi.lib, 'snowllm_file_reader_read_rows_host', read_rows)):
        yield


def install(directory, model, preset):
    path = Path(__file__).resolve().parents[2] / 'recipes-v3' / f'{model}.json'
    raw = next(r for r in model_recipes.expand(json.loads(path.read_text())) if r.get('preset') == preset)
    recipe = recipes.Recipe(raw)
    root = directory / recipe.dir
    filename = raw['include'][0].replace('*', recipe.dir)
    hidden = checkpoint(root / filename, model + '_' + raw['variant'])
    checkpoint(root / raw['vision_file'], 'mmproj', hidden)
    processor = 'Qwen4VLProcessor' if model == 'qwen4-35b-a3b' else 'Qwen3VLProcessor'
    settings = dict(processor_class=processor, patch_size=16, temporal_patch_size=2, merge_size=2)
    (root / 'preprocessor_config.json').write_text(json.dumps(dict(
        settings, image_processor_type='Qwen2VLImageProcessorFast')))
    (root / 'video_preprocessor_config.json').write_text(json.dumps(dict(
        settings, video_processor_type='Qwen3VLVideoProcessor')))
    for source in recipe.sources:
        for name in source.include:
            if name.startswith('MTP/'):
                checkpoint(root / name, 'flash-mtp')
            elif source.subdir == 'dflash2' and name == 'model.safetensors':
                safetensors(root / 'dflash2', 'flash-dflash2')
    (root / recipes.MANIFEST).write_text(json.dumps(raw))
    return root, recipe.id


class ModelRequests(unittest.TestCase):
    def test_qwen4(self):
        self.run_model('qwen4-35b-a3b', 'ud-q4-k-m:mtp-adaptive', 31)

    def test_qwen4_plain(self):
        self.run_model('qwen4-35b-a3b', 'ud-q4-k-m', 0)

    def test_issue17(self):
        self.run_model('qwen4-35b-a3b', 'ud-q4-k-m:mtp-adaptive-nvfp4-kv', 8, [
            '--max-num-seqs', '1', '--max-model-len', '786000', '--max-num-batched-tokens', '8192',
            '--max-gpu-mem', '60GiB', '--max-host-mem', '24GiB', '--num-spec', '8',
            '--mtp-adaptive', '--mtp-prompt-lookup', '--spec-tool-draft', '--kv-cache-dtype', 'nvfp4'])

    def test_flash_iq2(self):
        self.run_model('qwen3.8-flash-next', 'iq2-mtp-adaptive', 7)

    def test_flash_iq4(self):
        self.run_model('qwen3.8-flash-next', 'iq4-mtp-adaptive', 7)

    def test_flash_q3(self):
        with patch.object(_platform, 'windows_pagefile_info', return_value=(33 << 30, 128 << 30)), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.run_model('qwen3.8-flash-next', 'q3-mtp-adaptive', 7)
        text = output.getvalue()
        self.assertEqual(text.count(_platform.WINDOWS_PAGEFILE_GUIDE), 1)
        self.assertLess(text.index(_platform.WINDOWS_PAGEFILE_GUIDE), text.index('tracing weight storages'))

    def test_flash_q3_dflash2(self):
        self.run_model('qwen3.8-flash-next', 'ud-q3-k-xl-ud3.1:dflash2', 7)

    def test_dense(self):
        self.run_model('qwen3.8-27b', 'ud-q4-k-xl-mtp', 2)

    # Synthetic readbacks require host scheduling because the shim never executes graphs.
    @patch.dict('os.environ', SNOWLLM_GRAPH_BACKEND='off')
    def run_model(self, model, preset, spec, extra=()):
        with tempfile.TemporaryDirectory() as tmp, model_io():
            root, name = install(Path(tmp), model, preset)
            parser, args, path, recipe = cli.prepare([name, '--dir', str(root), *extra])
            self.assertIs(cli.inference_app(parser), api.app)
            allocated = st.cuda.memory_allocated()
            server = cli.build_prepared(args, path, recipe)
            try:
                self.assertIsNotNone(server.model.visual)
                engine = server.engine.engine
                self.assertEqual(engine.num_spec, spec)
                dflash = preset.endswith(':dflash2')
                self.assertEqual(engine.dflash is not None, dflash)
                self.assertEqual(engine.mtp_adaptive, bool(spec) and not dflash)
                if dflash:
                    self.assertTrue(engine.dflash.geo.dflash2)
                    self.assertTrue(engine.dflash.adaptive_verification)
                self.assertEqual(engine.prefill_chunk, 8192)
                self.assertEqual(engine.max_model_len, args.max_model_len)
                self.assertEqual(engine.max_num_seqs, args.max_num_seqs)
                self.assertEqual(engine.runner.kv_cache_dtype, 'nvfp4' if 'nvfp4' in preset else 'bf16')
                self.assertIn(1, engine.graph_sizes)
                state.install(server)
                self.assertIs(api.app.state.registry.scheduler, server.engine.scheduler)
                self.assertEqual(api.app.state.registry.default, server.model_name)
                asyncio.run(self.requests(server, model))
                self.assertTrue(server.engine.scheduler.closed)
                self.assertFalse(hasattr(api.app.state, 'registry'))
                self.assertEqual(st.cuda.memory_allocated(), allocated)
            finally:
                hip.shim_clear_readbacks()
                if not server.engine.scheduler.closed:
                    if hasattr(api.app.state, 'registry'):
                        asyncio.run(api.app.state.registry.close())
                        del api.app.state.registry
                    else:
                        asyncio.run(server.engine.close())

    async def requests(self, server, model):
        async with api.app.router.lifespan_context(api.app):
            await self.exercise(server, model)

    async def exercise(self, server, model):
        engine = server.engine.engine
        planner = engine.runner.arena.planner
        buf, served = planner.buf, planner.served
        launches, replays = hip.shim_model_launches(), hip.shim_replays()
        if engine.dflash:
            # Emit two tokens per round so the second round replays the draft graph.
            readback(engine.dflash.sampling.accepted, 2)
            readback(engine.dflash.d_draft, 18)
            readback(engine.dflash.sampling.tokens, 18)
        elif engine.spec:
            # The first target disagrees with the draft. Commit the correction and propose again.
            readback(engine.spec.d_tokens, 18)
            readback(engine.spec.d_accept, 1)
            readback(engine.spec.d_drafts, 19)

        argmax = ops.argmax

        def sample(logits, *, out=None):
            if out is not None and out.data_ptr() == engine.sampler.output.host.data_ptr():
                hip.shim_expect(_capi.lib.snowllm_abi_version, 1)
                hip.shim_argmax(out.data_ptr(), (ctypes.c_int64 * 1)(17), 1)
            return argmax(logits, out=out)

        async with (httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client,
                    asyncio.timeout(90)):
            health = await client.get('/health')
            self.assertEqual(health.status_code, 200, health.text)
            self.assertEqual(health.json()['runtime_config']['model_path'], engine.runtime_config['model_path'])
            self.assertEqual((await client.get('/worker/status')).status_code, 404)
            self.assertEqual((await client.post('/worker/load')).status_code, 404)
            with (patch.object(ops, 'argmax', sample),
                  patch.object(planner, 'begin', wraps=planner.begin) as begin,
                  patch.object(ops, 'mtp_norm_project', wraps=ops.mtp_norm_project) as project):
                prompt = 'a' * 7216
                expected = '23333' if engine.dflash else '233' if engine.spec else '222'
                params = dict(model=server.model_name, temperature=0, max_tokens=len(expected))
                result = await client.post('/v1/completions', json=dict(params, prompt=prompt))
                self.assertEqual(result.status_code, 200, result.text)
                body = result.json()
                self.assertEqual(body['usage']['prompt_tokens'], len(prompt))
                self.assertEqual(body['usage']['completion_tokens'], params['max_tokens'])
                self.assertEqual(body['choices'][0]['text'], expected)
                self.assertEqual(body['choices'][0]['finish_reason'], 'length')
                begin.assert_any_call(PLAN_MAIN)
                if engine.dflash:
                    self.assertGreater(engine.runner.n_draft_replays, 0)
                elif engine.spec:
                    begin.assert_any_call(PLAN_MTP)
                    if model == 'qwen4-35b-a3b':
                        self.assertEqual([(c.args[0].shape[0], c.kwargs.get('n_hc', 1)) for c in project.call_args_list
                                          if c.kwargs['prefill']], [(7216, 4), (7216, 1)])
                self.assertGreater(planner.served, served)
                self.assertGreater(hip.shim_model_launches(), launches)
                self.assertGreater(hip.shim_replays(), replays)
                self.assertGreater(engine.runner.n_graph_replays, 0)
                await self.stream(client, params, prompt)
                if model == 'qwen4-35b-a3b':
                    response = await client.post('/v1/chat/completions', json=dict(
                        params, messages=[dict(role='user', content='Hello')], reasoning_effort='none'))
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()['choices'][0]['finish_reason'], 'length')
            self.assertIsNone(server.engine.error)
            self.assertFalse(server.engine.busy)
            self.assertIs(planner.buf, buf)
            self.assertFalse(planner.missed)
            self.assertFalse(planner.eager)

    async def stream(self, client, params, prefix):
        prompt = prefix + 'b' * (8192 + 17)
        response = await client.post('/v1/completions', json=dict(
            params, prompt=prompt, stream=True, stream_options={'include_usage': True}))
        self.assertEqual(response.status_code, 200, response.text)
        lines = [line.removeprefix('data: ') for line in response.iter_lines() if line]
        self.assertEqual(lines.pop(), '[DONE]')
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[-2]['choices'][0]['finish_reason'], 'length')
        usage = events[-1]['usage']
        self.assertEqual(usage['prompt_tokens'], len(prompt))
        self.assertEqual(usage['completion_tokens'], params['max_tokens'])
        self.assertGreater(usage['prompt_tokens_details']['cached_tokens'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2, buffer=True)
