# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from checkpoint import checkpoint, safetensors
from model_requests import model_io
from suite import hip, st
from snowllm import capacity, cli, ops
from snowllm.hub import model_recipes, recipes
from snowllm.checkpoint import loader
from snowllm.engine import dspark_profile
from snowllm.mineru import runtime
from snowllm.ops import _common
from snowllm.ops.trace import PlanMismatch

TEST_TAGS = ('hip_shim', 'e2e', 'planner', 'slow', 'recipe')

DRAFTS = {
    'deepseek-v4-flash-0731': 'deepseek-0731-dspark',
    'deepseek-v4.1-flash-1214': 'deepseek-1214-dspark',
    'inkling-2-mini': 'inkling-dspark',
    'lfm2.5-8b-a1b': 'lfm-dspark',
    'minicpm-v-4.7-35b-a3b': 'minicpmv-dspark',
    'minicpm5-15b-a2.5b': 'minicpm5-dspark',
    'qwen3.8-27b': 'qwen38-dflash2',
    'qwen4-35b-a3b': 'qwen4-dflash2',
}


def cases():
    for path in sorted((Path(__file__).resolve().parents[2] / 'recipes-v3').glob('*.json')):
        model = json.loads(path.read_text())
        for row in model_recipes.expand(model):
            variant = row.get('variant')
            if not variant:
                alias = model['legacy_ids'][row['id']]
                variant = model['presets'][alias['preset']]['variant'] if 'preset' in alias else alias['variant']
            yield path.stem, variant, row


def install(root, model, variant, row):
    key = model + '_' + variant.removesuffix('-vision')
    if model.startswith('mineru'):
        safetensors(root, 'mineru')
        if model == 'mineru':
            for relative in runtime.COMPONENTS.values():
                asset = root / 'small-models' / relative
                asset.parent.mkdir(parents=True, exist_ok=True)
                asset.touch()
                asset.with_suffix('.yml').touch()
                asset.with_name(asset.stem.removesuffix('_infer') + '_inference.yml').touch()
    elif variant == 'fp8':
        safetensors(root, key)
    else:
        filename = row['include'][0].replace('*', row['dir']).replace('-0000?-of-00005', '').split('.part')[0]
        checkpoint(root / filename, key, startup=True)
    if model == 'deepseek-v4.1-flash-1017':
        tables = root / 'deepseek-engram'
        safetensors(tables, 'engram')
        for n in (47, 48):
            (tables / f'model-000{n}-of-00048.safetensors').hardlink_to(tables / 'model.safetensors')
    vision = row.get('vision_file')
    if vision and vision != 'none':
        stem = vision.removeprefix('mmproj-').removesuffix('.gguf').lower()
        key = model + '_' + stem + '-vision'
        if model in ('qwen3.6-35b-a3b', 'qwen4-35b-a3b') and stem == 'bf16':
            key = 'mmproj'
        checkpoint(root / vision, key, startup=True)
    for source in recipes.Recipe(row).sources:
        for name in source.include:
            dest = root / (source.subdir or '') / name
            if name.lower().startswith('mtp'):
                checkpoint(dest, 'gemma-mtp' if model.startswith('gemma') else 'flash-mtp', startup=True)
            elif name == 'model.safetensors':
                key = 'flash-' + source.subdir if model == 'qwen3.8-flash-next' else 'qwen36-dflash'
                safetensors(dest.parent, key)
            elif name.endswith('.gguf') and ('dspark' in name.lower() or 'dflash' in name.lower()):
                checkpoint(dest, DRAFTS[model], startup=True)
    (root / recipes.MANIFEST).write_text(json.dumps(row))


@contextlib.contextmanager
def check_runtime_allocations():
    load, retry = loader._load_placed, cli._start_with_placement_retry
    planned = None

    def placed(build, cfg, kv, *args, **kwargs):
        nonlocal planned
        model = load(build, cfg, kv, *args, **kwargs)
        planned = kv['aux_host_peak'], kv['aux_mapped_peak']
        return model

    def checked(load_model, start, kv):
        return retry(load_model, lambda model: verify(start, model), kv)

    def verify(start, model):
        # The target reader has closed. Draft I/O and runtime buffers have different peaks.
        base = capacity._host_reserved + ops.host_pinned_bytes()
        pageable = capacity._host_pageable
        count = st.cuda.allocation_count()
        gpu = st.cuda.memory_allocated() - model._startup_storage.layout.draft_extra
        peak = mapped = 0

        def measure(fn):
            def allocate(*args, **kwargs):
                nonlocal peak, mapped
                result = fn(*args, **kwargs)
                used = capacity._host_reserved + ops.host_pinned_bytes() - base
                peak = max(peak, used)
                mapped = max(mapped, used - (capacity._host_pageable - pageable))
                return result
            return allocate

        with (patch.object(capacity, 'reserve_host', measure(capacity.reserve_host)),
              patch.object(_common, '_pinned', measure(_common._pinned))):
            result = start(model)
        assert (peak, mapped) == planned, (planned, (peak, mapped))
        assert st.cuda.allocation_count() == count, st.cuda.allocation_count() - count
        assert st.cuda.memory_allocated() == gpu, st.cuda.memory_allocated() - gpu
        return result

    with patch.object(loader, '_load_placed', placed), patch.object(cli, '_start_with_placement_retry', checked):
        yield


def startup(tmp, model, variant, row):
    root = tmp / row['dir']
    install(root, model, variant, row)
    tok = SimpleNamespace(encode=lambda *args, **kw: [])
    # Capacity planning can catch a mismatch and repeat the walk before startup succeeds.
    mismatches = []
    init = PlanMismatch.__init__

    def record_mismatch(exc, *args):
        init(exc, *args)
        mismatches.append(str(exc))

    def simulate_timing(run, **kwargs):
        tolist = st.Tensor.tolist

        def proposals(tensor):
            if not tensor.is_cuda:
                return tolist(tensor)
            assert tensor.ndim == 2 and tensor.dtype in (st.int64, st.float32)
            hip.shim_readback(tensor.data_ptr(), bytes(tensor.nbytes), tensor.nbytes)
            try:
                return tolist(tensor)
            finally:
                hip.shim_clear_readbacks()

        with patch.object(st.Tensor, 'tolist', proposals):
            run()
        return 1.

    # The shim has no device timings, ONNX data or natural-language vocabulary.
    with (model_io(), check_runtime_allocations(),
          patch.object(PlanMismatch, '__init__', record_mismatch),
          patch.object(dspark_profile, 'elapsed', simulate_timing),
          patch.object(runtime, 'Session', return_value=SimpleNamespace(weight_bytes=0)),
          patch.object(loader, 'load_tokenizer', return_value=(tok, {1})),
          patch.object(loader, 'load_processor', return_value=None)):
        _, args, path, recipe = cli.prepare([row['id'], '--dir', str(root)], managed=True)
        before = st.cuda.memory_allocated()
        server = cli.build_prepared(args, path, recipe)
        try:
            engine = server.engine.engine
            assert recipe.id == row['id']
            assert bool(engine.num_spec) == (row['spec'].lower() not in ('none', '')), (engine.num_spec, row['spec'])
            assert bool(engine.dflash) == bool(row['defaults'].get('dflash'))
            if row.get('vision_file'):
                assert (server.model.visual is not None) == (row['vision_file'] != 'none')
            assert engine.max_num_seqs == args.max_num_seqs
            assert not engine.runner.arena.planner.missed
            assert not mismatches, mismatches[:3]
        finally:
            asyncio.run(server.engine.close())
        assert st.cuda.memory_allocated() == before


def run_case(tmp, case):
    with (tmp / 'log').open('w') as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    try:
        startup(tmp, *case)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)


def main():
    jobs = int(os.getenv('SNOWLLM_RECIPE_JOBS', '4'))
    shard, total = map(int, os.getenv('SNOWLLM_RECIPE_SHARD', '1/1').split('/'))
    if jobs <= 0 or not 1 <= shard <= total:
        raise ValueError('Expected positive workers and a one-based shard such as 1/2')
    only = os.getenv('SNOWLLM_RECIPE_FILTER', '').split()
    selected = [case for case in cases() if not only or any(x in case[2]['id'] for x in only)]
    todo = selected[shard-1::total]
    if not todo:
        raise ValueError('No matching recipes')
    print(f'Recipe startup {shard}/{total}, {len(todo)} of {len(selected)} entries, {jobs} workers', flush=True)
    os.environ['SNOWLLM_GRAPH_BACKEND'] = 'off'
    hip.shim_model_capacity.argtypes = [ctypes.c_size_t]
    hip.shim_model_capacity.restype = None
    hip.shim_model_capacity(256 << 30)
    started = time.monotonic()
    failed = []
    pending = {}
    count = len(todo)
    # Fork before starting scheduler threads. Each case owns its HIP globals and can abort independently.
    with tempfile.TemporaryDirectory() as temp:
        while todo or pending:
            while todo and len(pending) < jobs:
                case = todo.pop()
                tmp = Path(temp) / str(len(todo))
                tmp.mkdir()
                pid = os.fork()
                if not pid:
                    run_case(tmp, case)
                pending[pid] = case[2]['id'], tmp, time.monotonic()
            pid, status, usage = os.wait4(-1, 0)
            name, tmp, start = pending.pop(pid)
            print('FAIL' if status else 'PASS', name, f'{time.monotonic()-start:.2f}s',
                  f'{usage.ru_maxrss/1024:.0f}MiB', flush=True)
            if status:
                failed.append(name)
                print(f'{name} exited with {os.waitstatus_to_exitcode(status)}')
                print((tmp / 'log').read_text(errors='replace')[-6400:], flush=True)
            shutil.rmtree(tmp)
    print(f'{count} recipes, {len(failed)} failed, {jobs} workers, {time.monotonic()-started:.2f}s')
    if failed:
        sys.exit('Failed recipes: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
