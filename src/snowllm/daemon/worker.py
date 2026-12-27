# SPDX-License-Identifier: Apache-2.0
import json
import asyncio
import os
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from ..targets import Target
from ..telemetry import enabled, model_snapshot
from ..loading import LoadBatch
from ..serve.routing import RequestUsage
from .tasks import HISTORY_LIMIT


class LoadModel(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    id: str | None = Field(default=None, min_length=1, max_length=256)
    models_dir: str | None = None
    models_dirs: list[str] | None = Field(None, min_length=1)
    recipes_url: str | None = None
    timeout: float | None = Field(None, gt=0, allow_inf_nan=False)
    target: Target | None = None


class SelectModel(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1)
    force: bool = False


class BenchmarkReservation(SelectModel):
    instance: str | None = None
    model_id: str = Field(min_length=1, max_length=256)


class BatchLoad(LoadBatch):
    models_dir: str | None = None
    models_dirs: list[str] | None = Field(None, min_length=1)
    recipes_url: str | None = None
    timeout: float | None = Field(None, gt=0, allow_inf_nan=False)


def model_sources(body):
    sources = {'SNOWLLM_MODELS': body.models_dir, 'SNOWLLM_RECIPES_URL': body.recipes_url}
    if body.models_dirs is not None:
        sources['SNOWLLM_MODEL_DIRS'] = json.dumps(body.models_dirs)
    elif body.models_dir is not None and os.environ.get('SNOWLLM_MODEL_DIRS'):
        sources['SNOWLLM_MODEL_DIRS'] = None
    return sources


def configure(app, registry):
    app.state.registry = registry
    usage = app.state.request_usage = RequestUsage(HISTORY_LIMIT)
    from ..benchmark.lease import BenchmarkLease
    lease = app.state.benchmark = BenchmarkLease(registry)

    @app.post('/worker/benchmark/reserve')
    async def reserve_benchmark(body: BenchmarkReservation):
        try:
            return lease.reserve(body.id, body.model_id, body.instance)
        except (ValueError, RuntimeError, LookupError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get('/worker/benchmark/status')
    async def benchmark_status():
        return dict(id=lease.owner, idle=lease.idle(), started=lease.started)

    @app.post('/worker/benchmark/begin')
    async def begin_benchmark(body: SelectModel):
        try:
            row = lease.begin(body.id)
            from ..benchmark.provenance import native_identity
            runtime = registry.records[lease.model_id].state.engine.engine.runtime_config
            runtime['native'] = await asyncio.to_thread(native_identity)
            row['runtime_config'] = runtime
            return row
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/worker/benchmark/release')
    async def release_benchmark(body: SelectModel):
        try:
            await lease.release(body.id)
            return dict(status='released')
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    def with_usage(snapshot):
        if enabled():
            samples = {}
            for row in snapshot['models']:
                if row['state'] != 'ready':
                    continue
                state = registry.records[row['id']].state
                if getattr(state, 'model', None) is not None:
                    runtime = row.get('runtime_config') or {}
                    samples[row['instance']] = model_snapshot(state, runtime.get('gpu_arch'))
            snapshot['model_telemetry'] = samples
        return snapshot

    @app.get('/worker/status')
    async def status():
        return with_usage({**registry.snapshot(), 'request_usage': usage.snapshot(),
                           'benchmark_requests': list(usage.benchmark_requests.values())})

    @app.post('/worker/load')
    async def load(body: LoadModel):
        try:
            return with_usage(await registry.load(
                body.model,
                body.options,
                body.id,
                target=body.target,
                sources=model_sources(body), timeout=body.timeout,
            ))
        except (ValueError, RuntimeError, MemoryError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/worker/unload')
    async def unload(body: SelectModel):
        try:
            record = registry.records.get(body.id)
            # Keep only the CPU counters until in-flight requests have drained.
            acct = None
            if enabled() and record and record.state and not record.frozen:
                acct = getattr(record.state.engine.engine, 'acct', None)
            result = with_usage(await registry.unload(body.id, body.force))
            if acct is not None and 'model_telemetry' in result:
                result['model_telemetry'][record.instance] = dict(
                    prefill_tokens=acct.prefill_tokens, decode_tokens=acct.decode_tokens)
            return {**result, 'request_usage': usage.snapshot()}
        except (ValueError, RuntimeError, LookupError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/worker/load-many')
    async def load_many(body: BatchLoad):
        try:
            return with_usage(await registry.load_many(
                [item.model_dump() for item in body.models], sources=model_sources(body), timeout=body.timeout))
        except (ValueError, RuntimeError, MemoryError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/worker/default')
    async def default(body: SelectModel):
        try:
            return with_usage(registry.set_default(body.id))
        except (ValueError, RuntimeError, LookupError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/worker/load/cancel')
    async def cancel():
        raise HTTPException(409, 'a model load cannot be cancelled after it starts')


def main(argv):
    import uvicorn
    from ..cli import inference_app, parser
    from ..serve.registry import ModelRegistry
    from .logging import access_log_config

    p = parser()
    args = p.parse_args(argv)
    app = inference_app(p)
    source = getattr(args, 'model', None) or args.model_flag
    # Keep the recipe source so its defaults are resolved by the same builder as later loads.
    index = argv.index(source) if source else None
    options = argv[:index] + argv[index + 1 :] if source else []
    app.state.initial_model = (source, options) if source else None
    configure(app, ModelRegistry())
    uvicorn.run(app, host=args.host, port=args.port, log_level='info', log_config=access_log_config())
