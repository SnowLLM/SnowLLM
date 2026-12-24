# SPDX-License-Identifier: Apache-2.0
import asyncio
import gc
import logging
import os
import sys
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from collections.abc import Callable

from ..errors import NPU_UNAVAILABLE, is_fatal_gpu_error
from ..execution import ExecutionScheduler
from ..loading import LoadBatch, match_model_name, model_name_key
from ..targets import TARGETS, Target, normalize_target, resolve_target
from .state import validate_model_id

logger = logging.getLogger(__name__)


def _requested_served_name(source, options):
    from ..cli import parser
    try:
        names = parser().parse_args([source, *options]).served_model_name
    except SystemExit as exc:
        raise ValueError('invalid model load options') from exc
    return names[0].partition('=')[0] if names else None


@dataclass(frozen=True)
class ModelBackend:
    build: Callable
    dispose: Callable


@dataclass
class ModelRecord:
    id: str
    source: str
    options: list
    target: Target = 'gpu'
    instance: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: object = None
    phase: str = 'loading'
    active: int = 0
    error: str | None = None
    frozen: dict | None = None
    blocked_by: str | None = None
    implicit_id: bool = False

    @property
    def failure(self):
        if self.frozen is None and self.state and self.state.engine.error:
            return self.state.engine.error
        return self.error

    @property
    def status(self):
        if self.phase == 'ready' and self.failure:
            return 'failed'
        return self.phase

    def snapshot(self):
        if self.frozen is not None:
            return {**self.frozen, 'state': self.phase, 'active_requests': self.active,
                    'error': self.error or self.frozen['error']}
        engine = self.state.engine if self.state is not None else None
        memory = dict(getattr(engine, 'memory', {}) if engine else {})
        arena = getattr(getattr(getattr(engine, 'engine', None), 'runner', None), 'arena', None)
        if arena is not None and getattr(arena, 'shared_workspace', None) is not None:
            shared = arena.required_bytes
            memory['total'] = max(0, memory.get('total', 0) - shared)
            memory['workspace'] = max(0, memory.get('workspace', 0) - shared)
            memory['shared_workspace_bytes'] = shared
        return dict(
            id=self.id,
            implicit_id=self.implicit_id,
            source=self.source,
            options=list(self.options),
            target=self.target,
            instance=self.instance,
            state=self.status,
            active_requests=self.active,
            error=self.failure,
            blocked_by=self.blocked_by,
            aliases=list(self.state.aliases) if self.state else [],
            runtime_config=getattr(engine.engine, 'runtime_config', None) if engine else None,
            memory=memory,
            engine=asdict(engine.stats()) if engine else None,
            scheduling=engine.context.snapshot() if engine else None,
        )


class ModelRegistry:
    def __init__(self, builder=None, disposer=None, *, backends=None):
        self.schedulers = {target: ExecutionScheduler(target) for target in TARGETS}
        self.scheduler = self.schedulers['gpu']
        for target, scheduler in self.schedulers.items():
            scheduler.workspace.before_resize = lambda target=target: self._invalidate_target(target)
        self.records = {}
        self.default = None
        self.operation = None
        self._operation_task = None
        self._load_deadline = None
        self.builder = builder or self._build
        self.disposer = disposer or self._dispose
        self.backends = {
            'gpu': ModelBackend(
                lambda source, options, model_id, *, scheduler: self.builder(source, options, model_id),
                lambda state: self.disposer(state),
            ),
            **{normalize_target(key): value for key, value in (backends or {}).items()},
        }
        self.process_config = None
        self.closing = False
        self.runtime_overhead = None

    def acquire(self, name=None):
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError('model must be a nonempty string')
        record = self.records.get(name or self.default)
        if name and (record is None or record.state is None):
            record = next(
                (
                    item
                    for item in self.records.values()
                    if item.state and match_model_name(name, item.state.aliases) is not None
                ),
                record,
            )
        if record is None:
            if name:
                raise LookupError(f'unknown model: {name}')
            raise RuntimeError('no default model is ready')
        if (
            self.closing
            or self.schedulers[record.target].failed
            or record.status != 'ready'
        ):
            raise RuntimeError(
                self.schedulers[record.target].failed or record.failure or f'model {record.id} is {record.status}'
            )
        record.active += 1
        return record

    def snapshot(self):
        workspaces = {target: scheduler.workspace.snapshot() for target, scheduler in self.schedulers.items()}
        shared_bytes = sum(row['bytes'] for row in workspaces.values())
        shared_host = sum(scheduler.workspace.nbytes for scheduler in self.schedulers.values()
                          if scheduler.workspace.allocation == 'host')
        errors = {target: scheduler.failed for target, scheduler in self.schedulers.items() if scheduler.failed}
        rows = []
        for record in self.records.values():
            row = record.snapshot()
            if error := errors.get(record.target):
                row = {**row, 'state': 'failed', 'error': error}
            rows.append(row)
        failed = next(iter(errors.values()), None) if not any(
            row['target'] not in errors and row['state'] != 'failed' for row in rows
        ) else None
        return dict(
            default_model=self.default,
            models=rows,
            operation=self.operation,
            cancel_requested=False,
            worker_error=failed,
            target_errors=errors,
            queues={target: {**scheduler.snapshot(), 'available': target in self.backends}
                    for target, scheduler in self.schedulers.items()},
            process_config=self.process_config,
            memory=dict(
                tensor_bytes=shared_bytes + sum((row.get('memory') or {}).get('total', 0) for row in rows),
                shared_workspaces=workspaces,
                host_weight_bytes=sum(
                    (row.get('memory') or {}).get('host_weights', 0) for row in rows
                ),
                device_tensor_bytes=shared_bytes - shared_host + sum(
                    (row.get('memory') or {}).get('total', 0)
                    for row in rows
                    if (row.get('memory') or {}).get('allocation', 'GPU') != 'host'
                ),
                host_tensor_bytes=shared_host + sum(
                    (row.get('memory') or {}).get('host_weights', 0)
                    + (
                        (row.get('memory') or {}).get('total', 0)
                        if (row.get('memory') or {}).get('allocation') == 'host'
                        else 0
                    )
                    for row in rows
                ),
                graph_bytes=sum((row.get('memory') or {}).get('graph_bytes', 0) for row in rows),
                driver_graph_bytes=sum(
                    (row.get('memory') or {}).get('driver_graph_bytes', 0) for row in rows
                ),
                runtime_overhead_bytes=self.runtime_overhead,
                by_target={target: dict(
                    tensor_bytes=workspaces[target]['bytes'] + sum((row.get('memory') or {}).get('total', 0)
                                     for row in rows if row['target'] == target),
                    host_weight_bytes=sum((row.get('memory') or {}).get('host_weights', 0)
                                          for row in rows if row['target'] == target),
                ) for target in TARGETS},
            ),
        )

    async def load(self, source, options, model_id=None, *, sources=None, target=None, timeout=None):
        return await self.load_many([dict(model=source, options=options, id=model_id, target=target)],
                                    sources=sources, timeout=timeout)

    def _validate_loads(self, models):
        entries = [item.model_dump() for item in LoadBatch(models=models).models]
        keys = set()
        for item in entries:
            if not item['model'].strip():
                raise ValueError('model source must not be empty')
            item['target'] = resolve_target(item['options'], item['target'])
            if item['target'] not in self.backends:
                raise ValueError(NPU_UNAVAILABLE)
            if self.schedulers[item['target']].failed:
                raise RuntimeError(self.schedulers[item['target']].failed)
            validate_model_id(item['id'])
            request_key = item['id'] or item['model']
            key = request_key
            if not item['id'] and key not in self.records:
                candidates = [record for record in self.records.values()
                              if record.implicit_id and record.status == 'failed'
                              and record.source == request_key and record.target == item['target']]
                if candidates:
                    name = _requested_served_name(request_key, item['options'])
                    matches = [record.id for record in candidates if record.id == name or
                               (name is None and _requested_served_name(record.source, record.options) is None)]
                    if len(matches) == 1:
                        key = matches[0]
            item['key'] = key
            batch_keys = {request_key, key}
            if item['id']:
                batch_keys.add(model_name_key(key))
            if not keys.isdisjoint(batch_keys):
                raise ValueError(f'duplicate model in load batch: {key}')
            keys.update(batch_keys)
            if any((key == record.id or item['id'] and record.state and match_model_name(key, record.state.aliases))
                   and record.status not in ('failed', 'skipped') for record in self.records.values()):
                raise ValueError(f'model id or alias is already loaded: {key}')
        return entries

    def _check_load(self):
        if self.closing:
            raise RuntimeError('model loading cancelled')
        if self._load_deadline is not None and time.monotonic() >= self._load_deadline:
            raise TimeoutError('model loading timed out')

    async def load_many(self, models, *, sources=None, timeout=None):
        if self.closing or self.operation:
            raise ValueError('a model operation is already in progress')
        entries = self._validate_loads(models)
        targets = {item['target'] for item in entries}
        parked = [record for record in self.records.values()
                  if record.target in targets and record.state and record.status == 'ready']
        created = []
        drained = False
        stopped_by = None
        queued = []
        for item in entries:
            key = item['key']
            previous = self.records.get(key)
            if previous and previous.state:
                continue
            record = ModelRecord(key, item['model'], list(item['options']),
                                 target=item['target'], phase='queued', implicit_id=item['id'] is None)
            self.records[record.id] = record
            queued.append(record)
        self.operation = dict(kind='load', model=entries[0]['id'] or entries[0]['model'],
                              target=entries[0]['target'], stage='draining', total=len(entries), index=0,
                              started=time.time())
        self._load_deadline = None if timeout is None else time.monotonic() + timeout
        self._operation_task = asyncio.current_task()
        for record in parked:
            record.phase = 'draining'
        for target in targets:
            self.schedulers[target].defer_capture = True
        try:
            while any(record.active or record.state.engine.busy for record in parked):
                self._check_load()
                await asyncio.sleep(0.02)
            drained = True
            for index, item in enumerate(entries, 1):
                self._check_load()
                key = item['key']
                self.operation.update(model=key, target=item['target'], stage='loading', index=index)
                try:
                    previous = self.records[key]
                    if previous.state and previous.status == 'failed':
                        previous.phase, previous.error = 'failed', previous.failure
                        if await self._release(previous):
                            raise asyncio.CancelledError
                        self._check_load()
                        self.operation.update(target=item['target'], stage='loading')
                    created.append(await self._load_one(item, sources))
                except Exception as exc:
                    stopped_by = key, str(exc)
                    record = self.records.get(stopped_by[0])
                    if record is not None and record.phase == 'queued':
                        record.phase, record.error = 'failed', str(exc)
                        logger.exception('Failed to start loading model %r: %s', record.id, exc)
                    raise
        finally:
            for record in queued:
                if record.phase == 'queued' and self.records.get(record.id) is record:
                    record.phase = 'skipped'
                    record.blocked_by = stopped_by[0] if stopped_by else None
                    record.error = (f'Not attempted: batch stopped after {stopped_by[0]!r} failed: {stopped_by[1]}'
                                    if stopped_by else 'Not attempted: loading stopped before this model was built')
                    logger.warning('Skipped model %r: %s', record.id, record.error)
            async def finish():
                self.operation['stage'] = 'capturing'
                try:
                    if drained:
                        await self._initialize_models(parked + created)
                    else:
                        for record in parked:
                            record.phase = 'ready'
                finally:
                    for target in targets:
                        self.schedulers[target].defer_capture = False
                    self.operation = None
                    self._operation_task = None
                    self._load_deadline = None
            task = asyncio.create_task(finish())
            cancelled = False
            while True:
                try:
                    await asyncio.shield(task)
                    break
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
        if self.closing:
            raise RuntimeError('model loading cancelled')
        return {**self.snapshot(), 'loaded': {
            item['id'] or item['model']: {'id': record.id, 'instance': record.instance}
            for item, record in zip(entries, created)}}

    async def _load_one(self, item, sources):
        source, options, model_id, target = (item[key] for key in ('model', 'options', 'id', 'target'))
        scheduler, backend = self.schedulers[target], self.backends[target]
        key = item['key']
        if any(other.state and (key == other.id or model_id and match_model_name(key, other.state.aliases))
               for other in self.records.values()):
            raise ValueError(f'model id or alias is already loaded: {key}')
        record = ModelRecord(key, source, list(options), target=target, implicit_id=model_id is None)
        self.records[key] = record
        state = None
        try:
            def build_model():
                import os
                for name, value in (sources or {}).items():
                    if name not in ('SNOWLLM_MODELS', 'SNOWLLM_MODEL_DIRS', 'SNOWLLM_RECIPES_URL'):
                        raise ValueError('unknown model source setting')
                    if value is None and name == 'SNOWLLM_MODEL_DIRS':
                        os.environ.pop(name, None)
                    if value is not None:
                        os.environ[name] = value
                return backend.build(source, options, model_id, scheduler=scheduler)

            build = asyncio.create_task(scheduler.run(build_model))
            cancelled = False
            while True:
                try:
                    state = await asyncio.shield(build)
                    break
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
            name = state.model_name
            aliases = {model_name_key(alias) for alias in (*state.aliases, name)}
            if any(other is not record and other.state and
                   any(model_name_key(alias) in aliases for alias in (*other.state.aliases, other.id))
                   for other in self.records.values()):
                raise ValueError('model id or aliases conflict with a loaded model; choose a unique id')
            self._check_load()
            if target == 'gpu' and self.process_config is None:
                self.process_config = state.engine.process_config
            del self.records[key]
            record.id = model_id or name
            record.state = state
            state.engine.context.name = record.id
            self.records[record.id] = record
            if self.default == key or (
                self.default is None and sum(row.state is not None for row in self.records.values()) == 1
            ):
                self.default = record.id
            return record
        except BaseException as exc:
            logger.error('Failed to load model %r (source=%r, target=%s): %s',
                         record.id, source, target, exc, exc_info=True)
            if state is not None:
                await state.engine.close()
                await scheduler.run(lambda: backend.dispose(state), context=state.engine.context)
            record.phase, record.error = 'failed', str(exc)
            raise

    def _invalidate_target(self, target):
        for record in self.records.values():
            if record.target == target and record.state:
                engine = record.state.engine.engine
                if hasattr(engine, 'invalidate_graphs'):
                    engine.invalidate_graphs()
                record.state.engine.memory.update(graph_bytes=0, driver_graph_bytes=0)
        gc.collect()

    @staticmethod
    def _capture_record(record):
        engine = record.state.engine.engine
        if hasattr(engine, 'capture_graphs'):
            record.state.engine.context.activate()
            engine.capture_graphs()
            budget = engine.runner.budget
            record.state.engine.memory.update(graph_bytes=budget.retained_bytes,
                                              driver_graph_bytes=budget.driver_bytes)

    async def _initialize_models(self, records):
        first_error = None
        for record in records:
            if self.closing:
                return
            scheduler = self.schedulers[record.target]
            try:
                if record.phase == 'loading':
                    self._check_load()
                await scheduler.run(lambda record=record: self._capture_record(record))
            except Exception as exc:
                record.phase, record.error = 'failed', f'graph initialization failed: {exc}'
                record.state.engine.error = record.error
                first_error = first_error or exc
        if self.closing:
            return
        for record in records:
            if record.phase == 'failed':
                continue
            if error := self.schedulers[record.target].failed:
                record.phase, record.error = 'failed', error
                continue
            if record.phase == 'loading':
                try:
                    self._check_load()
                    record.state.engine.start()
                except Exception as exc:
                    record.phase, record.error = 'failed', f'engine start failed: {exc}'
                    record.state.engine.error = record.error
                    first_error = first_error or exc
                    continue
            record.phase = 'ready'
        if first_error is not None:
            raise first_error

    def _build(self, source, options, model_id):
        import torch
        from .. import cli, capacity
        from ..host_alloc import enabled
        from .._platform import release_device_cache
        from ..capacity import MemoryBudget

        gc.collect()
        release_device_cache()
        try:
            p, args, path, recipe = cli.prepare([source, *options], managed=True)
        except SystemExit as exc:
            raise ValueError('invalid model load options') from exc
        if (args.enable_profiler and sys.platform == 'linux' and torch.version.hip
                and os.environ.get('HSA_TOOLS_DISABLE_REGISTER') == '1'):
            raise ValueError(
                'ROCm profiling requires tool registration at worker startup. '
                'Unload all models and load the model with profiling enabled first, '
                'or restart the Web UI with HSA_TOOLS_DISABLE_REGISTER=0.'
            )
        if recipe and getattr(recipe, 'runtime', 'llm') == 'mineru' and any(
            item.state and getattr(item.state.engine, 'mineru', None) is not None
            for item in self.records.values()
        ):
            raise ValueError('this worker already has a MinerU model bundle loaded')
        if self.process_config is not None:
            shared = self.process_config['budget']
            flags = {value.split('=', 1)[0] for value in options}
            for group, names in (
                (
                    {'--max-gpu-mem', '--gpu-memory-utilization'},
                    ('max_gpu_mem_util', 'max_gpu_mem_gib'),
                ),
                ({'--max-host-mem'}, ('max_host_mem_util', 'max_host_mem_gib')),
                ({'--max-disk-offload'}, ('max_disk_mem_gib',)),
            ):
                if not flags & group:
                    for name in names:
                        setattr(args, name, shared[name])
            if not flags & {'--host-alloc', '--no-host-alloc'}:
                args.host_alloc = self.process_config['host_alloc']
        limits = MemoryBudget(
            args.max_gpu_mem_util,
            args.max_host_mem_util,
            args.max_host_mem_gib,
            max_gpu_mem_gib=args.max_gpu_mem_gib,
            max_disk_mem_gib=args.max_disk_mem_gib,
        )
        budget_config = asdict(limits)
        if budget_config['max_gpu_mem_util'] is None and budget_config['max_gpu_mem_gib'] is None:
            from ..defaults import DEFAULT_GPU_UTIL

            budget_config['max_gpu_mem_util'] = DEFAULT_GPU_UTIL
        config = dict(budget=budget_config, host_alloc=args.host_alloc)
        if self.process_config is not None and config != self.process_config:
            raise ValueError(
                'GPU/host memory limits, disk limit and host allocation mode are shared by this worker; use the same settings for all models'
            )
        if enabled() and not args.host_alloc:
            raise ValueError('host allocation mode cannot change until the GPU worker restarts')
        if model_id:
            args.served_model_name = [model_id, *(args.served_model_name or [])]
        from pathlib import Path

        aliases = {
            model_name_key(name.partition('=')[0])
            for name in args.served_model_name
            or [recipe.serve_as if recipe and recipe.serve_as else Path(path).name]
        }
        if any(
            record.state and any(model_name_key(alias) in aliases for alias in (*record.state.aliases, record.id))
            for record in self.records.values()
        ):
            raise ValueError('model id or aliases conflict with a loaded model; choose a unique id')
        disk_limit = limits.disk_limit()
        if disk_limit is not None:
            used = sum(
                (record.state.engine.engine.runtime_config or {}).get(
                    'disk_offloaded_weight_bytes', 0
                )
                for record in self.records.values()
                if record.state is not None and record.target == 'gpu'
            )
            args.max_disk_mem_gib = max(0, disk_limit - used) / (1 << 30)
        if self.runtime_overhead is None:
            from .._platform import device_mem_info

            free, total = device_mem_info()
            self.runtime_overhead = max(0, total - free - torch.cuda.memory_reserved())
        from ..ops._common import capture_host_mappings, release_unused_host_mappings
        previous_budget = capacity.budget
        rng = torch.random.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state()
        state = None
        fatal = False
        try:
            with capture_host_mappings() as mappings:
                state = cli.build_prepared(args, path, recipe, scheduler=self.scheduler)
            state.engine._host_mappings = mappings
            state.engine.process_config = config
            budget = state.engine.engine.runner.budget
            state.engine.memory.update(
                graph_bytes=budget.retained_bytes, driver_graph_bytes=budget.driver_bytes
            )
            return state
        except BaseException as exc:
            # Exception frame locals must not retain a failed builder's weights.
            error, seen = exc, set()
            while error is not None and id(error) not in seen:
                seen.add(id(error))
                fatal = fatal or is_fatal_gpu_error(str(error))
                traceback.clear_frames(error.__traceback__)
                error = error.__cause__ or error.__context__
            if state is not None and not fatal:
                self._dispose(state)
            raise
        finally:
            torch.random.set_rng_state(rng)
            if not fatal:
                torch.cuda.set_rng_state(gpu_rng)
                if self.process_config is not None:
                    capacity.configure(previous_budget)
                gc.collect()
                release_unused_host_mappings(mappings)
                if state is None:
                    from .. import device_alloc
                    device_alloc.trim()
                else:
                    release_device_cache()

    @staticmethod
    def _dispose(state):
        import torch
        from .. import device_alloc

        engine = state.engine.engine
        mappings = getattr(state.engine, '_host_mappings', None)
        torch.cuda.current_stream().synchronize()
        if getattr(state.engine, 'mineru', None) is not None:
            state.engine.mineru.close()
        if hasattr(engine.runner, '_discard_pools'):
            engine.runner._discard_pools()
        for obj in (engine, state.engine):
            for name in list(vars(obj)):
                if name in ('scheduler', 'context', '_owns_scheduler', 'error'):
                    continue
                setattr(obj, name, None)
        for name in ('model', 'processor', 'tokenizer'):
            object.__setattr__(state, name, None)
        gc.collect()
        if mappings:
            from ..ops._common import release_unused_host_mappings
            release_unused_host_mappings(mappings)
        device_alloc.trim()

    async def _release(self, record):
        state = record.state
        engine = state.engine
        scheduler, backend = self.schedulers[record.target], self.backends[record.target]
        previous_phase = record.phase
        self.operation.update(target=record.target, stage='draining')
        while True:
            if self.operation['kind'] == 'load':
                self._check_load()
            if not record.active and (record.frozen is not None or not engine.busy):
                break
            await asyncio.sleep(0.02)
        record.frozen = record.snapshot()
        self.operation['stage'] = record.phase = 'unloading'

        async def release():
            await engine.close()
            await scheduler.run(lambda: backend.dispose(state), context=engine.context)

        task = asyncio.create_task(release())
        cancelled = False
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            task.result()
        except BaseException as exc:
            record.phase, record.error = 'failed', f'unload failed: {exc}'
            raise
        record.state = record.frozen = None
        record.phase = previous_phase
        return cancelled

    async def unload(self, model_id, force=False):
        if self.operation:
            raise ValueError('a model operation is already in progress')
        record = self.records.get(model_id)
        if record is None:
            raise LookupError(f'unknown model: {model_id}')
        self.operation = dict(kind='unload', model=model_id, target=record.target, stage='draining', started=time.time())
        previous_phase = record.phase
        record.phase = 'draining'
        self._operation_task = asyncio.current_task()
        try:
            cancelled = False
            if record.state:
                if force and record.frozen is None:
                    record.state.engine.cancel_all()
                cancelled = await self._release(record)
            del self.records[model_id]
            if self.default == model_id:
                self.default = None
            if cancelled:
                raise asyncio.CancelledError
            return self.snapshot()
        except BaseException:
            if record.phase == 'draining':
                record.phase = previous_phase
                if force and previous_phase == 'ready' and record.state:
                    record.state.engine.accepting = True
            raise
        finally:
            self.operation = None
            self._operation_task = None

    def set_default(self, model_id):
        record = self.acquire(model_id)
        record.active -= 1
        self.default = record.id
        return self.snapshot()

    async def close(self):
        self.closing = True
        for record in self.records.values():
            if record.state and record.frozen is None:
                record.state.engine.cancel_all()
        task = self._operation_task
        if task and task is not asyncio.current_task():
            try:
                await asyncio.shield(task)
            except (Exception, asyncio.CancelledError):
                pass
        for record in self.records.values():
            if record.state:
                record.frozen = record.snapshot()
                record.phase = 'unloading'
                await record.state.engine.close()
                scheduler = self.schedulers[record.target]
                if not scheduler.failed:
                    await scheduler.run(
                        lambda: self.backends[record.target].dispose(record.state), context=record.state.engine.context
                    )
        self.records.clear()
        await asyncio.gather(*(scheduler.close() for scheduler in self.schedulers.values()))
