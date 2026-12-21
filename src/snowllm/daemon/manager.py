# SPDX-License-Identifier: Apache-2.0
import asyncio
from dataclasses import asdict
import json
from itertools import count
import shutil
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import sys
import uuid

import httpx
from .._rocm import profiler_requested
from .._platform import worker_startupinfo
from ..auth import ADMIN_KEY_ENV, API_KEY_ENV
from ..updates import Update
from ..errors import NPU_UNAVAILABLE, is_capacity_error
from ..defaults import DEFAULT_PROFILER_DIR
from ..telemetry import Telemetry, enabled as telemetry_enabled, announce_opt_out
from ..config import (models_directory, models_directories, normalize_model_directories,
                      read_config, write_config, recipes_source, disk_offload_directory, normalize_expert_cache_dirs,
                      library_path, bundled_library_path, DEFAULT_RECIPES_URL)
from .host_metrics import ResourceHistory
from .tasks import TaskQueue


class ModelDirectoryConflict(ValueError):
    def __init__(self, template, *paths):
        self.template = template
        self.paths = list(map(str, paths))
        super().__init__(template.format(*self.paths))


class DaemonManager:
    def __init__(self, config: Path, load_timeout: float = 600,
                 models_dir: str | list[str] | None = None):
        self.config_path = config.expanduser().resolve()
        self.config = read_config(self.config_path)
        if not self.config_path.exists():
            # Persist the built-in default, not a temporary environment/CLI override.
            self.config = {"models_dir": str(Path("~/models").expanduser().resolve()),
                           "recipes_url": DEFAULT_RECIPES_URL, "library_path": None}
            write_config(self.config_path, self.config)
        self.load_timeout = load_timeout
        self.inference_url = "http://127.0.0.1:8000"
        self.inference_auth_enabled = False
        self.models_override = models_dir
        self.process = None
        self.download = None
        self.download_recipe = None
        self.download_root = None
        self.last_load = None
        self.runtime_config = None
        self.update = Update()
        self.progress_path = self.config_path.parent / "download-progress.json"
        self.task = None
        self.transition_stage = None
        self.state = "idle"
        self.model = None
        self.models = []
        self._snapshot_order = count(1)
        self._applied_snapshot = 0
        self.default_model = None
        self.operation = None
        self.shared_worker = False
        self.cancel_requested = False
        self.process_config = None
        self.memory = {}
        self.queues = {}
        self.target_errors = {}
        self.load_advice = None
        self._load_advice_shown = False
        self.instance = uuid.uuid4().hex
        self.error = None
        self.backend = None
        self.active = 0
        self.lock = asyncio.Lock()
        self.closing = False
        self.storage_busy = False
        self.telemetry = None
        self.load_count = 0
        self._loaded_instances = set()
        self.resource_history = ResourceHistory(
            self.config.get("record_resource_history", False),
            path=self.config_path.with_suffix(".resource-history.json"),
        )
        self.jobs = TaskQueue()
        from ..benchmark.jobs import BenchmarkJobs
        self.benchmarks = BenchmarkJobs(self)
        self.log_path = self.config_path.parent / "inference.log"
        self.download_log = self.config_path.parent / "download.log"
        self._has_inference_log = False
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5), trust_env=False)

    def start_telemetry(self):
        sandbox = os.getenv("SNOWLLM_SANDBOX_CHILD") == "1"
        if os.getenv("SNOWLLM_TELEMETRY_CHILD") == "1" and not sandbox:
            return
        if not telemetry_enabled(self.config_path):
            announce_opt_out()
        elif self.telemetry is None:
            self.telemetry = Telemetry(self._telemetry_samples, local_only=sandbox)
            self.telemetry.start()

    async def _telemetry_samples(self):
        if not self.shared_worker:
            return await self.telemetry_sample()
        backend = self.backend
        if backend:
            response = await self.client.get(backend + "/worker/status", timeout=1)
            response.raise_for_status()
            if backend == self.backend:
                samples = response.json().get("model_telemetry")
                if samples is None and len(self._loaded_instances) == 1:
                    return await self.telemetry_sample()
                return samples

    async def telemetry_sample(self):
        backend = self.backend
        if not backend:
            return None
        response = await self.client.get(backend + "/health", timeout=1)
        response.raise_for_status()
        if backend == self.backend:
            return response.json().get("telemetry")

    @property
    def models_dir(self):
        return str(models_directory(self.config_path, self.config, self.models_override)[0])

    @property
    def models_dirs(self):
        return list(map(str, models_directories(self.config_path, self.config, self.models_override)[0]))

    def worker_state(self):
        if (self.backend and self.process and self.transition_stage is None
                and not self.closing and self.process.poll() is not None):
            self._record_worker_exit()
        return self.state

    def status(self):
        self.worker_state()
        directories, source = models_directories(self.config_path, self.config, self.models_override)
        directory = directories[0]
        offload = disk_offload_directory(self.config_path, self.config)
        recipe_url, recipe_source = recipes_source(self.config_path, self.config)
        library, lib_source = library_path(self.config_path, self.config)
        progress = None
        if self.download:
            try:
                progress = json.loads(self.progress_path.read_text())
            except (OSError, ValueError):
                pass
        return dict(tasks=self.task_snapshot(), benchmark=(dict(id=self.benchmarks.current['id'], state=self.benchmarks.current['state'])
                               if self.benchmarks.busy else None), load_advice=self.load_advice, process_config=self.process_config, memory=self.memory, queues=self.queues, target_errors=self.target_errors, cancel_requested=self.cancel_requested, models=self.models, default_model=self.default_model, operation=self.operation, last_load=self.last_load, runtime_config=self.runtime_config, update=asdict(self.update), state=self.state, model=self.model, error=self.error,
                    error_kind="capacity" if self.error and is_capacity_error(self.error) else None,
                    inference_url=self.inference_url, inference_auth_enabled=self.inference_auth_enabled,
                    active_requests=self.active, models_dir=str(directory),
                    models_dirs=list(map(str, directories)),
                    disk_offload_dir=str(offload) if offload else None,
                    moe_cache_dirs=self.config.get("moe_cache_dirs"),
                    moe_cache_dirs_override=os.environ.get('SNOWLLM_MOE_CACHE_DIRS') or None,
                    config_file=str(self.config_path),
                    saved_models_dir=self.config.get("models_dir"),
                    saved_models_dirs=self.config.get('models_dirs'),
                    models_dir_source=source,
                    recipes_url=recipe_url, recipes_url_source=recipe_source,
                    saved_recipes_url=self.config.get("recipes_url"),
                    library_path=library or bundled_library_path(), library_path_source=lib_source,
                    saved_library_path=self.config.get("library_path"),
                    enable_profiler=self.config.get("enable_profiler", False),
                    profiler_dir_override=os.environ.get("SNOWLLM_TORCH_PROFILER_DIR") or None,
                    pid=self.process.pid if self.process else None,
                    download=(dict(recipe=self.download_recipe, pid=self.download.pid,
                                   exit_code=self.download.poll(), progress=progress, log=str(self.download_log))
                              if self.download else None), log=str(self.log_path))

    def configure(self, directory=None, **settings):
        self.ensure_no_benchmark()
        updated = dict(self.config)
        directories = settings.pop('models_dirs', None)
        if directories is not None or directory is not None:
            if self.storage_busy:
                raise ValueError("wait for model deletion to finish before changing model directories")
            if directories is not None and not isinstance(directories, list):
                raise ValueError('models_dirs must be a list of paths')
            paths = normalize_model_directories(directories if directories is not None else directory,
                                                self.config_path.parent)
            if directories is not None and directory is not None and normalize_model_directories(
                    directory, self.config_path.parent)[0] != paths[0]:
                raise ValueError('models_dir must match the first models_dirs entry')
            roots = set(paths)
            for path in paths:
                for parent in path.parents:
                    if parent in roots:
                        raise ModelDirectoryConflict(
                            'Cannot save. Model directory "{0}" is inside "{1}". Choose separate directories.',
                            path, parent)
                if path.exists() and not path.is_dir():
                    raise ValueError(f'model directory is not a directory: {path}')
            path = paths[0]
            path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=path):
                pass
            updated["models_dir"] = str(path)
            if directories is None:
                updated.pop('models_dirs', None)
            else:
                updated['models_dirs'] = list(map(str, paths))
        for key, value in settings.items():
            if key in ("enable_profiler", "record_resource_history"):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a boolean")
                updated[key] = value
                continue
            if key == "library_path" and (self.backend or self.jobs.busy) and value != self.config.get(key):
                raise ValueError("unload all models before changing the kernel library")
            if key not in ("recipes_url", "library_path", "disk_offload_dir", "moe_cache_dirs"):
                raise ValueError(f"unknown setting: {key}")
            if value is None or value == "":
                updated.pop(key, None)
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string")
            value = value.strip()
            # Validate the saved value independently of any environment override.
            if key == "moe_cache_dirs":
                value = normalize_expert_cache_dirs(value, self.config_path.parent)
                for directory in value.split(os.pathsep):
                    Path(directory).mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryFile(dir=directory):
                        pass
            elif key != "recipes_url" or not value.startswith(("http://", "https://")):
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = self.config_path.parent / path
                path = path.resolve()
                if key == "disk_offload_dir":
                    path.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryFile(dir=path):
                        pass
                elif not path.is_file():
                    raise ValueError(f"{key} file does not exist: {path}")
                value = str(path)
            updated[key] = value
        write_config(self.config_path, updated)
        self.config = updated
        self.resource_history.set_enabled(updated.get("record_resource_history", False))
        return self.status()

    def read_log(self, download=False):
        available = self.download is not None if download else self._has_inference_log
        if not available:
            return ""
        path = self.download_log if download else self.log_path
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 65536))
                return stream.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def worker_error(self):
        text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', self.read_log())
        for line in reversed(text.splitlines()):
            if re.match(r'^(?:snowllm(?:: error)?|[\w.]+(?:Error|Exception)):\s*', line):
                return line[:2048]
        return f"inference exited with code {self.process.returncode}; see {self.log_path}"

    def _record_worker_exit(self):
        if self.telemetry:
            self.telemetry.reconcile(set(), {})
        self._loaded_instances.clear()
        self.error = self.worker_error()
        self.state = 'failed'
        self.shared_worker = False
        self.backend = self.operation = None
        self.queues = {}
        self.models = [{**row, 'state': 'failed', 'error': self.error} for row in self.models]

    def spawn(self, args, log):
        env = os.environ.copy()
        env.pop(ADMIN_KEY_ENV, None)
        env.pop(API_KEY_ENV, None)
        env["SNOWLLM_CONFIG"] = str(self.config_path)
        env["SNOWLLM_MODELS"] = self.models_dir
        env['SNOWLLM_MODEL_DIRS'] = json.dumps(self.models_dirs)
        env["SNOWLLM_RECIPES_URL"] = recipes_source(self.config_path, self.config)[0]
        # Only the supervisor sends telemetry; workers expose local counters.
        env["SNOWLLM_TELEMETRY_CHILD"] = "1"
        env["SNOWLLM_NO_UPDATE_CHECK"] = "1"
        configured_library, _ = library_path(self.config_path, self.config)
        if configured_library:
            env["SNOWLLM_LIB"] = configured_library
        if args and args[0] == "pull":
            env["SNOWLLM_DOWNLOAD_PROGRESS"] = str(self.progress_path)
        else:
            env.pop("SNOWLLM_DOWNLOAD_PROGRESS", None)
        command = [sys.executable, "-m", "snowllm.cli", *args]
        if args and args[0] != 'pull':
            if self.config.get("moe_cache_dirs") and not env.get("SNOWLLM_MOE_CACHE_DIRS"):
                env["SNOWLLM_MOE_CACHE_DIRS"] = self.config["moe_cache_dirs"]
            if self.config.get("enable_profiler"):
                env["SNOWLLM_TORCH_PROFILER_DIR"] = env.get("SNOWLLM_TORCH_PROFILER_DIR") or DEFAULT_PROFILER_DIR
                env.pop("HSA_TOOLS_DISABLE_REGISTER", None)
            command.append('--managed-worker')
            wrapper = Path.home() / 'withgpu' / 'withgpu'
            if wrapper.is_file():
                command = [str(wrapper), *command]
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as output:
            return subprocess.Popen(command, startupinfo=worker_startupinfo(), stdout=output, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=os.name != "nt")

    async def stop_process(self, proc):
        if proc is None:
            return
        # Kill the entire group even if the leader exited.
        def terminate(sig):
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True)
                else:
                    os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        terminate(signal.SIGTERM)
        try:
            await asyncio.wait_for(asyncio.to_thread(proc.wait), 15)
        except asyncio.TimeoutError:
            terminate(getattr(signal, "SIGKILL", signal.SIGTERM))
            await asyncio.to_thread(proc.wait)
        if os.name != "nt":
            terminate(signal.SIGKILL)

    def ensure_no_benchmark(self):
        if self.benchmarks.busy:
            raise ValueError("wait for the benchmark to finish or cancel it")

    def task_snapshot(self):
        rows = self.jobs.snapshot()
        for row in rows:
            if (self.jobs.active and row['id'] == self.jobs.active['id']
                    and row['kind'] in ('load', 'unload') and self.operation
                    and row['state'] != 'cancelling'):
                if self.operation.get('stage') == 'draining':
                    row.update(state='waiting', wait_reason='active_requests')
                row['stage'] = self.operation.get('stage')
            elif (self.jobs.active and row['id'] == self.jobs.active['id']
                  and self.transition_stage == 'waiting' and row['state'] != 'cancelling'):
                row.update(state='waiting', wait_reason='active_requests')
        return rows

    async def _submit_model_job(self, kind, payload, *, legacy=False):
        async with self.lock:
            if self.closing or self.storage_busy:
                raise ValueError('a storage operation is running or the service is shutting down')
            first = payload.get('models', [{}])[0]
            model = payload.get('id') or payload.get('model') or first.get('id') or first.get('model')
            record = next((row for row in self.models if row['id'] == model), None)
            instance = (record or {}).get('instance') if kind == 'unload' else None
            target = payload.get('target') or (record or {}).get('target') or first.get('target')

            async def run(job):
                self.error = None
                self.cancel_requested = False
                if instance and not any(row['id'] == model and row.get('instance') == instance for row in self.models):
                    raise ValueError('the queued operation refers to a model instance that is no longer loaded')
                if legacy:
                    await self._switch_now(payload['model'], payload['options'], payload['force'],
                                           all_models=payload['all_models'])
                    if self.error:
                        raise RuntimeError(self.error)
                    if kind == 'load' and self.shared_worker and len(self.models) == 1:
                        ready, = self.models
                        job['loaded'] = {model: {'id': ready['id'], 'instance': ready['instance']}}
                    return
                if kind == 'load':
                    self.last_load = ({'models': payload['models']} if 'models' in payload else
                                      {key: payload[key] for key in ('model', 'options', 'id', 'target')})
                    self._advise_batch_load()
                if kind == 'unload' and (not self.backend or not self.process or self.process.poll() is not None):
                    await self._remove_stopped_model(model)
                    return
                self.operation = dict(kind=kind, model=model, target=target or 'gpu', stage='queued')
                loaded = await self._model_operation(kind, payload)
                if kind == 'load':
                    job['loaded'] = loaded or {}

            row, _ = self.jobs.submit(kind, model, target, run)
            if kind == 'load':
                row['models'] = [dict(id=item.get('id'), model=item['model'], target=item.get('target'))
                                 for item in payload.get('models', [payload])]
                row['targets'] = sorted({item['target'] for item in row['models'] if item['target']})
            self.task = self.jobs.runner
        return {**self.status(), 'task_id': row['id']}

    async def switch(self, model, options, force=False, *, all_models=False):
        from ..targets import resolve_target
        if any(not isinstance(value, str) for value in options):
            raise ValueError('options must be strings')
        if any(value.split('=', 1)[0] in ('--host', '--port', '--model', '--managed-worker') for value in options):
            raise ValueError('--host, --port and --model are managed by the daemon')
        target = resolve_target(options) if model is not None else None
        if target == 'npu':
            raise ValueError(NPU_UNAVAILABLE)
        return await self._submit_model_job('load' if model is not None else 'unload',
            dict(model=model, options=list(options), force=force, all_models=all_models, target=target), legacy=True)

    async def _switch_now(self, model, options, force=False, *, all_models=False):
        async with self.lock:
            self.ensure_no_benchmark()
            if (self.process and self.process.poll() is None
                    and len([row for row in self.models if row.get("runtime_config")]) > 1
                    and not (model is None and all_models)):
                raise ValueError("multiple models are loaded; use `snowllm unload MODEL_ID` or "
                                 "`snowllm unload --all`; use `snowllm load MODEL` to add a model")
            if self.closing:
                raise ValueError("a model transition is already in progress")
            if model is not None:
                self._advise_batch_load()
            if model is not None:
                self.last_load = dict(model=model, options=list(options), force=force)
            self.state = "draining"
            self.transition_stage = "waiting"
            self.error = None
        await self.transition(model, options, force)

    async def transition(self, model, options, force):
        try:
            while self.active and not force:
                await asyncio.sleep(.1)
            self.transition_stage = "stopping"
            if self.telemetry:
                await self.telemetry.unloading()
            await self.stop_process(self.process)
            self.process = None
            self.backend = None
            self.models = []
            self.default_model = None
            self.shared_worker = False
            self.process_config = None
            self.memory = {}
            self.queues = {}
            self.target_errors = {}
            self.model = model
            self.runtime_config = None
            if model is None:
                self.state = "idle"
                return
            self.state = "loading"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.backend = f"http://127.0.0.1:{port}"
            self.process = self.spawn([model, *options, "--host", "127.0.0.1", "--port", str(port)], self.log_path)
            self._has_inference_log = True
            deadline = asyncio.get_running_loop().time() + self.load_timeout
            while asyncio.get_running_loop().time() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(self.worker_error())
                try:
                    response = await self.client.get(self.backend + "/health", timeout=1)
                    if response.status_code == 200:
                        data = response.json()
                        self.runtime_config = data.get("runtime_config")
                        self.state = "ready"
                        if "models" in data:
                            self.shared_worker = True
                            self.accept_snapshot(data)
                        else:
                            self.load_count += 1
                            if self.telemetry:
                                self.telemetry.loaded(data.get("telemetry"))
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(.25)
            raise RuntimeError(f"model loading timed out after {self.load_timeout:g}s; see {self.log_path}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.error = str(exc)
            self.state = "failed"
            await self.stop_process(self.process)
            self.process = None
            self.backend = None
        finally:
            self.transition_stage = None

    def accept_snapshot(self, snapshot, *, order=None):
        order = next(self._snapshot_order) if order is None else order
        if order < self._applied_snapshot:
            return False
        self._applied_snapshot = order
        for task_id, metrics in snapshot.get('request_usage', {}).items():
            task = self.jobs.records.get(task_id)
            if task and task['kind'] == 'inference':
                task['metrics'] = metrics
        self.models = snapshot.get('models', [])
        # An existing model can return to ready after another model's graph capture.
        instances = {row['instance'] for row in self.models
                     if row.get('instance') and row['state'] not in ('failed', 'skipped')}
        self._loaded_instances.intersection_update(instances)
        samples = snapshot.get('model_telemetry', {})
        if self.telemetry:
            self.telemetry.reconcile(instances, samples)
        for row in self.models:
            instance = row.get('instance')
            if not instance or row['state'] != 'ready' or instance in self._loaded_instances:
                continue
            self._loaded_instances.add(instance)
            self.load_count += 1
            if self.telemetry:
                data = samples.get(instance)
                if data is None and row['id'] == snapshot.get('default_model'):
                    data = snapshot.get('telemetry')
                self.telemetry.loaded(data, instance)
        self.process_config = snapshot.get('process_config')
        self.memory = snapshot.get('memory', {})
        self.queues = snapshot.get('queues', {})
        self.target_errors = snapshot.get('target_errors', {})
        self.default_model = snapshot.get('default_model')
        previous = self.operation
        self.operation = snapshot.get('operation')
        if self.operation is None and previous and previous.get('stage') == 'queued' and self.task and not self.task.done():
            self.operation = previous
        self.cancel_requested = snapshot.get('cancel_requested', False)
        default = next((row for row in self.models if row['id'] == self.default_model), None)
        self.model = self.default_model
        self.runtime_config = default.get('runtime_config') if default else None
        ready = any(row['state'] == 'ready' for row in self.models)
        if ready:
            self.state = 'ready'
        elif self.operation:
            self.state = 'draining' if self.operation.get('kind') == 'unload' else 'loading'
        else:
            self.state = 'idle'
        if snapshot.get('worker_error'):
            self.error = snapshot['worker_error']
            self.models = [{**row, 'state': 'failed', 'error': self.error} for row in self.models]
            self.state = 'failed'
        elif not ready and any(row['state'] == 'failed' for row in self.models):
            self.state = 'failed'
        return True

    async def refresh(self):
        if self.transition_stage is not None:
            return self.status()
        if self.shared_worker and self.backend and self.process and self.process.poll() is None:
            backend = self.backend
            process = self.process
            order = next(self._snapshot_order)
            try:
                response = await self.client.get(backend + '/worker/status', timeout=2)
                response.raise_for_status()
                if self.transition_stage is not None or process is not self.process or backend != self.backend:
                    return self.status()
                snapshot = response.json()
                if self.accept_snapshot(snapshot, order=order) and snapshot.get('worker_error'):
                    await self.stop_process(process)
                    if self.process is process:
                        self.process = self.backend = None
                        self.shared_worker = False
            except httpx.HTTPError:
                pass
        return self.status()

    async def add_model(self, model, options, model_id=None, *, target=None):
        from ..serve.state import validate_model_id
        from ..targets import resolve_target
        validate_model_id(model_id)
        if any(not isinstance(value, str) for value in options):
            raise ValueError('model options must be strings')
        if any(value.split('=', 1)[0] in ('--host', '--port', '--model', '--managed-worker') for value in options):
            raise ValueError('--host, --port and --model are managed by the daemon')
        target = resolve_target(options, target)
        options = list(options)
        if not any(value.split('=', 1)[0] == '--target' for value in options):
            options.extend(['--target', target])
        return await self.model_operation('load', dict(model=model, options=options, id=model_id,
                                                     target=target,
                                                     models_dir=self.models_dir, models_dirs=self.models_dirs,
                                                     recipes_url=recipes_source(self.config_path, self.config)[0]))

    async def add_models(self, models):
        from ..loading import LoadBatch
        from ..targets import resolve_target
        entries = [item.model_dump() for item in LoadBatch(models=models).models]
        for item in entries:
            item['target'] = resolve_target(item['options'], item['target'])
            if any(value.split('=', 1)[0] in ('--host', '--port', '--model', '--managed-worker')
                   for value in item['options']):
                raise ValueError('--host, --port and --model are managed by the daemon')
        if len(entries) == 1:
            item = entries[0]
            return await self.add_model(item['model'], item['options'], item['id'], target=item['target'])
        return await self.model_operation('load', dict(models=entries, models_dir=self.models_dir,
            models_dirs=self.models_dirs,
            recipes_url=recipes_source(self.config_path, self.config)[0]))

    def _advise_batch_load(self):
        from ..loading import MODEL_LOADING_GUIDE
        if self._load_advice_shown or not any(row['state'] == 'ready' for row in self.models):
            return
        self._load_advice_shown = True
        if os.environ.get('SNOWLLM_NO_LOAD_ADVICE', '').lower() in ('1', 'true', 'yes', 'on'):
            return
        message = ('Load all models together, or load the model with the largest workspace first. '
                   'Growing a shared workspace replans and recaptures models on that target. '
                   'GPU and NPU use separate workspaces.')
        self.load_advice = dict(id=self.instance, message=message, url=MODEL_LOADING_GUIDE)
        print(f'[snowllm] {message} {MODEL_LOADING_GUIDE} '
              '(hide with SNOWLLM_NO_LOAD_ADVICE=1)', flush=True)
        return self.load_advice

    async def _start_shared_worker(self, *, enable_profiler=False):
        self.state = 'loading'
        self.shared_worker = False
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.backend = f'http://127.0.0.1:{port}'
        args = ['--host', '127.0.0.1', '--port', str(port)]
        if enable_profiler:
            args.append('--enable-profiler')
        self.process = self.spawn(args, self.log_path)
        self._has_inference_log = True
        try:
            deadline = asyncio.get_running_loop().time() + self.load_timeout
            while asyncio.get_running_loop().time() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(self.worker_error())
                try:
                    response = await self.client.get(self.backend + '/health', timeout=1)
                    if response.is_success:
                        self.shared_worker = True
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(.1)
            raise RuntimeError(f'worker startup timed out after {self.load_timeout:g}s')
        except BaseException:
            await self.stop_process(self.process)
            self.process = self.backend = None
            raise

    async def unload_model(self, model_id, force=False):
        return await self.model_operation('unload', dict(id=model_id, force=force))

    async def _remove_stopped_model(self, model_id):
        if not any(row['id'] == model_id for row in self.models):
            raise ValueError(f'unknown model: {model_id}')
        await self.stop_process(self.process)
        self.process = self.backend = None
        self.shared_worker = False
        self.models = [row for row in self.models if row['id'] != model_id]
        if self.default_model == model_id:
            self.model = self.default_model = self.runtime_config = None
        self.state = 'failed' if self.models else 'idle'
        if not self.models:
            self.error = None
            self.memory = {}
            self.process_config = None

    async def set_default(self, model_id):
        if not self.backend:
            raise ValueError('no GPU worker is running')
        async with self.lock:
            self.ensure_no_benchmark()
            if self.task and not self.task.done():
                raise ValueError('wait for the model operation to finish')
            response = await self.client.post(self.backend + '/worker/default', json=dict(id=model_id))
            if not response.is_success:
                raise ValueError(response.json().get('detail', 'could not set default model'))
            self.accept_snapshot(response.json())
            return self.status()

    async def model_operation(self, kind, payload):
        return await self._submit_model_job(kind, payload)

    async def _model_operation(self, kind, payload):
        try:
            if not self.backend or not self.process or self.process.poll() is not None:
                entries = payload.get('models', [payload]) if kind == 'load' else ()
                await self._start_shared_worker(
                    enable_profiler=any(profiler_requested(item['options']) for item in entries))
            endpoint = 'load-many' if kind == 'load' and 'models' in payload else kind
            if kind == 'load':
                payload = {**payload, 'timeout': self.load_timeout}
            response = await self.client.post(self.backend + '/worker/' + endpoint, json=payload)
            if not response.is_success:
                raise ValueError(response.json().get('detail', 'model operation failed'))
            result = response.json()
            self.accept_snapshot(result)
            if not any(row.get('runtime_config') for row in self.models):
                self.backend = None
                await self.stop_process(self.process)
                self.process = None
                self.shared_worker = False
                self.process_config = None
                self.memory = {}
                self.state = 'idle'
            if self.error:
                raise RuntimeError(self.error)
            return result.get('loaded')
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.process is not None and self.process.poll() is not None:
                self._record_worker_exit()
                raise RuntimeError(self.error) from exc
            self.error = str(exc)
            if self.process is None:
                self.state = 'failed'
                self.shared_worker = False
            await self.refresh()
            raise
        finally:
            self.operation = None

    def pull(self, recipe):
        self.ensure_no_benchmark()
        if self.closing or self.storage_busy or (self.download and self.download.poll() is None):
            raise ValueError("a download or storage operation is already running")
        self.progress_path.unlink(missing_ok=True)
        self.download_root = self.models_dir
        self.download = self.spawn(["pull", recipe], self.download_log)
        self.download_recipe = recipe
        return self.status()

    async def cancel_download(self):
        # Keep the process reference until it has stopped, preventing a second pull.
        await self.stop_process(self.download)
        return self.status()

    async def cancel_load(self):
        active = self.jobs.active
        if not active or active['kind'] != 'load':
            raise ValueError('no model load is in progress')
        await self.jobs.cancel(active['id'])
        return self.status()

    async def delete_model(self, path):
        async with self.lock:
            self.ensure_no_benchmark()
            if self.closing or (self.task and not self.task.done()):
                raise ValueError("wait for the model transition to finish")
            if self.download and self.download.poll() is None:
                raise ValueError("stop the download before deleting models")
            roots = [Path(value).resolve() for value in self.models_dirs]
            root = roots[0]
            target = Path(path).expanduser().absolute()
            saved = self.config.get('models_dirs') or self.config.get('models_dir') or '~/models'
            protected = set(roots).union(normalize_model_directories(saved, self.config_path.parent))
            if target.is_symlink() or target.resolve().parent not in roots or target.resolve() in protected:
                raise ValueError("only model directories directly inside model storage can be deleted; symlinks are excluded")
            target = target.resolve()
            for storage in sorted(protected):
                if target in storage.parents:
                    raise ModelDirectoryConflict(
                        'Cannot delete "{0}". It contains the configured model directory "{1}". '
                        'To keep that directory, move it outside "{0}" and update the model directory settings.',
                        target, storage)
            if self.config_path == target or target in self.config_path.parents:
                raise ValueError("the daemon configuration directory cannot be deleted")
            if not target.is_dir():
                raise ValueError("model directory does not exist")
            for row in self.models:
                runtime = row.get('runtime_config') or {}
                for used in (runtime.get('model_path'), runtime.get('dflash_path')):
                    if used and (Path(used).resolve() == target or target in Path(used).resolve().parents):
                        raise ValueError('unload the model before deleting files used by inference')
            # Resolve recipes as well as bare paths before checking the active worker.
            active = self.runtime_config and self.runtime_config.get("model_path")
            if self.model:
                if not active:
                    active = self.model if Path(self.model).is_absolute() else str(root / self.model)
                    from ..hub import recipes
                    try:
                        if self.model.startswith("local/"):
                            from ..hub.local_recipes import Store
                            match = recipes.find(self.model, Store(self.config_path).book(self.model))
                        else:
                            match = next((r for r in recipes.catalogue(url=self.status()["recipes_url"],
                                bundle=self.model.startswith("b/"), roots=roots) if r.ref == self.model), None)
                        if match:
                            active = str(recipes.installed(match, roots) or match.path(root))
                    except Exception:
                        raise ValueError("cannot verify the active model path; unload the model first")
                active_path = Path(active).resolve()
                draft = self.runtime_config and self.runtime_config.get("dflash_path")
                if active_path == target or target in active_path.parents or (draft and (Path(draft).resolve() == target or target in Path(draft).resolve().parents)):
                    raise ValueError("unload the model before deleting files used by inference")
            from ..hub.recipes import loadable, MANIFEST
            if not loadable(target) and not (target / MANIFEST).is_file() and not any(target.rglob("*.snowllm-part")):
                raise ValueError("directory does not contain a recognized model or partial download")
            self.storage_busy = True
            deletion = asyncio.create_task(asyncio.to_thread(shutil.rmtree, target))
            try:
                await asyncio.shield(deletion)
            except asyncio.CancelledError:
                await deletion
                raise
            finally:
                self.storage_busy = False
            return {"deleted": str(target)}

    async def close(self):
        self.closing = True
        await self.resource_history.close()
        await self.jobs.close()
        await self.benchmarks.close()
        if self.task and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        if self.telemetry:
            await self.telemetry.unloading()
        await self.stop_process(self.process)
        await self.stop_process(self.download)
        self.process = self.download = None
        if self.telemetry:
            await self.telemetry.close()
        await self.client.aclose()
