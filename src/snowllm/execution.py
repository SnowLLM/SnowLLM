# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextvars
import contextlib
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from . import _platform, device_alloc
from .errors import fatal_gpu_message
from .workspace import SharedWorkspace, current_workspace

if TYPE_CHECKING:
    from snowllm_common.targets import normalize_target
    from .engine.async_engine import AsyncEngine
else:
    from .targets import normalize_target


class ExecutionScheduler:
    def __init__(self, target='gpu'):
        self.target = normalize_target(target)
        self.workspace = SharedWorkspace(self.target)
        self.defer_capture = False
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'snowllm-{self.target}')
        self._lock = asyncio.Lock()
        self.waiting = 0
        self.closed = False
        self.failed = None
        self.profiler_owner: "AsyncEngine | None" = None
        self.current = None

    def build(self, function):
        if self.closed:
            raise RuntimeError(f'the {self.target.upper()} executor is closed')
        if self.failed:
            raise RuntimeError(self.failed)
        # Registry loads already run on this worker.
        if current_workspace() is self.workspace:
            return function()
        work = contextvars.copy_context()
        return self._worker.submit(work.run, self._execute, None, function).result()

    async def run(self, function, *, context=None):
        if self.closed:
            raise RuntimeError(f'the {self.target.upper()} executor is closed')
        self.waiting += 1
        try:
            await self._lock.acquire()
        finally:
            self.waiting -= 1
        try:
            if self.closed:
                raise RuntimeError(f'the {self.target.upper()} executor is closed')
            if self.failed:
                raise RuntimeError(self.failed)
            self.current = context
            work = contextvars.copy_context()
            future = asyncio.get_running_loop().run_in_executor(
                self._worker, work.run, functools.partial(self._execute, context, function)
            )
            try:
                # Cancellation cannot release the executor while native work is still running.
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                while not future.done():
                    try:
                        await asyncio.shield(future)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not future.cancelled():
                    future.exception()
                raise
            finally:
                self.current = None
        finally:
            self._lock.release()

    def snapshot(self):
        return dict(target=self.target, waiting=self.waiting, running=self._lock.locked() and not self.closed,
                    model=getattr(self.current, 'name', None), error=self.failed, closed=self.closed)

    def _execute(self, context, function):
        try:
            if context is not None:
                if self.target == 'gpu':
                    device_alloc.check_cleanup()
                context.activate()
            with self.workspace.scope(), (
                context.scope()
                if context is not None and hasattr(context, 'scope')
                else contextlib.nullcontext()
            ):
                if self.target == 'gpu':
                    return device_alloc.run(function)
                return function()
        except BaseException as exc:
            if message := fatal_gpu_message(exc):
                if self.target == 'gpu' and _platform.WINDOWS:
                    stage = 'model startup' if context is None else 'model execution'
                    if diagnostic := device_alloc.launch_diagnostic(exc, stage):
                        self.failed = str(diagnostic)
                        if diagnostic is exc:
                            raise
                        raise diagnostic from exc
                self.failed = message
            elif context is None:
                self.workspace.release_unused()
            raise

    def shutdown(self):
        self.closed = True
        self._worker.shutdown(wait=True)
        self.workspace.close()

    async def close(self):
        async with self._lock:
            self.shutdown()


class ModelExecutionContext:
    def __init__(self, engine, target='gpu'):
        self.target = normalize_target(target)
        self.geometry = None
        if self.target == 'gpu':
            from . import ops
            self.geometry = ops.geometry_id()
        draft = getattr(engine, 'dflash_geo', None)
        self.draft = (
            draft if getattr(engine, 'dflash', None) and not hasattr(draft, 'stack') else None
        )
        self.stream = None
        self.name = type(engine.runner.model).__name__
        self.steps = 0
        self.wait_seconds = 0.0
        self.execute_seconds = 0.0

    def activate(self):
        if self.geometry is None:
            return
        from . import tensor as st
        from . import ops

        if self.stream is None:
            self.stream = st.cuda.default_stream()
        st.cuda.set_stream(self.stream)
        if ops.geometry_id() != self.geometry:
            ops.select_geometry(self.geometry)
        if self.draft is not None:
            from .ops import dflash

            if dflash._G != self.draft:
                dflash.select(self.draft)

    def scope(self):
        if self.target != 'gpu':
            return contextlib.nullcontext()
        from .trace import span

        return span(f'model {self.name}')

    def snapshot(self):
        return dict(
            steps=self.steps, wait_seconds=self.wait_seconds, execute_seconds=self.execute_seconds
        )
