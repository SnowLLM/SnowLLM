# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import asyncio
import pathlib
import time
import traceback
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from .. import term
from ..errors import fatal_gpu_message
from ..execution import ExecutionScheduler, ModelExecutionContext
from . import Engine, EngineStats, Request, SamplingParams

if TYPE_CHECKING:
    from typing import TypedDict
    from typing_extensions import Unpack
    from weakref import ReferenceType

    from ..mineru.runtime import MinerURuntime
    from ..serve.state import ServerState
    from ..tensor import Tensor
    from .mtp_tool import MtpToolFormat, ToolHeaders

    class RequestOptions(TypedDict, total=False):
        mrope: Tensor | None
        pos_delta: int
        embeds: Tensor | None
        embed_rows: list[int] | None
        system_prefix_len: int
        tool_draft: MtpToolFormat | ToolHeaders | None
        lookup_passages: tuple[list[int], ...]


class AsyncEngine:
    def __init__(self, engine: Engine, profile_dir: str | None = None,
                 stats_interval: float = 0.0, *, scheduler: ExecutionScheduler) -> None:
        self.engine = engine
        self.stats_interval = stats_interval
        self._last_stats = (0.0, None)
        self.profile_dir = pathlib.Path(profile_dir).expanduser() if profile_dir else None
        if self.profile_dir:
            self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._profiler = None
        self.scheduler = scheduler
        self._owns_scheduler = False
        self._state_ref: "ReferenceType[ServerState] | None" = None
        self.mineru: "MinerURuntime | None" = None
        self.context = ModelExecutionContext(engine, scheduler.target)
        self.error = None
        self.accepting = True
        self._live: list[Request] = []
        self._queues: dict[int, asyncio.Queue] = {}
        self._sent: dict[int, int] = {}
        self._submitted = {}
        self._inbox: list[Request] = []
        self._aborts: list[tuple[Request, str]] = []
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._close_lock = asyncio.Lock()

    def start(self) -> None:
        if self.mineru is not None and self.mineru.loop is None:
            self.mineru.start()
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def start_profile(self) -> None:
        if self.scheduler.target != 'gpu':
            raise RuntimeError('profiling is not available for this target')
        if self.profile_dir is None:
            raise RuntimeError("profiling is off; start the server with --enable-profiler")
        if self.scheduler.profiler_owner is not None:
            raise RuntimeError("a profile is already running on this GPU worker")
        self.scheduler.profiler_owner = self
        try:
            await self.scheduler.run(self._profiler_start)
        except BaseException:
            if self._profiler is None:
                self.scheduler.profiler_owner = None
            raise

    async def stop_profile(self) -> str:
        return await self.scheduler.run(self._profiler_stop)

    def _profiler_start(self) -> None:
        from ..trace import Profile
        from ..trace_archive import export_profile
        from functools import partial
        if self._profiler is not None:
            raise RuntimeError("a profile is already running")
        assert self.profile_dir is not None
        profiler = Profile(on_trace_ready=partial(export_profile, directory=self.profile_dir))
        profiler.start()
        self._profiler = profiler

    def _profiler_stop(self) -> str:
        if self._profiler is None:
            raise RuntimeError("no profile is running")
        p, self._profiler = self._profiler, None
        try:
            p.stop()
        finally:
            self.scheduler.profiler_owner = None
        return str(self.profile_dir)

    async def close(self) -> None:
        async with self._close_lock:
            if not self.scheduler.closed and self.engine is not None:
                await self._shutdown()

    async def _shutdown(self) -> None:
        self.accepting = False
        self._interrupt_decode()
        try:
            if self.mineru is not None:
                await self.mineru.aclose()
            if self._task:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
            if self._profiler is not None and not self.scheduler.failed:
                await self.stop_profile()
        finally:
            self._fail_all()
            self._aborts.clear()
            if self._owns_scheduler:
                try:
                    state_ref = self._state_ref
                    if state_ref is not None and not self.scheduler.failed:
                        from ..serve.state import dispose_model
                        await self.call(lambda: dispose_model(self, state_ref()))
                finally:
                    await self.scheduler.close()

    async def call(self, function):
        return await self.scheduler.run(function, context=self.context)

    @property
    def busy(self):
        return bool(self.engine is not None and not self.error and
                    (self._live or self.engine.waiting or self.engine.running))

    def cancel_all(self):
        self.accepting = False
        if self.mineru is not None:
            self.mineru.cancel()
        self.abort_requests()

    def abort_requests(self):
        for request in list(self._live):
            self.abort(request)

    def stats(self) -> EngineStats:
        return self.engine.stats()

    def submit(self, prompt: list[int], params: SamplingParams, rope_factor: float | None = None,
               **mm: "Unpack[RequestOptions]") -> Request:
        if self.error or self.scheduler.failed:
            raise RuntimeError(self.error or self.scheduler.failed)
        if not self.accepting:
            return Request(prompt=list(prompt), params=params, done=True, finish_reason='abort')
        r = self.engine.add(prompt, params, rope_factor=rope_factor, queue=False, **mm)
        self._inbox.append(r)
        self._interrupt_decode()
        self._live.append(r)
        key = id(r)
        self._queues[key] = asyncio.Queue()
        self._sent[key] = 0
        self._submitted[key] = time.monotonic()
        self._wake.set()
        return r

    async def stream(self, r: Request) -> AsyncIterator[int]:
        key = id(r)
        if r.done and key not in self._queues:
            for token in r.out:
                yield token
            return
        q = self._queues[key]
        try:
            while True:
                tok = await q.get()
                if tok is None:
                    return
                yield tok
        finally:
            if r.done:
                self._close(r)
            else:
                self.abort(r)
                self._queues.pop(key, None)

    def _interrupt_decode(self):
        device = getattr(self.engine, 'device_decode', None)
        if device is not None and device.on_output is not None:
            device.interrupt()

    def abort(self, r: Request, reason: str = "abort") -> None:
        self._aborts.append((r, reason))
        self._interrupt_decode()
        self._wake.set()

    def _apply(self) -> None:
        self.engine.waiting.extend(self._inbox)
        self._inbox.clear()
        for r, reason in self._aborts:
            r.done = True
            r.finish_reason = r.finish_reason or reason
            if r in self.engine.waiting:
                self.engine.waiting.remove(r)
                q = self._queues.get(id(r))
                if q is not None:
                    q.put_nowait(None)
                self._close(r)
        self._aborts.clear()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        spec = getattr(self.engine, 'spec', None)
        while True:
            self._apply()
            if not self.engine.waiting and not self.engine.running:
                await self._wake.wait()
                self._wake.clear()
                continue
            queued = time.monotonic()
            requests = tuple(r for r in self._live if not r.done)

            def publish(request):
                loop.call_soon_threadsafe(self._publish, request, len(request.out))
                return (self._inbox or self._aborts or not self.accepting or self.scheduler.waiting
                        or self.scheduler.closed or self.scheduler.profiler_owner is not None)

            def step(enqueued):
                started = time.monotonic()
                waited = started - enqueued
                self.context.wait_seconds += waited
                for request in requests:
                    request.timing.scheduler_wait_seconds += waited
                try:
                    device = getattr(self.engine, 'device_decode', None)
                    if device is None:
                        self.engine.step()
                    else:
                        device.on_output = publish
                        try:
                            self.engine.step()
                        finally:
                            device.on_output = None
                    for request in requests:
                        if request.slot >= 0:
                            submitted = self._submitted.pop(id(request), None)
                            if submitted is not None:
                                request.timing.queue_seconds = started - submitted
                finally:
                    self.context.steps += 1
                    self.context.execute_seconds += time.monotonic() - started

            def run():
                before = getattr(spec, 'joint_replays', None)
                step(queued)
                if (before is None or before == spec.joint_replays or len(requests) != 1
                        or requests[0].done or self.engine.waiting or len(self.engine.running) != 1
                        or self._inbox or self._aborts or not self.accepting or self.scheduler.waiting
                        or self.scheduler.closed or self.scheduler.profiler_owner is not None):
                    return
                # Publish only this completed prefix while the worker executes one more step.
                request = requests[0]
                loop.call_soon_threadsafe(self._publish, request, len(request.out))
                step(time.monotonic())

            try:
                await self.call(run)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                traceback.print_exc()
                fatal = self.scheduler.failed or fatal_gpu_message(exc)
                if not fatal and requests and not self.scheduler.closed:
                    self._fail_all()
                    continue
                self.error = fatal or f"{type(exc).__name__}: {exc}"
                self._fail_all()
                return
            self._dispatch()
            self._log_stats()

    def _log_stats(self) -> None:
        if not self.stats_interval or self.engine.acct is None:
            return
        now = time.monotonic()
        was_at, was = self._last_stats
        if was is not None and now - was_at < self.stats_interval:
            return
        cur = self.engine.acct.snapshot()
        self._last_stats = (now, cur)
        if was is None:
            return
        dp_t = cur["prefill_tokens"] - was["prefill_tokens"]
        dd_t = cur["decode_tokens"] - was["decode_tokens"]
        dd_r = cur["decode_rows"] - was["decode_rows"]
        st = self.engine.stats()
        kv = 1.0 - st.free_kv_blocks / max(self.engine.blocks.total, 1)
        span = now - was_at
        exact = self.engine.exact_stats
        rate = "step" if exact else "wall"
        dp_s = cur["prefill_seconds"] - was["prefill_seconds"] if exact else span
        dd_s = cur["decode_seconds"] - was["decode_seconds"] if exact else span
        print(f"{term.stamp(time.strftime('%H:%M:%S'))} "
              f"prefill {dp_t / dp_s if dp_s else 0.0:7.1f} tok/s | "
              f"decode {dd_t / dd_s if dd_s else 0.0:7.1f} tok/s ({rate}) | "
              f"AL {dd_t / dd_r if dd_r else 0.0:.3f} | "
              f"running {st.running:3d} waiting {st.waiting:4d} | KV {kv * 100:4.1f}% "
              f"preempted {st.preemptions} | cache {st.cache_hits}/"
              f"{st.cache_hits + st.cache_misses} saving {st.prefill_tokens_saved} tok", flush=True)
        self._accept_line()

    def _accept_line(self) -> None:
        spec = getattr(self.engine, "spec", None)
        hist = list(getattr(spec, "accept_hist", None) or ())
        rows = sum(hist)
        if rows < 1 or len(hist) < 2:
            return
        widths = getattr(spec, "verify_hist", None)
        opportunities = [rows if widths is None else sum(widths[j:])
                         for j in range(1, len(hist))]
        rate = " ".join(f"{sum(hist[j + 1:]) / offered:.3f}"
                        for j, offered in enumerate(opportunities) if offered)
        drafted = sum(opportunities)
        kept = sum(i * n for i, n in enumerate(hist))
        print(f"{term.stamp(time.strftime('%H:%M:%S'))}   accepted {kept}/{drafted} drafts "
              f"({kept / drafted * 100:.1f}%) over {rows} verify rows | per position {rate}",
              flush=True)

    def _fail_all(self) -> None:
        for r in self._live:
            if not r.done:
                r.done, r.finish_reason = True, "error"
            if r in self.engine.waiting:
                self.engine.waiting.remove(r)
        self._inbox.clear()
        self._dispatch()

    def _publish(self, request: Request, end: int) -> None:
        key = id(request)
        q = self._queues.get(key)
        if q is not None and end > self._sent[key]:
            for token in request.out[self._sent[key]:end]:
                q.put_nowait(token)
            self._sent[key] = end

    def _dispatch(self) -> None:
        for r in list(self._live):
            key = id(r)
            q = self._queues.get(key)
            if q is None:
                self._close(r)
                continue
            self._publish(r, len(r.out))
            if r.done:
                q.put_nowait(None)
                self._close(r)

    def _close(self, r: Request) -> None:
        if r in self._live:
            self._live.remove(r)
        key = id(r)
        self._sent.pop(key, None)
        self._submitted.pop(key, None)
        self._queues.pop(key, None)
