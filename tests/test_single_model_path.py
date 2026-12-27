# SPDX-License-Identifier: Apache-2.0
import asyncio
from collections import deque
import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from snowllm import cli
from snowllm.execution import ExecutionScheduler
from snowllm.workspace import current_workspace

TEST_TAGS = ('cpu', 'unit')


class FakeRequest(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(out=[], **kwargs)


class FakeEngine:
    def __init__(self):
        self.waiting = deque()
        self.running = []
        self.fail_next = False

    def add(self, prompt, params, **kwargs):
        return FakeRequest(
            prompt=prompt, params=params, done=False, finish_reason=None, slot=-1,
            timing=SimpleNamespace(scheduler_wait_seconds=0., queue_seconds=0.)
        )

    def step(self):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("test step failure")
        while self.waiting:
            request = self.waiting.popleft()
            if not request.done:
                request.slot = 0
                request.out.append(42)
                request.done, request.finish_reason = True, "stop"


def async_engine_class():
    package = ModuleType("snowllm.engine")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "src" / "snowllm" / "engine")]
    package.Engine = FakeEngine
    package.Request = FakeRequest
    package.EngineStats = package.SamplingParams = SimpleNamespace
    path = Path(package.__path__[0]) / "async_engine.py"
    spec = importlib.util.spec_from_file_location(
        "snowllm.engine._single_path_test", path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"snowllm.engine": package}):
        spec.loader.exec_module(module)
    return module


def build_engine(module, native, *, scheduler=None, stats_interval=0):
    def initialize(args, path, recipe, scheduler):
        context = SimpleNamespace(activate=Mock(), steps=0, wait_seconds=0., execute_seconds=0.)
        with patch.object(module, 'ModelExecutionContext', return_value=context):
            api = module.AsyncEngine(native, scheduler=scheduler, stats_interval=stats_interval)
        native.workspace = current_workspace()
        native.thread = threading.get_ident()
        return SimpleNamespace(engine=api)

    with patch.object(cli, '_build_prepared', initialize):
        return cli.build_prepared(SimpleNamespace(), 'test', None, scheduler=scheduler).engine


class SingleModelPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_build_and_execution_use_the_same_scheduler(self):
        native = FakeEngine()
        api = build_engine(async_engine_class(), native)
        try:
            self.assertIsInstance(api.scheduler, ExecutionScheduler)
            self.assertIs(native.workspace, api.scheduler.workspace)
            self.assertIs(await api.call(current_workspace), native.workspace)
            self.assertEqual(await api.call(threading.get_ident), native.thread)
            self.assertNotEqual(native.thread, threading.get_ident())
            api.context.activate.assert_called()
            self.assertIsNone(current_workspace())
        finally:
            await api.close()
        self.assertTrue(api.scheduler.closed)

    async def test_registry_build_reuses_worker_and_leaves_it_open(self):
        scheduler = ExecutionScheduler()
        self.addAsyncCleanup(scheduler.close)
        module = async_engine_class()
        first = await scheduler.run(lambda: build_engine(module, FakeEngine(), scheduler=scheduler))
        second = build_engine(module, FakeEngine(), scheduler=scheduler)
        try:
            self.assertIs(first.scheduler, scheduler)
            self.assertIs(first.engine.workspace, second.engine.workspace)
            self.assertEqual(first.engine.thread, second.engine.thread)
            await first.close()
            self.assertFalse(scheduler.closed)
            self.assertIs(await second.call(current_workspace), scheduler.workspace)
        finally:
            await second.close()

    async def test_failed_build_releases_empty_workspace_and_only_closes_owned_scheduler(self):
        created = []
        def fail(args, path, recipe, scheduler):
            created.append(scheduler)
            self.assertIs(current_workspace(), scheduler.workspace)
            scheduler.workspace.reserve(16, bytearray)
            raise ValueError('failed load')

        shared = ExecutionScheduler()
        self.addAsyncCleanup(shared.close)
        with patch.object(cli, '_build_prepared', fail):
            for scheduler in (None, shared):
                with self.assertRaisesRegex(ValueError, 'failed load'):
                    cli.build_prepared(SimpleNamespace(), 'test', None, scheduler=scheduler)
                self.assertIsNone(created[-1].workspace.buffer)
                self.assertEqual(created[-1].closed, scheduler is None)
        self.assertIs(await shared.run(current_workspace), shared.workspace)

    def test_periodic_rates_use_the_clock_named_in_the_log(self):
        module = async_engine_class()
        engine = FakeEngine()
        engine.blocks = SimpleNamespace(total=1)
        engine.stats = lambda: SimpleNamespace(free_kv_blocks=1, running=0, waiting=0,
            preemptions=0, cache_hits=0, cache_misses=0, prefill_tokens_saved=0)
        api = build_engine(module, engine, stats_interval=1)
        try:
            for exact, decode, expected_prefill, expected_decode in (
                (False, 20, 10, 2), (True, 20, 50, 5), (True, 0, 50, 0),
            ):
                with self.subTest(exact=exact, decode=decode):
                    engine.exact_stats = exact
                    values = dict(prefill_tokens=100, prefill_seconds=2, decode_tokens=decode,
                                  decode_seconds=4 if decode else 0, decode_rows=decode)
                    engine.acct = SimpleNamespace(snapshot=lambda: values)
                    api._last_stats = (10., dict.fromkeys(values, 0))
                    with patch.object(module.time, "monotonic", return_value=20.), patch("builtins.print") as log:
                        api._log_stats()
                    line = log.call_args.args[0]
                    self.assertIn(f"prefill {expected_prefill:7.1f} tok/s", line)
                    self.assertIn(f"decode {expected_decode:7.1f} tok/s ({'step' if exact else 'wall'})", line)
        finally:
            asyncio.run(api.close())

    async def test_stream_can_start_after_the_request_finishes(self):
        engine = build_engine(async_engine_class(), FakeEngine())
        try:
            first, second = (engine.submit([i], SimpleNamespace()) for i in (1, 2))
            engine.start()
            self.assertEqual([t async for t in engine.stream(first)], [42])
            self.assertTrue(second.done)
            self.assertEqual(engine.context.steps, 1)
            self.assertGreaterEqual(second.timing.queue_seconds, 0.)
            self.assertEqual([t async for t in engine.stream(second)], [42])
        finally:
            await engine.close()

    async def test_close_completes_a_waiting_stream(self):
        engine = build_engine(async_engine_class(), FakeEngine())
        request = engine.submit([1], SimpleNamespace())

        async def collect():
            return [t async for t in engine.stream(request)]

        stream = asyncio.create_task(collect())
        await asyncio.sleep(0)
        await engine.close()
        self.assertEqual(await asyncio.wait_for(stream, 1), [])
        self.assertEqual(request.finish_reason, "error")
        late = engine.submit([2], SimpleNamespace())
        self.assertEqual([t async for t in engine.stream(late)], [])
        self.assertEqual(late.finish_reason, "abort")

    async def test_start_twice_owns_one_run_loop(self):
        engine = build_engine(async_engine_class(), FakeEngine())
        engine.start()
        task = engine._task
        try:
            engine.start()
            self.assertIs(engine._task, task)
        finally:
            await engine.close()
        self.assertTrue(task.done())

    async def test_failed_admission_is_removed_before_the_next_step(self):
        module = async_engine_class()
        native = FakeEngine()
        engine = build_engine(module, native)
        bad = engine.submit([1], SimpleNamespace())
        attempts = []
        step = native.step

        def reject():
            if bad in native.waiting:
                attempts.append(bad)
                if len(attempts) < 3:
                    raise ValueError("cannot admit test request")
            step()

        native.step = reject
        try:
            with patch.object(module.traceback, "print_exc", Mock()):
                engine.start()
                self.assertEqual([t async for t in engine.stream(bad)], [])
                good = engine.submit([2], SimpleNamespace())
                self.assertEqual([t async for t in engine.stream(good)], [42])
            self.assertEqual(bad.finish_reason, "error")
            self.assertEqual(len(attempts), 1)
        finally:
            await engine.close()

    async def test_stops_after_launch_failure(self):
        module = async_engine_class()
        native = FakeEngine()
        failure = RuntimeError("graph teardown failed")
        failure.__context__ = RuntimeError("hip status 719: unspecified launch failure")
        native.step = Mock(side_effect=failure)
        engine = build_engine(module, native)
        try:
            with patch.object(module.traceback, "print_exc", Mock()):
                engine.start()
                request = engine.submit([1], SimpleNamespace())
                self.assertEqual([token async for token in engine.stream(request)], [])
            self.assertEqual(request.finish_reason, "error")
            with self.assertRaisesRegex(RuntimeError, "719"):
                engine.submit([2], SimpleNamespace())
            self.assertIn('719', engine.scheduler.failed)
            native.step.assert_called_once()
        finally:
            await engine.close()

    async def test_keeps_serving_after_a_failed_step(self):
        module = async_engine_class()
        native = FakeEngine()
        engine = build_engine(module, native)
        engine.start()
        try:
            native.fail_next = True
            request = engine.submit([1], SimpleNamespace())
            with patch.object(module.traceback, "print_exc", Mock()):
                self.assertEqual([token async for token in engine.stream(request)], [])
            self.assertEqual(request.finish_reason, "error")
            self.assertIsNone(engine.error)
            request = engine.submit([2], SimpleNamespace())
            self.assertEqual([token async for token in engine.stream(request)], [42])
            self.assertEqual(request.finish_reason, "stop")
        finally:
            await engine.close()


if __name__ == "__main__":
    unittest.main()
