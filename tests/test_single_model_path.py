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

TEST_TAGS = ('cpu', 'unit')


class FakeEngine:
    def __init__(self):
        self.waiting = deque()
        self.running = []
        self.fail_next = False

    def add(self, prompt, params, **kwargs):
        return SimpleNamespace(
            prompt=prompt, params=params, out=[], done=False, finish_reason=None
        )

    def step(self):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("test step failure")
        while self.waiting:
            request = self.waiting.popleft()
            if not request.done:
                request.out.append(42)
                request.done, request.finish_reason = True, "stop"


def async_engine_class():
    package = ModuleType("snowllm.engine")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "src" / "snowllm" / "engine")]
    package.Engine = FakeEngine
    package.EngineStats = package.Request = package.SamplingParams = SimpleNamespace
    path = Path(package.__path__[0]) / "async_engine.py"
    spec = importlib.util.spec_from_file_location(
        "snowllm.engine._single_path_test", path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"snowllm.engine": package}):
        spec.loader.exec_module(module)
    return module


class SingleModelPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_standalone_uses_original_private_executor_without_model_switches(
        self,
    ):
        module = async_engine_class()
        with patch.object(
            module, "ModelExecutionContext", side_effect=AssertionError("model switch")
        ):
            first = module.AsyncEngine(FakeEngine())
            second = module.AsyncEngine(FakeEngine())
        try:
            self.assertIsNone(first.scheduler)
            self.assertIsNone(first.context)
            self.assertIsNot(first._worker, second._worker)
            workers = await asyncio.gather(
                first.call(threading.get_ident), second.call(threading.get_ident)
            )
            self.assertNotEqual(workers[0], workers[1])
            self.assertNotIn(threading.get_ident(), workers)
        finally:
            await first.close()
            await second.close()

    def test_periodic_rates_use_the_clock_named_in_the_log(self):
        module = async_engine_class()
        engine = FakeEngine()
        engine.blocks = SimpleNamespace(total=1)
        engine.stats = lambda: SimpleNamespace(free_kv_blocks=1, running=0, waiting=0,
            preemptions=0, cache_hits=0, cache_misses=0, prefill_tokens_saved=0)
        api = module.AsyncEngine(engine, stats_interval=1)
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
        engine = async_engine_class().AsyncEngine(FakeEngine())
        try:
            first, second = (engine.submit([i], SimpleNamespace()) for i in (1, 2))
            engine.start()
            self.assertEqual([t async for t in engine.stream(first)], [42])
            self.assertTrue(second.done)
            self.assertEqual([t async for t in engine.stream(second)], [42])
        finally:
            await engine.close()

    async def test_close_completes_a_waiting_stream(self):
        engine = async_engine_class().AsyncEngine(FakeEngine())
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
        engine = async_engine_class().AsyncEngine(FakeEngine())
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
        engine = module.AsyncEngine(native)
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

    async def test_standalone_stops_after_launch_failure(self):
        module = async_engine_class()
        native = FakeEngine()
        native.step = Mock(side_effect=RuntimeError("hip status 719: unspecified launch failure"))
        engine = module.AsyncEngine(native)
        try:
            with patch.object(module.traceback, "print_exc", Mock()):
                engine.start()
                request = engine.submit([1], SimpleNamespace())
                self.assertEqual([token async for token in engine.stream(request)], [])
            self.assertEqual(request.finish_reason, "error")
            with self.assertRaisesRegex(RuntimeError, "719"):
                engine.submit([2], SimpleNamespace())
            native.step.assert_called_once()
        finally:
            await engine.close()

    async def test_standalone_keeps_serving_after_a_failed_step(self):
        module = async_engine_class()
        native = FakeEngine()
        engine = module.AsyncEngine(native)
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
