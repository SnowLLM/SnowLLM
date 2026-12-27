# SPDX-License-Identifier: Apache-2.0
import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
import threading
import unittest

import httpx
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

from snowllm.execution import ExecutionScheduler, ModelExecutionContext
from snowllm.serve.registry import ModelBackend, ModelRegistry
from snowllm.serve.routing import ModelRouting
from snowllm.serve.state import serving

from _test_tags import tags

TEST_TAGS = ('cpu', 'unit')


@dataclass
class Stats:
    running: int = 0
    waiting: int = 0


class FakeEngine:
    def __init__(self, scheduler=None):
        self.scheduler = scheduler
        self.context = SimpleNamespace(activate=lambda: None, snapshot=lambda: {})
        self.engine = SimpleNamespace(runtime_config={'model_path': '/models/fake'})
        self.error = None
        self.memory = {}
        self.process_config = {}
        self.busy = False
        self.closed = False

    def start(self):
        pass

    async def close(self):
        self.closed = True

    def stats(self):
        return Stats()

    def cancel_all(self):
        self.busy = False


def state(name, scheduler=None):
    return SimpleNamespace(model_name=name, aliases={name: object()}, engine=FakeEngine(scheduler))


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_gpu_and_npu_run_in_parallel_but_each_target_serializes(self):
        schedulers = [ExecutionScheduler(target) for target in ('gpu', 'npu')]
        barrier = threading.Barrier(2, timeout=2)
        finish = threading.Event()
        entered = {target: threading.Event() for target in ('gpu', 'npu')}
        events = []

        def first(target):
            entered[target].set()
            barrier.wait()
            finish.wait(3)
            events.append(target)

        jobs = [asyncio.create_task(scheduler.run(lambda s=scheduler: first(s.target)))
                for scheduler in schedulers]
        try:
            async def started():
                while not all(event.is_set() for event in entered.values()):
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(started(), 2)
            following = [asyncio.create_task(s.run(lambda s=s: events.append(s.target + '-next')))
                         for s in schedulers]
            jobs.extend(following)
            await asyncio.sleep(0.01)
            for scheduler in schedulers:
                self.assertTrue(scheduler.snapshot()['running'])
                self.assertEqual(scheduler.snapshot()['waiting'], 1)
            self.assertEqual(events, [])
            finish.set()
            await asyncio.gather(*jobs)
            for target in ('gpu', 'npu'):
                self.assertLess(events.index(target), events.index(target + '-next'))
        finally:
            finish.set()
            await asyncio.gather(*jobs, return_exceptions=True)
            await asyncio.gather(*(s.close() for s in schedulers))

    async def test_npu_context_does_not_import_gpu_modules(self):
        from unittest.mock import patch
        with patch.dict('sys.modules', {'torch': None, 'snowllm.ops': None, 'snowllm.trace': None}):
            context = ModelExecutionContext(SimpleNamespace(runner=SimpleNamespace(model=object())), 'npu')
            scheduler = ExecutionScheduler('npu')
            try:
                self.assertEqual(await scheduler.run(lambda: 42, context=context), 42)
            finally:
                await scheduler.close()

    async def test_cancel_queued_npu_work_preserves_running_work_and_queue_count(self):
        scheduler = ExecutionScheduler('npu')
        entered, finish = threading.Event(), threading.Event()

        def native():
            entered.set()
            finish.wait(3)

        first = asyncio.create_task(scheduler.run(native))
        try:
            async def started():
                while not entered.is_set():
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(started(), 2)
            pending = asyncio.create_task(scheduler.run(lambda: self.fail('cancelled work ran')))
            await asyncio.sleep(0.01)
            self.assertEqual(scheduler.snapshot()['waiting'], 1)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            self.assertEqual(scheduler.snapshot()['waiting'], 0)
            self.assertTrue(scheduler.snapshot()['running'])
            self.assertFalse(first.done())
        finally:
            finish.set()
            await first
            await scheduler.close()

    async def test_round_robin_uses_one_thread_and_never_overlaps(self):
        scheduler = ExecutionScheduler()
        events, threads = [], set()
        active = 0

        def step(name):
            nonlocal active
            self.assertEqual(active, 0)
            active += 1
            threads.add(threading.get_ident())
            events.append(name)
            active -= 1

        async def producer(name):
            for _ in range(4):
                await scheduler.run(lambda: step(name))

        try:
            async with scheduler._lock:
                jobs = [asyncio.create_task(producer(name)) for name in ('a', 'b')]
                await asyncio.sleep(0)
                self.assertEqual(scheduler.waiting, 2)
            await asyncio.gather(*jobs)
            self.assertEqual(events, ['a', 'b'] * 4)
            self.assertEqual(len(threads), 1)
        finally:
            await scheduler.close()

    async def test_cancel_does_not_release_native_execution_early(self):
        scheduler = ExecutionScheduler()
        started, finish = threading.Event(), threading.Event()
        entered = []

        def native():
            started.set()
            finish.wait(3)
            entered.append('native')

        first = asyncio.create_task(scheduler.run(native))
        while not started.is_set():
            await asyncio.sleep(0.001)
        first.cancel()
        second = asyncio.create_task(scheduler.run(lambda: entered.append('next')))
        await asyncio.sleep(0.02)
        first.cancel()
        await asyncio.sleep(0.01)
        self.assertEqual(entered, [])
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await second
        await scheduler.close()
        self.assertEqual(entered, ['native', 'next'])


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.disposed = []
        self.registry = ModelRegistry(
            builder=lambda source, options, model_id: state(model_id or source),
            disposer=lambda item: self.disposed.append(item.model_name),
        )

    async def asyncTearDown(self):
        await self.registry.close()

    def install_npu(self, build=None):
        self.registry.backends['npu'] = ModelBackend(
            build or (lambda source, options, model_id, *, scheduler: state(model_id or source, scheduler)),
            lambda item: self.disposed.append('npu:' + item.model_name),
        )

    async def test_npu_unavailable_never_falls_back_to_gpu(self):
        with self.assertRaisesRegex(ValueError, 'dedicated runtime'):
            await self.registry.load('model.gguf', [], target='npu')
        self.assertFalse(self.registry.records)
        self.assertFalse(self.registry.snapshot()['queues']['npu']['available'])

    async def test_yarn_units_route_to_the_advertised_model(self):
        def build(source, options, model_id):
            item = state('Local')
            item.aliases.update({'Local-512k': object(), 'Local-1M': object()})
            return item

        self.registry.builder = build
        await self.registry.load('source', [])
        for alias in ('Local-512K', 'Local-1m'):
            lease = self.registry.acquire(alias)
            self.assertEqual(lease.id, 'Local')
            lease.active -= 1
        with self.assertRaises(LookupError):
            self.registry.acquire('local-512K')
        with self.assertRaises(ValueError):
            await self.registry.load('other', [], 'Local-512K')

    async def test_managed_usage_per_instance_and_sandbox_events(self):
        import os
        from pathlib import Path
        import tempfile
        from unittest.mock import AsyncMock, patch
        from fastapi import FastAPI
        from snowllm.daemon.api import create_app, create_inference_app
        from snowllm.daemon.manager import DaemonManager
        from snowllm.daemon.worker import configure
        from snowllm.telemetry import Telemetry

        class DeepSeekV41ForCausalLM:
            pass

        def build(source, options, model_id):
            item = state(model_id or source)
            item.model = DeepSeekV41ForCausalLM()
            item.engine.engine.runtime_config['gpu_arch'] = 'gfx1151'
            item.engine.engine.acct = SimpleNamespace(prefill_tokens=0, decode_tokens=0)
            return item

        self.registry.builder = build
        worker = FastAPI()
        configure(worker, self.registry)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ), \
                patch('snowllm.daemon.worker.enabled', return_value=True):
            manager = DaemonManager(Path(folder) / 'config.json')
            await manager.client.aclose()
            manager.stop_process = AsyncMock()
            manager.client = httpx.AsyncClient(transport=httpx.ASGITransport(worker))

            async def start(**kwargs):
                manager.process = SimpleNamespace(pid=1234, poll=lambda: None)
                manager.backend = 'http://worker'
                manager.shared_worker = True

            manager._start_shared_worker = start
            self.addAsyncCleanup(manager.close)
            admin = httpx.AsyncClient(transport=httpx.ASGITransport(create_app(manager)), base_url='http://admin')
            self.addAsyncCleanup(admin.aclose)

            async def submit(action, **body):
                response = await admin.post('/daemon/models/' + action, json=body)
                self.assertEqual(response.status_code, 200, response.text)
                await manager.task
                self.assertIsNone(manager.error)

            reporter = manager.telemetry = Telemetry(manager._telemetry_samples)
            reporter.emit()
            await submit('load', models=[dict(model='private-a')])
            self.assertIsNone(reporter.queue.get_nowait()['model_class'])
            first = reporter.queue.get_nowait()
            self.assertEqual((first['load_count'], first['model_class'], first['gpu_arch']),
                             (1, 'DeepSeekV41ForCausalLM', 'gfx1151'))
            self.assertNotIn('private', str(first))
            await submit('load', models=[dict(model='private-b'), dict(model='private-c')])
            self.assertEqual([reporter.queue.get_nowait()['load_count'] for _ in range(2)], [2, 3])
            await manager.set_default('private-b')
            await manager.refresh()
            self.assertTrue(reporter.queue.empty())
            for i, record in enumerate(self.registry.records.values(), 1):
                record.state.engine.engine.acct.prefill_tokens = i * 10
            await reporter.refresh()
            reporter.emit()
            rows = [reporter.queue.get_nowait() for _ in range(3)]
            self.assertEqual([(r['load_count'], r['prefill_tokens']) for r in rows], [(1, 10), (2, 20), (3, 30)])
            self.registry.records['private-a'].state.engine.engine.acct.decode_tokens = 7
            await submit('unload', id='private-a')
            last = reporter.queue.get_nowait()
            self.assertEqual((last['load_count'], last['decode_tokens']), (1, 7))
            await submit('unload', id='private-b')
            await submit('unload', id='private-c')
            self.assertFalse(reporter.models)

            manager.telemetry = None
            with patch.dict(os.environ, SNOWLLM_SANDBOX_CHILD='1', SNOWLLM_TELEMETRY_CHILD='1'), \
                    patch('snowllm.daemon.manager.telemetry_enabled', return_value=True), \
                    patch('snowllm.usage.enabled', return_value=True):
                manager.start_telemetry()
                api = create_inference_app(manager, api_key='secret')
                async with httpx.AsyncClient(transport=httpx.ASGITransport(api), base_url='http://api') as client:
                    url = '/health?telemetry=true&after='
                    self.assertNotIn('events', (await client.get(url + '0')).json())
                    client.headers['Authorization'] = 'Bearer secret'
                    await submit('load', models=[dict(model='private-a')])
                    self.registry.records['private-a'].state.engine.engine.acct.decode_tokens = 15
                    await submit('unload', id='private-a')
                    events = (await client.get(url + '0')).json()['events']
                    self.assertEqual([(e['load_count'], e['decode_tokens']) for e in events], [(0, 0), (1, 0), (1, 15)])
                    self.assertNotIn('private', str(events))
                    self.assertEqual((await client.get(url + '3')).json()['events'], [])
                    await submit('load', models=[dict(model='private-b')])
                    self.registry.records['private-b'].state.engine.engine.acct.decode_tokens = 9
                    final = (await client.get(url + '4&final=1')).json()['events']
                    self.assertEqual([(e['load_count'], e['decode_tokens']) for e in final], [(2, 9)])
                    self.assertTrue(manager.telemetry.queue.empty())

    async def test_worker_load_endpoint_routes_target_to_backend(self):
        from fastapi import FastAPI
        from snowllm.daemon.worker import configure

        self.install_npu()
        app = FastAPI()
        configure(app, self.registry)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://worker') as client:
            response = await client.post('/worker/load', json={'model': 'native-weights', 'id': 'n', 'target': 'npu'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['models'][0]['target'], 'npu')
            self.assertEqual(response.json()['default_model'], 'n')
            self.assertEqual(response.json()['loaded']['n'],
                             {'id': 'n', 'instance': self.registry.records['n'].instance})
            response = await client.post('/worker/load', json={
                'model': 'b', 'target': 'npu', 'options': ['--target', 'gpu']})
            self.assertEqual(response.status_code, 409)
            response = await client.post('/worker/load', json={'model': 'b', 'target': 'cpu'})
            self.assertEqual(response.status_code, 422)
            response = await client.post('/worker/unload', json={'id': 'n'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.disposed, ['npu:n'])

    async def test_target_options_and_api_target_must_agree(self):
        self.install_npu()
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            await self.registry.load('a', ['--target', 'gpu'], target='npu')
        await self.registry.load('a', ['--target=NPU'])
        self.assertEqual(self.registry.records['a'].target, 'npu')
        self.assertIs(self.registry.records['a'].state.engine.scheduler, self.registry.schedulers['npu'])
        self.assertIsNone(self.registry.process_config)
        await self.registry.unload('a')
        self.assertEqual(self.disposed, ['npu:a'])

    async def test_npu_lifecycle_does_not_wait_for_busy_gpu(self):
        self.install_npu()
        entered, finish = threading.Event(), threading.Event()

        def gpu_work():
            entered.set()
            finish.wait(3)

        work = asyncio.create_task(self.registry.scheduler.run(gpu_work))
        try:
            async def started():
                while not entered.is_set():
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(started(), 2)
            await asyncio.wait_for(self.registry.load('npu-model', [], target='npu'), 1)
            await asyncio.wait_for(self.registry.unload('npu-model'), 1)
            self.assertFalse(work.done())
            self.assertEqual(self.disposed, ['npu:npu-model'])
        finally:
            finish.set()
            await work

    async def test_device_failure_only_rejects_that_targets_models(self):
        self.install_npu()
        await self.registry.load('gpu-model', [])
        await self.registry.load('npu-model', [], target='npu')

        def fail():
            raise RuntimeError('device lost')

        for failed, healthy in (('gpu', 'npu'), ('npu', 'gpu')):
            with self.subTest(target=failed):
                scheduler = self.registry.schedulers[failed]
                with self.assertRaisesRegex(RuntimeError, 'device lost'):
                    await scheduler.run(fail)
                snapshot = self.registry.snapshot()
                self.assertIsNone(snapshot['worker_error'])
                self.assertIn(failed, snapshot['target_errors'])
                self.assertEqual({row['id']: row['state'] for row in snapshot['models']},
                                 {failed + '-model': 'failed', healthy + '-model': 'ready'})
                with self.assertRaises(RuntimeError):
                    self.registry.acquire(failed + '-model')
                record = self.registry.acquire(healthy + '-model')
                record.active -= 1
                self.assertEqual(await self.registry.schedulers[healthy].run(lambda: 42), 42)
                scheduler.failed = None

    async def test_duplicate_names_failure_and_default_are_isolated(self):
        await self.registry.load('a', [])
        await self.registry.load('b', [])
        self.assertEqual(self.registry.default, 'a')
        with self.assertRaises(ValueError):
            await self.registry.load('other', [], 'a')
        with self.assertRaises(LookupError):
            self.registry.acquire('unknown')
        self.registry.set_default('b')
        lease = self.registry.acquire()
        self.assertEqual(lease.id, 'b')
        lease.active -= 1
        await self.registry.unload('a')
        self.assertEqual(self.disposed, ['a'])
        self.assertEqual(self.registry.default, 'b')

    async def test_batch_returns_the_registered_instance_for_each_source(self):
        self.install_npu(lambda source, options, model_id, *, scheduler: state(model_id or 'served', scheduler))
        result = await self.registry.load_many([dict(model='b/recipe', target='npu'),
                                               dict(model='other', id='explicit')])
        self.assertEqual(result['loaded'], {
            'b/recipe': {'id': 'served', 'instance': self.registry.records['served'].instance},
            'explicit': {'id': 'explicit', 'instance': self.registry.records['explicit'].instance},
        })

    async def test_removing_default_does_not_retarget_model_less_requests(self):
        await self.registry.load('a', [])
        await self.registry.load('b', [])
        await self.registry.unload('a')
        await self.registry.load('c', [])
        self.assertIsNone(self.registry.default)
        with self.assertRaises(RuntimeError):
            self.registry.acquire()
        self.registry.set_default('b')
        record = self.registry.acquire()
        self.assertEqual(record.id, 'b')
        record.active -= 1

    async def test_unload_drains_a_lease_and_rejects_new_requests(self):
        await self.registry.load('a', [])
        record = self.registry.acquire('a')
        task = asyncio.create_task(self.registry.unload('a'))
        await asyncio.sleep(0.01)
        with self.assertRaises(RuntimeError):
            self.registry.acquire('a')
        self.assertFalse(task.done())
        record.active -= 1
        await task
        self.assertIsNone(self.registry.default)
        self.assertEqual(self.disposed, ['a'])

    async def test_failed_load_preserves_resident_model(self):
        await self.registry.load('a', [])

        def fail(*args):
            raise MemoryError('capacity shortfall')

        self.registry.builder = fail
        with self.assertRaises(MemoryError):
            await self.registry.load('b', [])
        self.assertEqual(self.registry.records['a'].phase, 'ready')
        self.assertEqual(self.registry.records['b'].phase, 'failed')
        self.assertEqual(self.registry.default, 'a')
        self.registry.builder = lambda *args: state('b')
        await self.registry.load('b', [])
        self.assertEqual(self.registry.records['b'].phase, 'ready')
        self.assertEqual(self.disposed, [])

    async def test_worker_recaptures_sibling_and_releases_failed_instance_before_retry(self):
        from fastapi import FastAPI
        from snowllm.daemon.worker import configure

        events = []
        original = state('a')
        sibling = state('b')
        replacement = state('a')
        for item in (original, sibling):
            item.engine.engine.runner = SimpleNamespace(budget=SimpleNamespace(retained_bytes=32, driver_bytes=8))
        original.engine.engine.capture_graphs = lambda: events.append('capture a')

        def fail_capture():
            raise RuntimeError('capture interrupted')

        def capture_sibling():
            self.assertEqual(self.registry.records['b'].phase, 'loading')
            events.append('capture b')

        def build(source, options, model_id):
            events.append('build ' + source)
            return {'first': original, 'sibling': sibling, 'retry': replacement}[source]

        sibling.engine.engine.capture_graphs = capture_sibling
        sibling.engine.start = lambda: events.append('start b')
        self.registry.builder = build
        self.registry.disposer = lambda item: events.append(('dispose', id(item), item.engine.closed))
        app = FastAPI()
        configure(app, self.registry)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://worker') as client:
            first = await client.post('/worker/load', json={'model': 'first', 'id': 'a'})
            self.assertEqual(first.status_code, 200)
            original.engine.engine.capture_graphs = fail_capture
            failed = await client.post('/worker/load', json={'model': 'sibling', 'id': 'b'})
            self.assertEqual(failed.status_code, 409)
            self.assertIn('capture interrupted', failed.json()['detail'])
            rows = {row['id']: row for row in (await client.get('/worker/status')).json()['models']}
            self.assertEqual((rows['a']['state'], rows['b']['state']), ('failed', 'ready'))
            self.assertEqual(rows['b']['memory']['graph_bytes'], 32)
            with self.assertRaisesRegex(RuntimeError, 'capture interrupted'):
                self.registry.acquire('a')
            lease = self.registry.acquire('b')
            lease.active -= 1
            sibling.engine.engine.capture_graphs = lambda: events.append('recapture b')
            retry = await client.post('/worker/load', json={'model': 'retry', 'id': 'a'})
            self.assertEqual(retry.status_code, 200)
            self.assertNotEqual(retry.json()['loaded']['a'], first.json()['loaded']['a'])
            lease = self.registry.acquire()
            self.assertIs(lease.state, replacement)
            lease.active -= 1
            unloaded = await client.post('/worker/unload', json={'id': 'a'})
            self.assertEqual(unloaded.status_code, 200)
        self.assertEqual(events, ['build first', 'capture a', 'build sibling', 'capture b', 'start b',
                                  ('dispose', id(original), True), 'build retry', 'recapture b',
                                  ('dispose', id(replacement), True)])

    async def test_fatal_capture_failure_leaves_only_healthy_target_ready(self):
        self.install_npu()
        events = []

        def fail_capture():
            events.append('capture a')
            raise RuntimeError('device lost')

        def build(source, options, model_id):
            item = state(source)
            item.engine.engine.capture_graphs = fail_capture if source == 'a' else lambda: events.append('capture b')
            item.engine.start = lambda: events.append('start ' + source)
            return item

        self.registry.builder = build
        with self.assertRaisesRegex(RuntimeError, 'device lost'):
            await self.registry.load_many([dict(model='a'), dict(model='b'), dict(model='c', target='npu')])
        self.assertEqual({name: record.phase for name, record in self.registry.records.items()},
                         {'a': 'failed', 'b': 'failed', 'c': 'ready'})
        self.assertIn('device lost', self.registry.snapshot()['target_errors']['gpu'])
        self.assertEqual(events, ['capture a'])
        lease = self.registry.acquire('c')
        lease.active -= 1

    async def test_runtime_failure_is_reported_and_same_load_replaces_instance(self):
        self.registry.builder = lambda source, options, model_id: state(model_id or 'implicit')
        for model_id in (None, 'explicit'):
            with self.subTest(model_id=model_id):
                name = model_id or 'implicit'
                await self.registry.load('recipe', [], model_id)
                old = self.registry.records[name]
                old.state.engine.error = 'decode step failed'
                self.assertEqual(old.snapshot()['state'], 'failed')
                with self.assertRaisesRegex(RuntimeError, 'decode step failed'):
                    self.registry.acquire(name)
                result = await self.registry.load('recipe', ['--max-model-len', '8192'], model_id)
                self.assertNotEqual(result['loaded'][model_id or 'recipe']['instance'], old.instance)
                self.assertIsNone(old.state)
                self.assertEqual(self.disposed[-1], name)
                lease = self.registry.acquire()
                self.assertEqual(lease.id, name)
                lease.active -= 1
                await self.registry.unload(name)

    async def test_implicit_retry_keeps_other_served_names_from_the_same_source(self):
        from snowllm.cli import parser
        cli = parser()

        def build(source, options, model_id):
            names = cli.parse_args([source, *options]).served_model_name
            return state(names[0].partition('=')[0] if names else 'base')

        self.registry.builder = build
        for name in ('helper', 'other'):
            await self.registry.load('recipe', ['--served-model-name', name])
            self.registry.records[name].state.engine.error = 'engine start failed'
        other = self.registry.records['other']
        await self.registry.load('recipe', ['--max-model-len', '8192'])
        self.assertEqual(self.disposed, [])
        await self.registry.load('recipe', ['--served-model-name=helper', '--max-model-len', '8192'])
        self.assertEqual(self.disposed, ['helper'])
        self.assertIs(self.registry.records['other'], other)
        self.assertEqual({r.id: r.status for r in self.registry.records.values()},
                         {'base': 'ready', 'helper': 'ready', 'other': 'failed'})

    @tags('hip_shim')
    async def test_advertised_alias_routes_past_a_failed_load_record(self):
        from fastapi import FastAPI
        from unittest.mock import patch
        from snowllm.serve import api
        from snowllm.serve.state import Alias
        from snowllm.loading import serving_model_row

        def build(source, options, model_id):
            if source == 'missing':
                raise FileNotFoundError('missing weights')
            item = state('base')
            item.aliases = {'base': Alias(1, 4096), 'base-512k': Alias(2, 4096)}
            item.tokenizer, item.model, item.created = None, None, 0
            return item

        self.registry.builder = build
        with self.assertRaises(FileNotFoundError):
            await self.registry.load('missing', [], 'base-512k')
        await self.registry.load('base', [])
        app = FastAPI()
        app.state.registry = self.registry
        app.add_middleware(ModelRouting)
        app.get('/v1/models')(api.models)

        @app.post('/v1/probe')
        async def probe():
            return serving().model_name

        with patch.object(api.app.state, 'registry', self.registry, create=True):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://worker') as client:
                models = (await client.get('/v1/models')).json()['data']
                self.assertIn('base-512k', [row['id'] for row in models])
                response = await client.post('/v1/probe', json={'model': 'base-512k'})
                self.assertEqual((response.status_code, response.json()), (200, 'base'))
        rows = self.registry.snapshot()['models']
        self.assertEqual(serving_model_row(rows, 'base-512k')['id'], 'base')
        await self.registry.unload('base-512k')
        self.assertEqual(self.registry.records['base'].status, 'ready')

    async def test_capture_timeout_restores_existing_model_and_allows_retry(self):
        from unittest.mock import patch

        await self.registry.load('base', [])
        captured = []

        def capture(record):
            captured.append(record.id)
            if record.id == 'slow':
                self.registry._load_deadline = 0

        with patch.object(self.registry, '_capture_record', side_effect=capture):
            with self.assertRaisesRegex(TimeoutError, 'model loading timed out'):
                await self.registry.load_many([dict(model='slow'), dict(model='next')], timeout=10)
        self.assertEqual(captured, ['base', 'slow'])
        self.assertIsNone(self.registry.operation)
        lease = self.registry.acquire('base')
        lease.active -= 1
        for name in ('slow', 'next'):
            self.assertEqual(self.registry.records[name].phase, 'failed')
            with self.assertRaisesRegex(RuntimeError, 'timed out'):
                self.registry.acquire(name)
        await self.registry.load('slow', [])
        self.assertEqual(self.registry.records['slow'].phase, 'ready')

    async def test_load_timeout_while_draining_preserves_active_model(self):
        await self.registry.load('a', [])
        lease = self.registry.acquire()
        lease.state.engine.engine.capture_graphs = lambda: self.fail('captured while request was active')
        with self.assertRaisesRegex(TimeoutError, 'timed out'):
            await self.registry.load('b', [], timeout=.01)
        self.assertEqual((lease.status, lease.active), ('ready', 1))
        self.assertEqual(self.registry.records['b'].phase, 'skipped')
        lease.active -= 1

    async def test_retry_keeps_failed_record_if_disposal_fails_or_load_is_cancelled(self):
        await self.registry.load('a', [])
        old = self.registry.records['a']
        old.phase, old.error = 'failed', 'capture failed'

        def fail_dispose(item):
            raise RuntimeError('disposal interrupted')

        self.registry.disposer = fail_dispose
        with self.assertRaisesRegex(RuntimeError, 'disposal interrupted'):
            await self.registry.load('retry', [], 'a')
        self.assertIs(self.registry.records['a'], old)
        self.assertIn('disposal interrupted', old.snapshot()['error'])
        self.assertIsNotNone(old.state)

        started, finish = threading.Event(), threading.Event()

        def dispose(item):
            started.set()
            finish.wait(3)
            self.disposed.append(item.model_name)

        self.registry.disposer = dispose
        retry = asyncio.create_task(self.registry.load('retry', [], 'a'))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            self.assertEqual(self.registry.snapshot()['models'][0]['state'], 'unloading')
            retry.cancel()
        finally:
            finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await retry
        self.assertIs(self.registry.records['a'], old)
        self.assertIsNone(old.state)
        self.assertEqual(old.phase, 'failed')
        await self.registry.load('retry', [], 'a')
        self.assertEqual(self.registry.records['a'].phase, 'ready')
        self.assertEqual(self.disposed, ['a'])

    async def test_batch_failure_records_unattempted_models_and_logs_the_cause(self):
        built = []
        original = self.registry.builder

        def build(source, options, model_id):
            built.append(source)
            if source == 'missing-draft':
                raise FileNotFoundError('draft weights are missing')
            return original(source, options, model_id)

        self.registry.builder = build
        with self.assertLogs('snowllm.serve.registry', level='WARNING') as logs:
            with self.assertRaisesRegex(FileNotFoundError, 'draft weights are missing'):
                await self.registry.load_many([dict(model='a'), dict(model='missing-draft'), dict(model='later')])
        self.assertEqual(built, ['a', 'missing-draft'])
        rows = {row['id']: row for row in self.registry.snapshot()['models']}
        self.assertEqual({key: row['state'] for key, row in rows.items()},
                         {'a': 'ready', 'missing-draft': 'failed', 'later': 'skipped'})
        self.assertEqual(rows['later']['blocked_by'], 'missing-draft')
        self.assertIn('Not attempted', rows['later']['error'])
        self.assertIn('draft weights are missing', '\n'.join(logs.output))
        self.assertIn('Traceback', '\n'.join(logs.output))
        self.assertEqual(self.registry.default, 'a')
        record = self.registry.acquire('a')
        record.active -= 1
        self.registry.builder = original
        ready_instance = self.registry.records['a'].instance
        result = await self.registry.load_many([dict(model='missing-draft'), dict(model='later')])
        self.assertEqual(set(result['loaded']), {'missing-draft', 'later'})
        self.assertEqual(self.registry.records['a'].instance, ready_instance)
        self.assertTrue(all(row['state'] == 'ready' for row in result['models']))

    async def test_cancelled_load_disposes_completed_build(self):
        started, finish = threading.Event(), threading.Event()

        def build(*args):
            started.set()
            finish.wait(3)
            return state('a')

        self.registry.builder = build
        task = asyncio.create_task(self.registry.load('a', []))
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.disposed, ['a'])
        self.assertIsNone(self.registry.default)

    async def test_status_is_frozen_while_native_disposal_changes_the_engine(self):
        await self.registry.load('a', [])
        started, finish = threading.Event(), threading.Event()

        def dispose(item):
            item.engine.engine = None
            item.engine.stats = lambda: self.fail('status must not read a disposing engine')
            started.set()
            finish.wait(3)
            self.disposed.append(item.model_name)

        self.registry.disposer = dispose
        task = asyncio.create_task(self.registry.unload('a'))
        try:
            while not started.is_set():
                await asyncio.sleep(0.001)
            row = self.registry.snapshot()['models'][0]
            self.assertEqual(row['state'], 'unloading')
            self.assertEqual(row['engine']['running'], 0)
        finally:
            finish.set()
            await task

    async def test_shutdown_waits_for_build_and_disposes_before_executor_closes(self):
        started, finish = threading.Event(), threading.Event()

        def build(*args):
            started.set()
            finish.wait(3)
            return state('new')

        self.registry.builder = build
        load = asyncio.create_task(self.registry.load('new', []))
        while not started.is_set():
            await asyncio.sleep(0.001)
        close = asyncio.create_task(self.registry.close())
        await asyncio.sleep(0.01)
        self.assertFalse(close.done())
        finish.set()
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            await load
        await close
        self.assertEqual(self.disposed, ['new'])
        self.assertFalse(self.registry.records)

    async def test_routing_releases_parsed_body_before_replaying_chunks(self):
        import json
        import weakref
        from unittest.mock import patch

        class Body(dict):
            pass

        await self.registry.load('a', [])
        messages = iter([{'type': 'http.request', 'body': b'{"model":', 'more_body': True},
                         {'type': 'http.request', 'body': b'"a"}'}])
        refs = []
        loads = json.loads

        def parse(data):
            body = Body(loads(data))
            refs.append(weakref.ref(body))
            return body

        async def receive():
            return next(messages)

        async def handler(scope, replay, send):
            self.assertIsNone(refs[0]())
            self.assertEqual(serving().model_name, 'a')
            self.assertEqual((await replay())['body'], b'{"model":')
            self.assertEqual((await replay())['body'], b'"a"}')

        app = Starlette()
        app.state.registry = self.registry
        scope = dict(type='http', app=app, path='/v1/completions', method='POST')
        with patch('snowllm.serve.routing.json.loads', parse):
            await ModelRouting(handler)(scope, receive, None)

    async def test_routing_binds_entire_stream_and_releases_lease(self):
        await self.registry.load('a', [])
        await self.registry.load('b', [])

        async def handler(request):
            self.assertEqual((await request.json())['model'], 'a')

            async def chunks():
                yield serving().model_name
                self.registry.set_default('b')
                await asyncio.sleep(0)
                yield serving().model_name

            return StreamingResponse(chunks())

        app = Starlette(routes=[Route('/v1/chat/completions', handler, methods=['POST'])])
        app.state.registry = self.registry
        app.add_middleware(ModelRouting)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url='http://test'
        ) as client:
            response = await client.post('/v1/chat/completions', json={'model': 'a'})
            self.assertEqual(response.text, 'aa')
            self.assertEqual(self.registry.records['a'].active, 0)
            self.assertEqual(self.registry.default, 'b')
            response = await client.post('/v1/chat/completions', json={'model': 'missing'})
            self.assertEqual(response.status_code, 404)
            response = await client.post('/v1/messages', json={'model': 'missing'})
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()['error']['type'], 'not_found_error')


if __name__ == '__main__':
    unittest.main()
