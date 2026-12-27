# SPDX-License-Identifier: Apache-2.0
import asyncio
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import FastAPI
from starlette.requests import Request

from snowllm.daemon.api import create_app, create_inference_app
from snowllm.daemon.manager import DaemonManager
from snowllm.daemon.tasks import TaskQueue
from snowllm.benchmark.config import BenchmarkConfig
from snowllm.daemon.worker import configure
from snowllm.metrics import RequestTiming
from snowllm.serve.registry import ModelRegistry
from snowllm.serve.routing import ModelRouting, track_usage

TEST_TAGS = ('cpu', 'unit')


@dataclass
class Stats:
    running: int = 0
    waiting: int = 0


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.queue = TaskQueue()

    async def asyncTearDown(self):
        await self.queue.close()

    async def test_fifo_pending_cancellation_and_concurrent_inference(self):
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def first(row):
            entered.set()
            await release.wait()
            calls.append('first')

        async def following(row):
            calls.append(row['model'])

        request = self.queue.begin_request('chat', 'gpu', AsyncMock())
        head, head_done = self.queue.submit('load', 'first', 'gpu', first)
        middle, middle_done = self.queue.submit('unload', 'middle', 'gpu', following)
        tail, tail_done = self.queue.submit('load', 'tail', 'npu', following)
        await entered.wait()
        snapshot = {row['id']: row for row in self.queue.snapshot()}
        self.assertEqual(snapshot[tail['id']]['waiting_for'], middle['id'])
        self.assertEqual(snapshot[middle['id']]['waiting_for'], head['id'])
        self.assertEqual(snapshot[request['id']]['state'], 'running')
        await self.queue.cancel(middle['id'])
        self.assertEqual((await middle_done)['state'], 'cancelled')
        release.set()
        await self.queue.runner
        self.assertEqual(calls, ['first', 'tail'])
        self.assertEqual((await head_done)['state'], 'completed')
        self.assertEqual((await tail_done)['state'], 'completed')
        self.queue.finish_request(request['id'], 'completed')
        self.assertFalse(self.queue.busy)

    async def test_cancellation_cleanup_finishes_before_next_operation(self):
        entered, cleaning, cleaned, next_started = (asyncio.Event() for _ in range(4))

        async def run(row):
            entered.set()
            await asyncio.Event().wait()

        async def cancel():
            execution = self.queue.execution
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)
            cleaning.set()
            await cleaned.wait()

        async def following(row):
            next_started.set()

        head, _ = self.queue.submit('load', 'first', 'gpu', run, cancel=cancel)
        self.queue.submit('unload', 'next', 'gpu', following)
        await entered.wait()
        cancelling = asyncio.create_task(self.queue.cancel(head['id']))
        await cleaning.wait()
        self.assertFalse(next_started.is_set())
        cleaned.set()
        await cancelling
        await self.queue.runner
        self.assertTrue(next_started.is_set())
        self.assertEqual(head['state'], 'cancelled')

    async def test_cancel_between_dispatch_and_callback_does_not_touch_previous_operation(self):
        run, cancel = AsyncMock(), AsyncMock()
        row, done = self.queue.submit('benchmark', 'main', 'all', run, cancel=cancel)
        await asyncio.sleep(0)
        await self.queue.cancel(row['id'])
        await done
        run.assert_not_awaited()
        cancel.assert_not_awaited()
        self.assertEqual(row['state'], 'cancelled')

    async def test_failure_and_queue_timeout_do_not_stall_following_jobs(self):
        self.queue.wait_timeout = .03
        release, entered = asyncio.Event(), asyncio.Event()

        async def failing(row):
            entered.set()
            await release.wait()
            raise ValueError('load failed')

        head, _ = self.queue.submit('load', 'broken', 'gpu', failing)
        tail, done = self.queue.submit('unload', 'expired', 'gpu', AsyncMock())
        await entered.wait()
        self.assertEqual((await asyncio.wait_for(done, 1))['state'], 'failed')
        self.assertIn('timed out', tail['error'])
        release.set()
        await self.queue.runner
        self.assertEqual(head['state'], 'failed')
        self.queue.wait_timeout = 1
        following, done = self.queue.submit('load', 'retry', 'gpu', AsyncMock())
        await done
        self.assertEqual(following['state'], 'completed')

    async def test_running_unload_is_not_cancellable_and_history_is_bounded(self):
        self.queue.history_limit = 3
        for index in range(8):
            _, done = self.queue.submit('unload', str(index), 'gpu', AsyncMock())
            await done
        self.assertEqual(len(self.queue.snapshot()), 3)
        entered, release = asyncio.Event(), asyncio.Event()

        async def run(row):
            entered.set()
            await release.wait()

        row, _ = self.queue.submit('unload', 'active', 'gpu', run)
        await entered.wait()
        with self.assertRaisesRegex(ValueError, 'cannot be cancelled'):
            await self.queue.cancel(row['id'])
        release.set()
        await self.queue.runner

    async def test_shutdown_cancels_queued_work_and_does_not_execute_it(self):
        entered = asyncio.Event()

        async def run(row):
            entered.set()
            await asyncio.Event().wait()

        head, _ = self.queue.submit('unload', 'active', 'gpu', run)
        following = AsyncMock()
        tail, done = self.queue.submit('load', 'queued', 'gpu', following)
        await entered.wait()
        await self.queue.close()
        self.assertEqual(head['state'], 'cancelled')
        self.assertEqual((await done)['state'], 'cancelled')
        following.assert_not_awaited()
        self.assertEqual(tail['state'], 'cancelled')


class ManagerQueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = DaemonManager(Path(self.tmp.name) / 'config.json')
        self.manager.stop_process = AsyncMock()
        self.api = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.manager)),
                                    base_url='http://127.0.0.1')

    async def asyncTearDown(self):
        await self.api.aclose()
        await self.manager.close()
        self.tmp.cleanup()

    async def test_model_operations_queue_and_keep_submission_sources(self):
        entered, release = asyncio.Event(), asyncio.Event()
        seen = []

        async def operation(kind, payload):
            if not seen:
                entered.set()
                await release.wait()
            seen.append((kind, payload))

        with patch.object(self.manager, '_model_operation', side_effect=operation):
            first = await self.manager.add_model('/models/first', [], 'first')
            await entered.wait()
            old_root = self.manager.models_dir
            second = await self.manager.add_models([dict(model='/models/a', id='a'), dict(model='/models/b', id='b')])
            self.manager.configure(str(Path(self.tmp.name) / 'new-root'))
            rows = (await self.api.get('/daemon/tasks')).json()['tasks']
            self.assertEqual(rows[-1]['waiting_for'], first['task_id'])
            self.assertEqual(rows[-1]['models'][1]['id'], 'b')
            release.set()
            await self.manager.task
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1][1]['models_dir'], old_root)
        self.assertEqual(self.manager.jobs.records[second['task_id']]['state'], 'completed')

    async def test_replaced_model_instance_cannot_be_unloaded_by_stale_task(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocker(row):
            entered.set()
            await release.wait()

        self.manager.jobs.submit('load', 'block', 'gpu', blocker)
        await entered.wait()
        self.manager.models = [dict(id='main', instance='old', state='ready')]
        result = await self.manager.unload_model('main')
        self.manager.models[0]['instance'] = 'new'
        release.set()
        await self.manager.task
        row = self.manager.jobs.records[result['task_id']]
        self.assertEqual(row['state'], 'failed')
        self.assertIn('instance', row['error'])
        self.assertEqual(self.manager.models[0]['instance'], 'new')

    @patch.dict('os.environ')
    async def test_running_load_rejects_cancellation_during_capture_and_finishes_before_unload(self):
        entered, release = threading.Event(), threading.Event()
        disposed = []

        def capture():
            entered.set()
            self.assertTrue(release.wait(5))

        def build(source, options, model_id):
            engine = SimpleNamespace(
                error=None, busy=False, memory={}, process_config={},
                engine=SimpleNamespace(runtime_config={'model_path':'/models/fake', 'max_model_len':4096}),
                context=SimpleNamespace(activate=lambda: None, snapshot=lambda: {}),
                stats=Stats, start=Mock(), close=AsyncMock(), cancel_all=Mock())
            if source == 'slow':
                engine.engine.capture_graphs = capture
                engine.engine.runner = SimpleNamespace(budget=SimpleNamespace(retained_bytes=0, driver_bytes=0))
            return SimpleNamespace(model_name=model_id, aliases={model_id:object()}, engine=engine)

        registry = ModelRegistry(builder=build, disposer=lambda state: disposed.append(state.model_name))
        app = FastAPI()
        configure(app, registry)
        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://worker')
        self.manager.process = SimpleNamespace(poll=lambda:None, pid=1234)
        self.manager.backend, self.manager.shared_worker = 'http://worker', True
        try:
            first = await self.manager.add_model('fast', [], 'first')
            await asyncio.wait_for(self.manager.task, 3)
            self.assertEqual(self.manager.jobs.records[first['task_id']]['state'], 'completed')
            second = await self.manager.add_model('slow', [], 'second')
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(.01)
            self.assertTrue(entered.is_set())
            following = await self.manager.unload_model('first')
            for path in ('/daemon/load/cancel', f"/daemon/tasks/{second['task_id']}/cancel"):
                response = await self.api.post(path)
                self.assertEqual(response.status_code, 409)
            response = await self.manager.client.post('/worker/load/cancel')
            self.assertEqual(response.status_code, 409)
            job = self.manager.jobs.records[second['task_id']]
            self.assertEqual((job['state'], job['cancellable'], job['cancel_requested']), ('running', False, False))
            self.assertEqual(self.manager.jobs.records[following['task_id']]['state'], 'queued')
            release.set()
            await asyncio.wait_for(self.manager.task, 3)
            self.assertEqual(job['state'], 'completed')
            self.assertEqual(job['loaded']['second']['instance'], registry.records['second'].instance)
            self.assertEqual(registry.records['second'].status, 'ready')
            self.assertEqual(self.manager.jobs.records[following['task_id']]['state'], 'completed')
            self.assertEqual(disposed, ['first'])
        finally:
            release.set()
            await self.manager.jobs.close()
            await registry.close()

    async def test_worker_exit_during_load_fails_models_and_task(self):
        proc = Mock(pid=1234, returncode=None)
        proc.poll.side_effect = lambda: proc.returncode
        self.manager.process = proc
        self.manager.backend, self.manager.shared_worker = 'http://worker', True

        async def disconnect(*args, **kwargs):
            self.manager.accept_snapshot(dict(operation={'kind': 'load', 'stage': 'loading'},
                models=[dict(id='old', state='draining'), dict(id='new', state='loading')]))
            proc.returncode = 42
            raise httpx.RemoteProtocolError('Server disconnected')

        with patch.object(self.manager.client, 'post', side_effect=disconnect):
            submission = await self.manager.add_model('recipe', [], 'new')
            await self.manager.task
        for _ in range(2):
            status = (await self.api.get('/daemon/status')).json()
            self.assertEqual(status['state'], 'failed')
            self.assertIn('exited with code 42', status['error'])
            self.assertEqual([(r['id'], r['state'], r['error']) for r in status['models']],
                             [('old', 'failed', status['error']), ('new', 'failed', status['error'])])
            self.assertIsNone(status['operation'])
        task = self.manager.jobs.records[submission['task_id']]
        self.assertEqual((task['state'], task['error']), ('failed', status['error']))

    async def test_failed_load_prevents_queued_benchmark_from_using_old_model(self):
        entered, release = asyncio.Event(), asyncio.Event()
        self.manager.shared_worker, self.manager.backend = True, 'http://worker'
        self.manager.models = [dict(id='main', instance='old', state='ready',
            runtime_config={'model_path':'/models/old', 'max_model_len':4096, 'max_num_seqs':1})]

        async def operation(kind, payload):
            entered.set()
            await release.wait()
            raise ValueError('weights are missing')

        with patch.object(self.manager, '_model_operation', side_effect=operation):
            await self.manager.add_model('/models/missing', [], 'main')
            await entered.wait()
            benchmark = await self.manager.benchmarks.start(BenchmarkConfig(model_id='main', isl=[1024]))
            release.set()
            with patch.object(self.manager.benchmarks, 'execute', new_callable=AsyncMock) as execute:
                await self.manager.task
                execute.assert_not_awaited()
        self.assertEqual(self.manager.benchmarks.detail(benchmark['id'])['state'], 'failed')
        self.assertEqual(self.manager.jobs.records[benchmark['id']]['state'], 'failed')
        self.assertEqual(self.manager.benchmarks.detail(benchmark['id'])['error'],
                         'the required model load failed: weights are missing')

    async def test_cancel_queued_benchmark_updates_saved_record_and_is_local_only(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocker(row):
            entered.set()
            await release.wait()

        self.manager.jobs.submit('load', 'main', 'gpu', blocker)
        await entered.wait()
        benchmark = await self.manager.benchmarks.start(BenchmarkConfig(model_id='main', isl=[1024]))
        response = await self.api.post('/daemon/tasks/' + benchmark['id'] + '/cancel')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.manager.benchmarks.detail(benchmark['id'])['state'], 'cancelled')
        self.assertEqual((await self.api.post('/daemon/tasks/unknown/cancel')).status_code, 404)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_inference_app(self.manager)),
                                    base_url='http://local') as public:
            self.assertEqual((await public.get('/daemon/tasks')).status_code, 404)
        release.set()
        await self.manager.jobs.runner

    async def test_inference_cancellation_before_headers_releases_request(self):
        entered = asyncio.Event()

        async def upstream(request):
            entered.set()
            await asyncio.Event().wait()

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        request = asyncio.create_task(self.api.post('/daemon/inference/chat/completions',
            json={'model': 'main', 'messages': [{'role': 'user', 'content': 'private prompt'}]}))
        await entered.wait()
        row = self.manager.task_snapshot()[-1]
        self.assertEqual(row['kind'], 'inference')
        self.assertNotIn('private prompt', json.dumps(row))
        response = await self.api.post(f"/daemon/tasks/{row['id']}/cancel")
        self.assertEqual(response.status_code, 200)
        self.assertEqual((await asyncio.wait_for(request, 1)).status_code, 499)
        self.assertEqual(self.manager.active, 0)
        self.assertEqual(self.manager.jobs.records[row['id']]['state'], 'cancelled')

    @patch('snowllm.daemon.worker.enabled', new=lambda: True)
    async def test_inference_usage_follows_task_id_across_concurrent_requests(self):
        worker = FastAPI()
        worker.add_middleware(ModelRouting)
        snapshot = dict(models=[dict(id='main', instance='test', target='gpu', state='ready')], default_model='main')
        record = SimpleNamespace(active=0, state=object())

        def acquire(name):
            record.active += 1
            return record

        configure(worker, SimpleNamespace(snapshot=lambda: snapshot, records={'main': record}, acquire=acquire))
        entered, release = asyncio.Event(), asyncio.Event()

        @worker.post('/v1/chat/completions')
        async def complete(body: dict):
            count = body['count']
            request = SimpleNamespace(out=[], timing=RequestTiming())
            track_usage(count, request)
            request.timing.add('prefill', count - 1, 0.5)
            if count == 5:
                entered.set()
                await release.wait()
            request.out.extend([12345] * count)
            request.timing.add('decode', count - 1, 0.25)
            return {'content': 'private reply'}

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=worker))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        self.manager.shared_worker = True
        self.manager.process = SimpleNamespace(pid=42, poll=lambda: None)
        path = '/daemon/inference/chat/completions'
        first = asyncio.create_task(self.api.post(path, json={'count': 5}))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            task_id = self.manager.task_snapshot()[-1]['id']
            second = await self.api.post(path, json={'count': 8}, headers={'X-SnowLLM-Task-ID': task_id})
            self.assertEqual(second.json(), {'content': 'private reply'})
            rows = (await self.api.get('/daemon/tasks')).json()['tasks']
            self.assertEqual(rows[0]['metrics'], dict(prompt_tokens=5, completion_tokens=0,
                                                      prefill_tok_s=8, decode_tok_s=None))
            self.assertEqual(rows[1]['metrics'], dict(prompt_tokens=8, completion_tokens=8,
                                                      prefill_tok_s=14, decode_tok_s=28))
        finally:
            release.set()
            await first
        tasks = (await self.api.get('/daemon/status')).json()['tasks']
        self.assertEqual(tasks[0]['metrics']['decode_tok_s'], 16)
        self.assertEqual(tasks[0]['metrics']['completion_tokens'], 5)
        self.assertEqual(tasks[1]['metrics'], rows[1]['metrics'])
        self.assertEqual(record.active, 0)
        self.assertNotIn('private reply', json.dumps(tasks))
        self.assertFalse(worker.state.request_usage.active)

    async def test_direct_benchmark_requests_appear_only_while_active(self):
        worker = FastAPI()
        worker.add_middleware(ModelRouting)
        record = SimpleNamespace(id='main', target='gpu', active=0, state=object())
        snapshot = dict(models=[dict(id='main', target='gpu', state='ready')], default_model='main')

        def acquire(name):
            record.active += 1
            return record

        configure(worker, SimpleNamespace(snapshot=lambda: snapshot, records={'main': record}, acquire=acquire))
        worker.state.benchmark.owner = 'run'
        worker.state.benchmark.started = True
        entered, release = asyncio.Event(), asyncio.Event()

        @worker.post('/v1/chat/completions')
        async def complete(body: dict):
            track_usage(body['count'], SimpleNamespace(out=[12345], timing=RequestTiming()))
            if record.active == 2:
                entered.set()
            await release.wait()
            return {}

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=worker))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        self.manager.shared_worker = True
        self.manager.process = SimpleNamespace(pid=42, poll=lambda: None)
        parent = self.manager.jobs.create('benchmark', 'main', 'all', task_id='run')
        parent['state'] = 'running'
        self.manager.benchmarks.current = parent
        requests = [asyncio.create_task(self.manager.client.post('http://worker/v1/chat/completions',
            headers={'X-SnowLLM-Benchmark': 'run'}, json={'count': count, 'prompt': 'private prompt'}))
            for count in (128, 512)]
        try:
            await asyncio.wait_for(entered.wait(), 3)
            status = (await self.api.get('/daemon/status')).json()
            self.assertEqual(status['active_requests'], 2)
            rows = status['tasks'][1:]
            self.assertEqual(len({row['id'] for row in rows}), 2)
            self.assertEqual(sorted(row['metrics']['prompt_tokens'] for row in rows), [128, 512])
            for row in rows:
                self.assertEqual((row['kind'], row['benchmark_id'], row['model'], row['target']),
                                 ('inference', 'run', 'main', 'gpu'))
                self.assertEqual(row['metrics']['completion_tokens'], 1)
                self.assertFalse(row['cancellable'])
            self.assertNotIn('private prompt', json.dumps(rows))
            self.assertEqual((await self.api.get('/daemon/tasks')).json()['tasks'][1:], rows)
        finally:
            release.set()
            await asyncio.gather(*requests)
            self.manager.jobs.finish('run', 'completed')
        self.assertEqual(self.manager.task_snapshot(), [parent])
        self.assertFalse(worker.state.request_usage.benchmark_requests)
        self.assertFalse(worker.state.request_usage.snapshot())
        self.assertEqual((await self.api.get('/daemon/status')).json()['active_requests'], 0)

    async def test_inference_task_tracks_stream_errors_and_preserves_events(self):
        class Stream(httpx.AsyncByteStream):
            def __init__(self, content):
                self.content = content

            async def __aiter__(self):
                for offset in range(0, len(self.content), 3):
                    yield self.content[offset:offset + 3]

        def upstream(request):
            content = gzip.compress(body) if compressed else body
            headers = {'content-type': 'text/event-stream; charset=utf-8', 'content-length': str(len(content))}
            if compressed:
                headers['content-encoding'] = 'gzip'
            return httpx.Response(200, headers=headers, stream=Stream(content))

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        partial = 'data: {"delta":"private reply é"}\r\n\r\n'.encode()
        cases = [
            ('responses', b'data: {"type":"response.failed",\r\ndata: "response":{"status":"failed"}}\r\n\r\n', 'failed'),
            ('chat/completions', b'data: {"error":{"message":"failure"}}\n\ndata: [DONE]\n\n', 'failed'),
            ('completions', b'data: {"error":{"message":"failure"}}\n\n', 'failed'),
            ('messages', b'event: error\rdata: {"type":"error","error":{"type":"api_error"}}\r\r', 'failed'),
            ('responses', b'data: {"type":"response.completed","response":{"error":null}}\n\n', 'completed'),
            ('responses', b'data: {"type":"response.incomplete"}\n\n', 'completed'),
            ('messages', b'event: message_stop\ndata: {"type":"message_stop"}\n\n', 'completed'),
            ('chat/completions', b'', 'interrupted'),
            ('completions', b'data: {"text":"[DONE]"}\n\n', 'interrupted'),
            ('messages', b'data: {"text":"message_stop"}\n\n', 'interrupted'),
            ('responses', b'data: {"type":"response.output_text.delta","delta":"response.completed"}\n\n', 'interrupted'),
            ('chat/completions', b'data: {"choices":[{"delta":{"content":"response.failed"}}]}\n\ndata: [DONE]\n\n',
             'completed'),
        ]
        transport = httpx.ASGITransport(app=create_inference_app(self.manager))
        async with httpx.AsyncClient(transport=transport, base_url='http://local') as public:
            for path, terminal, expected in cases:
                with self.subTest(path=path, terminal=terminal):
                    body = partial + terminal
                    compressed = path == 'completions'
                    result = await public.post('/v1/' + path, json={'model':'main', 'stream':True})
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.content, body)
                    row = self.manager.jobs.records[result.headers['x-snowllm-task-id']]
                    self.assertEqual(row['state'], expected)
                    self.assertEqual(bool(row['error']), expected != 'completed')
                    self.assertNotIn('private reply', json.dumps(row))
                    self.assertEqual(self.manager.active, 0)

    async def test_disconnect_after_delivered_response_does_not_cancel_inference(self):
        # A client can close after receiving Content-Length bytes or a terminal event,
        # while the proxy is still waiting for the upstream iterator to end.
        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield payload
                await asyncio.Event().wait()

        await self.manager.client.aclose()
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        endpoint = create_inference_app(self.manager).routes[-1].endpoint
        scope = dict(type='http', method='POST', path='/v1/chat/completions', headers=[],
                     query_string=b'', asgi={'spec_version': '2.3'})
        sse = {'content-type': 'text/event-stream'}
        cases = [
            ({'content-length': '2'}, b'{}', 200, 'completed'),
            ({'content-length': '3'}, b'{}', 200, 'cancelled'),
            ({'content-length': '2'}, b'{}', 400, 'failed'),
            (sse, b'data: [DONE]\n\n', 200, 'completed'),
            (sse, b'data: {"delta":"[DONE]"}\n\n', 200, 'cancelled'),
            (sse, b'data: {"error":"bad"}\n\ndata: [DONE]\n\n', 200, 'failed'),
        ]
        for headers, payload, status, expected in cases:
            with self.subTest(headers=headers, payload=payload, status=status):
                disconnected = asyncio.Event()
                upstream = httpx.Response(status, stream=Stream(), headers=headers)
                self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: upstream))

                async def receive():
                    await disconnected.wait()
                    return {'type': 'http.disconnect'}

                async def send(message):
                    if message.get('body') == payload:
                        disconnected.set()

                async def incoming():
                    return {'type': 'http.request', 'body': b'{}', 'more_body': False}

                async with self.manager.client:
                    response = await endpoint('v1/chat/completions', Request(scope, incoming))
                    await asyncio.wait_for(response(scope, receive, send), 2)
                self.assertTrue(upstream.is_closed)
                self.assertEqual(self.manager.active, 0)
                self.assertEqual(self.manager.task_snapshot()[-1]['state'], expected)

    async def test_stream_cancellation_closes_upstream_and_finishes_task(self):
        entered, closed = asyncio.Event(), asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: first\n\n'
                entered.set()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, stream=Stream(), headers={'content-type':'text/event-stream'})))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        app = create_inference_app(self.manager)
        scope = dict(type='http', method='POST', path='/v1/chat/completions', headers=[], query_string=b'',
                     asgi={'spec_version':'2.4'})

        async def receive():
            return {'type':'http.request', 'body':b'{"model":"main"}', 'more_body':False}

        sent = []

        async def send(message):
            sent.append(message)

        response = await app.routes[-1].endpoint('v1/chat/completions', Request(scope, receive))
        streaming = asyncio.create_task(response(scope, receive, send))
        await entered.wait()
        row = self.manager.task_snapshot()[-1]
        await self.manager.jobs.cancel(row['id'])
        await asyncio.wait_for(streaming, 1)
        self.assertTrue(closed.is_set())
        self.assertEqual(self.manager.active, 0)
        self.assertEqual(self.manager.jobs.records[row['id']]['state'], 'cancelled')
        self.assertTrue(any(message.get('body') == b'data: first\n\n' for message in sent))

    async def test_cancel_racing_response_headers_does_not_leak_upstream(self):
        upstream_response = httpx.Response(200, stream=httpx.ByteStream(b'hello'))

        async def upstream(request):
            task = self.manager.task_snapshot()[-1]
            await self.manager.jobs.cancel(task['id'])
            return upstream_response

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        response = await self.api.post('/daemon/inference/chat/completions', json={'model':'main'})
        self.assertEqual(response.status_code, 499)
        self.assertTrue(upstream_response.is_closed)
        self.assertEqual(self.manager.active, 0)
        self.assertEqual(self.manager.task_snapshot()[-1]['state'], 'cancelled')

    async def test_client_disconnect_before_headers_cancels_request(self):
        entered, disconnected = asyncio.Event(), asyncio.Event()

        async def upstream(request):
            entered.set()
            await asyncio.Event().wait()

        await self.manager.client.aclose()
        self.manager.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.manager.state, self.manager.backend = 'ready', 'http://worker'
        app = create_inference_app(self.manager)
        scope = dict(type='http', method='POST', path='/v1/chat/completions', headers=[], query_string=b'')
        consumed = False

        async def receive():
            nonlocal consumed
            if not consumed:
                consumed = True
                return {'type':'http.request', 'body':b'{"model":"main"}', 'more_body':False}
            await disconnected.wait()
            return {'type':'http.disconnect'}

        from fastapi import HTTPException
        request = asyncio.create_task(app.routes[-1].endpoint('v1/chat/completions', Request(scope, receive)))
        await entered.wait()
        disconnected.set()
        with self.assertRaises(HTTPException) as result:
            await asyncio.wait_for(request, 1)
        self.assertEqual(result.exception.status_code, 499)
        self.assertEqual(self.manager.active, 0)
        self.assertEqual(self.manager.task_snapshot()[-1]['state'], 'cancelled')


if __name__ == '__main__':
    unittest.main()
