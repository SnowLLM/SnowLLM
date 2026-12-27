# SPDX-License-Identifier: Apache-2.0
import json
import uuid
from collections import OrderedDict, deque
from contextvars import ContextVar
from datetime import datetime, timezone

from starlette.responses import JSONResponse
from starlette.datastructures import QueryParams

from .state import _REQUEST_STATE


_TASK = ContextVar('snowllm_inference_task', default=None)


def track_usage(prompt_tokens, request):
    if (task := _TASK.get()) is not None:
        usage, task_id = task
        usage.active[task_id] = (prompt_tokens, request.out, request.timing)


class RequestUsage:
    def __init__(self, limit):
        self.limit = limit
        self.active = {}
        self.recent = OrderedDict()
        self.benchmark_requests = {}

    def begin_benchmark_request(self, benchmark_id, record):
        task_id = uuid.uuid4().hex
        self.benchmark_requests[task_id] = dict(
            id=task_id, benchmark_id=benchmark_id, model=record.id, target=record.target,
            started_at=datetime.now(timezone.utc).isoformat())
        return task_id

    @staticmethod
    def metrics(prompt_tokens, output, timing):
        rates = timing.snapshot()
        return dict(prompt_tokens=prompt_tokens, completion_tokens=len(output),
                    prefill_tok_s=rates['prefill_tok_s'], decode_tok_s=rates['decode_tok_s'])

    def finish(self, task_id):
        # Keep only counters after the request, never prompts or generated token IDs.
        values = self.active.pop(task_id, None)
        if self.benchmark_requests.pop(task_id, None) is not None:
            return
        if values is not None:
            self.recent[task_id] = self.metrics(*values)
            if len(self.recent) > self.limit:
                self.recent.popitem(last=False)

    def snapshot(self):
        return {**self.recent, **{key: self.metrics(*values) for key, values in self.active.items()}}


class ModelRouting:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        registry = getattr(scope['app'].state, 'registry', None)
        path = scope['path']
        lease = getattr(scope['app'].state, 'benchmark', None)
        headers = dict(scope.get('headers', []))
        if (lease and lease.owner and scope['method'] != 'GET'
                and not path.startswith('/worker/benchmark/')
                and headers.get(b'x-snowllm-benchmark') != lease.owner.encode()):
            return await JSONResponse({'detail': 'a benchmark has exclusive use of inference'},
                                      status_code=503)(scope, receive, send)
        if not path.startswith('/v1/') or path == '/v1/models':
            return await self.app(scope, receive, send)

        def error(status, exc):
            if path.startswith('/v1/messages'):
                kind = (
                    'api_error'
                    if status >= 500
                    else 'not_found_error'
                    if status == 404
                    else 'invalid_request_error'
                )
                body = {'type': 'error', 'error': {'type': kind, 'message': str(exc)}}
            else:
                body = {'detail': str(exc)}
            return JSONResponse(body, status_code=status)

        if registry is None:
            return await error(503, 'no model registry is ready')(scope, receive, send)

        tensors = path == '/v1/inference' or path.startswith('/v1/inference/')
        chunks = deque()
        if not tensors:
            while True:
                message = await receive()
                if message['type'] == 'http.disconnect':
                    return
                chunks.append(message)
                if not message.get('more_body'):
                    break
        try:
            if tensors:
                name = QueryParams(scope.get('query_string', b'')).get('model')
            else:
                body = json.loads(b''.join(item.get('body', b'') for item in chunks) or b'{}')
                name = body.get('model') if isinstance(body, dict) else None
                # The handler parses the replayed body and may stream for minutes.
                del body, message
            record = registry.acquire(name)
        except (ValueError, TypeError) as exc:
            return await error(400, exc)(scope, receive, send)
        except LookupError as exc:
            return await error(404, exc)(scope, receive, send)
        except RuntimeError as exc:
            return await error(503, exc)(scope, receive, send)

        async def replay():
            return chunks.popleft() if chunks else await receive()

        usage = getattr(scope['app'].state, 'request_usage', None)
        task_id = headers.get(b'x-snowllm-task-id', b'').decode('latin1')
        if (usage and lease and lease.owner and lease.started and scope['method'] == 'POST'
                and headers.get(b'x-snowllm-benchmark') == lease.owner.encode()):
            task_id = usage.begin_benchmark_request(lease.owner, record)
        task_token = _TASK.set((usage, task_id) if usage and task_id else None)
        token = _REQUEST_STATE.set(record.state)
        try:
            await self.app(scope, replay, send)
        finally:
            _REQUEST_STATE.reset(token)
            _TASK.reset(task_token)
            record.active -= 1
            if usage and task_id:
                usage.finish(task_id)
