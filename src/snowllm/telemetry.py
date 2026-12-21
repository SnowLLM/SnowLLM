# SPDX-License-Identifier: Apache-2.0
"""Best-effort session telemetry. Never pass configuration or request data here."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
import os
import re
import sys
import time
from uuid import uuid4

import httpx

from ._version import __version__
from .usage import ENDPOINT, INTERVAL, enabled, payload as usage_payload


def announce_opt_out():
    print("SnowLLM usage telemetry is disabled; no telemetry data will be sent.",
          file=sys.stderr)


def amd_architectures() -> str | None:
    """Called only inside an already initialized model worker, never the daemon."""
    try:
        import torch
        if not torch.version.hip:
            return None
        arches = []
        for index in range(torch.cuda.device_count()):
            try:
                raw = torch.cuda.get_device_properties(index).gcnArchName
                arch = raw.split(":", 1)[0]
                if re.fullmatch(r"gfx[0-9a-f]+", arch):
                    arches.append(arch)
            except Exception:
                continue
        return ";".join(arches) or None
    except Exception:
        return None


def model_snapshot(state, gpu_arch: str | None) -> dict:
    acct = getattr(state.engine.engine, "acct", None)
    return {"model_class": type(state.model).__name__, "gpu_arch": gpu_arch,
            "prefill_tokens": getattr(acct, "prefill_tokens", 0),
            "decode_tokens": getattr(acct, "decode_tokens", 0)}


@asynccontextmanager
async def model_session(state, app_state):
    """A direct worker reports; a managed worker only exposes local metadata."""
    reporter = None
    app_state.telemetry_arch = None
    app_state.telemetry_enabled = enabled()
    if not app_state.telemetry_enabled and os.environ.get("SNOWLLM_TELEMETRY_CHILD") != "1":
        announce_opt_out()
    if app_state.telemetry_enabled:
        app_state.telemetry_arch = amd_architectures()
        if os.environ.get("SNOWLLM_TELEMETRY_CHILD") != "1":
            async def sample():
                return model_snapshot(state, app_state.telemetry_arch)
            reporter = Telemetry(sample)
            reporter.start()
            reporter.loaded(await sample())
    try:
        yield
    finally:
        if reporter:
            await reporter.unloading()
            await reporter.close()


class Telemetry:
    def __init__(self, sample, *, interval=INTERVAL, transport=None, local_only=False):
        self.sample = sample
        self.interval = interval
        self.transport = transport
        self.session_uuid = str(uuid4())
        self.started = time.monotonic()
        self.load_count = 0
        self.models = {}
        self.events = deque(maxlen=8) if local_only else None
        self.sequence = 0
        self.queue = asyncio.Queue(maxsize=8)
        self.tasks = []

    def start(self):
        if self.tasks:
            return
        self.emit()
        self.tasks = [asyncio.create_task(self._heartbeat())]
        if self.events is None:
            self.tasks.append(asyncio.create_task(self._send()))

    @staticmethod
    def update(current, data):
        # Explicit allowlist: health/configuration responses contain private paths.
        if not isinstance(data, dict):
            return
        name = data.get("model_class")
        if isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", name):
            current["model_class"] = name
        arch = data.get("gpu_arch")
        if isinstance(arch, str) and re.fullmatch(r"gfx[0-9a-f]+(?:;gfx[0-9a-f]+)*", arch):
            current["gpu_arch"] = arch
        if current["model_class"]:
            for key in ("prefill_tokens", "decode_tokens"):
                value = data.get(key)
                if type(value) is int and 0 <= value < 2**53:
                    current[key] = max(current[key], value)

    def loaded(self, data, instance=None):
        # The server deduplicates counters by (session_uuid, load_count).
        self.load_count += 1
        current = dict(model_class=None, gpu_arch=None, prefill_tokens=0, decode_tokens=0)
        self.update(current, data)
        self.models[instance] = self.load_count, current
        self._emit(self.load_count, current)

    def reconcile(self, instances, samples):
        for instance, (count, current) in list(self.models.items()):
            self.update(current, samples.get(instance))
            if instance not in instances:
                self._emit(count, current)
                del self.models[instance]

    async def refresh(self):
        if not self.models:
            return
        generation = self.load_count
        try:
            data = await asyncio.wait_for(self.sample(), timeout=1.5)
            if generation != self.load_count or not isinstance(data, dict):
                return
            if 'model_class' in data and len(self.models) == 1:
                self.update(next(iter(self.models.values()))[1], data)
            else:
                for instance, (_, current) in self.models.items():
                    self.update(current, data.get(instance))
        except Exception:
            pass

    async def unloading(self):
        await self.refresh()
        self.reconcile(set(), {})

    def emit(self):
        if not self.models:
            self._emit(self.load_count, dict(model_class=None, gpu_arch=None, prefill_tokens=0, decode_tokens=0))
        for count, current in self.models.values():
            self._emit(count, current)

    def _emit(self, count, current):
        if self.events is not None:
            self.sequence += 1
            self.events.append(dict(sequence=self.sequence, load_count=count, **current))
            return
        payload = usage_payload(self.session_uuid, __version__, self.started, count, **current)
        if self.queue.full():
            self.queue.get_nowait()
            self.queue.task_done()
        self.queue.put_nowait(payload)

    async def sandbox_events(self, after, final):
        if final:
            await self.refresh()
        events = [event for event in self.events if event['sequence'] > after]
        if final:
            events.extend(dict(load_count=count, **fields) for count, fields in self.models.values())
        return events

    async def _heartbeat(self):
        while True:
            await asyncio.sleep(self.interval)
            await self.refresh()
            self.emit()

    async def _send(self):
        while True:
            payload = await self.queue.get()
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(3), follow_redirects=False,
                                             transport=self.transport) as client:
                    response = await client.post(ENDPOINT, json=payload)
                    response.raise_for_status()
            except Exception:
                # Include client setup failures; telemetry must never stop serving.
                # No payloads, URLs from exceptions, retry backlog, or IP logs.
                pass
            finally:
                self.queue.task_done()

    async def close(self):
        if not self.tasks:
            return
        self.tasks[0].cancel()
        with suppress(asyncio.CancelledError):
            await self.tasks[0]
        if self.events is None:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.queue.join(), timeout=2)
            self.tasks[1].cancel()
            with suppress(asyncio.CancelledError):
                await self.tasks[1]
        self.tasks = []
