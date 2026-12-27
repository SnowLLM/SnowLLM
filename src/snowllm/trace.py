# SPDX-License-Identifier: Apache-2.0
import contextlib
import ctypes
import json
import os
import threading
import time
from functools import cache
from pathlib import Path

_FORCE = bool(os.environ.get("SNOWLLM_TRACE"))
_NULL = contextlib.nullcontext()
_active = threading.local()


@cache
def _roctx():
    try:
        return ctypes.CDLL("libroctx64.so")
    except OSError:
        return None


class Profile:
    def __init__(self, on_trace_ready):
        self.on_trace_ready = on_trace_ready
        self.events = []

    def start(self):
        if getattr(_active, "profile", None) is not None:
            raise RuntimeError("a profile is already running")
        _active.profile = self

    def stop(self):
        _active.profile = None
        self.on_trace_ready(self)

    def export_chrome_trace(self, path):
        Path(path).write_text(json.dumps({"traceEvents": self.events}), encoding="utf-8")


@contextlib.contextmanager
def _region(name, profile):
    lib = _roctx() if _FORCE else None
    if lib is not None:
        lib.roctxRangePushA(name.encode())
    start = time.monotonic_ns()
    try:
        yield
    finally:
        if profile is not None:
            profile.events.append(dict(name=name, ph="X", cat="snowllm", pid=os.getpid(),
                                       tid=threading.get_native_id(), ts=start / 1000,
                                       dur=(time.monotonic_ns()-start) / 1000))
        if lib is not None:
            lib.roctxRangePop()


def span(name):
    profile = getattr(_active, 'profile', None)
    return _region(name, profile) if _FORCE or profile is not None else _NULL
