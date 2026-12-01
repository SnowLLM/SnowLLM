# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import collections
import hashlib
import http.client
import json
import os
import pathlib
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TextIO

from ..errors import SnowLLMError
from .._version import __version__

CHUNK_BYTES = 32 << 20
BLOCK_BYTES = 1 << 20
DEFAULT_JOBS = 8
RETRIES = 5
TIMEOUT = 30.0
BACKOFF = 1.5
HASH_JOBS = 4
PART_SUFFIX = ".snowllm-part"
USER_AGENT = f"snowllm/{__version__}"


class DownloadError(SnowLLMError):
    pass


class Unrangeable(DownloadError):
    pass


@dataclass(frozen=True)
class Blob:
    url: str | None
    dest: pathlib.Path
    size: int
    sha256: str | None = None
    receipt_source_id: str | None = None

    @property
    def source_id(self) -> str | None:
        return hashlib.sha256(self.url.encode()).hexdigest() if self.url else self.receipt_source_id


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


def duration(seconds: float) -> str:
    if seconds != seconds or seconds in (float("inf"), float("-inf")) or seconds < 0:
        return "--"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: object, code: int, msg: str,
                         headers: object, newurl: str) -> None:
        return None


class Source:
    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.url = url
        self.headers = headers
        self._lock = threading.Lock()
        self._direct: str | None = None

    def direct(self) -> str:
        with self._lock:
            if self._direct is None:
                self._direct = self._resolve()
            return self._direct

    def expired(self, used: str) -> None:
        with self._lock:
            if self._direct == used:
                self._direct = None

    def _resolve(self) -> str:
        req = urllib.request.Request(self.url, headers=self.headers, method="HEAD")
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            with opener.open(req, timeout=TIMEOUT) as r:
                return r.geturl()
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                target = e.headers.get("location")
                e.close()
                if target:
                    return urllib.parse.urljoin(self.url, target)
                return self.url
            raise


class Progress:
    def __init__(self, total: int, stream: TextIO = sys.stderr, interval: float = 0.2,
                 window: float = 5.0) -> None:
        self.progress_file = os.environ.get("SNOWLLM_DOWNLOAD_PROGRESS")
        self.total = total
        self.done = 0
        self.stream = stream
        self.interval = interval
        self.window = window
        self.tty = hasattr(stream, "isatty") and stream.isatty()
        if not self.tty and not self.progress_file:
            self.interval = max(interval, 5.0)
        self._lock = threading.Lock()
        self._marks: collections.deque = collections.deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._width = 0
        self._suffix = ""

    def add(self, n: int) -> None:
        with self._lock:
            self.done += n

    def phase(self, suffix: str) -> None:
        with self._lock:
            self._suffix = suffix

    def start(self) -> None:
        if self._thread is not None:
            return
        self._marks.append((time.monotonic(), self.done))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._lock:
            if self.tty and self._width:
                self.stream.write("\r" + " " * self._width + "\r")
                self.stream.flush()
                self._width = 0

    def _rate(self, now: float, done: int) -> float:
        self._marks.append((now, done))
        while len(self._marks) > 2 and now - self._marks[0][0] > self.window:
            self._marks.popleft()
        t0, b0 = self._marks[0]
        return (done - b0) / (now - t0) if now > t0 else 0.0

    def _run(self) -> None:
        last_suffix = ""
        last_log = 0.0
        while True:
            stopped = self._stop.wait(self.interval)
            now = time.monotonic()
            with self._lock:
                done, total, suffix = self.done, self.total, self._suffix
            if suffix != last_suffix:
                self._marks.clear()
                last_suffix = suffix
            rate = max(0.0, self._rate(now, done))
            left = (total - done) / rate if rate > 0 else float("inf")
            pct = 100.0 * done / total if total else 100.0
            if self.progress_file:
                path = pathlib.Path(self.progress_file)
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(done_bytes=done, total_bytes=total,
                                               bytes_per_second=rate,
                                               eta_seconds=left if rate > 0 else None,
                                               phase='checking' if suffix else 'downloading')))
                tmp.replace(path)
            line = (f"  {pct:5.1f}%  {human(done)} / {human(total)}  "
                    f"{human(rate)}/s  eta {duration(left)}{suffix}")
            if self.progress_file and not self.tty and not stopped and now - last_log < 5:
                continue
            last_log = now
            with self._lock:
                if self.tty:
                    self.stream.write("\r" + line.ljust(self._width))
                    self._width = max(len(line), 0)
                else:
                    self.stream.write(line + "\n")
                self.stream.flush()
            if stopped:
                return


class _Part:
    def __init__(self, blob: Blob, chunk: int) -> None:
        self.blob = blob
        self.path = blob.dest.with_name(blob.dest.name + PART_SUFFIX)
        self.marks = self.path.with_name(self.path.name + ".json")
        self.chunk = chunk
        self.count = max(1, -(-blob.size // chunk))
        self.have: set[int] = set()
        self.lock = threading.Lock()
        self.fd = -1

    def span(self, i: int) -> tuple[int, int]:
        return i * self.chunk, min((i + 1) * self.chunk, self.blob.size)

    def usable(self) -> tuple[bool, set[int]]:
        state = {}
        if self.marks.exists():
            try:
                state = json.loads(self.marks.read_text())
            except (OSError, ValueError):
                state = {}
        if (not isinstance(state, dict) or not self.blob.source_id or state.get("source_id") != self.blob.source_id
                or state.get("sha256") != self.blob.sha256 or state.get("size") != self.blob.size
                or state.get("chunk") != self.chunk or not self.path.is_file()
                or self.path.stat().st_size != self.blob.size):
            return False, set()
        have = state.get("have")
        if not isinstance(have, list) or not all(type(i) is int and 0 <= i < self.count for i in have):
            return False, set()
        return True, set(have)

    def reserved(self) -> int:
        try:
            st = self.path.stat()
        except OSError:
            return 0
        return min(st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size, self.blob.size)

    def held(self, have: set[int] | None = None) -> int:
        have = self.usable()[1] if have is None else have
        return sum(self.span(i)[1] - self.span(i)[0] for i in have)

    def resume(self) -> int:
        fits, self.have = self.usable()
        if not fits:
            self.marks.unlink(missing_ok=True)
        return self.held(self.have)

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
        size = os.fstat(self.fd).st_size
        if size > self.blob.size:
            os.ftruncate(self.fd, self.blob.size)
        elif size < self.blob.size:
            try:
                os.posix_fallocate(self.fd, 0, self.blob.size)
            except (AttributeError, OSError):
                os.ftruncate(self.fd, self.blob.size)

    def write(self, buf: bytes, offset: int) -> int:
        pwrite = getattr(os, "pwrite", None)
        if pwrite is not None:
            return pwrite(self.fd, buf, offset)
        # lseek changes the shared descriptor's position, unlike pwrite.
        with self.lock:
            os.lseek(self.fd, offset, os.SEEK_SET)
            return os.write(self.fd, buf)

    def took(self, i: int | None) -> None:
        with self.lock:
            if i is None:
                self.have.update(range(self.count))
            else:
                self.have.add(i)
            tmp = self.marks.with_name(self.marks.name + ".tmp")
            tmp.write_text(json.dumps({"size": self.blob.size, "chunk": self.chunk,
                                       "source_id": self.blob.source_id, "sha256": self.blob.sha256,
                                       "have": sorted(self.have)}))
            tmp.replace(self.marks)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def finish(self) -> None:
        self.path.replace(self.blob.dest)
        self.marks.unlink(missing_ok=True)

    def discard(self) -> None:
        self.path.unlink(missing_ok=True)
        self.marks.unlink(missing_ok=True)


def _elsewhere(a: str, b: str) -> bool:
    return urllib.parse.urlsplit(a).netloc != urllib.parse.urlsplit(b).netloc


def _get(source: Source, headers: dict[str, str], start: int, end: int,
         whole: bool, serial: bool) -> http.client.HTTPResponse:
    url = source.direct()
    ask = dict(headers)
    if _elsewhere(url, source.url):
        ask.pop("Authorization", None)
    if not whole:
        ask["Range"] = f"bytes={start}-{end - 1}"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=ask), timeout=TIMEOUT)
    except urllib.error.HTTPError as e:
        e.close()
        if e.code in (401, 403, 410):
            source.expired(url)
        raise
    if r.status == 200 and not (whole or serial):
        r.close()
        raise Unrangeable(f"{source.url}: the server ignored Range and offered the whole file, "
                          f"so it cannot be fetched in parallel. Retry with --jobs 1.")
    if r.status not in (200, 206):
        r.close()
        raise DownloadError(f"{source.url}: HTTP {r.status} for bytes {start}-{end - 1}")
    return r


def _chunk(part: _Part, source: Source, headers: dict[str, str], i: int,
           progress: Progress, stop: threading.Event, serial: bool) -> int:
    if serial and i in part.have:
        return 0
    start, end = part.span(i)
    whole = start == 0 and end == part.blob.size
    restarted = 0
    for attempt in range(RETRIES):
        if stop.is_set():
            return 0
        at = start
        try:
            r = _get(source, headers, start, end, whole, serial)
            with r:
                if r.status == 206:
                    value = r.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", value.strip(), re.IGNORECASE)
                    if not match or tuple(map(int, match.groups())) != (start, end - 1, part.blob.size):
                        raise DownloadError(f"{source.url}: unexpected Content-Range {value!r}, "
                                            f"expected bytes {start}-{end - 1}/{part.blob.size}")
                if r.status == 200 and not whole:
                    # Only the serial worker may replace previously completed ranges.
                    restarted = part.held(part.have)
                    progress.add(-restarted)
                    part.marks.unlink(missing_ok=True)
                    part.have.clear()
                    start, at, end = 0, 0, part.blob.size
                    whole = True
                while at < end:
                    if stop.is_set():
                        progress.add(start - at)
                        return 0
                    buf = r.read(min(BLOCK_BYTES, end - at))
                    if not buf:
                        break
                    n = 0
                    while n < len(buf):
                        wrote = part.write(buf[n:], at + n)
                        if wrote <= 0:
                            raise OSError("download file write made no progress")
                        n += wrote
                    at += n
                    progress.add(n)
                if at == end and r.read(1):
                    raise DownloadError(f"{source.url}: response exceeds expected length {end - start}")
            if at == end:
                part.took(None if whole else i)
                return restarted
            raise DownloadError(f"{source.url}: got {at - start} of {end - start} bytes")
        except (OSError, urllib.error.URLError, http.client.HTTPException, DownloadError) as e:
            progress.add(start - at)
            if isinstance(e, Unrangeable):
                raise
            if isinstance(e, urllib.error.HTTPError) and e.code in (400, 404, 416):
                raise DownloadError(f"{source.url}: HTTP {e.code}") from e
            if attempt == RETRIES - 1:
                raise DownloadError(f"{source.url}: {e}") from e
            if not stop.wait(BACKOFF ** attempt):
                continue
            return 0


def digest(path: pathlib.Path, progress: Progress | None = None,
           stop: threading.Event | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while True:
            if stop is not None and stop.is_set():
                return ""
            buf = f.read(8 << 20)
            if not buf:
                break
            h.update(buf)
            if progress is not None:
                progress.add(len(buf))
    return h.hexdigest()


def present(blob: Blob, verify: bool = False) -> bool:
    try:
        return (blob.dest.is_file() and blob.dest.stat().st_size == blob.size
                and (not verify or not blob.sha256 or digest(blob.dest) == blob.sha256))
    except OSError:
        return False


def held(blob: Blob, chunk: int = CHUNK_BYTES, *, verify: bool = False, refresh: bool = False) -> int:
    return blob.size if not refresh and present(blob, verify) else _Part(blob, chunk).held()


def forget(blob: Blob, chunk: int = CHUNK_BYTES) -> None:
    blob.dest.unlink(missing_ok=True)
    _Part(blob, chunk).discard()


def fetch(blobs: list[Blob], jobs: int = DEFAULT_JOBS, verify: bool = True,
          headers: Callable[[str], dict[str, str]] | None = None,
          chunk: int = CHUNK_BYTES, refresh: frozenset[pathlib.Path] = frozenset(),
          force: bool = False) -> int:
    ask = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    jobs = max(1, jobs)

    want = [b for b in blobs if force or b.dest in refresh or not present(b, verify)]
    if not want:
        return 0

    parts = [_Part(b, chunk) for b in want]
    for part in parts:
        if not part.blob.url and (force or len(part.usable()[1]) != part.count):
            raise DownloadError(f"No download URL for {part.blob.dest.name}. "
                                "Use a catalogue with download sources to fetch it.")
    total = sum(b.size for b in want)

    free = shutil.disk_usage(_nearest(want[0].dest.parent)).free
    need = total - sum(p.reserved() for p in parts)
    if free < need:
        raise DownloadError(f"{human(need)} more disk space needed, {human(free)} free on "
                            f"{want[0].dest.parent}")

    if force:
        for p in parts:
            p.marks.unlink(missing_ok=True)
    already = sum(p.resume() for p in parts)
    progress = Progress(total)
    progress.done = already
    stop = threading.Event()
    work = [(p, i) for p in parts for i in range(p.count) if i not in p.have]

    try:
        for p in parts:
            p.open()
        sources = {id(p): Source(p.blob.url, {**ask, **(headers(p.blob.url) if headers else {})})
                   for p in parts if p.blob.url}
        progress.start()
        with ThreadPoolExecutor(jobs, thread_name_prefix="snowllm-fetch") as pool:
            futures = [pool.submit(_chunk, p, sources[id(p)], sources[id(p)].headers, i,
                                   progress, stop, jobs == 1)
                       for p, i in work]
            try:
                restarted = sum(f.result() for f in futures)
            except BaseException:
                stop.set()
                for f in futures:
                    f.cancel()
                raise
        for p in parts:
            p.close()

        if verify:
            _verify(parts, progress, stop, jobs)
        for p in parts:
            p.finish()
    finally:
        progress.stop()
        for p in parts:
            p.close()
    return total - already + restarted


def _verify(parts: list[_Part], progress: Progress, stop: threading.Event, jobs: int) -> None:
    todo = [p for p in parts if p.blob.sha256]
    if not todo:
        return
    progress.done = 0
    progress.total = sum(p.blob.size for p in todo)
    progress.phase("  checking")
    with ThreadPoolExecutor(min(HASH_JOBS, jobs), thread_name_prefix="snowllm-hash") as pool:
        got = list(pool.map(lambda p: digest(p.path, progress, stop), todo))
    progress.phase("")
    for p, seen in zip(todo, got):
        if seen and seen != p.blob.sha256:
            p.discard()
            raise DownloadError(f"{p.blob.dest.name} is corrupt: sha256 {seen}, expected "
                                f"{p.blob.sha256}. It has been deleted; run the same command "
                                f"again to refetch it.")


def _nearest(path: pathlib.Path) -> pathlib.Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path
