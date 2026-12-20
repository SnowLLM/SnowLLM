# SPDX-License-Identifier: Apache-2.0
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from . import usage
from ._models import MODELS
from ._version import __version__
from .settings import write_config
from .hub import recipes
from .hub.inventory import catalogue_rows


class Management:
    def __init__(self, roots, folder, catalogue, source=None):
        self.roots = roots
        self.folder = folder
        self.catalogue = catalogue
        self.source = source
        self.lock = threading.Lock()
        self.refresh_lock = threading.Lock()
        self.process = None
        self.progress = folder / 'progress.json'
        self.log = folder / 'download.log'
        self.bundled = recipes.catalogue(bundle=True)
        self.packaged = [item.raw for item in self.bundled]
        book = recipes.catalogue(source, roots=roots) if source else [recipes.Recipe(raw) for raw in self.packaged]
        self.publish(book)

    def publish(self, book):
        snapshot = {'schema': recipes.SCHEMA, 'recipes': [r.offline() for r in book]}
        with self.lock:
            write_config(self.catalogue, snapshot)
            self.book = book

    def inventory(self, bundle, refresh):
        if refresh and not bundle:
            with self.refresh_lock:
                self.publish(recipes.catalogue(self.source, refresh=True, roots=self.roots))
        book = self.bundled if bundle else self.book
        rows = catalogue_rows(book, self.roots, self.source or recipes.CATALOGUE_URL,
                              bundle=bundle, packaged=self.packaged)
        for row in rows:
            row.pop('files', None)
        return dict(recipe_types=recipes.RECIPE_TYPES, recipes=rows)

    def start(self, name):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError('download already running')
            if isinstance(name, str) and name.startswith('local/'):
                # Only the Runtime owns local recipes and their paths.
                self.process = None
                return False
            if not isinstance(name, str) or not re.fullmatch(r'(?:b/)?[a-zA-Z0-9][\w.:=@-]{0,255}', name):
                raise ValueError('invalid recipe')
            book = self.bundled if name.startswith('b/') else self.book
            recipe = recipes.find(name, book)
            if recipe.ref != name:
                raise ValueError('select a recipe from the catalogue')
            root = self.roots[0]
            recipes.under(root, recipe.dir)
            if recipe.from_receipt:
                raise ValueError('download requires a catalogue source')
            # Pin the selection while a concurrent catalogue refresh may change the list.
            selection = self.folder / 'selection.json'
            write_config(selection, {'recipes': [recipe.raw]})
            self.progress.unlink(missing_ok=True)
            self.name = name
            env = dict(os.environ, SNOWLLM_DOWNLOAD_PROGRESS=str(self.progress))
            with self.log.open('wb') as output:
                self.process = subprocess.Popen(
                    [sys.executable, '-I', '-S', str(Path(__file__).with_name('bootstrap.py')),
                     'pull', recipe.id, '--catalogue', str(selection), '--models-dir', str(root)],
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, env=env)
            return True

    def status(self):
        with self.lock:
            if not self.process:
                return None
            try:
                progress = json.loads(self.progress.read_text())
            except (OSError, ValueError):
                progress = None
            return dict(recipe=self.name, pid=self.process.pid, exit_code=self.process.poll(), progress=progress)

    def cancel(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.kill()
                self.process.wait()


def request(bridge, method, target, body=None, *, api=False, timeout=60, key=None):
    conn = http.client.HTTPConnection('127.0.0.1')
    conn.sock = bridge.connect(0 if api else 1)
    conn.sock.settimeout(timeout)
    try:
        headers = {'Content-Type': 'application/json', 'Connection': 'close'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        conn.request(method, target, body, headers)
        return conn.getresponse()
    finally:
        conn.close()


def report(bridge, stop, api_key, version=__version__):
    session = str(uuid4())
    started = time.monotonic()
    count, loaded = 0, False
    while not stop.is_set() and usage.enabled():
        try:
            with request(bridge, 'GET', '/health', api=True, timeout=2, key=api_key) as response:
                data = json.loads(response.read(65536)).get('telemetry') or {}
            name = data.get('model_class')
            if name not in MODELS:
                name = None
            arch = data.get('gpu_arch')
            count += bool(name) and not loaded
            loaded = bool(name)
            payload = dict(session_uuid=session, snowllm_version=version, os=usage.operating_system(),
                           uptime_s=int(time.monotonic() - started), load_count=count,
                           model_class=name,
                           gpu_arch=arch if isinstance(arch, str) and re.fullmatch(r'gfx[0-9a-f]{3,5}', arch) else None)
            for key in ('prefill_tokens', 'decode_tokens'):
                n = data.get(key)
                payload[key] = n if type(n) is int and 0 <= n < 2**53 else 0
            with closing(http.client.HTTPSConnection(urlsplit(usage.ENDPOINT).netloc, timeout=3)) as client:
                client.request('POST', '/', json.dumps(payload), {'Content-Type': 'application/json'})
                client.getresponse().close()
        except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError, RecursionError):
            pass
        stop.wait(usage.INTERVAL)
