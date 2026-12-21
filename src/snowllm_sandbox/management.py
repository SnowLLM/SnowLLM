# SPDX-License-Identifier: Apache-2.0
from contextlib import closing, suppress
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
from .gpu import TARGETS
from ._models import MODELS
from .settings import configure_storage, default_config_path, read_config, save_settings, storage_status, write_config
from .hub import recipes
from .hub.inventory import catalogue_rows


class Management:
    def __init__(self, roots, folder, catalogue, catalogue_override=None, *, config=None,
                 models_override=None, check_directory=None, bundled_only=False):
        self.config_path = default_config_path()
        self.update = None
        self.overrides = models_override, catalogue_override
        self.check_directory = check_directory
        self.storage = storage_status(self.config_path, config or {}, *self.overrides)
        self.roots = roots
        self.folder = folder
        self.catalogue = catalogue
        self.lock = threading.Lock()
        self.refresh_lock = threading.Lock()
        self.process = None
        self.progress = folder / 'progress.json'
        self.log = folder / 'download.log'
        self.bundled = recipes.catalogue(bundle=True)
        self.packaged = [item.raw for item in self.bundled]
        book = ([recipes.Recipe(raw) for raw in self.packaged] if bundled_only else
                recipes.catalogue(self.source, roots=roots, quiet=True))
        self.publish(book)

    @property
    def source(self):
        return self.storage['recipes_url']

    def configure(self, changes):
        with self.refresh_lock:
            config = read_config(self.config_path)
            if 'recipe_sources' in changes:
                recipes.check_sources(self.config_path, self.storage['recipe_sources'], changes['recipe_sources'])
            credentials = configure_storage(config, self.config_path, changes.pop('models_dir', None), changes,
                                            self.check_directory)
            updated = storage_status(self.config_path, config, *self.overrides, credentials=credentials)
            mounted = list(map(str, self.roots))
            if updated['models_dirs'] != mounted:
                updated.update(models_dir=mounted[0], models_dirs=mounted, models_restart_required=True)
            source = updated['recipes_url']
            book = None if source == self.source else recipes.catalogue(source, roots=self.roots, quiet=True)
            save_settings(self.config_path, config, credentials)
            if book is not None:
                self.publish(book)
            self.storage = updated

    def publish(self, book):
        snapshot = {'schema': recipes.SCHEMA, 'recipes': [r.offline() for r in book]}
        with self.lock:
            write_config(self.catalogue, snapshot)
            self.book = book

    def inventory(self, bundle, refresh):
        if refresh and not bundle:
            with self.refresh_lock:
                self.publish(recipes.catalogue(self.source, refresh=True, roots=self.roots, quiet=True))
        book = self.bundled if bundle else self.book
        rows = catalogue_rows(book, self.roots, self.source,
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
            progress = None
            with suppress(OSError, ValueError):
                progress = json.loads(self.progress.read_text())
            return dict(recipe=self.name, pid=self.process.pid, exit_code=self.process.poll(), progress=progress)

    def cancel(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.kill()
                self.process.wait()


def request(bridge, method, target, body=None, *, api=False, timeout=60, key=None):
    with closing(http.client.HTTPConnection('127.0.0.1')) as conn:
        conn.sock = bridge.connect(0 if api else 1)
        conn.sock.settimeout(timeout)
        headers = {'Content-Type': 'application/json', 'Connection': 'close'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        conn.request(method, target, body, headers)
        return conn.getresponse()


def _send_usage(session, version, started, count, data):
    name = data.get('model_class')
    if not count or name not in MODELS:
        name = None
    arch = data.get('gpu_arch')
    if not isinstance(arch, str) or len(arch) > 2048 or any(part not in TARGETS for part in arch.split(';')):
        arch = None

    def counter(key):
        n = data.get(key)
        return n if name and type(n) is int and 0 <= n < 2**53 else 0

    payload = usage.payload(session, version, started, count, model_class=name, gpu_arch=arch,
                            prefill_tokens=counter('prefill_tokens'), decode_tokens=counter('decode_tokens'))
    with closing(http.client.HTTPSConnection(urlsplit(usage.ENDPOINT).netloc, timeout=3)) as client:
        client.request('POST', '/', json.dumps(payload), {'Content-Type': 'application/json'})
        client.getresponse().close()


def report(bridge, stop, api_key, version):
    session = str(uuid4())
    started = time.monotonic()
    cursor = 0
    final = False
    while usage.enabled():
        delay = 5
        try:
            path = f'/health?telemetry=true&after={cursor}' + ('&final=1' if final else '')
            with request(bridge, 'GET', path, api=True, timeout=2, key=api_key) as response:
                body = json.loads(response.read(65536))
            events = body.get('events')
            if isinstance(events, list):
                for event in events[:16]:
                    if not isinstance(event, dict):
                        continue
                    sequence = event.get('sequence')
                    if type(sequence) is int and cursor < sequence < 2**53:
                        cursor = sequence
                    elif not (final and sequence is None):
                        continue
                    count = event.get('load_count')
                    if type(count) is int and 0 <= count < 2**31:
                        _send_usage(session, version, started, count, event)
            elif isinstance(body.get('telemetry'), dict):
                # Direct model servers and older runtimes expose one current sample.
                data = body['telemetry']
                count = data.get('load_count', int(bool(data.get('model_class'))))
                if type(count) is int and 0 <= count < 2**31:
                    delay = usage.INTERVAL
                    _send_usage(session, version, started, count, data)
        except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError, RecursionError):
            pass
        if final:
            break
        final = stop.wait(delay)
