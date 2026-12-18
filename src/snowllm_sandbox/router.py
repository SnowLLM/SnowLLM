# SPDX-License-Identifier: Apache-2.0
import http.client
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import re
import shutil
import socketserver
from urllib.parse import parse_qs, urlsplit

from .access import authorized
from .control import local_url
from .common import SnowLLMError
from .management import request

_STATIC = Path(__file__).with_name('static')
_TYPES = {'.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html',
          '.svg': 'image/svg+xml', '.json': 'application/json'}
_ASSETS = {'/ui/' + path.relative_to(_STATIC).as_posix(): path for path in _STATIC.rglob('*')
           if path.suffix in _TYPES and path.is_file() and path.resolve().is_relative_to(_STATIC.resolve())}
_ASSETS['/'] = _ASSETS['/ui/index.html']
_GET = re.compile(r'/daemon/(status|logs|metrics|host-metrics|resource-history|tasks|local-models|'
                  r'inference/models|benchmarks(?:/[a-zA-Z0-9_-]+(?:/export)?)?)')
_POST = re.compile(r'/daemon/(models/(load|unload|default)|load|unload|load/cancel|tasks/[\w-]+/cancel|'
                   r'inference/chat/completions|profile/(start|stop)|benchmarks(?:/[\w-]+/cancel)?)')


class Inference(socketserver.BaseRequestHandler):
    def handle(self):
        self.server.bridge.forward(self.request)


def redact_urls(text):
    return re.sub(r'https?://\S+', '[URL]', text, flags=re.I)


class Admin(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass

    def headers_for(self, code, content_type, length=None):
        self.sent = True
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if code == 401:
            self.send_header('WWW-Authenticate', 'Basic realm="SnowLLM Sandbox"')
        if length is not None:
            self.send_header('Content-Length', str(length))
        self.end_headers()

    def reply(self, value, code=200):
        content = json.dumps(value, allow_nan=False).encode()
        self.headers_for(code, 'application/json', len(content))
        self.wfile.write(content)

    def dispatch(self):
        address, port = self.connection.getsockname()[:2]
        names = {address, self.server.host.lower()}
        if address in ('127.0.0.1', '::1'):
            names.add('localhost')
        allowed = {local_url(name, port) for name in names}
        if port == 80:
            allowed.update(url[:-3] for url in list(allowed))
        origin = 'http://' + self.headers.get('Host', '').lower()
        if len(self.headers.get_all('Host', [])) != 1 or origin not in allowed or (
                self.headers.get('Origin', origin) != origin or
                self.headers.get('Sec-Fetch-Site') in ('cross-site', 'same-site')):
            return self.reply({'detail': 'invalid origin'}, 403)
        if not authorized(self.headers, self.server.key, admin=True):
            return self.reply({'detail': 'management key required'}, 401)
        try:
            self.route()
        except (SnowLLMError, ValueError, KeyError, TypeError, RecursionError) as exc:
            self.reply({'detail': redact_urls(str(exc))}, 400)
        except (OSError, http.client.HTTPException):
            if not getattr(self, 'sent', False):
                self.reply({'detail': 'Runtime unavailable'}, 502)

    do_GET = do_POST = do_PUT = dispatch

    def read_body(self, path):
        size = int(self.headers.get('Content-Length', '0'))
        limit = 64 << 20 if path == '/daemon/inference/chat/completions' else 1 << 20
        if not 0 <= size <= limit or len(self.headers.get_all('Content-Length', [])) > 1:
            raise ValueError('invalid content length')
        if size and self.headers.get_content_type() != 'application/json':
            raise ValueError('JSON required')
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError('incomplete request')
        return body

    def route(self):
        manager = self.server.manager
        url = urlsplit(self.path)
        path = url.path
        params = parse_qs(url.query, max_num_fields=16)
        get = self.command == 'GET'
        if url.netloc or url.scheme or url.fragment or self.headers.get('Transfer-Encoding'):
            raise ValueError('unsupported request')
        body = None if get else self.read_body(path)
        if get and path in _ASSETS:
            asset = _ASSETS[path]
            self.headers_for(200, _TYPES[asset.suffix], asset.stat().st_size)
            with asset.open('rb') as stream:
                shutil.copyfileobj(stream, self.wfile)
            return
        if get and path == '/daemon/recipes':
            if params.get('local') == ['true']:
                return self.reply({'detail': 'Local recipes require the regular SnowLLM Web UI.'}, 403)
            rows = manager.inventory(params.get('bundle') == ['true'], params.get('refresh') == ['true'])
            rows['load_defaults'] = self.server.defaults
            return self.reply(rows)
        if get and path == '/daemon/directories':
            root = manager.roots[0]
            usage = shutil.disk_usage(root)
            return self.reply(dict(path=str(root), parent=str(root), directories=[],
                                   free_bytes=usage.free, total_bytes=usage.total))
        if get and path == '/daemon/logs' and params.get('download') == ['true']:
            text = ''
            if manager.log.exists():
                with manager.log.open('rb') as stream:
                    stream.seek(max(0, manager.log.stat().st_size - 65536))
                    if stream.tell():
                        stream.readline(65536)
                    text = redact_urls(stream.read(65536).decode(errors='replace'))
            return self.reply({'text': text})
        if self.command == 'POST' and path in ('/daemon/pull', '/daemon/download/cancel'):
            if path == '/daemon/pull':
                data = json.loads(body)
                if not isinstance(data, dict) or set(data) != {'recipe'}:
                    raise ValueError('expected recipe ID only')
                manager.start(data['recipe'])
            else:
                manager.cancel()
            return self.forward('GET', '/daemon/status', '', None)
        if (get and _GET.fullmatch(path)) or (self.command == 'POST' and _POST.fullmatch(path)):
            return self.forward(self.command, path, url.query, body)
        self.reply({'detail': 'Not available in sandbox mode. Set paths at launch.'}, 403)

    def forward(self, method, path, query, body):
        manager = self.server.manager
        target = path + ('?' + query if query else '')
        with request(self.server.bridge, method, target, body, timeout=600) as response:
            if response.getheader('Content-Type', '').split(';')[0] == 'text/event-stream':
                self.headers_for(response.status, 'text/event-stream')
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
                return
            data = response.read(16 << 20)
            if path == '/daemon/metrics' and response.getheader('Content-Type', '').startswith('text/plain'):
                self.headers_for(response.status, 'text/plain', len(data))
                self.wfile.write(data)
                return
            result = json.loads(data)
            if isinstance(result, dict) and 'inference_url' in result:
                result.update(download=manager.status(), inference_url=self.server.api_url,
                              models_dirs=list(map(str, manager.roots)), models_dir=str(manager.roots[0]),
                              recipes_url='configured' if manager.source else 'bundled', sandbox=True,
                              models_dir_source='command-line', recipes_url_source='environment',
                              library_path_source='environment', load_advice=None, update=None)
            if path == '/daemon/local-models' and response.status == 200:
                for row in result['models']:
                    row['deletable'] = False
            self.reply(result, response.status)
