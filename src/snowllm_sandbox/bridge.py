# SPDX-License-Identifier: Apache-2.0
import codecs
from contextlib import ExitStack, suppress
import itertools
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time

_HEADER = struct.Struct('!II')
_BLOCK = 65536
_WRITE_TIMEOUT = 1.0


def background(function, *args):
    thread = threading.Thread(target=function, args=args, daemon=True)
    thread.start()
    return thread


_CSI = re.compile(r'\x1b(?:\[([0-?]{0,64})([@-~]|\Z))?')
_STYLE = re.compile(r'[0-4]|2[2-4]|3[0-7]|39|9[0-7]')


def output(stream, *, progress=False):
    if not stream.isatty():
        return stream.buffer.write
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    controls = dict.fromkeys((*range(9), 11, 12, *range(14, 32), *range(127, 160)))
    del controls[ord('\x1b')]
    color = not os.getenv('NO_COLOR') and os.getenv('TERM') != 'dumb'
    pending = ''

    def filter_escape(match):
        nonlocal pending
        params, command = match.groups()
        # A pipe read can end anywhere in a terminal sequence.
        if not command and match.end() == len(match.string):
            pending = match[0]
        elif progress and command == 'K' and params == '2':
            return match[0]
        elif command == 'm' and color and (not params or all(map(_STYLE.fullmatch, params.split(';')))):
            return match[0]
        return ''

    def write(data):
        nonlocal pending
        text = decoder.decode(data).translate(controls)
        text, pending = pending + text, ''
        stream.write(_CSI.sub(filter_escape, text))
    return write


class Bridge:
    # Only the host allocates channels. An empty frame closes a channel.
    def __init__(self, reader, writer, ports=(), *, on_timeout=None):
        self.reader = reader
        self.writer = writer
        self.ports = ports
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.timed_out = False
        self.on_timeout = on_timeout
        self.channels = {}
        self.ids = itertools.count(1)
        background(self.write)

    def shutdown(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        for channel in list(self.channels):
            self.close(channel)

    def write(self):
        # A blocked pipe must never hold the lock needed to cancel other senders.
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.pending is not None)
                    if self.closed:
                        return
                    frame = self.pending
                self.writer.write(frame)
                self.writer.flush()
                with self.condition:
                    self.pending = None
                    self.condition.notify_all()
        except (OSError, ValueError):
            self.shutdown()

    def send(self, channel, data, *, opening=False):
        deadline = time.monotonic() + _WRITE_TIMEOUT
        frame = _HEADER.pack(channel, len(data) | (opening << 31)) + data
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.pending is None, _WRITE_TIMEOUT)
            if self.closed:
                raise BrokenPipeError('IPC bridge closed')
            if self.pending is None:
                self.pending = frame
                self.condition.notify_all()
                self.condition.wait_for(lambda: self.closed or self.pending is not frame,
                                        deadline - time.monotonic())
                if self.pending is not frame:
                    return
                if self.closed:
                    raise BrokenPipeError('IPC bridge closed')
            # A partially written frame cannot be retried on the same stream.
            self.closed = self.timed_out = True
        self.shutdown()
        if self.on_timeout:
            self.on_timeout()
        raise TimeoutError('IPC bridge write timed out')

    def pump(self, channel, sock):
        try:
            while True:
                try:
                    data = sock.recv(_BLOCK)
                except socket.timeout:
                    continue
                if not data:
                    break
                self.send(channel, data)
        except (ValueError, OSError):
            pass
        finally:
            self.close(channel)
            with suppress(ValueError, OSError):
                self.send(channel, b'')

    def close(self, channel):
        if sock := self.channels.pop(channel, None):
            with sock, suppress(ValueError, OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def open_channel(self, sock, index):
        channel = next(self.ids)
        sock.settimeout(_WRITE_TIMEOUT)
        self.channels[channel] = sock
        try:
            self.send(channel, bytes([index]), opening=True)
        except (ValueError, OSError):
            self.close(channel)
            raise
        return channel

    def forward(self, client):
        self.pump(self.open_channel(client, 0), client)

    def connect(self, index):
        client, relay = socket.socketpair()
        try:
            channel = self.open_channel(relay, index)
        except (ValueError, OSError):
            client.close()
            raise
        background(self.pump, channel, relay)
        return client

    def read(self):
        write = output(sys.stdout)
        try:
            while header := self.reader.read(_HEADER.size):
                if len(header) != _HEADER.size:
                    break
                channel, size = _HEADER.unpack(header)
                opening, length = size >> 31, size & 0x7fffffff
                if length > _BLOCK:
                    raise ValueError('oversized IPC frame')
                data = self.reader.read(length)
                if len(data) != length:
                    break
                if not data:
                    self.close(channel)
                elif channel == 0 and not self.ports:
                    write(data)
                    sys.stdout.flush()
                elif sock := self.channels.get(channel):
                    try:
                        sock.sendall(data)
                    except (ValueError, OSError):
                        self.close(channel)
                elif opening and self.ports and len(data) == 1 and data[0] < len(self.ports):
                    try:
                        sock = socket.create_connection(('127.0.0.1', self.ports[data[0]]), timeout=2)
                    except (ValueError, OSError):
                        self.send(channel, b'')
                        continue
                    sock.settimeout(_WRITE_TIMEOUT)
                    self.channels[channel] = sock
                    background(self.pump, channel, sock)
        finally:
            self.shutdown()


def webui_ports(stack, args, handles):
    from pathlib import Path
    root = Path(sys.executable).parent.parent
    # Older Runtime wheels bind the port numbers themselves.
    inherit = (root / 'Lib/site-packages/snowllm/daemon/listeners.py').is_file()
    ports, fds = [], []
    for option in ('--port', '--admin-port'):
        sock = stack.enter_context(socket.socket())
        if inherit:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.set_inheritable(True)
            fds.append(sock.fileno())
        sock.bind(('127.0.0.1', 0))
        ports.append(sock.getsockname()[1])
        args[args.index(option) + 1] = str(ports[-1])
    if inherit:
        handles.extend(fds)
        os.environ['SNOWLLM_LISTENER_HANDLES'] = ','.join(map(str, fds))
    else:
        stack.close()
    return ports


def child():
    args, ports = sys.argv[3:], tuple(map(int, sys.argv[1:3]))
    info = None
    with ExitStack() as stack:
        if os.name == 'nt':
            handles = list(map(int, os.environ['SNOWLLM_DESKTOP_HANDLES'].split(',')))
            if args[0] == 'webui':
                ports = webui_ports(stack, args, handles)
            info = subprocess.STARTUPINFO(lpAttributeList={'handle_list': handles})
        proc = subprocess.Popen([sys.executable, '-I', '-X', 'utf8', '-u', '-m', 'snowllm.cli', *args],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, startupinfo=info)
    bridge = Bridge(sys.stdin.buffer, sys.stdout.buffer, ports, on_timeout=lambda: os._exit(1))
    # AppContainer can deny access to NUL. A closed pipe gives the child EOF.
    proc.stdin.close()

    def listen():
        try:
            bridge.read()
        finally:
            if proc.poll() is None:
                proc.kill()
    background(listen)
    while data := proc.stdout.read1(_BLOCK):
        bridge.send(0, data)
    return proc.wait()


if __name__ == '__main__':
    os._exit(child())
