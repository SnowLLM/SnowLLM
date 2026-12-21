# SPDX-License-Identifier: Apache-2.0
import os
import socket


def bind_listeners(servers, sockets):
    handles = None
    if os.name == 'nt' and os.getenv('SNOWLLM_SANDBOX_CHILD') == '1':
        handles = os.environ.pop('SNOWLLM_LISTENER_HANDLES', None)
    if not handles:
        for server in servers:
            sockets.append(server.config.bind_socket())
        return

    # The AppContainer bridge has already bound both loopback sockets.
    for server, handle in zip(servers, handles.split(','), strict=True):
        sock = socket.socket(fileno=int(handle))
        sockets.append(sock)
        sock.set_inheritable(False)
        if sock.getsockname() != ('127.0.0.1', server.config.port) or server.config.host != '127.0.0.1':
            raise RuntimeError('Unexpected sandbox listener address')
