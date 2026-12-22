# SPDX-License-Identifier: Apache-2.0
import socket

from .targets import resolve_target


def local_host(host):
    return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)


def local_url(host, port):
    host = local_host(host)
    return f"http://{'[' + host + ']' if ':' in host else host}:{port}"


def advertised_url(host, port):
    if host in ("0.0.0.0", "::"):
        family, destination = ((socket.AF_INET, "192.0.2.1") if host == "0.0.0.0"
                               else (socket.AF_INET6, "2001:db8::1"))
        try:
            # UDP connect selects a local source address without sending a packet.
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.connect((destination, 9))
                host = probe.getsockname()[0]
        except OSError:
            pass
    return local_url(host, port)


def validate_model_id(value):
    if value is not None and (not isinstance(value, str) or not value.strip()
                              or len(value) > 256 or '=' in value or any(ord(char) < 32 for char in value)):
        raise ValueError("model id must be a nonempty string of at most 256 characters without '=' or control characters")


def arguments(p, name):
    if name == "load":
        p.add_argument("--force", action="store_true",
                       help="replace the sole loaded model and interrupt its requests")
        p.add_argument("--id", metavar='MODEL_ID', help="assign a management ID when loading one model")
        p.add_argument("model", nargs='+', metavar='MODEL')
        p.epilog = "Inference options after the model list apply to every model; use -- to separate them explicitly."
    elif name == "unload":
        selection = p.add_mutually_exclusive_group()
        selection.add_argument("id", nargs='?', metavar='MODEL_ID',
                               help="model ID from snowllm status; may be omitted when only one model is loaded")
        selection.add_argument("--all", action="store_true", help="unload all models in the service")
        p.add_argument("--force", action="store_true", help="interrupt requests for the selected model(s)")
    elif name == "default":
        p.add_argument("id", metavar='MODEL_ID', help="use this loaded model for requests without a model")
    elif name == "logs":
        p.add_argument("--download", action="store_true")
    elif name == "pull":
        p.add_argument("recipe")
    elif name == "config":
        storage = p.add_mutually_exclusive_group()
        storage.add_argument("--models-dir")
        storage.add_argument("--models-dirs", nargs="+", metavar="DIR")
        p.add_argument("--recipes-url", help="catalogue URL or local JSON file; empty resets the default")
        p.add_argument("--library-path", help="development kernel library file; empty uses bundled kernels")


def management_request(p, action, a, options):
    method, endpoint, payload, params = "GET", action, None, None
    if action == "load":
        method = "POST"
        if a.id is not None:
            try:
                validate_model_id(a.id)
            except ValueError as exc:
                p.error(str(exc))
            if len(a.model) != 1 or a.force:
                p.error('--id requires one model and cannot be combined with --force')
        entries = []
        for source in a.model:
            prefix, separator, path = source.partition(':')
            target = prefix if separator and prefix in ('gpu', 'npu') else None
            try:
                selected = resolve_target(options, target)
            except ValueError as exc:
                p.error(str(exc))
            entries.append(dict(model=path if target else source, options=list(options), target=selected))
        if a.id is not None:
            entries[0]['id'] = a.id
        if a.force:
            if len(entries) != 1:
                p.error('--force supports switching to one model; omit it for a batch load')
            item = entries[0]
            payload = dict(model=item['model'], options=item['options'], target=item['target'], force=True)
        else:
            endpoint, payload = 'models/load', dict(models=entries)
    elif action == "unload":
        method = "POST"
        if a.id is not None:
            endpoint, payload = 'models/unload', dict(id=a.id, force=a.force)
        else:
            params = {"force": str(a.force).lower()}
            if a.all:
                params['all_models'] = 'true'
    elif action == "default":
        method, endpoint, payload = "POST", 'models/default', dict(id=a.id)
    elif action == "pull":
        method, payload = "POST", dict(recipe=a.recipe)
    elif action == "logs":
        params = {"download": str(a.download).lower()}
    elif action == "config":
        method, endpoint, params = "PUT", "config", None
        fields = ("models_dir", "models_dirs", "recipes_url", "library_path")
        payload = {key: getattr(a, key) for key in fields if getattr(a, key) is not None}
        if not payload:
            p.error("config requires --models-dir, --models-dirs, --recipes-url, or --library-path")
    return method, endpoint, payload, params
