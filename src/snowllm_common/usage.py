# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import platform
import sys
import time

ENDPOINT = "https://status.snowllm.dev"
INTERVAL = 600


def enabled(config_path=None) -> bool:
    if any(os.environ.get(key) == "1" for key in
           ("SNOWLLM_NO_USAGE_STATS", "DO_NOT_TRACK")):
        return False
    home = Path.home()
    legacy = home / ".config" / "snowllm"
    directory = (Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming") / "SnowLLM"
                 if sys.platform == "win32" else
                 Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "snowllm")
    paths = {directory / "do_not_track", legacy / "do_not_track"}
    custom = config_path or os.environ.get("SNOWLLM_CONFIG")
    if custom:
        paths.add(Path(custom).expanduser().parent / "do_not_track")
    for path in paths:
        try:
            path.stat()  # Existence alone disables collection; never read contents.
        except FileNotFoundError:
            continue
        except OSError:
            return False  # An unreadable opt-out location must not enable tracking.
        return False
    return True


def operating_system() -> str:
    name = platform.system().lower()
    if name == "linux" and ("microsoft" in platform.release().lower()
                            or "microsoft" in platform.version().lower()):
        return "wsl"
    return {"darwin": "macos"}.get(name, name)


def payload(session, version, started, count, *, model_class, gpu_arch, prefill_tokens, decode_tokens):
    return dict(session_uuid=session, snowllm_version=version, os=operating_system(),
                uptime_s=int(time.monotonic() - started), load_count=count,
                model_class=model_class, gpu_arch=gpu_arch,
                prefill_tokens=prefill_tokens, decode_tokens=decode_tokens)
