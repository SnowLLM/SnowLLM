# SPDX-License-Identifier: Apache-2.0
import ctypes
import pathlib
import sys

WINDOWS = sys.platform == "win32"
MEMINFO = pathlib.Path("/proc/meminfo")


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong)
        for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                  "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")
    ]


def _meminfo(key: str) -> int:
    try:
        for line in MEMINFO.read_text().splitlines():
            if line.startswith(key):
                return int(line.split()[1]) << 10
    except OSError:
        pass
    return 0


def _status_ex() -> _MemoryStatusEx:
    st = _MemoryStatusEx()
    st.dwLength = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return _MemoryStatusEx()
    return st


def host_total() -> int:
    return int(_status_ex().ullTotalPhys) if WINDOWS else _meminfo("MemTotal:")
