# SPDX-License-Identifier: Apache-2.0
import contextlib
import os

from ..locking import locked
from ._file_io import pread, pwrite


if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    _kernel32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                         wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                         ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    _kernel32.DeviceIoControl.restype = wintypes.BOOL


def prepare(fd):
    if os.name == 'nt':
        handle, returned, compression = msvcrt.get_osfhandle(fd), wintypes.DWORD(), ctypes.c_ushort(0)
        # Disable inherited compression before marking the unwritten expert ranges sparse.
        for code, data, size in ((0x0009C040, ctypes.byref(compression), 2),
                                 (0x000900C4, None, 0)):
            if not _kernel32.DeviceIoControl(handle, code, data, size, None, 0,
                                             ctypes.byref(returned), None):
                error = ctypes.get_last_error()
                if error not in (1, 50, 87):
                    raise ctypes.WinError(error)
    else:
        import array
        import errno
        import fcntl
        flags = array.array('L', [0])
        try:
            # Compressed extents can make Btrfs fall back from O_DIRECT to buffered reads.
            fcntl.ioctl(fd, 0x80086601, flags, True)
            flags[0] = (flags[0] & ~0x4) | 0x400
            fcntl.ioctl(fd, 0x40086602, flags)
        except OSError as exc:
            if exc.errno not in (errno.ENOTTY, errno.EOPNOTSUPP, errno.EINVAL):
                raise


def write_all(fd, data, offset):
    while data:
        count = pwrite(fd, data, offset)
        if count <= 0:
            raise OSError('short expert cache write')
        data, offset = data[count:], offset + count


def drop_pages(fd):
    if hasattr(os, 'POSIX_FADV_DONTNEED'):
        with contextlib.suppress(OSError):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
