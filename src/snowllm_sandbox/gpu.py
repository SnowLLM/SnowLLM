# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import re
import sys


# Marketing names such as Radeon 840M span multiple architectures.
PCI_IDS = {
    'gfx1103': ('15BF', '15C8', '1900', '1901'),
    'gfx1150': ('150E',),
    'gfx1151': ('1586',),
    'gfx1152': ('1114',),
    'gfx1153': ('1902',),
}
TARGETS = tuple(PCI_IDS)


def windows_devices():
    import ctypes as c
    api = c.WinDLL('cfgmgr32')
    flags = 0x100 | 0x001  # CM_GETIDLIST_FILTER_PRESENT | CM_GETIDLIST_FILTER_ENUMERATOR
    size = c.c_ulong()
    if api.CM_Get_Device_ID_List_SizeW(c.byref(size), 'PCI', flags):
        raise OSError('Cannot enumerate PCI devices')
    devices = c.create_unicode_buffer(size.value)
    if api.CM_Get_Device_ID_ListW('PCI', devices, size, flags):
        raise OSError('Cannot read PCI devices')
    return devices[:].split('\0')


def windows_targets(devices):
    pattern = re.compile(r'PCI\\VEN_1002&DEV_([0-9A-F]{4})&')
    ids = {match[1] for device in devices if (match := pattern.match(device.upper()))}
    return {target for target, chips in PCI_IDS.items() if ids.intersection(chips)}


def linux_targets(nodes):
    targets = set()
    for path in nodes.glob('*/properties'):
        properties = path.read_text(encoding='ascii')
        if match := re.search(r'^gfx_target_version\s+(\d{2})0(\d)0(\d)$', properties, re.MULTILINE):
            targets.add('gfx' + ''.join(match.groups()))
    return targets.intersection(TARGETS)


def detect_target(command):
    try:
        if sys.platform == 'win32':
            targets = windows_targets(windows_devices())
        elif sys.platform == 'linux':
            targets = linux_targets(Path('/sys/class/kfd/kfd/topology/nodes'))
        else:
            raise RuntimeError('SnowLLM Sandbox requires Linux or Windows')
    except OSError as exc:
        reason = str(exc)
    else:
        if len(targets) == 1:
            return next(iter(targets))
        reason = 'Multiple GPU targets detected: ' + ', '.join(sorted(targets)) if targets else 'No supported GPU detected'
    raise RuntimeError(f'{reason}. Run {command} --target GFX with one of {", ".join(TARGETS)}.')
