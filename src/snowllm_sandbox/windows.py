# SPDX-License-Identifier: Apache-2.0
from contextlib import ExitStack
import ctypes as c
from ctypes import byref, sizeof, wintypes as w
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

kernel = c.WinDLL('kernel32', use_last_error=True)
userenv = c.WinDLL('userenv', use_last_error=True)
advapi = c.WinDLL('advapi32', use_last_error=True)
kernel.CreateJobObjectW.restype = w.HANDLE

SECURITY_CAPABILITIES = 0x20009
HANDLE_LIST = 0x20002
KILL_ON_JOB_CLOSE = 0x2000
JOB_MEMORY = 0x200
EXTENDED_STARTUPINFO_PRESENT = 0x80000
CREATE_UNICODE_ENVIRONMENT = 0x400
CREATE_SUSPENDED = 0x4


class SecurityCapabilities(c.Structure):
    _fields_ = [('sid', w.LPVOID), ('capabilities', w.LPVOID),
                ('count', w.DWORD), ('reserved', w.DWORD)]


class SidAndAttributes(c.Structure):
    _fields_ = [('sid', w.LPVOID), ('attributes', w.DWORD)]


class StartupInfoEx(c.Structure):
    _fields_ = [('cb', w.DWORD), ('reserved', w.LPWSTR), ('desktop', w.LPWSTR),
                ('title', w.LPWSTR), ('coordinates', w.DWORD * 7), ('flags', w.DWORD),
                ('show', w.WORD), ('size', w.WORD), ('data', w.LPVOID),
                ('stdin', w.HANDLE), ('stdout', w.HANDLE), ('stderr', w.HANDLE),
                ('attributes', w.LPVOID)]


class ProcessInfo(c.Structure):
    _fields_ = [('process', w.HANDLE), ('thread', w.HANDLE), ('pid', w.DWORD), ('tid', w.DWORD)]


class JobLimits(c.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Win64.
    _fields_ = [('time_limits', c.c_int64 * 2), ('flags', w.DWORD),
                ('working_sets', c.c_size_t * 2), ('active_processes', w.DWORD),
                ('affinity', c.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD),
                ('io_counters', c.c_uint64 * 6), ('process_memory', c.c_size_t),
                ('job_memory', c.c_size_t), ('peak_memory', c.c_size_t * 2)]


def check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


class SecurityAttributes(c.Structure):
    _fields_ = [('length', w.DWORD), ('descriptor', w.LPVOID), ('inherit', w.BOOL)]


def private_desktop(name, startup):
    # USER32 needs a desktop even for console Python in non-interactive SSH sessions.
    user = c.WinDLL('user32', use_last_error=True)
    user.GetProcessWindowStation.restype = user.CreateDesktopW.restype = w.HANDLE
    security = SecurityAttributes(sizeof(SecurityAttributes), None, True)
    # DESKTOP_CREATEWINDOW | DESKTOP_READOBJECTS | DESKTOP_WRITEOBJECTS
    desktop = w.HANDLE(user.CreateDesktopW(name, None, None, 0, 0x83, byref(security)))
    check(desktop)
    startup.callback(user.CloseDesktop, desktop)
    station = w.HANDLE()
    self_handle = w.HANDLE(-1)
    # WINSTA_READATTRIBUTES only. Never inherit the host desktop.
    check(kernel.DuplicateHandle(self_handle, w.HANDLE(user.GetProcessWindowStation()),
                                 self_handle, byref(station), 2, True, 0))
    startup.callback(user.CloseWindowStation, station)
    return station, desktop


class Process:
    returncode = stdin = stdout = stderr = None

    def poll(self):
        try:
            return self.wait(0)
        except subprocess.TimeoutExpired:
            return None

    def wait(self, timeout=None):
        if self.returncode is None:
            result = kernel.WaitForSingleObject(self.handle, -1 if timeout is None else int(timeout * 1000))
            if result == 258:
                raise subprocess.TimeoutExpired('SnowLLM', timeout)
            check(result == 0)
            code = w.DWORD()
            check(kernel.GetExitCodeProcess(self.handle, byref(code)))
            self.returncode = code.value
            self.cleanup.close()
        return self.returncode

    def kill(self):
        check(kernel.TerminateJobObject(self.job, 1))


def sid_text(sid):
    text = w.LPWSTR()
    check(advapi.ConvertSidToStringSidW(sid, byref(text)))
    try:
        return '*' + text.value
    finally:
        kernel.LocalFree(text)


def directory_capability(path, startup):
    # Bind the capability to this directory, not to a replacement or a renamed backup.
    info = path.stat()
    name = f'SnowLLM.{info.st_dev}.{info.st_ino}.{os.path.normcase(path)}'
    groups, sids = c.POINTER(w.LPVOID)(), c.POINTER(w.LPVOID)()
    ng, ns = w.DWORD(), w.DWORD()
    derive = c.WinDLL('kernelbase', use_last_error=True).DeriveCapabilitySidsFromName
    check(derive(name, byref(groups), byref(ng), byref(sids), byref(ns)))
    for entries, count in ((groups, ng.value), (sids, ns.value)):
        startup.callback(kernel.LocalFree, entries)
        for i in range(count):
            startup.callback(kernel.LocalFree, w.LPVOID(entries[i]))
    return w.LPVOID(sids[0])


def icacls(path, *arguments):
    exe = Path(os.environ['SystemRoot']) / 'System32/icacls.exe'
    return subprocess.check_output([str(exe), str(path), *arguments])


def grant_access(cleanup, startup, principal, root, models, catalogue, install, check_access, env):
    grants = {root: 'RX', **{path: 'R' for path in models}}
    if install:
        grants.update({path: 'RX' for path in install.read})
        grants.update({path: 'M' for path in install.write})
        if install.online and install.config:
            check_access(install.config)
            folder = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
            config = folder / 'pip.ini'
            config.write_bytes(install.config.read_bytes())
            grants[folder] = 'RX'
            env['PIP_CONFIG_FILE'] = str(config)
    if catalogue:
        grants[catalogue.parent] = 'R'
    if 'SNOWLLM_CONFIG' in env:
        grants[Path(env['SNOWLLM_CONFIG']).parent] = 'M'
    base = Path(sys.base_prefix)
    if not base.is_relative_to(Path(os.environ['ProgramFiles'])):
        grants[base] = 'RX'
    for path in grants:
        check_access(path)
    capabilities, missing = [], []
    for path, rights in grants.items():
        if not install and rights == 'RX':
            sid = directory_capability(path, startup)
            capabilities.append(sid)
            rule = sid_text(sid) + ':(OI)(CI)(RX)'
            if rule[1:].encode() not in icacls(path):
                missing.append((path, rule))
            continue
        rules = [f'{principal}:(OI)(CI)({rights})']
        if rights == 'R':
            rules.append(f'{principal}:(CI)(X)')  # Traverse directories only.
        icacls(path, '/grant', *rules)
        cleanup.callback(icacls, path, '/remove:g', principal)
        if rights == 'M':
            icacls(path, '/setintegritylevel', '(OI)(CI)L')
            cleanup.callback(icacls, path, '/setintegritylevel', '(OI)(CI)M')
    if missing:
        print('Setting up Windows sandbox permissions. The first launch may take a while...',
              file=sys.stderr, flush=True)
        for path, rule in missing:
            icacls(path, '/grant:r', rule)
    return capabilities


def standard_handles(startup, process, pipes, probe):
    def inherit(fd):
        handle = os.dup(fd)
        startup.callback(os.close, handle)
        os.set_inheritable(handle, True)
        return msvcrt.get_osfhandle(handle)

    def redirect(stream, mode, pipe=False):
        if not pipe:
            file = stream or startup.enter_context(open(os.devnull, mode))
            return None, inherit(file.fileno())
        read, write = os.pipe()
        local, remote = (read, write) if mode == 'wb' else (write, read)
        startup.callback(os.close, remote)
        return os.fdopen(local, 'rb' if mode == 'wb' else 'wb'), inherit(remote)

    info = StartupInfoEx(cb=sizeof(StartupInfoEx), flags=subprocess.STARTF_USESTDHANDLES)
    process.stdin, info.stdin = redirect(None, 'rb', pipes)
    process.stdout, info.stdout = redirect(sys.stdout, 'wb', pipes or probe or sys.stdout.isatty())
    process.stderr, info.stderr = redirect(None if probe else sys.stderr, 'wb', not probe and sys.stderr.isatty())
    return info


def create_profile(cleanup):
    name = 'SnowLLM.' + uuid.uuid4().hex
    sid = w.LPVOID()
    hr = userenv.CreateAppContainerProfile(name, name, name, None, 0, byref(sid))
    if hr:
        raise c.WinError(hr)
    cleanup.callback(userenv.DeleteAppContainerProfile, name)
    cleanup.callback(advapi.FreeSid, sid)
    return name, sid


def spawn(root, command, env, models, catalogue, install, pipes, memory, check_access, probe=False):
    if sizeof(w.HANDLE) != 8:
        raise RuntimeError('64-bit Windows is required')
    process = Process()
    with ExitStack() as cleanup, ExitStack() as startup:
        name, sid = create_profile(cleanup)
        system = Path(os.environ['SystemRoot']) / 'System32'
        work = Path(os.environ['LOCALAPPDATA']) / 'Packages' / name / 'AC' / 'Temp'
        work.mkdir(parents=True, exist_ok=True)
        env.update(SystemRoot=os.environ['SystemRoot'], PATH=f'{root}/Scripts;{system}',
                   USERPROFILE=str(work), TEMP=str(work), TMP=str(work), APPDATA=str(work),
                   LOCALAPPDATA=os.environ['LOCALAPPDATA'])
        sids = grant_access(cleanup, startup, sid_text(sid), root, models, catalogue, install, check_access, env)
        if install and install.online:
            internet = w.LPVOID()
            check(advapi.ConvertStringSidToSidW('S-1-15-3-1', byref(internet)))
            startup.callback(kernel.LocalFree, internet)
            sids.append(internet)
        caps = SecurityCapabilities(sid=sid.value)
        if sids:
            entries = (SidAndAttributes * len(sids))(*(SidAndAttributes(s, 4) for s in sids))
            caps.capabilities = c.addressof(entries)
            caps.count = len(entries)
        info = standard_handles(startup, process, pipes, probe)
        ui = private_desktop(name, startup)
        env['SNOWLLM_DESKTOP_HANDLES'] = ','.join(str(h.value) for h in ui)
        handles = (w.HANDLE * 5)(info.stdin, info.stdout, info.stderr, *ui)

        size = c.c_size_t()
        kernel.InitializeProcThreadAttributeList(None, 2, 0, byref(size))
        attributes = c.create_string_buffer(size.value)
        check(kernel.InitializeProcThreadAttributeList(attributes, 2, 0, byref(size)))
        startup.callback(kernel.DeleteProcThreadAttributeList, attributes)
        info.attributes = c.addressof(attributes)
        for kind, value in [(SECURITY_CAPABILITIES, caps), (HANDLE_LIST, handles)]:
            check(kernel.UpdateProcThreadAttribute(attributes, 0, kind, byref(value), sizeof(value), None, None))

        job = w.HANDLE(kernel.CreateJobObjectW(None, None))
        check(job)
        cleanup.callback(kernel.CloseHandle, job)
        limits = JobLimits(flags=KILL_ON_JOB_CLOSE)
        if memory is not None:
            limits.flags |= JOB_MEMORY
            limits.job_memory = memory
        check(kernel.SetInformationJobObject(job, 9, byref(limits), sizeof(limits)))
        if memory is not None:
            applied = JobLimits()
            check(kernel.QueryInformationJobObject(job, 9, byref(applied), sizeof(applied), None))
            if not applied.flags & JOB_MEMORY or applied.job_memory != memory:
                raise RuntimeError('Sandbox job memory limit was not applied')
        block = c.create_unicode_buffer(''.join(f'{k}={v}\0' for k, v in sorted(env.items())))
        line = c.create_unicode_buffer(subprocess.list2cmdline(command))
        child = ProcessInfo()
        flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED
        check(kernel.CreateProcessW(command[0], line, None, None, True, flags, block, str(work),
                                    byref(info), byref(child)))
        process.handle, process.job = w.HANDLE(child.process), job
        thread = w.HANDLE(child.thread)
        startup.callback(kernel.CloseHandle, thread)
        cleanup.callback(kernel.CloseHandle, process.handle)
        try:
            check(kernel.AssignProcessToJobObject(job, process.handle))
            check(kernel.ResumeThread(thread) != -1)
        except BaseException:
            kernel.TerminateProcess(process.handle, 1)
            raise
        process.cleanup = cleanup.pop_all()
        return process
