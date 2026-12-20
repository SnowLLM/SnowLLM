# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import shutil
import subprocess
import sys


def spawn(root, command, env, models, catalogue, install, pipes, memory, check_access, probe=False):
    bwrap = shutil.which('bwrap')
    if not bwrap:
        raise RuntimeError('Bubblewrap (bwrap) is required. Refusing to run without isolation.')
    args = [bwrap, '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
            '--clearenv', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--dir', '/tmp/home', '--chdir', '/tmp/home']
    env.update(HOME='/tmp/home', PATH=f'{root}/bin:/usr/bin:/bin', LANG='C.UTF-8')
    for name, value in env.items():
        args += ['--setenv', name, value]

    def mount(path, mode='--ro-bind'):
        check_access(path)
        args.extend([mode, str(path), str(path)])

    for path in ('/usr/lib', '/usr/lib64', '/usr/bin', '/lib', '/lib64', '/bin',
                 '/etc/ssl/certs/ca-certificates.crt', '/etc/ld.so.cache', '/etc/localtime',
                 '/etc/os-release', '/usr/share/zoneinfo'):
        if Path(path).exists():
            mount(path)
    if sys.base_prefix != '/usr':
        mount(Path(sys.base_prefix) / 'lib')
        executable = Path(sys._base_executable)
        mount(executable)
        # A venv may point at the unversioned alias of the mounted interpreter.
        for name in ('python', 'python3'):
            alias = executable.with_name(name)
            if alias != executable and alias.is_symlink() and alias.resolve() == executable.resolve():
                args += ['--symlink', str(executable), str(alias)]
    if not install or root not in install.write:
        mount(root)
    if install:
        for directory in install.read:
            mount(directory)
        for directory in install.write:
            mount(directory, '--bind')
        if install.bootstrap and Path('/usr/share/python-wheels').is_dir():
            mount('/usr/share/python-wheels')
        if install.online:
            args.append('--share-net')
            mount('/etc/resolv.conf')
            if Path('/etc/ssl/certs/ca-certificates.crt').is_file():
                args.extend(['--setenv', 'SSL_CERT_FILE', '/etc/ssl/certs/ca-certificates.crt'])
            args.extend(['--setenv', 'TMPDIR', str(install.write[0])])
            if install.config:
                check_access(install.config)
                args.extend(['--ro-bind', str(install.config), '/tmp/pip.conf',
                             '--setenv', 'PIP_CONFIG_FILE', '/tmp/pip.conf'])
    if catalogue:
        mount(catalogue.parent)
    if 'SNOWLLM_CONFIG' in env:
        mount(Path(env['SNOWLLM_CONFIG']).parent, '--bind')
    for model in models:
        mount(model)
    if models and os.environ.get('SNOWLLM_SANDBOX_CPU') != '1':
        for path in ('/sys', '/opt/rocm'):
            if Path(path).exists():
                mount(path)
        if Path('/dev/kfd').exists():
            mount('/dev/kfd', '--dev-bind')
        for node in Path('/dev/dri').glob('renderD*'):
            vendor = Path('/sys/class/drm') / node.name / 'device/vendor'
            if vendor.is_file() and vendor.read_text().strip() == '0x1002':
                mount(node, '--dev-bind')
    host_env = {}
    if memory is not None:
        runner = shutil.which('systemd-run')
        if not runner:
            raise RuntimeError('A sandbox memory limit requires systemd-run and cgroup v2')
        host_env = {key: os.environ[key] for key in ('XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS')
                    if key in os.environ}
        args = [runner, '--user', '--scope', '--quiet', '--expand-environment=no',
                '--description=SnowLLM sandbox', f'--property=MemoryMax={memory}', '--property=MemorySwapMax=0',
                '--', sys.executable, '-I', '-S', str(Path(__file__).resolve()), str(memory), *args]
    return subprocess.Popen([*args, '--', *command], env=host_env, close_fds=True,
                            stdin=subprocess.PIPE if pipes else subprocess.DEVNULL,
                            stdout=subprocess.PIPE if pipes or probe or sys.stdout.isatty() else None,
                            stderr=subprocess.DEVNULL if probe else subprocess.PIPE if sys.stderr.isatty() else None)


def check_memory_limit(memory):
    group = next((line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                  if line.startswith('0::/')), None)
    if not group or '..' in Path(group).parts:
        raise RuntimeError('Sandbox memory limit requires a visible cgroup v2 scope')
    folder = Path('/sys/fs/cgroup') / group.lstrip('/')
    maximum = (folder / 'memory.max').read_text().strip()
    swap = (folder / 'memory.swap.max').read_text().strip()
    if maximum != str(memory) or swap != '0':
        raise RuntimeError('Sandbox memory or swap limit was not applied')


if __name__ == '__main__':
    # Verify the kernel limits in the new scope before Bubblewrap hides the host cgroup.
    try:
        check_memory_limit(int(sys.argv[1]))
    except (OSError, RuntimeError) as exc:
        sys.exit(f'snowllm-sandbox: {exc}')
    os.execve(sys.argv[2], sys.argv[2:], {})
