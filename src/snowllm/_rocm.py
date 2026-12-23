# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys


def profiler_requested(args) -> bool:
    return any(arg.split('=', 1)[0] in ('--enable-profiler', '--profile-dir') for arg in args)


def configure_kpack_search() -> None:
    # ROCm's loader accepts absolute Torch archives via PATH_PREFIX, preserving
    # built-in paths. Mixing other libraries can shadow kernels on older loaders.
    if sys.platform != 'win32' or any(name in os.environ for name in
            ('ROCM_KPACK_PATH', 'ROCM_KPACK_PATH_PREFIX')):
        return
    archives = _torch_archives()
    if archives:
        os.environ.setdefault('ROCM_KPACK_PATH_PREFIX', os.pathsep.join(sorted(archives)))


def _torch_archives() -> set[str]:
    try:
        spec = PathFinder.find_spec('torch')
    except (ImportError, ValueError, OSError):
        # Missing or mocked Torch must not break management commands.
        return set()
    if spec is None:
        return set()
    archives = set()
    for location in spec.submodule_search_locations or ():
        root = Path(location)
        for directory in (root/'.kpack', root/'lib/.kpack', root/'bin/.kpack'):
            try:
                archives.update(str(path.resolve()) for path in directory.glob('torch_*.kpack')
                                if path.is_file())
            except OSError:
                continue
    return archives


def torch_device_error() -> str | None:
    torch = sys.modules.get('torch')
    if torch is None or not torch.version.hip or not torch.cuda.is_available():
        return None
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = gpu.gcnArchName.split(':', 1)[0]
    targets = {Path(path).stem.removeprefix('torch_') for path in _torch_archives()}
    if arch in targets:
        return None

    from importlib.metadata import PackageNotFoundError, metadata
    try:
        wheel = metadata('torch')
    except (PackageNotFoundError, OSError):
        return None
    if f'device-{arch}' not in wheel.get_all('Provides-Extra', []):
        return None

    # Generic kernels and custom KPACK paths can work without a matching local archive.
    try:
        torch.ones(1, device='cuda').item()
    except RuntimeError as exc:
        error = str(exc).lower()
        if not any(key in error for key in (
                'hiperrorinvalidimage', 'device kernel image is invalid',
                'hiperrorinvalidkernelfile', 'invalid kernel file',
                'hiperrornobinaryforgpu', 'no kernel image is available')):
            raise
        installed = ', '.join(sorted(targets)) or 'none'
        message = (f'PyTorch GPU architecture mismatch. {gpu.name} requires {arch}. '
                   f'Installed PyTorch targets: {installed}. ')
        if os.getenv('SNOWLLM_SANDBOX_CHILD') == '1':
            return message + f'Reinstall the sandbox runtime for {arch} and restart SnowLLM.'
        return (message + 'Run this in the SnowLLM environment and restart SnowLLM: '
                'python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ '
                f'"torch[device-{arch}]=={wheel["Version"]}"')
    return None
