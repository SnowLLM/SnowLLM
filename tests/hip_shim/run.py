# SPDX-License-Identifier: Apache-2.0
from collections import defaultdict
from importlib.util import find_spec
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def symbols(path, *flags):
    lines = subprocess.check_output(['nm', '--defined-only', *flags, path], text=True)
    return {line.split()[-1] for line in lines.splitlines() if line.strip()}


def build(sdk, runtime, directory):
    library = directory / runtime.name
    obj = directory / 'runtime.o'
    flags = ['g++', '-std=c++17', '-fPIC']
    subprocess.run([*flags, '-D__HIP_PLATFORM_AMD__', '-I', sdk / 'include',
                    '-c', HERE / 'runtime.cpp', '-o', obj], check=True)
    implemented = symbols(obj)
    versions = defaultdict(list)
    traps = directory / 'traps.cpp'
    # Preserve the SDK's versioned ABI even for methods that should never be called.
    with traps.open('w') as f:
        print('#include <cstdio>\n#include <cstdlib>', file=f)
        for symbol in sorted(symbols(runtime, '-D')):
            name, sep, version = symbol.partition('@@')
            if not sep or not version.startswith('hip_'):
                continue
            versions[version].append(name)
            if name not in implemented:
                print(f'extern "C" void {name}() {{ std::fprintf(stderr, '
                      f'"unexpected HIP call {name}\\n"); std::abort(); }}', file=f)
    exports = directory / 'exports.map'
    with exports.open('w') as f:
        for version, names in sorted(versions.items()):
            print(version, '{ global:', '; '.join(names), '; };', file=f)
        print('shim { global: shim_*; local: *; };', file=f)
    subprocess.run([*flags, '-shared', obj, traps, f'-Wl,--version-script={exports}',
                    f'-Wl,-soname,{runtime.name}', '-o', library], check=True)
    return library


def batches(args):
    if args and args[0] != '--selected':
        if args[0] == '--models':
            yield HERE / 'model_requests.py', args[1:]
        else:
            yield HERE / 'suite.py', args
        return

    sys.path.insert(0, str(ROOT / 'tests'))
    from _test_tags import discover
    selected = set(args[1:])
    units, models, scripts = [], [], []
    for case in discover():
        if 'hip_shim' not in case.tags or (args and case.name not in selected):
            continue
        selected.discard(case.name)
        if case.module == 'hip_shim.model_requests':
            models.append(case.method)
        elif case.module == 'hip_shim.suite':
            units.append('__main__.' + case.method)
        elif case.method:
            units.append(case.name)
        else:
            scripts.append(ROOT / 'tests' / (case.module.replace('.', '/') + '.py'))
    if selected or not (units or models or scripts):
        raise SystemExit(f'invalid HIP shim selection: {sorted(selected)}')
    if units:
        yield HERE / 'suite.py', units
    for script in scripts:
        yield script, []
    if models:
        yield HERE / 'model_requests.py', models


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sdk = Path(next(iter(find_spec('_rocm_sdk_core').submodule_search_locations))).resolve()
    runtime = sdk / 'lib/libamdhip64.so.7'
    with tempfile.TemporaryDirectory() as tmp:
        library = build(sdk, runtime, Path(tmp))
        # Mount over the SDK's absolute path too, since Python can load it via ctypes.
        command = ['bwrap', '--ro-bind', '/', '/', '--ro-bind', library, runtime,
                   '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/dev/shm',
                   '--tmpfs', '/tmp', '--tmpfs', '/sys', '--die-with-parent', '--',
                   sys.executable, '-B', '-u']
        paths = [str(ROOT / 'src'), str(ROOT / 'tests')]
        paths.extend(filter(None, os.environ.get('PYTHONPATH', '').split(os.pathsep)))
        env = dict(os.environ, HOME='/tmp', XDG_CACHE_HOME='/tmp', LD_LIBRARY_PATH=str(runtime.parent),
                   PYTHONPATH=os.pathsep.join(dict.fromkeys(paths)),
                   SNOWLLM_NO_USAGE_STATS='1', SNOWLLM_NO_UPDATE_CHECK='1', HF_HUB_OFFLINE='1', PYTHONFAULTHANDLER='1')
        for key in ('SNOWLLM_NUM_CUS', 'HSA_OVERRIDE_GFX_VERSION', 'LD_PRELOAD'):
            env.pop(key, None)
        for script, names in batches(sys.argv[1:]):
            print(f'== {script.name}', flush=True)
            result = subprocess.run([*command, script, *names], env=env, cwd=ROOT)
            if result.returncode:
                raise SystemExit(f'{script.name} exited with {result.returncode}')


if __name__ == '__main__':
    main()
