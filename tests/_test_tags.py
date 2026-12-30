# SPDX-License-Identifier: Apache-2.0
import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENVIRONMENTS = {'cpu', 'hip_shim', 'gpu'}
KINDS = {'unit', 'e2e'}
TAGS = ENVIRONMENTS | KINDS | {'checkpoint', 'numerical', 'slow', 'planner', 'recipe', 'sandbox', 'browser'}


def tags(*names):
    def mark(obj):
        obj.TEST_TAGS = names
        return obj
    return mark


@dataclass(frozen=True)
class Case:
    module: str
    method: str
    tags: frozenset[str]

    @property
    def name(self):
        return self.module + ('.' + self.method if self.method else '')


def merge(inherited, names, location):
    if not isinstance(names, tuple) or not all(isinstance(t, str) for t in names):
        raise ValueError(f'{location}: use literal tag names')
    own = set(names)
    if not names or len(own) != len(names) or own - TAGS:
        raise ValueError(f'{location}: invalid tags {names}')
    result = set(inherited)
    for group in (ENVIRONMENTS, KINDS):
        if len(own & group) > 1:
            raise ValueError(f'{location}: conflicting tags {names}')
        if own & group:
            result -= group
    return frozenset(result | own)


def decorated(node, inherited, path):
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id == 'tags':
            if decorator.keywords:
                raise ValueError(f'{path}:{decorator.lineno}: use positional tags')
            inherited = merge(inherited, tuple(map(ast.literal_eval, decorator.args)), f'{path}:{decorator.lineno}')
    return inherited


def read_cases(path, module):
    # Discovery must work before torch or any native library is installed.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    defaults = frozenset()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TEST_TAGS' for t in node.targets):
            if defaults:
                raise ValueError(f'{path}: duplicate TEST_TAGS')
            defaults = merge((), ast.literal_eval(node.value), path)
    methods = []
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        inherited = decorated(cls, defaults, path)
        for fn in cls.body:
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name.startswith('test'):
                methods.append(Case(module, f'{cls.name}.{fn.name}', decorated(fn, inherited, path)))
    return methods or [Case(module, '', defaults)]


def discover(directory=HERE):
    paths = sorted(directory.glob('test_*.py'))
    paths.extend(directory / 'hip_shim' / name for name in ('suite.py', 'model_requests.py', 'recipe_startup.py'))
    return [case for path in paths
            for case in read_cases(path, '.'.join(path.relative_to(directory).with_suffix('').parts))]


def select(cases, required, excluded, patterns):
    return [case for case in cases if set(required) <= case.tags and not case.tags.intersection(excluded)
            and (not patterns or any(p in case.name or p in case.module + '.py' for p in patterns))]


def commands(cases):
    modules = defaultdict(list)
    shim = []
    for case in cases:
        if 'hip_shim' in case.tags:
            shim.append(case.name)
        else:
            modules[case.module].append(case)
    for module, group in modules.items():
        if group[0].method:
            yield module, ['-m', 'unittest', *(case.name for case in group)]
        else:
            yield module, [str(HERE / (module + '.py'))]
    if shim:
        yield 'hip_shim', [str(HERE / 'hip_shim/run.py'), '--selected', *shim]


def run_job(args, env):
    command = [sys.executable, *args]
    if os.name == 'nt':
        return subprocess.run(command, env=env, cwd=ROOT).returncode
    job = [sys.executable, str(ROOT / 'scripts/run-job.py')]
    if timeout := env.get('SNOWLLM_TIMEOUT'):
        job.extend(['--timeout', timeout])
    with subprocess.Popen([*job, '--', *command], env=env, cwd=ROOT) as child:
        def forward(signum, frame):
            child.send_signal(signum)

        previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            return child.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def run(cases):
    env = os.environ.copy()
    # Sandbox subprocesses must import their installed wheel, including its generated version.
    sandbox_modules = {case.module for case in cases if 'sandbox' in case.tags}
    paths = [str(ROOT / 'src'), str(HERE), str(ROOT)]
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    failed = []
    for label, args in commands(cases):
        print(f'== {label}', flush=True)
        job_env = dict(env, PYTHONPATH=str(HERE)) if label in sandbox_modules else env
        code = run_job(args, job_env)
        if code in (129, 130, 143, -1, -2, -15):
            return 128 - code if code < 0 else code
        if code:
            failed.append(label)
    if failed:
        print('Failed:', *failed, file=sys.stderr)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description='Select SnowLLM tests without importing test modules.')
    parser.add_argument('--tag', action='append', choices=sorted(TAGS), default=[], help='require every selected tag')
    parser.add_argument('--exclude', action='append', choices=sorted(TAGS), default=[])
    parser.add_argument('--list', action='store_true', help='show matching names and tags without running')
    parser.add_argument('--untagged', action='store_true', help='fail if any case lacks an environment or kind')
    parser.add_argument('patterns', nargs='*', help='optional name substrings')
    args = parser.parse_args()
    try:
        cases = discover()
    except (SyntaxError, ValueError) as exc:
        parser.error(str(exc))
    missing = [c.name for c in cases if not c.tags & ENVIRONMENTS or not c.tags & KINDS]
    if missing:
        for name in missing:
            print(f'Missing environment or kind: {name}', file=sys.stderr)
        return 1
    if args.untagged:
        print(f'All {len(cases)} test methods and scripts are classified.')
        return 0
    selected = select(cases, args.tag, args.exclude, args.patterns)
    if not selected:
        parser.error('no matching tests')
    if args.list:
        for c in selected:
            print(c.name, *sorted(c.tags))
        return 0
    return run(selected)


if __name__ == '__main__':
    sys.exit(main())
