#!/usr/bin/env bash
# Build the distributable wheel and check the artifact is what it claims to be.
#
# Usage: scripts/build-wheel.sh [output-dir] [--python-only] (default: dist/)
#        PYTHON=/path/to/python scripts/build-wheel.sh
#        SNOWLLM_KERNELS_DIST=/path/to/dist scripts/build-wheel.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=""
PYTHON_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --python-only) PYTHON_ONLY=1 ;;
        --help|-h) echo "usage: $0 [output-dir] [--python-only]"; exit 0 ;;
        -*) echo "unknown option: $arg" >&2; exit 2 ;;
        *) [[ -z "$OUT" ]] || { echo "only one output directory is allowed" >&2; exit 2; }; OUT="$arg" ;;
    esac
done
OUT="${OUT:-$ROOT/dist}"
PY="${PYTHON:-python3}"

command -v "$PY" >/dev/null || { echo "build-wheel.sh: no such interpreter: $PY" >&2; exit 2; }

"$PY" - "$OUT" <<'EOF'
from pathlib import Path
import sys
out = Path(sys.argv[1])
if out.exists() and (not out.is_dir() or any(out.iterdir())):
    sys.exit(f"output must be an empty directory; existing artifacts are preserved: {out}")
EOF

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
"$PY" - "$ROOT" "$STAGE/source" <<'EOF'
from pathlib import Path
import shutil
import subprocess
import sys
root, source = map(Path, sys.argv[1:])
if (root / '.git').exists():
    inputs = ('src/snowllm', 'src/snowllm_common', 'recipes-v3', 'benchmarks/data/pg19_context_bench.txt', 'MANIFEST.in', 'pyproject.toml', 'README.md', 'CHANGELOG.md', 'LICENSE')
    result = subprocess.run(['git', '-C', str(root), 'status', '--porcelain=v1',
                             '-z', '--untracked-files=all', '--ignored=matching', '--', *inputs],
                            capture_output=True, text=True)
    if result.returncode:
        sys.exit('build-wheel.sh: cannot verify committed wheel inputs')
    pending = []
    for entry in result.stdout.split('\0'):
        if not entry:
            continue
        path = Path(entry[3:].rstrip('/'))
        if not any(path == Path(name) or Path(name) in path.parents for name in inputs):
            continue
        if entry.startswith('!! ') and ('__pycache__' in path.parts or path.suffix == '.pyc'):
            continue
        pending.append(entry)
    if pending:
        sys.exit('build-wheel.sh: wheel inputs contain uncommitted changes or untracked files; '
                 'build from a clean checkout or a committed source snapshot')
for package in ('src/snowllm', 'src/snowllm_common'):
    shutil.copytree(root / package, source / package,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
if (root / 'recipes-v3').is_dir():
    shutil.copytree(root / 'recipes-v3', source / 'recipes-v3')
corpus = root / 'benchmarks/data/pg19_context_bench.txt'
if corpus.is_file():
    (source / 'benchmarks/data').mkdir(parents=True)
    shutil.copyfile(corpus, source / 'benchmarks/data' / corpus.name)
if (root / 'MANIFEST.in').is_file():
    shutil.copyfile(root / 'MANIFEST.in', source / 'MANIFEST.in')
for name in ('pyproject.toml', 'README.md', 'CHANGELOG.md', 'LICENSE'):
    shutil.copyfile(root / name, source / name)
EOF
"$PY" -m pip wheel "$STAGE/source" --no-deps --no-build-isolation -w "$STAGE" -q

WHEEL=$(ls "$STAGE"/snowllm-*.whl)
"$PY" "$ROOT/scripts/check-public-wheel.py" "$WHEEL" --root "$ROOT"

if [[ "$PYTHON_ONLY" = 0 ]]; then
    KDIST="${SNOWLLM_KERNELS_DIST:-$ROOT/../SnowLLM-Kernels/dist}"
    "$PY" "$ROOT/scripts/prepare-kernel-wheel.py" "$WHEEL" "$KDIST" "$STAGE" "$ROOT"
fi
mkdir -p "$OUT"
cp "$STAGE"/*.whl "$OUT/"
echo "wheels verified -> $OUT"
