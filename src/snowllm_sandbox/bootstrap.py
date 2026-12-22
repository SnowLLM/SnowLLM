# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path
import sys

# Load only this package under -I -S so the metadata worker needs no access to its parent directory.
spec = importlib.util.spec_from_file_location('snowllm_sandbox', Path(__file__).with_name('__init__.py'))
package = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)

if sys.argv[1:] == ['metadata']:
    from snowllm_sandbox.metadata import worker
    worker()
else:
    from snowllm_sandbox.cli import main
    raise SystemExit(main())
