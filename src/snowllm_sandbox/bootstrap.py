# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from snowllm_sandbox.cli import main

raise SystemExit(main())
