# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from snowllm.serve.api import app
from snowllm.serve.registry import ModelRegistry


@contextmanager
def registered_model(state):
    registry = ModelRegistry()
    name = registry.default = getattr(state, 'model_name', 'local')
    record = SimpleNamespace(state=state, target='gpu', status='ready', active=0)
    registry.records[name] = record
    try:
        with patch.object(app.state, 'registry', registry, create=True):
            yield record
    finally:
        for scheduler in registry.schedulers.values():
            scheduler.shutdown()
