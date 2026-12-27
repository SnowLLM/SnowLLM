# SPDX-License-Identifier: Apache-2.0
from contextvars import ContextVar


class PlanError(ValueError):
    pass


_active = ContextVar("snow_execution", default=None)
