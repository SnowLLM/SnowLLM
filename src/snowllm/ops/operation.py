# SPDX-License-Identifier: Apache-2.0
from array import array
import functools
import sys

from .trace import planning, tracing
from ._workspace import Query

_workspace_bounds = {}


def _geometry_key():
    from .._capi import geometry_id, DRAFT_SHAPE_FIELDS
    draft = getattr(sys.modules.get('snowllm.ops.dflash'), '_G', None)
    shape = tuple(getattr(draft, name) for name in DRAFT_SHAPE_FIELDS) if draft is not None else ()
    return geometry_id(), shape


def geometry_cache(fn):
    @functools.lru_cache(None)
    def cached(namespace, *args, **kwargs):
        return fn(*args, **kwargs)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        # A cached plan may contain a capacity while execution needs the exact size.
        return cached((_geometry_key(), planning()), *args, **kwargs)

    call.cache_clear = cached.cache_clear
    call.cache_info = cached.cache_info
    return call


def workspace_capacity(key, rows, query, *args, reserve=False):
    # A plan can serve any shorter walk, even across a change in kernel dispatch.
    if rows <= 1 or (not reserve and not planning()):
        return query(rows, *args)
    namespace = query.cache_key() if type(query) is Query else _geometry_key()
    key = namespace, key, args
    sizes = _workspace_bounds.get(key)
    if sizes is None:
        sizes = _workspace_bounds[key] = array('q', [0])
    if len(sizes) <= rows:
        if type(query) is Query:
            query.extend(sizes, rows, args)
        else:
            for width in range(len(sizes), rows + 1):
                sizes.append(max(sizes[-1], query(width, *args)))
    return sizes[rows]


def operator(fn):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        trace = tracing()
        if trace is None or trace.lifetimes != 'uses':
            return fn(*args, **kwargs)
        values = args,kwargs
        with trace.operation(fn.__module__.rsplit('.',1)[-1]+'.'+fn.__name__,
                             reads=values,writes=values):
            result = fn(*args, **kwargs)
            # The caller can pass a nested result straight to a native kernel.
            tags = trace._tags(result)
            for op in trace._ops[-2:]:
                op['uses'].update(tags)
            return result
    return call
