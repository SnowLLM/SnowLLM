# SPDX-License-Identifier: Apache-2.0
from contextvars import ContextVar
from dataclasses import dataclass
import operator

from ._core import PlanError, _active


# Each arm gets its own constraints. Tensor shapes keep their original expressions.
_ranges = ContextVar("snow_ranges", default={})


class _UnknownFlag(PlanError):
    pass


class Flag:
    def __bool__(self):
        raise _UnknownFlag("use snow.dynamic, snow.conf or snow.when for a request flag")


def _key(x):
    return x._key if isinstance(x, DynInt) else x


def _expr(op, x, y):
    if not all(type(i) is int or isinstance(i, DynInt) for i in (x, y)):
        raise PlanError("shape arithmetic requires integers")
    if type(x) is type(y) is int:
        return op(x, y)
    result = object.__new__(DynInt)
    result._key = (op, _key(x), _key(y))
    result._op, result._a, result._b = op, x, y
    return result


class DynInt:
    __slots__ = ("_key", "_op", "_a", "_b")

    def __init__(self, lower, upper):
        if type(lower) is not int or type(upper) is not int or lower > upper:
            raise PlanError("DynInt needs inclusive integer bounds with lower <= upper")
        self._key = object()
        self._op, self._a, self._b = None, lower, upper

    @property
    def lower(self):
        return bounds(self)[0]

    @property
    def upper(self):
        return bounds(self)[1]

    def __repr__(self):
        return f"DynInt({self.lower}, {self.upper})"

    def __bool__(self):
        return bool(self != 0)

    def __index__(self):
        raise PlanError("cannot use a symbolic size as a Python integer, use snow.repeat for loops")

    def __add__(self, other): return _expr(operator.add, self, other)
    def __radd__(self, other): return _expr(operator.add, other, self)
    def __sub__(self, other): return _expr(operator.sub, self, other)
    def __rsub__(self, other): return _expr(operator.sub, other, self)
    def __mul__(self, other): return _expr(operator.mul, self, other)
    def __rmul__(self, other): return _expr(operator.mul, other, self)
    def __neg__(self): return 0 - self
    def __floordiv__(self, other): return _expr(operator.floordiv, self, other)
    def __rfloordiv__(self, other): return _expr(operator.floordiv, other, self)
    def __mod__(self, other): return _expr(operator.mod, self, other)
    def __rmod__(self, other): return _expr(operator.mod, other, self)
    def __lt__(self, other): return _Comparison(self, "<", other)
    def __le__(self, other): return _Comparison(self, "<=", other)
    def __gt__(self, other): return _Comparison(self, ">", other)
    def __ge__(self, other): return _Comparison(self, ">=", other)
    def __eq__(self, other): return _Comparison(self, "==", other)
    def __ne__(self, other): return _Comparison(self, "!=", other)


def minimum(x, y):
    return _expr(min, x, y)


def maximum(x, y):
    return _expr(max, x, y)


def _interval(x, env):
    op, a, b = x._op, x._a, x._b
    if op is None:
        return a, b
    lo, hi = bounds(a, env)
    low, high = bounds(b, env)
    if op is operator.add or op in (min, max):
        return op(lo, low), op(hi, high)
    if op is operator.sub:
        return (0, 0) if _key(a) == _key(b) else (lo - high, hi - low)
    if op is operator.mul:
        corners = lo * low, lo * high, hi * low, hi * high
        return min(corners), max(corners)
    if low <= 0:
        raise PlanError("shape division and modulo need a strictly positive divisor")
    if op is operator.mod:
        if low == high and lo // low == hi // low:
            return lo % low, hi % low
        return 0, min(hi, high - 1) if lo >= 0 else high - 1
    return min(lo // low, lo // high), max(hi // low, hi // high)


def bounds(x, env=None):
    if type(x) is int:
        return x, x
    if not isinstance(x, DynInt):
        raise PlanError("expected an integer or DynInt")
    if env is None:
        env = _ranges.get()
    lo, hi = _interval(x, env)
    if x._key in env:
        lower, upper = env[x._key]
        lo, hi = max(lo, lower), min(hi, upper)
        if lo > hi:
            raise _Impossible("inconsistent shape constraints")
    return lo, hi


def bounded(value, *, upper, lower=0):
    if type(lower) is not int or bounds(upper)[1] < lower:
        raise PlanError("invalid explicit size bounds")
    lo, hi = bounds(value)
    if lo > bounds(upper)[1] or hi < lower:
        raise PlanError("value is outside its declared bounds")
    if type(value) is int and type(upper) is int:
        return value
    return minimum(maximum(value, lower), upper)


def compatible(x, y):
    # Concrete shapes are checked again on replay, including non-injective views.
    a, b = bounds(x)
    c, d = bounds(y)
    return a <= d and c <= b


def join_dim(x, y, left, right):
    if _key(x) == _key(y):
        return x
    a, b = bounds(x, left)
    c, d = bounds(y, right)
    return DynInt(min(a, c), max(b, d))


class _Impossible(PlanError):
    pass


def _restrict(env, x, lower, upper):
    lo, hi = bounds(x, env)
    a, b = max(lo, lower), min(hi, upper)
    if a > b:
        raise _Impossible("empty interval")
    if (a, b) == (lo, hi):
        return
    env[x._key] = a, b
    op, u, v = x._op, x._a, x._b
    if op is None:
        return
    # Invert common shape expressions such as (M + tile - 1) // tile.
    p, q = bounds(u, env)
    r, s = bounds(v, env)
    if op is operator.add:
        _restrict(env, u, a - s, b - r)
        _restrict(env, v, a - q, b - p)
    elif op is operator.sub:
        _restrict(env, u, a + r, b + s)
        _restrict(env, v, p - b, q - a)
    elif op is operator.mul:
        if r == s and r > 0:
            _restrict(env, u, -(-a // r), b // r)
        if p == q and p > 0:
            _restrict(env, v, -(-a // p), b // p)
    elif op is operator.floordiv and r == s:
        _restrict(env, u, a * r, (b + 1) * r - 1)
    elif op is min:
        _restrict(env, u, a, b if r > b else q)
        _restrict(env, v, a, b if p > b else s)
    elif op is max:
        _restrict(env, u, a if s < a else p, b)
        _restrict(env, v, a if q < a else r, b)


def _assume(x, op, y):
    env = _ranges.get().copy()
    if op in (">", ">="):
        x, y, op = y, x, "<" if op == ">" else "<="
    try:
        a, b = bounds(x, env)
        c, d = bounds(y, env)
        if _key(x) == _key(y):
            return env if op in ("==", "<=") else None
        excluded = (operator.ne, frozenset((_key(x), _key(y))))
        if op == "!=":
            if bounds(x - y, env) == (0, 0):
                return None
            env[excluded] = (1, 1)
            if c == d:
                _restrict(env, x, a + (a == c), b - (b == c))
            if a == b:
                _restrict(env, y, c + (c == a), d - (d == a))
        else:
            if op == "==" and excluded in env:
                return None
            # Retain the relationship for shapes like history - M inside history > M.
            low = 0 if op == "==" else a - d
            high = -int(op == "<")
            _restrict(env, x - y, low, high)
            _restrict(env, y - x, -high, -low)
    except _Impossible:
        return None
    return env


_NEGATE = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


@dataclass(frozen=True, slots=True)
class _Comparison:
    x: object
    op: str
    y: object

    def split(self):
        return _assume(self.x, self.op, self.y), _assume(self.x, _NEGATE[self.op], self.y)

    def __bool__(self):
        yes, no = self.split()
        if yes is not None and no is not None:
            raise _UnknownFlag("use snow.dynamic, snow.conf or snow.when for a dynamic comparison")
        return yes is not None


@dataclass(frozen=True, slots=True)
class _Paths:
    yes: dict | None
    no: dict | None


def split(test):
    if isinstance(test, DynInt):
        test = test != 0
    if isinstance(test, _Comparison):
        return test.split()
    if isinstance(test, _Paths):
        return test.yes, test.no
    if type(test) in (bool, int) or isinstance(test, Flag):
        return _ranges.get(), _ranges.get()
    raise PlanError("expected a host boolean condition")


def _union(left, right):
    if left is None or right is None:
        return right if left is None else left
    return {k: (min(left[k][0], right[k][0]), max(left[k][1], right[k][1]))
            for k in left.keys() & right.keys()}


def logical(op, first, rest=None):
    state = _active.get()
    if state is None or not state.tracing or not state.symbolic:
        if op == "not":
            return not first
        if op == "and":
            return first and rest()
        return first or rest()
    if type(first) is int:
        first = bool(first)
    if type(first) is bool:
        if op == "not":
            return not first
        if first != (op == "and"):
            return first
    yes, no = split(first)
    if op == "not":
        return _Paths(no, yes)
    env = yes if op == "and" else no
    if env is None:
        return _Paths(yes, no)
    token = _ranges.set(env)
    try:
        right_yes, right_no = split(rest())
    finally:
        _ranges.reset(token)
    if op == "and":
        return _Paths(right_yes, _union(no, right_no))
    return _Paths(_union(yes, right_yes), right_no)


def chained(left, ops, *values):
    right = values[0]()
    predicate = getattr(operator, ops[0])(left, right)
    if len(ops) == 1:
        return predicate
    return logical("and", predicate, lambda: chained(right, ops[1:], *values[1:]))
