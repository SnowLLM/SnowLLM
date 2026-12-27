# SPDX-License-Identifier: Apache-2.0
import __future__
import ast
import inspect
import sys
import textwrap
from functools import update_wrapper
from types import CellType, CodeType, FunctionType

from .dim import chained, logical
from ._core import PlanError
from .control import _constant, _dynamic, dynamic, static


def _args(args):
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    return names | {a.arg for a in (args.vararg, args.kwarg) if a}


def _names(node, context=ast.Load):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, context)}


def _flow(node):
    # Names read before assignment, possibly written, and definitely assigned.
    if isinstance(node, list):
        reads, writes, bound = set(), set(), set()
        for stmt in node:
            use, store, define = _flow(stmt)
            reads |= use - bound
            writes |= store
            bound |= define
        return reads, writes, bound
    if isinstance(node, ast.If):
        left, lw, lb = _flow(node.body)
        right, rw, rb = _flow(node.orelse)
        return _names(node.test) | left | right, lw | rw, lb & rb
    if isinstance(node, ast.For):
        target = _names(node.target, ast.Store)
        reads, writes, _ = _flow(node.body)
        other, extra, _ = _flow(node.orelse)
        return _names(node.iter) | (reads - target) | other, target | writes | extra, set()
    if isinstance(node, ast.FunctionDef):
        reads = _flow(node.body)[0] - _args(node.args)
        return reads | _names(node.args), {node.name}, {node.name}
    reads, stores = _names(node), set()
    if isinstance(node, ast.AnnAssign) and node.value is None:
        return reads, {node.target.id} if isinstance(node.target, ast.Name) else set(), set()
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            stores |= _names(target, ast.Store)
        if isinstance(node, ast.AugAssign):
            reads |= stores
    return reads, stores, stores


def _returns(body):
    for s in body:
        if isinstance(s, ast.Return):
            return True
        if isinstance(s, (ast.If, ast.For)) and (_returns(s.body) or _returns(s.orelse)):
            return True
    return False


def _terminal(body):
    if not body:
        return False
    last = body[-1]
    return isinstance(last, ast.Return) or (
        isinstance(last, ast.If) and _terminal(last.body) and _terminal(last.orelse))


def _parameters(names=(), *, capture=False):
    defaults = [ast.Name(n, ast.Load()) for n in names] if capture else []
    return ast.arguments(posonlyargs=[], args=[ast.arg(arg=n) for n in names], kwonlyargs=[],
                         kw_defaults=[], defaults=defaults, vararg=None, kwarg=None)


def _function(name, params, body, location):
    extra = {"type_params": []} if sys.version_info >= (3, 12) else {}
    node = ast.FunctionDef(name=name, args=params, body=body, decorator_list=[],
                           returns=None, type_comment=None, **extra)
    return ast.copy_location(node, location)


def _owner_scope(name, root):
    extra = {"type_params": []} if sys.version_info >= (3, 12) else {}
    node = ast.ClassDef(name=name, bases=[], keywords=[], body=[root], decorator_list=[], **extra)
    return ast.copy_location(node, root)


def _result(names, context):
    values = [ast.Name(n, context()) for n in names]
    return values[0] if len(values) == 1 else ast.Tuple(values, context())


class _Lower(ast.NodeTransformer):
    def __init__(self, root, filename, bindings):
        self.filename = filename
        self.bindings = bindings
        self.taken = _names(root) | _names(root, ast.Store)
        self.taken.update(n.arg for n in ast.walk(root) if isinstance(n, ast.arg))
        self.taken.update(n.name for n in ast.walk(root) if isinstance(n, ast.FunctionDef))
        self.branch = self.fresh("_snow_branch")
        self.constant = self.fresh("_snow_static")
        self.logical = self.fresh("_snow_logical")
        self.chained = self.fresh("_snow_chained")
        self.captured = set()
        self.receiver = None

    def fresh(self, base):
        name = base
        i = 0
        while name in self.taken:
            i += 1
            name = f"{base}_{i}"
        self.taken.add(name)
        return name

    def site(self, node):
        return f"{self.filename}:{node.lineno}:{node.col_offset + 1}"

    def fail(self, node, reason):
        raise PlanError(f"{self.site(node)}: {reason}")

    def marker(self, node):
        if not isinstance(node, ast.Call):
            return None
        fn = node.func
        if isinstance(fn, ast.Name):
            value = self.bindings.get(fn.id)
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            module = self.bindings.get(fn.value.id)
            if module is not sys.modules[__package__]:
                return None
            value = vars(module).get(fn.attr)
        else:
            return None
        if value is dynamic or value is static:
            if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
                self.fail(node, f"snow.{value.__name__} expects one positional argument")
            return value
        return None

    def visit_Call(self, node):
        marker = self.marker(node)
        if marker is dynamic:
            self.fail(node, "use snow.dynamic(...) as the whole if or conditional expression test")
        if marker is static:
            args = [self.visit(node.args[0]), ast.Constant(self.site(node))]
            return ast.copy_location(ast.Call(ast.Name(self.constant, ast.Load()), args, []), node)
        return self.generic_visit(node)

    def captures(self, names=()):
        # Zero-argument super() consults the first argument of its own frame.
        args = sorted(names)
        if self.receiver:
            args = [self.receiver, *(n for n in args if n != self.receiver)]
        return _parameters(args, capture=True)

    def predicate(self, expr):
        # Preserve short circuiting and evaluate each comparison operand only once.
        if isinstance(expr, ast.BoolOp):
            op = "and" if isinstance(expr.op, ast.And) else "or"
            value = self.predicate(expr.values[-1])
            for item in reversed(expr.values[:-1]):
                args = [ast.Constant(op), self.predicate(item), ast.Lambda(self.captures(), value)]
                value = ast.Call(ast.Name(self.logical, ast.Load()), args, [])
            return value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            args = [ast.Constant("not"), self.predicate(expr.operand)]
            return ast.Call(ast.Name(self.logical, ast.Load()), args, [])
        if (isinstance(expr, ast.Compare) and len(expr.ops) > 1
                and all(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))
                        for op in expr.ops)):
            names = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}
            args = [self.visit(expr.left), ast.Constant(tuple(names[type(op)] for op in expr.ops))]
            args.extend(ast.Lambda(self.captures(), self.visit(x)) for x in expr.comparators)
            return ast.Call(ast.Name(self.chained, ast.Load()), args, [])
        return self.visit(expr)

    def choose(self, test, yes, no):
        for child in ast.walk(test.args[0]):
            if self.marker(child) is static:
                self.fail(child, "evaluate snow.static before snow.dynamic to avoid short-circuiting")
            if isinstance(child, ast.NamedExpr):
                self.fail(child, "assign the value before snow.dynamic")
        expr = self.predicate(test.args[0])
        args = [ast.Lambda(self.captures(), expr), yes, no, ast.Constant(self.site(test))]
        return ast.copy_location(ast.Call(ast.Name(self.branch, ast.Load()), args, []), test)

    def visit_IfExp(self, node):
        if self.marker(node.test) is not dynamic:
            return self.generic_visit(node)
        for child in ast.walk(node):
            if isinstance(child, (ast.NamedExpr, ast.Yield, ast.YieldFrom)):
                self.fail(child, "snow.dynamic expressions cannot assign or yield")
        yes = ast.Lambda(self.captures(), self.visit(node.body))
        no = ast.Lambda(self.captures(), self.visit(node.orelse))
        return self.choose(node.test, yes, no)

    def visit_FunctionDef(self, node):
        outer = self.captured, self.receiver, self.bindings
        params = node.args.posonlyargs + node.args.args
        self.receiver = params[0].arg if params and "super" in _names(node) else None
        self.bindings = self.bindings.copy()
        for name in _args(node.args) | _flow(node.body)[1]:
            self.bindings.pop(name, None)
        for stmt in node.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name == __package__:
                        self.bindings[alias.asname or alias.name] = sys.modules[__package__]
            elif isinstance(stmt, ast.ImportFrom) and stmt.module == __package__:
                for alias in stmt.names:
                    self.bindings[alias.asname or alias.name] = vars(sys.modules[__package__]).get(alias.name)
        self.captured = set()
        for child in ast.walk(node):
            if child is not node and isinstance(child, (ast.FunctionDef, ast.Lambda)):
                self.captured |= _names(child) - _args(child.args) - _names(child, ast.Store)
        node.body = self.block(node.body, _args(node.args), set(), tail=True)
        self.captured, self.receiver, self.bindings = outer
        return node

    def block(self, body, defined, live, *, tail=False):
        # A terminal early return can move its continuation into the opposite arm.
        for i, stmt in enumerate(body):
            if not isinstance(stmt, ast.If) or self.marker(stmt.test) is not dynamic:
                continue
            a, b = _terminal(stmt.body), _terminal(stmt.orelse)
            if a != b and (tail or _terminal(body[i + 1:])):
                other = stmt.orelse if a else stmt.body
                other.extend(body[i + 1:])
                if not _terminal(other):
                    other.append(ast.copy_location(ast.Return(None), stmt))
                body = body[:i + 1]
                break

        after = []
        for stmt in reversed(body):
            after.append(live | self.captured)
            reads, _, bound = _flow(stmt)
            live = reads | (live - bound)

        result = []
        for i, stmt in enumerate(body):
            following = after.pop()
            reads, writes, bound = _flow(stmt)
            if isinstance(stmt, ast.If):
                if self.marker(stmt.test) is dynamic:
                    result.extend(self.lower_if(stmt, defined, writes & following))
                else:
                    end = tail and i == len(body) - 1
                    stmt.test = self.visit(stmt.test)
                    stmt.body = self.block(stmt.body, defined, following, tail=end)
                    stmt.orelse = self.block(stmt.orelse, defined, following, tail=end)
                    result.append(stmt)
            elif isinstance(stmt, ast.For):
                stmt.iter = self.visit(stmt.iter)
                loop = defined | _names(stmt.target, ast.Store)
                stmt.body = self.block(stmt.body, loop, following | reads)
                stmt.orelse = self.block(stmt.orelse, defined, following)
                result.append(stmt)
            else:
                result.append(self.visit(stmt))
            defined = defined | bound
        return result

    def lower_if(self, node, defined, outputs):
        terminal = _terminal(node.body) and _terminal(node.orelse)
        if not terminal and (_returns(node.body) or _returns(node.orelse)):
            self.fail(node, "a return crossing snow.dynamic requires two terminal paths")
        outputs = [] if terminal else sorted(outputs)
        helpers = []
        for label, body in (("yes", node.body), ("no", node.orelse)):
            for stmt in body:
                for child in ast.walk(stmt):
                    if isinstance(child, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom,
                                          ast.Nonlocal, ast.Global, ast.Delete, ast.NamedExpr,
                                          ast.Try, ast.With, ast.While, ast.Match, ast.ClassDef)):
                        self.fail(child, f"{type(child).__name__} is unsupported inside snow.dynamic")
                    if isinstance(child, (ast.Attribute, ast.Subscript)) and isinstance(child.ctx, ast.Store):
                        self.fail(child, "snow.dynamic supports local assignment, move writes into an operator")
            reads, writes, bound = _flow(body)
            inputs = (set(outputs) - bound) | (writes & reads)
            missing = inputs - defined
            if missing:
                self.fail(node, f"initialize {', '.join(sorted(missing))} before snow.dynamic or in both arms")
            params = self.captures(writes & inputs)
            code = self.block(body, defined, set(outputs), tail=terminal)
            if outputs:
                code.append(ast.copy_location(ast.Return(_result(outputs, ast.Load)), node))
            name = self.fresh(f"_snow_{label}_{node.lineno}")
            helpers.append(_function(name, params, code or [ast.Pass()], node))
        value = self.choose(node.test, *(ast.Name(h.name, ast.Load()) for h in helpers))
        if terminal:
            stmt = ast.Return(value)
        elif outputs:
            stmt = ast.Assign([_result(outputs, ast.Store)], value)
        else:
            stmt = ast.Expr(value)
        return [*helpers, ast.copy_location(stmt, node)]


def _mentions_marker(code, bindings, has_snow=False):
    names = code.co_names + code.co_freevars
    has_snow = has_snow or __package__ in names
    for name in names:
        value = bindings.get(name)
        if value is dynamic or value is static:
            return True
        has_snow |= value is sys.modules[__package__]
    if has_snow and any(name in ("dynamic", "static", "dyn_if", "constexpr") for name in names):
        return True
    return any(_mentions_marker(c, bindings, has_snow) for c in code.co_consts if isinstance(c, CodeType))


def _child_code(code, name):
    return next(c for c in code.co_consts if isinstance(c, CodeType) and c.co_name == name)


def rewrite(fn):
    if isinstance(fn, type):
        methods = {}
        for name, member in vars(fn).items():
            if isinstance(member, (FunctionType, staticmethod, classmethod)):
                methods[name] = rewrite(member)
        for name, method in methods.items():
            if method is not vars(fn)[name]:
                setattr(fn, name, method)
        return fn
    if isinstance(fn, (staticmethod, classmethod)):
        method = rewrite(fn.__func__)
        return fn if method is fn.__func__ else type(fn)(method)
    if not isinstance(fn, FunctionType):
        raise PlanError("@snow.rewrite expects a Python function, method or class")
    if hasattr(fn, "__snow_lowered__"):
        return fn
    code = fn.__code__
    cells = dict(zip(code.co_freevars, fn.__closure__ or (), strict=True))
    bindings = fn.__globals__.copy()
    for name, cell in cells.items():
        try:
            bindings[name] = cell.cell_contents
        except ValueError:
            bindings.pop(name, None)
    if not _mentions_marker(code, bindings):
        return fn
    filename = code.co_filename
    try:
        lines, start = inspect.getsourcelines(code)
        indented = lines[0][0].isspace()
        tree = ast.parse(("if True:\n" if indented else "") + "".join(lines), filename)
    except (OSError, TypeError, SyntaxError) as exc:
        raise PlanError(f"{fn.__qualname__} needs Python source for AST rewriting, "
                        "use snow.conf or snow.when when source is unavailable") from exc
    nodes = tree.body[0].body if indented else tree.body
    if len(nodes) != 1 or not isinstance(nodes[0], ast.FunctionDef) or nodes[0].name != code.co_name:
        raise PlanError("snow.rewrite needs a regular def")
    root = ast.increment_lineno(nodes[0], start - 1 - int(indented))
    root.decorator_list = []
    lower = _Lower(root, filename, bindings)
    lower.visit(root)
    cells[lower.branch] = CellType(_dynamic)
    cells[lower.constant] = CellType(_constant)
    cells[lower.logical] = CellType(logical)
    cells[lower.chained] = CellType(chained)
    # Compile the lexical scope without executing decorators, defaults or annotations again.
    owner = fn.__qualname__.rpartition(".")[0].rpartition(".")[2]
    scope = _owner_scope(owner, root) if owner.isidentifier() else root
    factory = _function(lower.fresh("_snow_scope"), _parameters(cells), [scope], root)
    tree.body = [factory]
    flags = code.co_flags & __future__.annotations.compiler_flag
    compiled = compile(ast.fix_missing_locations(tree), filename, "exec", flags, dont_inherit=True)
    parent = _child_code(compiled, factory.name)
    if scope is not root:
        parent = _child_code(parent, owner)
    body = _child_code(parent, root.name)
    closure = tuple(cells[name] for name in body.co_freevars)
    result = FunctionType(body, fn.__globals__, fn.__name__, fn.__defaults__, closure)
    result.__kwdefaults__ = fn.__kwdefaults__
    update_wrapper(result, fn)
    result.__snow_lowered__ = ast.unparse(root)
    return result


def lowered_source(fn):
    source = getattr(fn, "__snow_lowered__", None)
    return source if source is not None else textwrap.dedent(inspect.getsource(fn))
