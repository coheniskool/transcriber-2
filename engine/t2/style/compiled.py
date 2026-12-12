"""S4b: rule expressions as nested closures, for counting millions of opportunities.

Same meaning as `rules.evaluate` (a test holds them equal on every published example), but the syntax tree
is walked once per expression instead of once per opportunity. Only the node types `rules.check_expression`
accepts are built; anything else raises.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

from t2.style.rules import FUNCTIONS, RuleError

Fn = Callable[[Mapping[str, Any]], Any]

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def compile_expr(expr: str, params: Mapping[str, Any] | None = None) -> Fn:
    """A function of a context dict; `params` are bound as constants. A missing name raises KeyError."""
    return _build(ast.parse(expr, mode="eval").body, dict(params or {}))


def _build(node: ast.AST, params: dict[str, Any]) -> Fn:
    if isinstance(node, ast.Constant):
        value = node.value
        return lambda c: value
    if isinstance(node, ast.Name):
        name = node.id
        if name in params:
            bound = params[name]
            return lambda c: bound
        return operator.itemgetter(name)
    if isinstance(node, ast.Tuple):
        items = [_build(e, params) for e in node.elts]
        return lambda c: tuple(f(c) for f in items)
    if isinstance(node, ast.BoolOp):
        parts = [_build(v, params) for v in node.values]
        join = all if isinstance(node.op, ast.And) else any
        return lambda c: join(f(c) for f in parts)
    if isinstance(node, ast.UnaryOp):
        inner = _build(node.operand, params)
        if isinstance(node.op, ast.Not):
            return lambda c: not inner(c)
        return lambda c: -inner(c)
    if isinstance(node, ast.BinOp):
        op = _BINOPS[type(node.op)]
        a, b = _build(node.left, params), _build(node.right, params)
        return lambda c: op(a(c), b(c))
    if isinstance(node, ast.Compare):
        first = _build(node.left, params)
        chain = [
            (_CMPOPS[type(o)], _build(x, params))
            for o, x in zip(node.ops, node.comparators, strict=True)
        ]
        if len(chain) == 1:
            op, right = chain[0]
            return lambda c: op(first(c), right(c))

        def compare(c):
            left = first(c)
            for op, right_of in chain:
                right = right_of(c)
                if not op(left, right):
                    return False
                left = right
            return True

        return compare
    if isinstance(node, ast.IfExp):
        test, yes, no = (_build(x, params) for x in (node.test, node.body, node.orelse))
        return lambda c: yes(c) if test(c) else no(c)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return _call(node.func.id, [_build(a, params) for a in node.args])
    raise RuleError([f"cannot build {ast.dump(node)}"])


def _call(name: str, args: list[Fn]) -> Fn:
    if name in ("has", "prev_has"):
        where, (x,) = "lanes" if name == "has" else "prev_lanes", args
        return lambda c: x(c) in c[where]
    if name == "count":
        return lambda c: sum(x(c) in c["lanes"] for x in args)
    fn = FUNCTIONS[name]
    return lambda c: fn(*(a(c) for a in args))
