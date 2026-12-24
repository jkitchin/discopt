"""Collect ``affine * log(affine)`` terms by their log argument (#2893).

Gibbs-energy objectives (MINLPLib ``ex6_2_*``) are sums of ``x*log(x/(a*x + y))`` over a
few recurring mixtures. Relaxed term by term each quotient is a bilinear of the ratio,
or a ``centropy`` atom, which the native kernel bounds by its interval only: on ex6_2_14
the kernel called a point tight whose lifted objective was -2.92 where the model's is
above -0.70, and declined after 14,935 nodes.

Splitting ``log(a/b)`` into ``log(a) - log(b)`` and adding up the multipliers of each
distinct log gives the same function as ``sum_k M_k(x) * log(A_k(x))`` with ``M_k`` and
``A_k`` affine. Where ``M_k`` is a multiple of ``A_k`` the term is one univariate atom
``t*log(t)`` of an affine ``t``, which has an exact envelope; otherwise the multiple that
leaves the fewest columns in ``M_k`` is split off and the rest stays a product.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    Model,
    SumOverExpression,
    UnaryOp,
)

#: Round-off of one multiplier subtraction, relative to its operands: a column whose
#: multiplier cancels to within a few of these is gone from the product.
_SAME = 1e-15


class _Affine:
    """``const + sum(coef * column)`` keyed by flat column index."""

    __slots__ = ("coef", "const")

    def __init__(self, coef: dict[int, float], const: float):
        self.coef = coef
        self.const = const

    def add(self, other: "_Affine", s: float = 1.0) -> "_Affine":
        coef = dict(self.coef)
        for j, c in other.coef.items():
            coef[j] = coef.get(j, 0.0) + s * c
        return _Affine(coef, self.const + s * other.const)

    def scale(self, s: float) -> "_Affine":
        return _Affine({j: s * c for j, c in self.coef.items()}, s * self.const)


def _scalar(e: Expression) -> float | None:
    if isinstance(e, Constant) and e.value.ndim == 0 and math.isfinite(float(e.value)):
        return float(e.value)
    return None


class _Collector:
    def __init__(self, model: Model, tick: Callable[[], None]):
        from .factorable_reform import _BoundMemo

        self.model = model
        self.tick = tick
        self.leaf: dict[int, Expression] = {}
        self.memo = _BoundMemo()
        self.args: dict[tuple, _Affine] = {}
        self.mult: dict[tuple, _Affine] = {}
        self.free = _Affine({}, 0.0)
        self.split_ratio = False

    # -- parsing ---------------------------------------------------------------
    def affine(self, e: Expression) -> _Affine | None:
        from .term_classifier import _get_flat_index

        self.tick()
        c = _scalar(e)
        if c is not None:
            return _Affine({}, c)
        j = _get_flat_index(e, self.model)
        if j is not None:
            self.leaf.setdefault(j, e)
            return _Affine({j: 1.0}, 0.0)
        if isinstance(e, UnaryOp) and e.op == "neg":
            a = self.affine(e.operand)
            return None if a is None else a.scale(-1.0)
        if isinstance(e, SumOverExpression):
            out = _Affine({}, 0.0)
            for t in e.terms:
                a = self.affine(t)
                if a is None:
                    return None
                out = out.add(a)
            return out
        if not isinstance(e, BinaryOp) or e.op not in ("+", "-", "*", "/"):
            return None
        a = self.affine(e.left)
        b = None if a is None else self.affine(e.right)
        if a is None or b is None:
            return None
        if e.op in ("+", "-"):
            return a.add(b, 1.0 if e.op == "+" else -1.0)
        if e.op == "*" and not a.coef:
            return b.scale(a.const)
        if not b.coef and not (e.op == "/" and b.const == 0.0):
            return a.scale(b.const if e.op == "*" else 1.0 / b.const)
        return None

    def _positive(self, e: Expression) -> bool:
        from .factorable_reform import _bound_expression

        lo, hi = _bound_expression(e, self.model, self.memo)
        return lo > 0.0 and math.isfinite(hi)

    def log_parts(self, e: Expression, s: float, out: list) -> bool:
        """``s*log(e)`` as ``[(coefficient, positive affine argument), ...]``."""
        if isinstance(e, BinaryOp) and e.op in ("*", "/"):
            c = _scalar(e.left) if e.op == "*" else _scalar(e.right)
            if c is None:
                if not (
                    self._positive(e.left)
                    and self._positive(e.right)
                    and self.log_parts(e.left, s, out)
                    and self.log_parts(e.right, s if e.op == "*" else -s, out)
                ):
                    return False
                self.split_ratio = True
                return True
        a = self.affine(e)
        if a is None or not self._positive(e):
            return False
        out.append((s, a))
        return True

    def factor(self, e: Expression) -> tuple[_Affine, list] | None:
        """``e == affine + sum(c * log(A))``."""
        from .factorable_reform import _split_additive, _strip_neg

        free = _Affine({}, 0.0)
        logs: list = []
        for s, t in _split_additive(e):
            sg, t = _strip_neg(t)
            s *= sg
            while isinstance(t, BinaryOp) and t.op == "*" and _scalar(t.left) is not None:
                s *= _scalar(t.left)  # type: ignore[operator]
                t = t.right
            if isinstance(t, FunctionCall) and t.func_name == "log" and len(t.args) == 1:
                if not self.log_parts(t.args[0], s, logs):
                    return None
                continue
            a = self.affine(t)
            if a is None:
                return None
            free = free.add(a, s)
        return free, logs

    def term(self, s: float, e: Expression) -> bool:
        """Add ``s*e`` to the collection; ``False`` leaves it untouched."""
        from .factorable_reform import _flatten_product, _strip_neg

        mult = _Affine({}, 1.0)
        rest: tuple[_Affine, list] | None = None
        for f in _flatten_product(e):
            sg, f = _strip_neg(f)
            s *= sg
            if isinstance(f, FunctionCall) and f.func_name in ("entropy", "centropy"):
                x = self.affine(f.args[0])
                logs: list = []
                if x is None or rest is not None or not self.log_parts(f.args[0], 1.0, logs):
                    return False
                if f.func_name == "centropy":
                    if not self.log_parts(f.args[1], -1.0, logs):
                        return False
                    self.split_ratio = True
                rest = (_Affine({}, 0.0), logs)
                a = x
            else:
                a = self.affine(f)  # type: ignore[assignment]
                if a is None:
                    if rest is not None:
                        return False
                    rest = self.factor(f)
                    if rest is None:
                        return False
                    continue
            if mult.coef and a.coef:
                return False
            mult = a.scale(mult.const) if a.coef else mult.scale(a.const)
        free, logs = rest if rest is not None else (_Affine({}, 1.0), [])
        if free.coef and mult.coef:
            return False
        linear = mult.scale(free.const) if not free.coef else free.scale(mult.const)
        self.free = self.free.add(linear, s)
        for c, arg in logs:
            self._collect(mult.scale(s * c), arg)
        return True

    def _collect(self, mult: _Affine, arg: _Affine) -> None:
        arg = _Affine({j: c for j, c in arg.coef.items() if c != 0.0}, arg.const)
        if not arg.coef:
            self.free = self.free.add(mult, math.log(arg.const))
            return
        # log(k*A) = log(k) + log(A): scale the leading coefficient to 1.
        lead = min(arg.coef)
        k = abs(arg.coef[lead])
        if k != 1.0:
            arg = arg.scale(1.0 / k)
            self.free = self.free.add(mult, math.log(k))
        cols = tuple((j, float(f"{c:.14g}")) for j, c in sorted(arg.coef.items()))
        key = (cols, float(f"{arg.const:.14g}"))
        self.args.setdefault(key, arg)
        self.mult[key] = self.mult.get(key, _Affine({}, 0.0)).add(mult)

    # -- emission --------------------------------------------------------------
    def expr(self, a: _Affine) -> Expression:
        out: Expression | None = None
        for j, c in sorted(a.coef.items()):
            if c == 0.0:
                continue
            t: Expression = self.leaf[j]
            if c != 1.0:
                t = BinaryOp("*", Constant(c), t)
            out = t if out is None else BinaryOp("+", out, t)
        if out is None:
            return Constant(a.const)
        return out if a.const == 0.0 else BinaryOp("+", out, Constant(a.const))

    def emit(self) -> Expression:
        parts: list[Expression] = []
        for key, arg in self.args.items():
            m = self.mult[key]
            scale = max([abs(c) for c in m.coef.values()] + [abs(m.const)])
            best = (len([c for c in m.coef.values() if c != 0.0]) + (m.const != 0.0), 0.0, m)
            ratios = [m.coef.get(j, 0.0) / c for j, c in arg.coef.items()]
            if arg.const != 0.0:
                ratios.append(m.const / arg.const)
            for r in ratios:
                if r == 0.0:
                    continue
                q = m.add(arg, -r)
                tol = 8 * _SAME * (scale + abs(r) * max(abs(c) for c in arg.coef.values()))
                q = _Affine(
                    {j: c for j, c in q.coef.items() if abs(c) > tol},
                    q.const if abs(q.const) > tol else 0.0,
                )
                n = len(q.coef) + (q.const != 0.0)
                if n < best[0]:
                    best = (n, r, q)
            n, r, q = best
            t = self.expr(arg)
            if r != 0.0:
                parts.append(BinaryOp("*", Constant(r), FunctionCall("entropy", t)))
            if n:
                log = FunctionCall("log", t)
                live = {j: c for j, c in q.coef.items() if c != 0.0}
                for j, c in sorted(live.items()):
                    parts.append(BinaryOp("*", Constant(c), BinaryOp("*", self.leaf[j], log)))
                if q.const != 0.0:
                    parts.append(BinaryOp("*", Constant(q.const), log))
        if any(c != 0.0 for c in self.free.coef.values()) or self.free.const != 0.0:
            parts.append(self.expr(self.free))
        out = parts[0] if parts else Constant(0.0)
        for p in parts[1:]:
            out = BinaryOp("+", out, p)
        return out


def collect_log_terms(
    expr: Expression, model: Model, tick: Optional[Callable[[], None]] = None
) -> Expression:
    """*expr* with its ``affine * log(ratio of affines)`` terms collected by log argument.

    Returned unchanged unless a quotient inside a log was split: otherwise nothing is
    gained over the atoms the terms already have. Two arguments are one when they agree
    to 14 digits after scaling, the accuracy the objective is evaluated to. Every split
    argument is strictly positive on the model's box, so the identity
    ``log(a/b) == log(a) - log(b)`` holds at every point of it.
    """
    from .factorable_reform import _split_additive

    col = _Collector(model, tick or (lambda: None))
    kept: list[tuple[float, Expression]] = []
    for s, t in _split_additive(expr):
        before = (dict(col.args), dict(col.mult), col.free, col.split_ratio)
        if not col.term(s, t):
            col.args, col.mult, col.free, col.split_ratio = before
            kept.append((s, t))
    if not col.split_ratio:
        return expr
    out = col.emit()
    for s, t in kept:
        out = BinaryOp("+" if s > 0 else "-", out, t)
    return out
