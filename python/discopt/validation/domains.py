"""Points outside a function's domain that an evaluator does not report.

A model is defined at a point only where every function in it is. The feasibility
check relied on the evaluator returning NaN there, and two things hide that NaN:

* an enclosing ``maximum``, ``minimum``, ``sign`` or ``** 0``. ``max(acos(x), 0.3)``
  is 0.3 at ``x = -3``, so the row ``max(acos(x), 0.3) <= 100`` held there and
  ``min x`` over ``[-3, 3]`` certified -3 where the optimum is -1;
* ``xlogx`` / ``centropy``, whose evaluator continues them linearly below 0 to keep
  the slope at 0 finite, so ``xlogx(x) >= 0`` held at ``x = -1``.

:func:`domain_guards` lists the arguments to check for exactly those cases. Where
every enclosing node passes a NaN through, the evaluator already refuses the point
and there is nothing to add, so an ordinary model has no guards and pays one walk.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numpy as np

from discopt._relax.function_domains import CLOSED_DOMAINS

#: Functions whose value at a NaN argument is NaN. Any other function is treated as
#: hiding it, which can only add a check.
_PASSES_NAN = frozenset(
    {"abs", "exp", "sin", "cos", "tan", "sinh", "cosh", "tanh", "atan", "asinh", "log1p"}
    | {"log", "log2", "log10", "sqrt", "asin", "acos", "acosh", "atanh"}
)

#: Functions the evaluator continues past the edge of their domain.
_CONTINUED = frozenset({"entropy", "centropy"})


#: How far outside a domain the box may reach and still count as inside it. Far below
#: the feasibility tolerance :class:`DomainCheck` judges the final point by.
_BOX_SLACK = 1e-12


class DomainGuard(NamedTuple):
    """``lo <= expr <= hi`` elementwise; a NaN ``expr`` fails."""

    expr: Any
    lo: float
    hi: float
    what: str
    root: int


def _children(node: Any) -> list:
    from discopt._relax.poles import _children as children
    from discopt.modeling.core import CustomCall

    if isinstance(node, CustomCall):
        return list(getattr(node, "args", ()))
    return children(node)


def _const(node: Any) -> Optional[np.ndarray]:
    from discopt.modeling.core import Constant, Parameter

    if isinstance(node, (Constant, Parameter)):
        return np.asarray(node.value, dtype=np.float64)
    return None


def _passes_nan(node: Any) -> bool:
    """Whether ``node`` is certainly NaN when one of its operands is."""
    from discopt.modeling.core import (
        BinaryOp,
        FunctionCall,
        IndexExpression,
        SumExpression,
        SumOverExpression,
        UnaryOp,
    )

    if isinstance(node, BinaryOp):
        if node.op == "**":
            p = _const(node.right)
            return p is not None and bool(np.all(p != 0.0))
        if node.op == "*":
            # The compiler may fold a multiplication by a literal 0 away.
            sides = (_const(node.left), _const(node.right))
            return all(c is None or bool(np.all(c != 0.0)) for c in sides)
        return node.op in ("+", "-", "/")
    if isinstance(node, FunctionCall):
        return node.func_name in _PASSES_NAN
    return isinstance(node, (UnaryOp, IndexExpression, SumExpression, SumOverExpression))


def _domains(node: Any) -> list[tuple[Any, float, float, str]]:
    """``(argument, lo, hi, description)`` for each argument ``node`` restricts."""
    from discopt.modeling.core import BinaryOp, FunctionCall

    if isinstance(node, FunctionCall):
        doms = CLOSED_DOMAINS.get(node.func_name, ())
        return [(a, lo, hi, node.func_name) for a, (lo, hi) in zip(node.args, doms)]
    if isinstance(node, BinaryOp) and node.op == "**":
        p = _const(node.right)
        if p is None:
            # Whether a negative base is allowed depends on the exponent's value at
            # the point: check the power itself, which is NaN where it is undefined.
            return [(node, -np.inf, np.inf, "power")]
        if p.ndim == 0 and float(p) != np.round(float(p)):
            return [(node.left, 0.0, np.inf, "power")]
        if p.ndim and np.any(p != np.round(p)):
            return [(node, -np.inf, np.inf, "power")]
    return []


def _suspects(root: Any, seen: set) -> list:
    """The outermost nodes under ``root`` that can need a guard, found cheaply.

    Everything above them passes a NaN through and carries no subscript, so
    :func:`domain_guards` need only walk from here. Ordinary rows have none: this
    runs once per model on every row, so it does the least it can per node. ``seen``
    is shared between roots, so a node shared by several is reported for the first.
    """
    from discopt.modeling.core import BinaryOp, Constant, FunctionCall, IndexExpression, Variable

    found: list = []
    stack = [root]
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind is Variable or kind is Constant:
            continue
        if kind is IndexExpression:
            if type(node.base) is not Variable:
                found.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        if kind is BinaryOp and node.op in ("+", "-", "/"):
            stack.append(node.left)
            stack.append(node.right)
        elif kind is FunctionCall and node.func_name in _PASSES_NAN:
            stack.extend(node.args)
        elif _passes_nan(node) and getattr(node, "func_name", None) not in _CONTINUED:
            stack.extend(_children(node))
        else:
            seen.discard(id(node))
            found.append(node)
    return found


def domain_guards(roots: list, *, by_root: bool = False) -> list[DomainGuard]:
    """The guards for ``roots``, each tagged with the index of its root.

    A guard in a subexpression several roots share is listed for the first one only,
    unless ``by_root``, which the disjuncts of a disjunction need.
    """
    from discopt.modeling.core import IndexExpression, Variable

    out: list[DomainGuard] = []
    plain: set = set()
    for k, root in enumerate(roots):
        # ``index`` carries the subscripts between here and an enclosing
        # ``f(X)[i]``: only the selected element of ``X`` is part of the model.
        seen: set = set()
        stack: list = [(node, False, ()) for node in _suspects(root, set() if by_root else plain)]
        while stack:
            node, hidden, index = stack.pop()
            key = (id(node), hidden, tuple(map(id, index)))
            if key in seen or isinstance(node, Variable):
                continue
            seen.add(key)
            shape = getattr(node, "_shape", None)

            def pick(arg: Any, shape: Any = shape, index: tuple = index) -> Optional[tuple]:
                """The subscripts that apply to ``arg``, or ``None`` when unknown."""
                a = np.shape(value) if (value := _const(arg)) is not None else None
                if a is None:
                    a = getattr(arg, "_shape", None)
                if not index or a == ():
                    return ()
                return index if isinstance(shape, tuple) and a == shape else None

            continued = getattr(node, "func_name", None) in _CONTINUED
            if hidden or continued:
                for arg, lo, hi, what in _domains(node):
                    if _const(arg) is not None:
                        continue
                    sub = index if arg is node else pick(arg)
                    for i in reversed(sub or ()):
                        arg = IndexExpression(arg, i)
                    out.append(DomainGuard(arg, lo, hi, what, k))
            below = hidden or not _passes_nan(node)
            if isinstance(node, IndexExpression):
                stack.append((node.base, below, (node.index, *index)))
                continue
            for child in _children(node):
                stack.append((child, below, pick(child) or ()))
    return out


def domain_roots(model: Any, constraints: Any) -> list:
    """The bodies of the plain rows in ``constraints``, and ``model``'s objective.

    A pending builder row (``add_linear_constraints``) is linear, so it has no
    domain, and reading its ``body`` would build the expression it exists to avoid.
    """
    from discopt.modeling.core import Constraint, builder_row_of

    roots = [c.body for c in constraints if type(c) is Constraint and builder_row_of(c) is None]
    if getattr(model, "_objective", None) is not None:
        roots.append(model._objective.expression)
    return roots


def hidden_domain_rows(model: Any) -> list:
    """The guards of ``model``'s plain rows and objective that its box does not
    already imply, as constraints.

    ``xlogx(x)`` with ``x >= 0`` declared is the ordinary case and gets no row, so
    such a model is solved exactly as written, dual layout included.

    Each holds wherever the model is defined, so adding them changes no solution.
    A disjunct's rows are left out: its domains bind only where it is selected.
    """
    guards = domain_guards(domain_roots(model, model._constraints))
    if not guards:
        return []
    from discopt._relax.convexity.interval_eval import evaluate_interval

    rows = []
    for g in guards:
        if not (np.isfinite(g.lo) or np.isfinite(g.hi)):
            continue
        box = evaluate_interval(g.expr, model)
        # The slack covers the enclosure's outward rounding of a sum at its bound.
        if np.isfinite(g.lo) and not np.all(np.asarray(box.lo) >= g.lo - _BOX_SLACK):
            rows.append(g.expr >= g.lo)
        if np.isfinite(g.hi) and not np.all(np.asarray(box.hi) <= g.hi + _BOX_SLACK):
            rows.append(g.expr <= g.hi)
    return rows


class DomainCheck:
    """The guards of a model's rows and objective, compiled for evaluation.

    Built with the evaluator it accompanies, so an in-place rewrite of an expression
    during a solve cannot change what is judged.
    """

    def __init__(self, model: Any, roots: list, *, by_root: bool = False) -> None:
        self.guards = domain_guards(roots, by_root=by_root)
        self._evaluator: Any = None
        if not self.guards:
            return
        from discopt._tape_nlp_evaluator import make_evaluator
        from discopt.modeling.core import Constant, Constraint, Model

        sub = Model("domain_guards")
        sub._variables = list(model._variables)
        sub._parameters = list(model._parameters)
        sub._constraints = [Constraint(g.expr, ">=", 0.0) for g in self.guards]
        sub.minimize(Constant(0.0))
        self._evaluator = make_evaluator(sub)
        entries = self._evaluator.constraint_row_map()
        if len(entries) != len(self.guards):
            raise RuntimeError("domain-guard row map does not follow its guards")
        self._spans = [(start, stop) for start, stop, _con in entries]

    def violated(self, x_flat: np.ndarray, tol: float) -> list[DomainGuard]:
        """The guards that fail at ``x_flat`` by more than ``tol``.

        ``tol`` is the tolerance of an ordinary row: an argument a solver leaves
        ``1e-17`` below 0 is on the boundary, not outside the domain.
        """
        if self._evaluator is None:
            return []
        g = np.asarray(self._evaluator.evaluate_constraints(x_flat), dtype=np.float64)
        bad = []
        for guard, (start, stop) in zip(self.guards, self._spans):
            v = g[start:stop]
            if not np.all((v >= guard.lo - tol) & (v <= guard.hi + tol)):
                bad.append(guard)
        return bad


def domain_check(model: Any, evaluator: Any) -> DomainCheck:
    """The :class:`DomainCheck` for ``evaluator``'s rows and ``model``'s objective.

    Kept on the evaluator, so it lives and dies with the rows it was built from.
    ``Model.solve`` calls this when it snapshots the declared evaluator.
    """
    cached = getattr(evaluator, "_domain_check", None)
    if cached is not None:
        return cached  # type: ignore[no-any-return]
    rows = [con for _start, _stop, con in evaluator.constraint_row_map()]
    check = DomainCheck(model, domain_roots(model, rows))
    evaluator._domain_check = check
    return check
