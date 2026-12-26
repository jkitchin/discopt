"""Points outside a function's domain that an evaluator does not report.

A model is defined at a point only where every function in it is. The feasibility
check relied on the evaluator returning NaN there, and two things hide that NaN:

* an enclosing ``maximum``, ``minimum``, ``sign`` or ``** 0``. ``max(acos(x), 0.3)``
  is 0.3 at ``x = -3``, so the row ``max(acos(x), 0.3) <= 100`` held there and
  ``min x`` over ``[-3, 3]`` certified -3 where the optimum is -1.
  Likewise at a pole: ``max(x / x, 0.3) <= 5`` held at ``x = 0``;
* ``xlogx`` / ``centropy``, whose evaluator continues them linearly below 0 to keep
  the slope at 0 finite, so ``xlogx(x) >= 0`` held at ``x = -1``.

An infinity is hidden more easily than a NaN: ``exp(-inf)`` is 0, ``tanh(inf)`` is 1
and ``1 / inf`` is 0. So ``exp(log(x))`` was 0 at ``x = 0``, and ``1 / (1 / x)`` too.
A division by 0, or a function at an infinite end of its domain, is therefore also
checked beneath those (:func:`_absorbs_infinity`).

:func:`domain_guards` lists the arguments to check for exactly those cases. Where
every enclosing node passes a NaN through, the evaluator already refuses the point
and there is nothing to add, so an ordinary model has no guards and pays one walk.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, NamedTuple, Optional

import numpy as np

from discopt._relax.function_domains import CLOSED_DOMAINS
from discopt._setup_clock import poll as _poll_setup_clock

#: Functions whose value at a NaN argument is NaN. Any other function is treated as
#: hiding it, which can only add a check.
_PASSES_NAN = frozenset(
    {"abs", "exp", "sin", "cos", "tan", "sinh", "cosh", "tanh", "atan", "asinh", "log1p"}
    | {"log", "log2", "log10", "sqrt", "asin", "acos", "acosh", "atanh"}
)

#: Functions in ``_PASSES_NAN`` that are finite at an infinite argument.
_ABSORBS_INFINITY = frozenset({"exp", "tanh", "atan"})

#: Functions the evaluator continues past the edge of their domain.
_CONTINUED = frozenset({"entropy", "centropy"})

#: ``(below, above)``: whether the function is infinite at that end of its closed domain.
#: A continuous argument comes as close to such an end as the tolerance, so the closed
#: domain is the one to pose; an argument of integer variables only stays away from it.
_INFINITE_END = {
    "log": (True, False),
    "log2": (True, False),
    "log10": (True, False),
    "log1p": (True, False),
    "atanh": (True, True),
}

#: An argument of integer variables only that is this close to a value has that value.
_SAME_VALUE = 1e-9

#: The largest residual a solver leaves in an integer variable.
_INTEGRALITY = 1e-5

#: How far outside a domain the box may reach and still count as inside it. Far below
#: the feasibility tolerance :class:`DomainCheck` judges the final point by.
_BOX_SLACK = 1e-12


class DomainGuard(NamedTuple):
    """``lo <= expr <= hi`` elementwise, and ``expr`` not within ``clear`` of a value in
    ``out`` (0 for a denominator); a NaN ``expr`` fails."""

    expr: Any
    lo: float
    hi: float
    what: str
    root: int
    out: tuple = ()
    clear: float = 0.0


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


def _absorbs_infinity(node: Any) -> list:
    """The operands of ``node`` that can be infinite while ``node`` is finite.

    Of the nodes :func:`_passes_nan` accepts; any other hides the NaN as well.
    """
    from discopt.modeling.core import FunctionCall

    if isinstance(node, FunctionCall):
        return list(node.args) if node.func_name in _ABSORBS_INFINITY else []
    den = _pole(node)
    if den is None:
        return []
    return [node.right if node.op == "/" else node.left]


def _has_limit(node: Any, den: Any) -> bool:
    """Whether ``1 / den`` tends to ``+inf`` wherever the scaled variable ``den`` is 0.

    ``exp(-E / (R * T))`` with ``T >= 0`` then has the limit 0 at ``T = 0``, which is what
    the evaluator reports: the closed box is the one to pose, as for ``log``. With both
    signs in the box ``atan(1 / x)`` has no value at 0, and with ``den <= 0`` the
    evaluator's ``1 / 0`` has the wrong sign.
    """
    from discopt._relax.convexity.interval_eval import evaluate_interval
    from discopt.modeling.core import BinaryOp, Constant, IndexExpression, Variable

    base = den
    while isinstance(base, BinaryOp) and base.op in ("*", "/"):
        if isinstance(base.right, Constant) and np.all(base.right.value != 0.0):
            base = base.left
        elif base.op == "*" and isinstance(base.left, Constant) and np.all(base.left.value != 0.0):
            base = base.right
        else:
            return False
    if isinstance(base, IndexExpression):
        base = base.base
    if not isinstance(base, Variable):
        return False
    p = _const(node.right) if node.op == "**" else None
    if p is not None and np.all(np.mod(p, 2.0) == 0.0):
        return True
    return bool(np.all(np.asarray(evaluate_interval(den, None).lo) >= -_BOX_SLACK))


def _can_be_infinite(root: Any, finite: set) -> bool:
    """Whether ``root`` contains a division by a non-constant or a function with an
    infinite end. ``finite`` collects the ids of nodes that do not, across calls."""
    from discopt.modeling.core import BinaryOp, Constant, FunctionCall, Variable

    seen: set = set()
    stack = [root]
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind is Variable or kind is Constant or id(node) in finite or id(node) in seen:
            continue
        seen.add(id(node))
        if kind is FunctionCall and node.func_name in _INFINITE_END:
            return True
        if kind is BinaryOp and node.op in ("/", "**"):
            if node.op == "**" and _const(node.right) is None:
                return True
            den = _pole(node)
            if den is not None and (type(den) is not Constant or np.any(den.value == 0.0)):
                return True
        stack.extend(_children(node))
    finite |= seen
    return False


def _undefined(arg: Any, lo: float, hi: float, ends: tuple) -> bool:
    """Whether the literal ``arg`` is outside ``[lo, hi]`` or at an excluded end."""
    v = np.asarray(arg.value, dtype=np.float64)
    return not np.all((v >= lo) & (v <= hi)) or any(bool(np.any(v == e)) for e in ends)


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


def _of_integers_only(expr: Any) -> bool:
    """Whether every variable in ``expr`` is integer or binary."""
    from discopt.modeling.core import CustomCall, Variable, VarType

    seen: set = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, CustomCall):
            return False
        if isinstance(node, Variable) and node.var_type == VarType.CONTINUOUS:
            return False
        stack.extend(_children(node))
    return True


def _fraction(value: Any) -> Optional[Fraction]:
    """The simple fraction whose float is exactly ``value``, or ``None``."""
    v = np.asarray(value, dtype=np.float64)
    if v.size != 1 or not np.isfinite(v).all():
        return None
    q = Fraction(float(v.reshape(()))).limit_denominator(10_000)
    return q if float(q) == float(v.reshape(())) else None


#: How many products deep :func:`_lattice` follows a polynomial.
_LATTICE_DEPTH = 3


def _lattice_product(a: tuple, b: tuple) -> tuple[Fraction, Fraction]:
    """The lattice of ``p * q`` for ``p`` in lattice ``a`` and ``q`` in ``b``."""
    (oa, sa), (ob, sb) = a, b
    return oa * ob, _gcd([oa * sb, ob * sa, sa * sb])


def _gcd(steps: list) -> Fraction:
    # Python integers: the products of a few steps can pass 64 bits.
    den = math.lcm(*(q.denominator for q in steps))
    return Fraction(math.gcd(*(int(q * den) for q in steps)), den)


def _lattice(
    expr: Any, *, parameters: bool = False, depth: int = _LATTICE_DEPTH
) -> Optional[tuple[Fraction, Fraction]]:
    """``(offset, step)`` with every value of the scalar ``expr`` in ``offset + step * Z``.

    ``None`` unless ``expr`` is a polynomial in integer variables with simple fractions
    for coefficients, a literal each. ``parameters`` also takes a parameter at its
    present value, for a caller that asks again when it changes.
    """
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        Parameter,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )

    literal = (Constant, Parameter) if parameters else (Constant,)
    offset, steps = Fraction(0), [Fraction(0)]
    stack = [(expr, Fraction(1))]
    while stack:
        node, scale = stack.pop()
        base = node.base if isinstance(node, IndexExpression) else node
        if isinstance(node, literal):
            q = _fraction(node.value)
            if q is None:
                return None
            offset += scale * q
        elif isinstance(base, Variable):
            if base.var_type == VarType.CONTINUOUS:
                return None
            steps.append(abs(scale))
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -scale))
        elif isinstance(node, SumOverExpression):
            stack.extend((t, scale) for t in node.terms)
        elif isinstance(node, BinaryOp) and node.op in ("+", "-"):
            stack.append((node.left, scale))
            stack.append((node.right, scale if node.op == "+" else -scale))
        elif isinstance(node, BinaryOp) and node.op in ("*", "/"):
            by, of = node.right, node.left
            if node.op == "*" and isinstance(of, literal):
                by, of = of, by
            if node.op == "*" and not isinstance(by, literal) and depth:
                la = _lattice(of, parameters=parameters, depth=depth - 1)
                lb = _lattice(by, parameters=parameters, depth=depth - 1)
                if la is None or lb is None:
                    return None
                o, s = _lattice_product(la, lb)
                offset += scale * o
                steps.append(abs(scale) * s)
                continue
            q = _fraction(by.value) if isinstance(by, literal) else None
            if q is None or (node.op == "/" and q == 0):
                return None
            stack.append((of, scale * q if node.op == "*" else scale / q))
        elif isinstance(node, BinaryOp) and node.op == "**" and depth:
            p = float(np.asarray(node.right.value)) if isinstance(node.right, Constant) else 0.0
            base_l = None
            if p in (1.0, 2.0, 3.0, 4.0):
                base_l = _lattice(node.left, parameters=parameters, depth=depth - 1)
            if base_l is None:
                return None
            o, s = base_l
            for _ in range(int(p) - 1):
                o, s = _lattice_product((o, s), base_l)
            offset += scale * o
            steps.append(abs(scale) * s)
        else:
            return None
    step = _gcd(steps)
    return (offset, step) if step >= Fraction(1, 10_000) else None


def _next_values(
    expr: Any, end: float, *, parameters: bool = False
) -> Optional[list[tuple[Any, float, float]]]:
    """``(element, below, above)`` for each scalar element of ``expr``: the nearest
    values to ``end`` that it can take on either side. ``None`` when not known."""
    from discopt._relax.scalarize import scalar_elements

    out = []
    for e in scalar_elements(expr) or ():
        lattice = _lattice(e, parameters=parameters)
        if lattice is None:
            return None
        offset, step = lattice
        at = (Fraction(end) - offset) / step
        above, below = at.__floor__() + 1, at.__ceil__() - 1
        out.append((e, float(offset + below * step), float(offset + above * step)))
    return out or None


def _clearance(expr: Any, out: tuple) -> float:
    """How close to a value in ``out`` an ``expr`` of integer variables only is at it."""
    near = [_next_values(expr, end) for end in out]
    if any(n is None for n in near):
        return _SAME_VALUE
    gaps = [
        min(above - end, end - below) for end, n in zip(out, near) for _e, below, above in n or ()
    ]
    return float(min([_INTEGRALITY, *(0.5 * g for g in gaps)]))


def _pole(node: Any) -> Any:
    """The expression that is 0 exactly where ``node`` divides by 0, or ``None``."""
    from discopt.modeling.core import BinaryOp, Constant

    if not isinstance(node, BinaryOp):
        return None
    if node.op == "/":
        return node.right
    if node.op != "**" or (p := _const(node.right)) is None or not np.any(p < 0.0):
        return None
    # Elements with a nonnegative exponent have no pole: ``base ** 0`` is 1 there.
    return node.left if np.all(p < 0.0) else BinaryOp("**", node.left, Constant(1.0 * (p < 0.0)))


def _suspects(root: Any, seen: set, finite: set) -> list:
    """The outermost nodes under ``root`` that can need a guard, found cheaply.

    Everything above them passes a NaN through and carries no subscript, so
    :func:`domain_guards` need only walk from here. Ordinary rows have none: this
    runs once per model on every row, so it does the least it can per node. ``seen``
    is shared between roots, so a node shared by several is reported for the first;
    so is ``finite`` (:func:`_can_be_infinite`).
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
        if (
            (kind is BinaryOp and node.op in ("/", "**"))
            or (kind is FunctionCall and node.func_name in _ABSORBS_INFINITY)
        ) and any(_can_be_infinite(a, finite) for a in _absorbs_infinity(node)):
            seen.discard(id(node))
            found.append(node)
        elif kind is BinaryOp and node.op in ("+", "-", "/"):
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
    from discopt.modeling.core import Constant, IndexExpression, Variable

    out: list[DomainGuard] = []
    plain: set = set()
    finite: set = set()
    walked = 0
    for k, root in enumerate(roots):
        _poll_setup_clock(1 + len(plain) - walked)
        walked = len(plain)
        # ``index`` carries the subscripts between here and an enclosing
        # ``f(X)[i]``: only the selected element of ``X`` is part of the model.
        seen: set = set()
        # ``hidden``: a NaN here does not reach the root. ``absorbed``: an infinity
        # may not.
        stack: list = [
            (node, False, False, ())
            for node in _suspects(root, set() if by_root else plain, finite)
        ]
        while stack:
            node, hidden, absorbed, index = stack.pop()
            key = (id(node), hidden, absorbed, tuple(map(id, index)))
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
            if hidden or absorbed or continued:
                for arg, lo, hi, what in _domains(node):
                    ends = _INFINITE_END.get(what, (False, False))
                    out_ = tuple(end for end, inf in zip((lo, hi), ends) if inf)
                    if isinstance(arg, Constant) and not _undefined(arg, lo, hi, out_):
                        continue
                    if not (hidden or continued):
                        # Outside the domain the value is NaN, which is seen. A power
                        # with a variable exponent may be infinite; it is its own check.
                        if arg is not node and not (out_ and _of_integers_only(arg)):
                            continue
                    sub = index if arg is node else pick(arg)
                    for i in reversed(sub or ()):
                        arg = IndexExpression(arg, i)
                    if not out_ or not _of_integers_only(arg):
                        out.append(DomainGuard(arg, lo, hi, what, k))
                    else:
                        clear = _clearance(arg, out_)
                        out.append(DomainGuard(arg, lo, hi, what, k, out_, clear))
                den = _pole(node)
                if den is not None and not (isinstance(den, Constant) and np.all(den.value != 0.0)):
                    sub = pick(den)
                    for i in reversed(sub or ()):
                        den = IndexExpression(den, i)
                    discrete = _of_integers_only(den)
                    if hidden or continued or discrete or not _has_limit(node, den):
                        clear = _clearance(den, (0.0,)) if discrete else 0.0
                        guard = DomainGuard(den, -np.inf, np.inf, "a division", k, (0.0,), clear)
                        out.append(guard)
            below = hidden or not _passes_nan(node)
            if isinstance(node, IndexExpression):
                stack.append((node.base, below, absorbed, (node.index, *index)))
                continue
            sinks = () if absorbed or below else tuple(map(id, _absorbs_infinity(node)))
            for child in _children(node):
                stack.append((child, below, absorbed or id(child) in sinks, pick(child) or ()))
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

    # ``x ** -0.5`` has two guards on ``x``: with ``x >= 0`` known, ``x != 0`` is a row.
    known = {id(g.expr): (g.lo, g.hi) for g in guards if np.isfinite(g.lo) or np.isfinite(g.hi)}
    rows = []
    for g in guards:
        # ``expr != end`` is no row in general. It is one where ``expr`` takes known,
        # separated values and its range stops at ``end``: there it is at least the
        # next value above, or at most the next below.
        glo, ghi = known.get(id(g.expr), (-np.inf, np.inf))
        for end in g.out if g.clear else ():
            for e, below, above in _next_values(g.expr, end) or ():
                box = evaluate_interval(e, model)
                if end >= max(glo, float(np.asarray(box.lo))) >= end - _BOX_SLACK:
                    rows.append(e >= above)
                elif end <= min(ghi, float(np.asarray(box.hi))) <= end + _BOX_SLACK:
                    rows.append(e <= below)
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
            ok = (v >= guard.lo - tol) & (v <= guard.hi + tol)
            for end in guard.out:
                ok &= np.abs(v - end) > guard.clear
            if not guard.out and np.isinf(guard.lo) and np.isinf(guard.hi):
                ok &= np.isfinite(v)  # a power checked by its own value
            if not np.all(ok):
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
