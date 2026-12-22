"""Affine rows without rounding, and the rounding error of a tangent cut (#2788).

An outer-approximation cut for ``g(x) <= 0`` (``g`` convex) at a point ``p`` is
``a.x <= a.p - g(p)`` with ``a = grad g(p)``. In exact arithmetic it holds at every
feasible point. In binary64 the right-hand side is the difference of two computed
quantities, and when the row's terms cancel both are wrong by far more than their own
last bit. Measured on #2788: ``1e4 sum(x) + 0.03 sum(t) + 1e4 sum(y) + 0.03 z <=
3.00001`` with ``|x|, |y| ~ 1e4`` has terms of magnitude 1e10 around a value of 3. The
residual was off by 6.8e-5, the cut's side ended 6.1e-5 below the activity of the
optimum, and the solve certified 1 on a maximum of 2. Two repairs, for two kinds of row:

* **Affine rows are never rebuilt from a point** (:func:`exact_affine_rows`,
  :func:`exact_affine_objective`). Affinity is proved from the expression, not sampled,
  and the constant is read at the origin, ``g(0)``, where every variable term is an exact
  zero and nothing can cancel. This is what the convex kernel does since #2697/#2698.
* **A tangent's side is relaxed by its rounding error** (:func:`tangent_slack`): the
  error of the computed ``g(p)``, plus the error of each computed slope times the
  distance across the box that the cut is used on. Relaxing only admits points.

What :func:`tangent_slack` covers
--------------------------------
Three bounds, cheapest first; a bound of the first two is used only while it is negligible
(:data:`_NEGLIGIBLE_SHIFT`):

1. for a polynomial body, an a priori bound (:func:`_poly_majorant`), a few float
   operations per cut, replaced at an integer point by the error itself in rational
   arithmetic (:meth:`_RunningError.exact_error`), which is often zero there;
2. for a scalar body, a running error analysis at ``p`` (:class:`_RunningError`), a few
   float operations per node of the body;
3. ``g`` and its gradient enclosed at ``p`` by outward-rounded interval AD, the enclosure
   :mod:`discopt.solvers.convex_node_bound` uses since #2752. It is tight and rigorous but
   costs a dense interval array per node: 63 ms per tangent on ``cvxnonsep_nsig30``, more
   than half the solve when it ran for every cut.

A cut whose error cannot be bounded gets ``inf`` and the caller must omit it.

Two cases keep only the few-ulp charge of :mod:`discopt._relax.convex_tangent_rows`
(``ROUNDOFF_OPS * eps`` of the magnitudes in the linearization) and are not rigorous: a
body with an atom that interval AD does not cover, and an evaluator without its source
expressions.

The distance is taken over the box, and a tangent only has to hold on the feasible set, so
an open side is first replaced by the bound the rows imply (:func:`close_open_sides`).
Where they imply none, the slope error is charged over ``max(1, |p_j|)`` and the tangent is
not rigorous farther out: an infinite distance would void every tangent of a model with an
unbounded nonlinear variable.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Optional

import numpy as np

from discopt._flat_index import resolve_scalar_slot
from discopt._relax._numeric import FLOAT_EPS, ROUNDOFF_OPS
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    CustomCall,
    Expression,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
)

__all__ = [
    "close_open_sides",
    "exact_affine_objective",
    "exact_affine_rows",
    "implied_box",
    "is_affine_expression",
    "tangent_rhs",
    "tangent_slack",
]

#: A box side at or beyond this is open (``convex_node_bound._OPEN_SIDE``).
_OPEN_SIDE = 1e15

#: Columns plus rows past which :func:`implied_box` gives up and an open side stays open.
#: FBBT took at most 12 ms on the in-repo corpus but over 10 minutes at 200,000 (#863). A
#: size, not a clock, so that the cuts do not depend on the machine's speed (#912).
_IMPLIED_BOX_MAX_SIZE = 20_000

#: The a priori bound is accepted as the slack while it is below this fraction of the
#: cut's largest coefficient, i.e. while it moves the cut by at most this distance. That
#: is the primal feasibility tolerance the master LPs run at, so the looseness is
#: invisible to them; a larger bound is replaced by the (much tighter) enclosure.
_NEGLIGIBLE_SHIFT = 1e-9


# ── Affine rows ──────────────────────────────────────────────────────────────


def _children(e: Expression) -> Optional[list]:
    """The operands of ``e``, or ``None`` for a node type this module does not know."""
    if isinstance(e, (Constant, Parameter, Variable)):
        return []
    if isinstance(e, (BinaryOp, MatMulExpression)):
        return [e.left, e.right]
    if isinstance(e, (UnaryOp, SumExpression)):
        return [e.operand]
    if isinstance(e, SumOverExpression):
        return list(e.terms)
    if isinstance(e, IndexExpression):
        return [e.base]
    if isinstance(e, FunctionCall) and not isinstance(e, CustomCall):
        return list(e.args)
    return None


def _degree(e: Expression, kids: list) -> int:
    """0 (no variable), 1 (affine) or 2 (not proved affine), from the children's."""
    if isinstance(e, (Constant, Parameter)):
        return 0
    if isinstance(e, Variable):
        return 1
    top = max(kids, default=0)
    if top != 1:
        return top
    if isinstance(e, (SumExpression, SumOverExpression, IndexExpression)):
        return 1
    if isinstance(e, UnaryOp):
        return 1 if e.op == "neg" else 2
    if isinstance(e, MatMulExpression):
        return 1 if min(kids) == 0 else 2
    if isinstance(e, BinaryOp):
        if e.op in ("+", "-"):
            return 1
        if e.op == "*":
            return 1 if min(kids) == 0 else 2
        if e.op == "/":
            return 1 if kids[1] == 0 else 2
    return 2


def is_affine_expression(expr: Expression) -> bool:
    """Whether every element of ``expr`` is affine in the variables, by its structure.

    A proof, never a sample, and it covers array-valued bodies and reductions
    (``dm.sum(x)``, ``A @ x``). ``False`` only means "not proved". Walks an explicit
    stack: a ``.nl`` body can be one node deep per term (#1064).
    """
    degree: dict[int, int] = {}
    stack: list[tuple[Any, Optional[list]]] = [(expr, None)]
    while stack:
        e, kids = stack.pop()
        if kids is None:
            if id(e) in degree:
                continue
            kids = _children(e)
            if kids is None:
                return False
            stack.append((e, kids))
            stack.extend((k, None) for k in kids)
            continue
        d = _degree(e, [degree[id(k)] for k in kids])
        if d > 1:
            return False
        degree[id(e)] = d
    return True


def exact_affine_rows(
    evaluator: Any, skip: Optional[set] = None
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """``{row: (columns, coefficients, constant)}`` for the evaluator's affine rows.

    Row ``k`` of the evaluator is ``coefficients . x[columns] + constant``. An
    array-valued constraint contributes every one of its rows. ``skip`` names rows the
    caller already has. A row that is not proved affine, or whose data are not finite,
    is absent, and the caller keeps treating it as nonlinear.
    """
    from discopt._relax.cutting_planes import jacobian_row_reader

    wanted: list[int] = []
    for start, stop, con in evaluator.constraint_row_map():
        rows = [r for r in range(start, stop) if skip is None or r not in skip]
        if rows and is_affine_expression(con.body):
            wanted.extend(rows)
    if not wanted:
        return {}
    origin = np.zeros(int(evaluator.n_variables), dtype=np.float64)
    const = np.asarray(evaluator.evaluate_constraints(origin), dtype=np.float64).ravel()
    jac_row = jacobian_row_reader(evaluator, origin)
    out = {}
    for r in wanted:
        a = np.asarray(jac_row(r), dtype=np.float64)
        if not (np.isfinite(const[r]) and np.all(np.isfinite(a))):
            continue
        cols = np.flatnonzero(a)
        out[r] = (cols, a[cols], float(const[r]))
    return out


def exact_affine_objective(evaluator: Any, expr: Expression) -> Optional[tuple[np.ndarray, float]]:
    """``(c, c0)`` with ``f(x) = c.x + c0`` in the evaluator's (minimization) sense.

    ``expr`` is the model's objective expression; ``None`` when it is not proved affine.
    """
    if not is_affine_expression(expr):
        return None
    origin = np.zeros(int(evaluator.n_variables), dtype=np.float64)
    c0 = float(evaluator.evaluate_objective(origin))
    c = np.array(evaluator.evaluate_gradient(origin), dtype=np.float64).ravel()
    if not (np.isfinite(c0) and np.all(np.isfinite(c))):
        return None
    return c, c0


# ── Tangent rounding ─────────────────────────────────────────────────────────


def tangent_rhs(grad: np.ndarray, func_val: float, x: np.ndarray) -> tuple[float, float]:
    """``(grad.x - func_val, bound on the rounding error of forming it)``.

    The products are summed with ``math.fsum``, so the error is the products' own half
    ulps plus the final rounding and does not grow with their number.
    """
    g = np.asarray(grad, dtype=np.float64).ravel()
    nz = np.flatnonzero(g)
    at = np.asarray(x, dtype=np.float64).ravel()[nz]
    prods = g[nz] * at
    terms = prods.tolist()
    terms.append(-float(func_val))
    rhs = math.fsum(terms)
    if nz.size <= _EXACT_MAX_NODES and math.isfinite(rhs) and np.array_equal(at, np.rint(at)):
        # Often exact at an integer point: measure it (see ``TangentErrors.slack``).
        true = sum((Fraction(a) * int(b) for a, b in zip(g[nz].tolist(), at.tolist())), Fraction(0))
        off = abs(true - Fraction(float(func_val)) - Fraction(rhs))
        return rhs, math.nextafter(float(off), math.inf) if off else 0.0
    return rhs, FLOAT_EPS * (float(np.abs(prods).sum()) + abs(rhs))


#: ``(coefficient 1-norm, degree, rounding count)`` of a scalar polynomial body.
_Growth = tuple[float, int, int]


def _poly_majorant(expr: Expression, model: Any) -> Optional[tuple[_Growth, np.ndarray]]:
    """``((norm, degree, ops), columns)`` with
    ``p~(|x|) <= norm * max(1, |x[columns]|_inf)**degree``.

    ``p~`` is the body with every constant and variable replaced by its magnitude and
    every subtraction by an addition, which is what bounds the evaluation error of the
    body and of its derivative in any summation order (Higham, *Accuracy and Stability
    of Numerical Algorithms*, section 3). ``None`` for a non-polynomial or array body,
    and for one with a ``Parameter``: the result is cached and a parameter can change.
    """
    memo: dict[int, _Growth] = {}
    columns: set[int] = set()
    stack: list[tuple[Any, Optional[list]]] = [(expr, None)]
    while stack:
        e, kids = stack.pop()
        if kids is None:
            if id(e) in memo:
                continue
            if isinstance(e, Constant):
                val = np.asarray(e.value)
                if val.size != 1:
                    return None
                memo[id(e)] = (abs(float(val.reshape(()))), 0, 0)
                continue
            if isinstance(e, Variable) or (
                isinstance(e, IndexExpression) and isinstance(e.base, Variable)
            ):
                slot = resolve_scalar_slot(e, model)
                if slot is None:
                    return None
                columns.add(slot)
                memo[id(e)] = (1.0, 1, 0)
                continue
            if not (
                isinstance(e, SumOverExpression)
                or (isinstance(e, UnaryOp) and e.op == "neg")
                or (isinstance(e, BinaryOp) and e.op in ("+", "-", "*", "/", "**"))
            ):
                return None
            kids = _children(e) or []
            stack.append((e, kids))
            stack.extend((k, None) for k in kids)
            continue
        parts = [memo[id(k)] for k in kids]
        ops = sum(p[2] for p in parts)
        if isinstance(e, UnaryOp):
            memo[id(e)] = parts[0]
        elif isinstance(e, SumOverExpression) or (isinstance(e, BinaryOp) and e.op in ("+", "-")):
            memo[id(e)] = (
                sum(p[0] for p in parts),
                max((p[1] for p in parts), default=0),
                ops + len(parts),
            )
        else:
            (n1, d1, _), (n2, d2, _) = parts
            if e.op == "*":
                memo[id(e)] = (n1 * n2, d1 + d2, ops + 1)
                continue
            if not isinstance(e.right, Constant):
                return None
            right = float(np.asarray(e.right.value).reshape(()))
            if e.op == "/":
                if right == 0.0:
                    return None
                memo[id(e)] = (n1 / abs(right), d1, ops + 1)
                continue
            if right != int(right) or not 1 <= right <= 16:
                return None
            k = int(right)
            # ``pow`` is good to a few ulps; its base's own roundings enter k times.
            memo[id(e)] = (n1**k, d1 * k, k * ops + 4)
    norm, degree, ops = memo[id(expr)]
    if not columns or not math.isfinite(norm):
        return None
    return (norm, degree, ops), np.array(sorted(columns), dtype=np.intp)


def _sigmoid_atom(u: float) -> tuple[float, float, float]:
    v = 1.0 / (1.0 + math.exp(-u)) if u > -700.0 else math.exp(u)
    d = v * (1.0 - v)
    return v, d, d


def _tanh_atom(u: float) -> tuple[float, float, float]:
    v = math.tanh(u)
    d = 1.0 - v * v
    return v, d, 2.0 * d


#: ``u -> (f(u), |f'(u)|, |f''(u)| or more)``. ``_SINGULAR`` names those whose derivatives
#: blow up inside or at the edge of the domain, where ``u``'s error must stay small
#: relative to ``u`` for the values at ``u`` to describe its neighbourhood.
_ATOMS: dict[str, Any] = {
    "exp": lambda u: (math.exp(u),) * 3,
    "expm1": lambda u: (math.expm1(u), math.exp(u), math.exp(u)),
    "log": lambda u: (math.log(u), 1.0 / u, 1.0 / (u * u)),
    "log2": lambda u: (math.log2(u), 1.5 / u, 1.5 / (u * u)),
    "log10": lambda u: (math.log10(u), 0.5 / u, 0.5 / (u * u)),
    "sqrt": lambda u: (math.sqrt(u), 0.5 / math.sqrt(u), 0.25 / (u * math.sqrt(u))),
    "sin": lambda u: (math.sin(u), 1.0, 1.0),
    "cos": lambda u: (math.cos(u), 1.0, 1.0),
    "sinh": lambda u: (math.sinh(u), math.cosh(u), math.cosh(u)),
    "cosh": lambda u: (math.cosh(u), math.cosh(u), math.cosh(u)),
    "tanh": _tanh_atom,
    "sigmoid": _sigmoid_atom,
}
_SINGULAR = frozenset({"log", "log2", "log10", "sqrt"})

#: Relative error of an operand past which the first-order analysis is not trusted.
_MAX_REL = 1e-4

#: What the running bound is multiplied by before use: it covers the second-order terms
#: it drops, its own rounding, and an evaluator that sums or factors the body in another
#: order. The bound itself is ~1e-14 against a threshold of 1e-9, so this costs nothing.
_RUNNING_SAFETY = 8.0

#: Work cap of :meth:`_RunningError.exact_error`, under a millisecond of rationals.
_EXACT_MAX_NODES = 256


class _RunningError:
    """A posteriori error of a scalar body's value and slopes at one point (Higham,
    section 3.3), in a few scalar operations per node.

    Every node carries ``(v, e, d, h)``: its value; a bound on that value's error; the
    absolute path sum ``sum_j |dv/dx_j| dist_j``, products taken path by path so a
    cancelling slope still counts in full; and a bound on
    ``sum_j err(dv/dx_j) dist_j``. The slope errors come weighted by the distances they
    are used over, which is all the slack needs, so no per-variable array is carried.
    """

    def __init__(self, program: list[tuple]):
        self._program = program

    @classmethod
    def compile(cls, expr: Expression, model: Any) -> Optional[_RunningError]:
        """The postorder program of ``expr``, or ``None`` for a body it does not cover
        (an array, a ``Parameter``, whose value may change, or an atom not in the table)."""
        index: dict[int, int] = {}
        program: list[tuple] = []
        stack: list[tuple[Any, Optional[list]]] = [(expr, None)]
        while stack:
            e, kids = stack.pop()
            if id(e) in index:
                continue
            if kids is None:
                if isinstance(e, Constant):
                    val = np.asarray(e.value)
                    if val.size != 1:
                        return None
                    program.append(("c", float(val.reshape(()))))
                elif isinstance(e, Variable) or (
                    isinstance(e, IndexExpression) and isinstance(e.base, Variable)
                ):
                    slot = resolve_scalar_slot(e, model)
                    if slot is None:
                        return None
                    program.append(("x", int(slot)))
                else:
                    if not (
                        isinstance(e, SumOverExpression)
                        or (isinstance(e, UnaryOp) and e.op == "neg")
                        or (isinstance(e, BinaryOp) and e.op in ("+", "-", "*", "/", "**"))
                        or (
                            isinstance(e, FunctionCall)
                            and not isinstance(e, CustomCall)
                            and e.func_name in _ATOMS
                            and len(e.args) == 1
                        )
                    ):
                        return None
                    if isinstance(e, BinaryOp) and e.op == "**":
                        exponent = e.right
                        if not isinstance(exponent, Constant) or np.size(exponent.value) != 1:
                            return None
                    kids = _children(e) or []
                    stack.append((e, kids))
                    stack.extend((k, None) for k in kids)
                    continue
            else:
                at = [index[id(k)] for k in kids]
                if isinstance(e, SumOverExpression):
                    program.append(("+", at))
                elif isinstance(e, UnaryOp):
                    program.append(("neg", at[0]))
                elif isinstance(e, FunctionCall):
                    program.append(("f", e.func_name, at[0]))
                elif isinstance(e, BinaryOp) and e.op == "**":
                    power: Any = e.right  # a scalar Constant, checked before the push
                    program.append(("^", at[0], float(np.asarray(power.value).reshape(()))))
                else:
                    program.append((e.op, at))
            index[id(e)] = len(program) - 1
        return cls(program)

    def bound(self, x: np.ndarray, dist: np.ndarray) -> Optional[float]:
        """The value error plus the distance-weighted slope error, or ``None`` where the
        first-order analysis does not apply at ``x``."""
        try:
            out = self._run(x, dist)
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
        return out if out is not None and math.isfinite(out) else None

    def exact_error(
        self, x: np.ndarray, dist: np.ndarray, func_val: float, grad: np.ndarray
    ) -> Optional[float]:
        """The error of ``func_val``/``grad`` themselves, in rational arithmetic:
        ``|g(x) - func_val| + sum_j |dg/dx_j - grad_j| dist_j``, rounded up.

        Zero where the evaluator did not round, which every a priori bound misses.
        ``None`` for a non-polynomial body or one over :data:`_EXACT_MAX_NODES`.
        """
        if len(self._program) > _EXACT_MAX_NODES:
            return None
        vals: list[Fraction] = []
        # Per node: the operands and the exact partial derivative in each.
        parts: list[list[tuple[int, Fraction]]] = []
        one = Fraction(1)
        for node in self._program:
            op = node[0]
            if op == "c" or op == "x":
                raw = node[1] if op == "c" else float(x[node[1]])
                if not math.isfinite(raw):
                    return None
                vals.append(Fraction(raw))
                parts.append([])
            elif op == "neg":
                vals.append(-vals[node[1]])
                parts.append([(node[1], -one)])
            elif op == "+":
                vals.append(sum((vals[k] for k in node[1]), Fraction(0)))
                parts.append([(k, one) for k in node[1]])
            elif op == "-":
                i, j = node[1]
                vals.append(vals[i] - vals[j])
                parts.append([(i, one), (j, -one)])
            elif op == "*":
                i, j = node[1]
                vals.append(vals[i] * vals[j])
                parts.append([(i, vals[j]), (j, vals[i])])
            elif op == "/":
                i, j = node[1]
                if vals[j] == 0:
                    return None
                vals.append(vals[i] / vals[j])
                parts.append([(i, 1 / vals[j]), (j, -vals[i] / vals[j] ** 2)])
            elif op == "^" and node[2] in (0.0, 1.0, 2.0, 3.0, 4.0):
                i, q = node[1], int(node[2])
                vals.append(vals[i] ** q)
                parts.append([(i, q * vals[i] ** (q - 1))] if q else [])
            else:
                return None
        adjoint = [Fraction(0)] * len(vals)
        adjoint[-1] = one
        slope: dict[int, Fraction] = {}
        for at in range(len(vals) - 1, -1, -1):
            w = adjoint[at]
            if not w:
                continue
            if self._program[at][0] == "x":
                slot = self._program[at][1]
                slope[slot] = slope.get(slot, Fraction(0)) + w
            for k, partial in parts[at]:
                adjoint[k] += w * partial
        g = np.asarray(grad, dtype=np.float64).ravel()
        if not (math.isfinite(func_val) and np.isfinite(g).all()):
            return None
        err = abs(vals[-1] - Fraction(func_val))
        for j in set(slope) | set(np.flatnonzero(g).tolist()):
            off = abs(slope.get(j, Fraction(0)) - Fraction(float(g[j])))
            if off:
                err += off * Fraction(float(dist[j]))
        return math.nextafter(float(err), math.inf) if err else 0.0

    def _run(self, x: np.ndarray, dist: np.ndarray) -> Optional[float]:
        eps = FLOAT_EPS
        vals: list[tuple[float, float, float, float]] = []
        for node in self._program:
            op = node[0]
            if op == "c":
                vals.append((node[1], 0.0, 0.0, 0.0))
            elif op == "x":
                vals.append((float(x[node[1]]), 0.0, float(dist[node[1]]), 0.0))
            elif op == "neg":
                v, e, d, h = vals[node[1]]
                vals.append((-v, e, d, h))
            elif op == "+" or op == "-":
                kids = [vals[k] for k in node[1]]
                v = kids[0][0] - kids[1][0] if op == "-" else sum(k[0] for k in kids)
                d = sum(k[2] for k in kids)
                # Each term meets at most ``len(kids)`` partial sums.
                r = len(kids) * eps
                e = sum(k[1] for k in kids) + r * sum(abs(k[0]) for k in kids)
                vals.append((v, e, d, sum(k[3] for k in kids) + r * d))
            elif op == "*":
                (a, ea, da, ha), (b, eb, db, hb) = (vals[k] for k in node[1])
                a_, b_ = abs(a), abs(b)
                v, d = a * b, a_ * db + b_ * da
                e = a_ * eb + b_ * ea + eps * abs(v)
                vals.append((v, e, d, a_ * hb + b_ * ha + ea * db + eb * da + 2.0 * eps * d))
            elif op == "/":
                (a, ea, da, ha), (b, eb, db, hb) = (vals[k] for k in node[1])
                a_, b_ = abs(a), abs(b)
                if eb > _MAX_REL * b_:
                    return None
                v, fa, fb = a / b, 1.0 / b_, a_ / (b_ * b_)
                d = fa * da + fb * db
                h = fa * ha + fb * hb + eb * fa * fa * da
                h += (ea * fa * fa + 2.0 * eb * fb * fa) * db + 4.0 * eps * d
                vals.append((v, fa * ea + fb * eb + eps * abs(v), d, h))
            else:
                u, eu, du, hu = vals[node[2] if op == "f" else node[1]]
                if op == "f":
                    singular = node[1] in _SINGULAR
                    v, f1, f2 = _ATOMS[node[1]](u)
                    ops = 4.0
                else:
                    q = node[2]
                    integral = q == int(q) and q >= 0.0
                    if u < 0.0 and q != int(q):
                        return None
                    singular = not integral
                    v = u**q
                    f1 = abs(q * u ** (q - 1.0)) if q != 0.0 else 0.0
                    f2 = abs(q * (q - 1.0) * u ** (q - 2.0)) if q not in (0.0, 1.0) else 0.0
                    # ``u**q`` may be computed as ``exp(q log u)`` or by repeated products.
                    ops = 4.0 + abs(q) * (1.0 + (abs(math.log(abs(u))) if u else 0.0))
                if eu > _MAX_REL * (abs(u) if singular else max(1.0, abs(u))):
                    return None
                d = f1 * du
                vals.append(
                    (v, f1 * eu + ops * eps * abs(v), d, f1 * hu + f2 * eu * du + 2 * ops * eps * d)
                )
        _v, e, d, h = vals[-1]
        # Adding the contributions of a shared operand rounds too, at most once per node.
        return _RUNNING_SAFETY * (e + h + len(vals) * eps * d)


def implied_box(evaluator: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The FBBT box of the evaluator's model, which holds every feasible point, or ``None``.

    Computed only when asked for, i.e. when a side is open, and again when the model's
    bounds, parameters or rows have changed.
    """
    return _row_errors(_base_evaluator(evaluator)).implied()


def close_open_sides(
    evaluator: Any, lb: np.ndarray, ub: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(lb, ub)`` with each open side replaced by the one the model's rows imply.

    A finite side is returned as it is, and a box without an open side costs nothing.
    Valid for whatever only has to hold at feasible points, such as a cut.
    """
    open_lo, open_hi = ~(lb > -_OPEN_SIDE), ~(ub < _OPEN_SIDE)
    if not (open_lo.any() or open_hi.any()):
        return lb, ub
    box = implied_box(evaluator)
    if box is None or box[0].size != lb.size:
        return lb, ub
    return (
        np.where(open_lo, np.maximum(lb, box[0]), lb),
        np.where(open_hi, np.minimum(ub, box[1]), ub),
    )


class _RowErrors:
    """Per-evaluator state of :func:`tangent_slack`: source expressions and majorants."""

    def __init__(self, evaluator: Any):
        from discopt.solvers.convex_node_bound import _row_sources

        self.sources: Any = None
        if hasattr(evaluator, "_source_constraints"):
            src = _row_sources(evaluator)
            if src is not None and len(src[3]) == int(evaluator.n_constraints):
                self.sources = src
        self._model = getattr(evaluator, "_model", None)
        self._n_rows = int(evaluator.n_constraints)
        self._implied: Any = None  # (key, box), see ``implied``
        self._majorants: dict[Optional[int], Optional[tuple[_Growth, np.ndarray]]] = {}
        self._running: dict[Optional[int], Optional[_RunningError]] = {}

    def implied(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """The FBBT box for the model as it is now.

        The evaluator outlives a solve: it is cached on the model's structure and reads
        bounds and parameter values live. The box depends on both, so it is kept only
        while they are unchanged; a stale one would cut off points a relaxed bound admits.
        """
        from discopt._evaluator_cache import solution_state_fingerprint

        model = self._model
        if model is None:
            return None
        n = sum(v.size for v in model._variables)
        if n + self._n_rows > _IMPLIED_BOX_MAX_SIZE:
            return None
        # The fingerprint pins the rows, so a new row cannot pass for a freed one by taking
        # its address (#1329). It leaves out a row's sense, which is writable in place.
        key = (
            solution_state_fingerprint(model),
            tuple((c.sense, float(c.rhs)) for c in model._constraints),
        )
        if self._implied is None or self._implied[0] != key:
            from discopt.solver import _fbbt_implied_box

            self._implied = (key, _fbbt_implied_box(model, n))
        box: Optional[tuple[np.ndarray, np.ndarray]] = self._implied[1]
        return box

    def expression(self, row: Optional[int]) -> Optional[Expression]:
        if self.sources is None:
            return None
        expr: Optional[Expression] = self.sources[1] if row is None else self.sources[3][row]
        return expr

    def majorant(self, row: Optional[int]) -> Optional[tuple[_Growth, np.ndarray]]:
        if row not in self._majorants:
            expr = self.expression(row)
            self._majorants[row] = None if expr is None else _poly_majorant(expr, self.sources[0])
        return self._majorants[row]

    def running(self, row: Optional[int]) -> Optional[_RunningError]:
        if row not in self._running:
            expr = self.expression(row)
            self._running[row] = (
                None if expr is None else _RunningError.compile(expr, self.sources[0])
            )
        return self._running[row]


def _base_evaluator(evaluator: Any) -> Any:
    """``evaluator`` without the bounds proxies around it.

    A tangent is kept for the whole solve, so its slope error is charged across the
    model's box, not across a subproblem's (``oa._BoundsProxy``).
    """
    while "_eval" in getattr(evaluator, "__dict__", {}):
        evaluator = evaluator._eval
    return evaluator


def _row_errors(base: Any) -> _RowErrors:
    """The cached state of ``base`` (an evaluator without proxies around it)."""
    state = getattr(base, "_tangent_row_errors", None)
    if not isinstance(state, _RowErrors):
        state = _RowErrors(base)
        try:
            base._tangent_row_errors = state
        except AttributeError:  # a slotted evaluator: recomputed next time
            pass
    return state


class TangentErrors:
    """:func:`tangent_slack` for several rows at one point: shares the per-point work."""

    def __init__(self, evaluator: Any, x: np.ndarray, bounds: Optional[tuple] = None):
        base = _base_evaluator(evaluator)
        self._state = _row_errors(base)
        self._x = np.asarray(x, dtype=np.float64).ravel()
        n = self._x.size
        if bounds is None:
            bounds = getattr(base, "variable_bounds", None)
        reach = np.maximum(1.0, np.abs(self._x))
        self._dist = reach
        if bounds is not None:
            lo = np.asarray(bounds[0], dtype=np.float64).ravel()
            hi = np.asarray(bounds[1], dtype=np.float64).ravel()
            if lo.size == n and hi.size == n:
                lo, hi = close_open_sides(base, lo, hi)
                down = np.where(lo > -_OPEN_SIDE, np.abs(self._x - lo), reach)
                up = np.where(hi < _OPEN_SIDE, np.abs(hi - self._x), reach)
                self._dist = np.maximum(down, up)
        self._box: Any = None

    def slack(
        self,
        row: Optional[int],
        func_val: float,
        grad: np.ndarray,
        tol: Optional[float] = None,
    ) -> float:
        """See :func:`tangent_slack`.

        ``tol`` replaces the largest cheap bound accepted, for a caller whose tangent is
        not a cut of its own but one term of a weighted sum (a Lagrangian, #2798). The
        value error is then charged at a zero gradient too, where a cut would be dropped.
        """
        g = np.asarray(grad, dtype=np.float64).ravel()
        nz = np.flatnonzero(g)
        if nz.size == 0 and tol is None:
            return 0.0
        if g.size != self._x.size:
            return self._few_ulps(func_val, g, nz)
        negligible = _NEGLIGIBLE_SHIFT * float(np.max(np.abs(g[nz]))) if tol is None else tol
        maj = self._state.majorant(row)
        if maj is not None:
            (norm, degree, ops), cols = maj
            size = max(1.0, float(np.max(np.abs(self._x[cols]))))
            gamma = (4 * ops + 8) * FLOAT_EPS
            # sum_j |d p~ / d x_j| <= degree * norm * size**(degree - 1), so the slope
            # errors together carry at most that times the longest distance.
            try:
                a_priori = (
                    gamma
                    * norm
                    * size ** max(degree - 1, 0)
                    * (size + degree * float(np.max(self._dist[cols])))
                )
            except OverflowError:
                a_priori = math.inf
            if a_priori <= negligible:
                # At an integer point the evaluator often does not round at all, and a
                # tangent that is exact must stay exact: at an optimum of 0 a master
                # already uses the whole absolute gap on its own row tolerance.
                at = self._x[cols]
                if np.array_equal(at, np.rint(at)):
                    run = self._state.running(row)
                    sign = -1.0 if row is None and self._state.sources[2] else 1.0
                    exact = (
                        None
                        if run is None
                        else run.exact_error(self._x, self._dist, sign * func_val, sign * g)
                    )
                    if exact is not None:
                        return exact
                return a_priori
        run = self._state.running(row)
        if run is not None:
            err = run.bound(self._x, self._dist)
            if err is not None and err <= negligible:
                return err
        expr = self._state.expression(row)
        if expr is not None:
            err = self._enclosed(expr, row is None, func_val, g)
            if err is not None:
                return err
        return self._few_ulps(func_val, g, nz)

    def _enclosed(
        self, expr: Expression, objective: bool, func_val: float, g: np.ndarray
    ) -> Optional[float]:
        from discopt.solvers.convex_node_bound import _enclosure_error, _point_box

        model, _obj, negate, _rows = self._state.sources
        if self._box is None:
            self._box = _point_box(model, self._x) or False
        if self._box is False:
            return None
        err = _enclosure_error(
            expr, model, self._box, func_val, g, self._dist, negate=objective and negate
        )
        return None if err is None else float(err)

    def _few_ulps(self, func_val: float, g: np.ndarray, nz: np.ndarray) -> float:
        a = np.abs(g[nz])
        mag = abs(func_val) + float(a.sum())
        if g.size == self._x.size:
            mag += float(a @ np.abs(self._x[nz])) + float(a @ self._dist[nz])
        return ROUNDOFF_OPS * FLOAT_EPS * mag


def tangent_slack(
    evaluator: Any,
    row: Optional[int],
    x: np.ndarray,
    func_val: float,
    grad: np.ndarray,
    bounds: Optional[tuple] = None,
) -> float:
    """How far a tangent of evaluator row ``row`` at ``x`` must be relaxed for the
    rounding in ``func_val`` and ``grad``; ``row=None`` is the objective.

    ``func_val``/``grad`` are the evaluator's values at ``x``. ``bounds`` is the box the
    cut is used on (default: the evaluator's). ``inf`` means the error has no bound and
    the cut must be omitted. The rounding of ``grad.x - func_val`` is separate
    (:func:`tangent_rhs`). See the module docstring for what is and is not covered.
    """
    return TangentErrors(evaluator, x, bounds).slack(row, func_val, grad)
