"""Squared-form second-order cone rewrite (issue #1933).

MIQCP modeling layers (Gurobi, CPLEX and SCIP conventions; pycse's MIP export,
Pyomo models handed over through ``.nl``) write a Lorentz cone in *squared* form:

    sum_i w_i * a_i(x)**2 + c  <=  k * t(x)**2,      t(x) >= 0

with ``a_i`` arbitrary, ``w_i > 0``, ``c >= 0``, ``k > 0`` and ``t`` affine. The
function ``q - k t**2`` is not convex, so the curvature walker (correctly) cannot
prove the row convex, although the *set* it defines is a cone. The equivalent
norm form is proven convex by the walker's ``sqrt(||A x + b||**2)`` rule.

This pass rewrites the row to

    sqrt(sum_i w_i * a_i(x)**2 + c)  <=  sqrt(k) * t(x)

Rotated cones (#2387)
---------------------
The *rotated* Lorentz cone ``sum_i w_i a_i(x)**2 + c <= k * y(x) * z(x)``, with
``y`` and ``z`` affine and both nonnegative on the box, is the form perspective
reformulations produce: MINLPLib's ``squfl*persp`` rows are ``x**2 <= s * b``
with ``b`` binary. Since ``4 y z = (y + z)**2 - (y - z)**2``, the row is the same
set as

    sqrt((4/k) * (sum_i w_i a_i(x)**2 + c) + (y - z)**2)  <=  y + z

(square both sides, using ``y + z >= 0``). The premises are the same structural
proofs as for the squared form, applied to both factors, and the rewritten row is
again kept only when the walker proves it convex. ``y == z`` is the squared form
and is read as that.

Exactness
---------
Write ``q = sum_i w_i a_i**2 + c``. Every summand is nonnegative by construction
(a positive weight times a square, or a nonnegative constant), so ``q >= 0``
everywhere, and ``t >= 0`` on the declared box (an outward bound on the affine
form over the box, :func:`_affine_box_lower_bound`). For
``u, v >= 0``, ``u <= v  <=>  sqrt(u) <= sqrt(v)``; with ``u = q`` and
``v = k t**2`` that is ``q <= k t**2  <=>  sqrt(q) <= sqrt(k) * t``. The feasible
set is therefore unchanged on the box, which the solve enforces as constraints.
Variable bounds are only ever tightened later, so the ``t >= 0`` premise cannot
be invalidated downstream.

The box is not always where ``t``'s sign is written. ``nd_netgen`` has free ``t``
with ``t = (s + b) / 2`` and ``s, b >= 0`` in a linear row. Every feasible point
then has ``t >= 0``, and the equivalence above holds at each of them, so the two
rows still cut out the same feasible set (:class:`_RowBounds`, #2894). Nothing
downstream has to keep that linear row: the norm row implies ``t >= 0`` itself.

Both premises are structural proofs, not tolerances: a row with a linear term, a
negative constant, more than one negatively weighted square, a non-affine ``t`` or
a ``t`` not provably nonnegative is left untouched (the hyperbola
``x**2 - 1 <= s**2`` is one such nonconvex set). The rewrite is adopted only when
the curvature walker then proves the new row convex, so it never replaces a row
with one that is no easier to handle.

At the cone's apex (``q == 0``) the new row is not differentiable. The tape lowers
``sqrt`` of a sum of squares as a norm there, with the valid subgradient ``0``
(``_nl_expr_compiler._is_sum_of_squares``), so a solve that starts or ends at the
apex does not stop on an invalid number.

The rewritten row is a different *function*, so its multiplier is not the one the
caller's row has: ``Model.solve`` rescales the reported constraint duals back
(:func:`convert_squared_soc_duals`).

References
----------
Lobo, Vandenberghe, Boyd, Lebret (1998), "Applications of second-order cone
  programming," Linear Algebra Appl. -- the hyperbolic/squared-to-norm
  equivalence of Lorentz cone constraints.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy as _copy
import logging
import math
import os
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterator, Optional

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Expression,
    FunctionCall,
    IndexExpression,
    Model,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
)

from .convexity.patterns import (
    _box_bounds,
    _expr_struct_eq,
    _summed_vector_square_base,
    _total_scalar_variables,
)

_LOG = logging.getLogger(__name__)

#: Deterministic work allowance for one pass over a model (#1456: this runs
#: before branch and bound arms ``time_limit``). Units: one per expression node
#: the scan visits, plus, for a candidate cone, one per term of each sparse affine
#: extraction (its ``t``, or its rotated ``y`` and ``z``) and the row's term count
#: per curvature unit charged to its classification. Exhausting it stops the scan;
#: the rows already rewritten are kept, which stays exact because each row's
#: rewrite is independent of the others. Measured: a 5000-term cone over 5001
#: variables spends 5.0e4 units; squfl040-080persp (3200 rotated cones over 6440
#: variables) spends 1.7e5. Until #2387 each extraction was dense and charged
#: ``n_total``, so the pass cost rows x variables and stopped squfl010-080persp
#: after 617 of its 800 cone rows.
_QUAD_CONE_WORK_BUDGET = 50_000_000
_SOC_SCAN_WORK_BUDGET = 5_000_000


class _ScanExhausted(Exception):
    """The pass spent :data:`_SOC_SCAN_WORK_BUDGET`. Private: raised by
    :func:`_sum_terms` / :func:`_charge` and caught only by the pass driver."""


def _charge(work: Any, units: int) -> None:
    if work is not None and not work.spend(units):
        raise _ScanExhausted


def _split_const_factors(expr: Expression) -> tuple[float, Optional[Expression]]:
    """``(k, core)`` with ``expr == k * core``, peeling scalar ``Constant`` factors.

    ``core`` is ``None`` when ``expr`` is a scalar constant. Unlike
    :func:`~discopt._relax.convexity.patterns._split_const_mul` this never folds a
    ``Parameter``: the rewritten row bakes the weights in as numbers, and a
    parameter's value may change between solves. A ``Parameter`` factor stays in
    ``core``, which is then not a square and the row is declined.
    """
    if isinstance(expr, Constant):
        v = np.asarray(expr.value)
        return (float(v), None) if v.ndim == 0 else (1.0, expr)
    if isinstance(expr, BinaryOp) and expr.op == "*":
        kl, cl = _split_const_factors(expr.left)
        kr, cr = _split_const_factors(expr.right)
        if cl is None and cr is None:
            return kl * kr, None
        if cl is None:
            return kl * kr, cr
        if cr is None:
            return kl * kr, cl
        if cl is expr.left and cr is expr.right:
            return kl * kr, expr
        return kl * kr, BinaryOp("*", cl, cr)
    return 1.0, expr


def _square_base(core: Expression) -> Optional[Expression]:
    """``b`` when ``core`` is ``b**2`` or ``b*b`` (structurally equal factors).

    Also accepts ``dm.sum(v**2)`` / ``dm.sum(v*v)`` (a full reduction), returning
    the summed node itself: a sum of squares is nonnegative too. Returns ``None``
    for anything else.
    """
    if isinstance(core, SumExpression):
        return core if _summed_vector_square_base(core) is not None else None
    if not isinstance(core, BinaryOp):
        return None
    if core.op == "**" and isinstance(core.right, Constant):
        p = np.asarray(core.right.value)
        if p.ndim == 0 and float(p) == 2.0:
            return core.left
        return None
    if core.op == "*" and _expr_struct_eq(core.left, core.right):
        return core.left
    return None


def _sum_terms(
    expr: Expression, sign: float, work: Any = None
) -> Iterator[tuple[float, Expression]]:
    """``(scale, term)`` over the ``+``/``-``/``neg``/n-ary-sum tree at ``expr``.

    The same reading as :func:`~discopt._relax.convexity.patterns._flatten_sum_terms`,
    but iterative and lazy: this scan runs on every row of every solve, ``.nl``
    rows carry ``+`` chains thousands deep (#1520), and a row stops being a
    candidate at its first term that is not a square.
    """
    stack = [(expr, sign)]
    while stack:
        node, scale = stack.pop()
        _charge(work, 1)
        if isinstance(node, BinaryOp) and node.op in ("+", "-"):
            stack.append((node.right, scale if node.op == "+" else -scale))
            stack.append((node.left, scale))
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -scale))
        elif isinstance(node, SumOverExpression):
            stack.extend((t, scale) for t in reversed(node.terms))
        else:
            yield scale, node


def _contains_parameter(expr: Expression) -> bool:
    """Does ``expr`` reference a ``Parameter`` (whose value may change between solves)?"""
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, Parameter):
            return True
        if isinstance(node, BinaryOp):
            stack.extend((node.left, node.right))
        elif isinstance(node, UnaryOp):
            stack.append(node.operand)
        elif isinstance(node, IndexExpression):
            stack.append(node.base)
        elif isinstance(node, SumExpression):
            stack.append(node.operand)
        elif isinstance(node, SumOverExpression):
            stack.extend(node.terms)
    return False


@dataclass(frozen=True)
class SquaredSocRow:
    """One rewritten row, with what :func:`convert_squared_soc_duals` needs.

    ``t(x) = t_val @ x_flat[t_idx] + t_const`` over the model's variables in
    declaration order (sparse: a dense row per cone costs rows x variables);
    ``sign`` is ``+1`` for a ``q - k t**2 <= 0`` row and ``-1``
    for ``k t**2 - q >= 0``. At an active row the caller's multiplier is
    ``sign * lambda_norm / (dual_scale * t(x))``. For the squared form
    ``dual_scale = 2 sqrt(k)`` and ``t`` is the cone's ``t``. For the rotated form
    (#2387) ``dual_scale = k / 2`` and ``t = y + z``, the right-hand side of the
    norm row.
    """

    index: int
    key: str
    sign: float
    dual_scale: float
    t_idx: np.ndarray
    t_val: np.ndarray
    t_const: float
    form: str = "squared"
    #: Found by the generic detector (:mod:`.quadratic_cone`), or a row its dual
    #: reduction turned into an equality: kept only when the rewritten model is
    #: proven convex (:func:`_keep_generic_rows_only_if_convex`).
    generic: bool = False


#: A sparse scalar affine form ``val @ x_flat[idx] + const``.
_Affine = tuple[np.ndarray, np.ndarray, float]


def _sparse_affine(expr: Expression, model: Model, work: Any) -> Optional[_Affine]:
    """``expr`` as a sparse affine form, or ``None`` when it is not affine."""
    from .convexity.linear_context import _affine_terms

    terms = _affine_terms(expr, model, _total_scalar_variables(model))
    if terms is None:
        return None
    coeffs, const = terms
    _charge(work, len(coeffs) + 1)
    idx = np.fromiter(coeffs.keys(), dtype=np.int64, count=len(coeffs))
    val = np.fromiter(coeffs.values(), dtype=np.float64, count=len(coeffs))
    keep = val != 0.0
    return idx[keep], val[keep], float(const)


def _affine_box_lower_bound(aff: _Affine, model: Model) -> Optional[Fraction]:
    """Exact minimum of a sparse affine form over the declared box, or ``None``
    when a contributing variable is unbounded in the needed direction (an
    infinite bound or the ``1e20`` sentinel).

    Exact (``Fraction``) rather than a float dot product, which can round a
    minimum a few ulps below zero up to ``>= 0`` and so admit a factor that is
    negative somewhere on the box (#2387 review).
    """
    from .quadratic_cone import _box_min_exact, _frac

    idx, val, const = aff
    lo_box, hi_box = _box_bounds(model)
    mn = _box_min_exact(np.asarray(idx, dtype=np.int64), [_frac(v) for v in val], lo_box, hi_box)
    if mn is None or not math.isfinite(const):
        return None
    return mn + Fraction(float(const))


_ROW_SIGN_FLAG = "DISCOPT_SOC_ROW_SIGN"


def _row_sign_enabled() -> bool:
    """Whether a cone's sign may be read off a linear row (default on; ``=0`` opts out)."""
    return os.environ.get(_ROW_SIGN_FLAG, "1") != "0"


class _RowBounds:
    """What one linear row, over the declared box, implies about an open variable.

    ``lower(j)`` is ``max`` over the linear rows holding ``x_j`` of the bound each gives
    when its other variables sit at their worst declared bound, in exact arithmetic on
    the row's float coefficients as ``_affine_terms`` returns them (a coefficient the
    model writes as ``0.1 * 3`` has been rounded once by then).
    One step, not a fixpoint: a bound found here is not fed back. The rows are read at
    the first question, so a model whose cones are signed by the box pays nothing.
    """

    def __init__(self, model: Model) -> None:
        self._model = model
        #: column -> ``[(coefficients, constant, is_equality)]`` for ``a.x + c <= 0``.
        self._rows: Optional[dict[int, list[tuple[dict[int, float], float, bool]]]] = None
        self._memo: dict[tuple[int, bool], Optional[Fraction]] = {}

    def _read(self, work: Any) -> dict[int, list[tuple[dict[int, float], float, bool]]]:
        from .convexity.linear_context import _affine_terms
        from .tangent_rounding import is_affine_expression

        if self._rows is None:
            rows: dict[int, list[tuple[dict[int, float], float, bool]]] = {}
            lo, hi = _box_bounds(self._model)
            n = _total_scalar_variables(self._model)
            for c in self._model._constraints:
                if not isinstance(c, Constraint) or c.sense not in ("<=", ">=", "=="):
                    continue
                if getattr(c.body, "shape", ()) not in ((), (1,)):
                    continue
                if not is_affine_expression(c.body) or _contains_parameter(c.body):
                    continue
                terms = _affine_terms(c.body, self._model, n)
                if terms is None:
                    continue
                coeffs, const = terms
                _charge(work, len(coeffs) + 1)
                if not math.isfinite(const) or not all(map(math.isfinite, coeffs.values())):
                    continue
                if c.sense == ">=":
                    coeffs, const = {j: -a for j, a in coeffs.items()}, -const
                entry = (coeffs, float(const), c.sense == "==")
                for j, a in coeffs.items():
                    # Only an open variable is ever asked about.
                    if a != 0.0 and not (abs(lo[j]) < 1e20 and abs(hi[j]) < 1e20):
                        rows.setdefault(j, []).append(entry)
            self._rows = rows
        return self._rows

    def bound(self, j: int, lower: bool, work: Any) -> Optional[Fraction]:
        """The implied lower (or upper) bound on ``x_j``, ``None`` when no row gives one."""
        from .quadratic_cone import _box_min_exact, _frac

        key = (j, lower)
        if key in self._memo:
            return self._memo[key]
        lo, hi = _box_bounds(self._model)
        best: Optional[Fraction] = None
        for coeffs, const, is_eq in self._read(work).get(j, ()):
            for sgn in (1.0, -1.0) if is_eq else (1.0,):
                # sgn * (a_j x_j + rest + c) <= 0. A lower bound needs sgn * a_j < 0.
                aj = sgn * coeffs[j]
                if (aj < 0.0) is not lower:
                    continue
                _charge(work, len(coeffs))
                others = [k for k in coeffs if k != j]
                rest = _box_min_exact(
                    np.asarray(others, dtype=np.int64),
                    [_frac(sgn * coeffs[k]) for k in others],
                    lo,
                    hi,
                )
                if rest is None:
                    continue
                b = -(rest + Fraction(sgn * const)) / _frac(aj)
                if best is None or (b > best if lower else b < best):
                    best = b
        self._memo[key] = best
        return best


def _affine_row_lower_bound(
    aff: _Affine, model: Model, rows: _RowBounds, work: Any
) -> Optional[Fraction]:
    """:func:`_affine_box_lower_bound`, asking ``rows`` about each open variable."""
    from .quadratic_cone import _frac

    idx, val, const = aff
    if not math.isfinite(const):
        return None
    lo, hi = _box_bounds(model)
    total = Fraction(float(const))
    for j, a in zip(np.asarray(idx).tolist(), np.asarray(val).tolist(), strict=True):
        end = lo[j] if a > 0 else hi[j]
        if math.isfinite(end) and abs(end) < 1e20:
            total += _frac(a) * _frac(end)
            continue
        b = rows.bound(j, a > 0, work)
        if b is None:
            return None
        total += _frac(a) * b
    return total


def _nonneg_scalar_affine(
    expr: Expression, model: Model, work: Any, rows: Optional[_RowBounds] = None
) -> Optional[_Affine]:
    """``expr``'s sparse affine form when it is a scalar, parameter-free affine
    form that is ``>= 0`` on the box, or, with ``rows``, at every point of the box that
    satisfies the linear rows; otherwise ``None``."""
    if getattr(expr, "shape", None) != () or _contains_parameter(expr):
        return None
    aff = _sparse_affine(expr, model, work)
    if aff is None:
        return None
    lb = _affine_box_lower_bound(aff, model)
    if lb is None and rows is not None:
        lb = _affine_row_lower_bound(aff, model, rows, work)
    return aff if lb is not None and lb >= 0.0 else None


def _squared_soc_row(
    c: Constraint, model: Model, work: Any = None, rows: Optional[_RowBounds] = None
) -> Optional[tuple[Constraint, float, float, _Affine, str, tuple[_Affine, ...]]]:
    """``(row, sign, dual_scale, t, form, factors)`` for the norm form of ``c``, or ``None``.

    ``form`` is ``"squared"`` (``q <= k t**2``) or ``"rotated"`` (``q <= k y z``,
    #2387). ``factors`` holds the sparse affine forms on the right-hand side,
    ``(t,)`` or ``(y, z)``, and ``t`` is the norm row's right-hand side (``t`` or
    ``y + z``). See :class:`SquaredSocRow` for ``dual_scale``. ``rows`` lets a linear row
    prove a factor nonnegative where the box does not.
    """
    if c.sense == "<=":
        sign = 1.0
    elif c.sense == ">=":
        sign = -1.0
    else:
        return None
    # A scalar row only: the dual conversion (and ``t``'s scalar check) read one
    # multiplier per row. A vector row ``x**2 <= t**2`` is not proven convex
    # today, but nothing here should depend on that.
    if getattr(c.body, "shape", ()) not in ((), (1,)):
        return None
    positive: list[tuple[float, Expression]] = []
    const = 0.0
    # The cone's single negative term: ``(k, (t,))`` for ``-k t**2`` or
    # ``(k, (y, z))`` for the rotated ``-k y z`` (#2387).
    neg: Optional[tuple[float, tuple[Expression, ...]]] = None
    for scale, term in _sum_terms(c.body, sign, work):
        k, core = _split_const_factors(term)
        w = scale * k
        if core is None:
            const += w
            continue
        if w == 0.0 or not math.isfinite(w):
            return None
        base = _square_base(core)
        if base is not None and w > 0.0:
            positive.append((w, core))
            continue
        # A negative term: the cone's ``-k t**2`` or its rotated ``-k y z``.
        # Exactly one, and every factor must be a scalar affine form that is
        # nonnegative on the box, with no parameter whose later value could make
        # it negative. Anything else (a linear term, a positive product) is not
        # this form.
        if w > 0.0 or neg is not None or isinstance(core, SumExpression):
            return None
        if base is not None:
            factors: tuple[Expression, ...] = (base,)
        elif isinstance(core, BinaryOp) and core.op == "*":
            factors = (core.left, core.right)
        else:
            return None
        affs = []
        for f in factors:
            aff = _nonneg_scalar_affine(f, model, work, rows)
            if aff is None:
                return None
            affs.append(aff)
        neg = (-w, factors)
        neg_affs = tuple(affs)
    # The cone needs its negative term and at least one square on the other side
    # (``c <= k t**2`` alone is the linear ``sqrt(c) <= sqrt(k) t``, not a cone).
    if neg is None or not positive or not math.isfinite(const) or const < 0.0:
        return None
    k, factors = neg

    def _weighted_q(mult: float) -> Expression:
        terms = [(mult * w, core) for w, core in positive]
        q: Expression = terms[0][1] if terms[0][0] == 1.0 else terms[0][0] * terms[0][1]
        for w, core in terms[1:]:
            q = q + (core if w == 1.0 else w * core)
        if const > 0.0:
            q = q + mult * const
        return q

    if len(factors) == 1:
        (t,) = factors
        sqrt_k = math.sqrt(k)
        rhs: Expression = t if k == 1.0 else sqrt_k * t
        row = Constraint(
            body=FunctionCall("sqrt", _weighted_q(1.0)) - rhs, sense="<=", rhs=0.0, name=c.name
        )
        return row, sign, 2.0 * sqrt_k, neg_affs[0], "squared", neg_affs
    # Rotated: q <= k y z with y, z >= 0. Since 4 y z = (y + z)**2 - (y - z)**2,
    # q <= k y z  <=>  (4/k) q + (y - z)**2 <= (y + z)**2  <=>  (y + z >= 0)
    # sqrt((4/k) q + (y - z)**2) <= y + z.
    y, z = factors
    q = _weighted_q(4.0 / k) + (y - z) ** 2
    t = y + z
    row = Constraint(body=FunctionCall("sqrt", q) - t, sense="<=", rhs=0.0, name=c.name)
    (iy, vy, cy), (iz, vz, cz) = neg_affs
    t_aff = (np.concatenate([iy, iz]), np.concatenate([vy, vz]), cy + cz)
    return row, sign, k / 2.0, t_aff, "rotated", neg_affs


def _term_count(body: Expression) -> int:
    """Terms of the rewritten row: the ``sqrt`` argument's summands, plus ``t``."""
    count = 1
    stack = [body]
    while stack:
        node = stack.pop()
        if isinstance(node, BinaryOp) and node.op in ("+", "-"):
            stack.extend((node.left, node.right))
        elif isinstance(node, FunctionCall):
            stack.extend(node.args)
        else:
            count += 1
    return count


def rewrite_squared_soc_rows(
    model: Model, deadline: Optional[Callable[[], bool]] = None, *, generic: bool = True
) -> tuple[Model, list[SquaredSocRow]]:
    """Rewrite squared-form second-order cone rows to their norm form.

    ``generic=False`` keeps the generic detector (:mod:`.quadratic_cone`) off for
    this call whatever ``DISCOPT_QUAD_CONE_DETECT`` says; the solver passes it
    when the model is bound for an engine that reads the rows as written.

    Returns ``(model, rows)``. When no row matches (see the module docstring), the
    caller's model is returned unchanged with ``rows == []``. Otherwise a shallow
    copy is returned with a fresh ``_constraints`` list in which each rewritten
    row is a new ``Constraint`` (same name, same position); the caller's objects
    are never mutated. A row is replaced only when ``t`` depends on a variable
    (otherwise ``q <= k c**2`` is a convex quadratic as written) and the
    rewritten row is proven convex.

    Two bounds (#1456): the deterministic :data:`_SOC_SCAN_WORK_BUDGET`, and
    ``deadline``, the solve's ``PresolveDeadline.abandon_hook`` -- checked once
    per row, the outer loop. When it fires the pass discards everything it
    rewrote and returns ``(model, [])``, the "found nothing" outcome.

    The curvature walks recurse one frame per node, so they run with the same
    size-scaled recursion headroom as :func:`~discopt._relax.convexity.classify_model`.
    """
    from .convexity.rules import _recursion_headroom_need, _run_with_deep_recursion
    from .factorable_reform import _max_expr_node_count

    if not model._constraints:
        # Nothing to scan (a fast-API model keeps its affine rows in builder
        # blocks, outside ``_constraints``): the pass would return ``(model, [])``,
        # after starting the large-stack worker its size estimate asks for, ~0.5 ms
        # on a 1,950-column LP (#2706).
        return model, []

    # No row of degree two or more: neither pass has anything to match, and proving
    # that row by row cost 4.5 s on 57,692 linear rows (#2793). The degree walk is
    # memoised, and the solve needs its answer anyway.
    from discopt.modeling.core import _is_fast_linear_quadratic_family

    if _is_fast_linear_quadratic_family(model):
        return model, []

    # #2387: the model-size estimate misses a small model with one deep row: the
    # cone detector's ``distribute_products`` recursed past the default limit on
    # hadamard_6, autocorr_bern* and edgecross10-* when this ran outside a solve
    # (a solve already raises the limit by the deepest body, ``solver.py``). Size
    # by that body too; the count is memoised by body identity.
    deepest = _max_expr_node_count(model)
    by_depth = min(4000 + 8 * deepest, 1_000_000) if deepest > 100 else 0
    new_model, rows = _run_with_deep_recursion(
        lambda: _rewrite_squared_soc_rows_inner(model, deadline, generic),
        depth_need=max(_recursion_headroom_need(model), by_depth),
    )
    return _keep_generic_rows_only_if_convex(model, new_model, rows)


def _generic_can_make_model_convex(
    model: Model, qc: Any, deadline: Optional[float] = None
) -> Optional[list[bool]]:
    """Pre-gate for the generic detector: every row the classifier leaves
    unproven must at least be a cone candidate (:func:`.quadratic_cone.cone_candidate`).

    The rows are kept only if the rewritten model is convex
    (:func:`_keep_generic_rows_only_if_convex`), and a nonconvex row that is no
    cone candidate makes that impossible -- so the per-row certificate LPs would
    be spent for nothing. Measured (#2387): nd_netgen-3000-1-1-b-b-ns_7 spent 78 s
    in the detector, radar-2000-10-a-6_lat_7 36 s, both then reverted. A model
    that is already convex needs no generic row either. The verdict is the
    solve's memoized classifier on the caller's model.

    Returns the classifier's constraint mask when the detector should run, else
    ``None``. The scan uses the mask to stop early: once an unproven row is left
    as it was (neither pass rewrote it), the model cannot become convex. Being a
    candidate is necessary, not sufficient -- on nd_netgen-3000-1-1-b-b-ns_7 every
    unproven row is one, and the 1,665 sheet LPs cost 71 s before the cutoff.

    ``deadline`` is the solve's deadline (a ``time.perf_counter()`` value, as
    :func:`_objective_can_be_convex` reads it), polled before each row's candidate
    test; past it this returns ``None`` (no generic detection), the "found
    nothing" outcome, and the scan's first per-row check of the pass's abandon
    hook then abandons the pass. A candidate test distributes the row's products
    up to the per-call term budget, about 1 s for a row over it: johnall's 192
    such rows cost 190 s here, before that check (#2462).
    """
    # Classification is not free (an LP solve must never pay it, #1712), and with
    # no cone candidate at all the detector can rewrite nothing: decide that from
    # the LP-free candidate test first.
    candidates: dict[int, bool] = {}

    def _is_candidate(i: int, c: Any) -> bool:
        if i not in candidates:
            if deadline is not None and time.perf_counter() >= deadline:
                raise _PreGateExpired
            candidates[i] = isinstance(c, Constraint) and qc.cone_candidate(c, model) is not None
        return candidates[i]

    try:
        return _generic_pre_gate(model, candidates, _is_candidate)
    except _PreGateExpired:
        _LOG.debug("generic cone pre-gate stopped: deadline")
        return None


def _generic_has_a_row(model: Model, qc: Any, row_bounds: Optional[_RowBounds] = None) -> bool:
    """Can the generic detector rewrite any row the structural pass leaves alone?

    The generic detector runs only on a row :func:`_squared_soc_row` does not
    match, and :func:`.quadratic_cone.detect_quadratic_cone` returns ``None`` for
    a row that is no :func:`.quadratic_cone.cone_candidate`. When no unmatched row
    is a candidate the detector can rewrite nothing, so the pre-gate's model
    classification (:func:`_generic_can_make_model_convex`) only costs time: 3.8
    s of a 5.5 s pass on squfl040-080persp, whose 3,200 cone rows are all
    structural. The answer is exact, so the rewrite is unchanged either way.

    The structural scan here spends its own copy of the pass's work budget; when
    it runs out the answer is ``True`` (run the pre-gate, as before). The
    candidate test polls the solve's deadline before each row, as the pre-gate's
    does (a test can cost about 1 s, #2462); past it the answer is ``False``,
    which is the pre-gate's own outcome there (no generic detection), and the
    pass then abandons at its first per-row deadline check.
    """
    from .objective_epigraph import WorkCounter

    deadline = getattr(model, "_solve_deadline", None)
    work = WorkCounter(_SOC_SCAN_WORK_BUDGET)
    for c in model._constraints:
        if not isinstance(c, Constraint):
            continue
        try:
            if _squared_soc_row(c, model, work, row_bounds) is not None:
                continue
        except _ScanExhausted:
            return True
        if deadline is not None and time.perf_counter() >= deadline:
            _LOG.debug("generic cone pre-check stopped: deadline")
            return False
        if qc.cone_candidate(c, model) is not None:
            return True
    return False


class _PreGateExpired(Exception):
    """The pass deadline fired inside :func:`_generic_can_make_model_convex`."""


def _generic_pre_gate(
    model: Model, candidates: dict[int, bool], _is_candidate: Callable[[int, Any], bool]
) -> Optional[list[bool]]:
    """The body of :func:`_generic_can_make_model_convex` past its set-up."""
    from discopt.solver import _classify_model_convexity

    if not any(_is_candidate(i, c) for i, c in enumerate(model._constraints)):
        return None
    known, is_convex, mask = _classify_model_convexity(
        model, failure_label="generic cone pre-gate convexity check failed"
    )
    if not known or is_convex or mask is None:
        return None
    for i, (ok, c) in enumerate(zip(mask, model._constraints, strict=True)):
        if ok:
            continue
        if not _is_candidate(i, c):
            return None
    # The rewrite touches rows only, so a model whose objective is not convex (in
    # the optimization sense) cannot become convex either, and the post-gate would
    # revert every row. Decide that before the sheet LPs: the same verdict
    # ``classify_model`` reaches on the objective, with the same linear context
    # for its sign premises. (With every row proven, ``is_convex`` False already
    # meant a nonconvex objective, and the loop above returned.)
    if not _objective_can_be_convex(model):
        return None
    return list(mask)


def _objective_can_be_convex(model: Model) -> bool:
    """The classifier's objective verdict (``_objective_is_convex``, certificate
    and exact-QP routes on), bounded by the solve deadline. Past the deadline the
    exact-QP route abstains, which reads as "not convex" and skips the detector."""
    from .convexity.linear_context import build_linear_context
    from .convexity.rules import _LINEAR_CONTEXT_KEY, _objective_is_convex

    cache: dict = {}
    ctx = build_linear_context(model)
    if ctx is not None:
        cache[_LINEAR_CONTEXT_KEY] = ctx
    return _objective_is_convex(
        model,
        cache,
        use_certificate=True,
        exact_qp=True,
        deadline=getattr(model, "_solve_deadline", None),
    )


def _keep_generic_rows_only_if_convex(
    model: Model, new_model: Model, rows: list[SquaredSocRow]
) -> tuple[Model, list[SquaredSocRow]]:
    """Undo the generic detector's rows unless they make the whole model convex.

    The generic rewrite is exact, but it only pays when a consumer exploits the
    convexity it exposes: the convex-MINLP route and the convex NLP path, both
    gated on the *model* being proven convex. In a model that stays nonconvex the
    spatial tree relaxes ``sqrt(quad) <= t`` factorably, through a concave
    ``sqrt``, where the row as written (``6.4 <= x0 x11`` on batch_nc) gets a
    McCormick relaxation that tightens with branching. Measured (#2387, 54
    instances where the detector fires, 60 s, ON vs OFF): every certificate gained
    (ndcc12persp, sssd08-04/12-05/15-04/18-06/20-04/25-04persp) is on a model the
    rewrite makes convex; the one lost (batch_nc) and the looser bound
    (pooling_epa1) are on models that stay nonconvex. The verdict is the solve's
    own memoized classifier, so the router reuses it. Structural rows (#1933) are
    kept either way: they are the shipped default and are not what was measured.
    """
    if not any(r.generic for r in rows):
        return new_model, rows
    from discopt.solver import _classify_model_convexity

    known, is_convex, _ = _classify_model_convexity(
        new_model, failure_label="generic cone rewrite convexity check failed"
    )
    if known and is_convex:
        return new_model, rows
    kept = [r for r in rows if not r.generic]
    _LOG.debug(
        "generic cone rewrite: %d row(s) undone, the rewritten model is not proven convex",
        len(rows) - len(kept),
    )
    if not kept:
        return model, []
    constraints = list(new_model._constraints)
    for r in rows:
        if r.generic:
            constraints[r.index] = model._constraints[r.index]
    out = _copy.copy(new_model)
    out._constraints = constraints
    setattr(out, "_convexity_classification_cache", None)
    return out, kept


def _rewrite_squared_soc_rows_inner(
    model: Model, deadline: Optional[Callable[[], bool]], allow_generic: bool = True
) -> tuple[Model, list[SquaredSocRow]]:
    from .convexity import classify_constraint
    from .objective_epigraph import WorkCounter

    new_constraints: Optional[list] = None
    rows: list[SquaredSocRow] = []
    cache: dict = {}
    work = WorkCounter(_SOC_SCAN_WORK_BUDGET)
    # The generic detector (#2387, :mod:`.quadratic_cone`) has its own budget:
    # its LP certificates must not starve the structural pass.
    from . import quadratic_cone as _qc

    row_bounds = _RowBounds(model) if _row_sign_enabled() else None

    proven = (
        _generic_can_make_model_convex(model, _qc, getattr(model, "_solve_deadline", None))
        if allow_generic and _qc.enabled() and _generic_has_a_row(model, _qc, row_bounds)
        else None
    )
    generic = proven is not None
    qc_work = WorkCounter(_QUAD_CONE_WORK_BUDGET)
    qc_state: dict[str, Any] = {}

    def _get_ls() -> Any:
        if "ls" not in qc_state:
            ls = _qc.build_linear_system(model, qc_work)
            ls.reducible = _qc.find_reducible_rows(model, ls, qc_work)
            qc_state["ls"] = ls
        return qc_state["ls"]

    def _get_expr() -> Any:
        # Built once: ``setdefault(k, f())`` evaluates ``f()`` on every call, and
        # this table walks every variable (gams05: 5,707 rows x 7,093 columns,
        # 19.7 s of a 33 s pass).
        if "expr" not in qc_state:
            qc_state["expr"] = _qc.flat_scalar_expr(model)
        return qc_state["expr"]

    def _left_unproven(j: int) -> bool:
        # Row ``j`` was unproven and is still the caller's row: the rewritten model
        # cannot classify convex, so ``_keep_generic_rows_only_if_convex`` would
        # undo every generic row. Stop paying for their certificates.
        assert proven is not None
        if proven[j]:
            return False
        return new_constraints is None or new_constraints[j] is model._constraints[j]

    reduced: set[int] = set()
    for i, c in enumerate(model._constraints):
        if generic and i > 0 and _left_unproven(i - 1):
            _LOG.debug("generic cone scan stopped at row %d: row %d stays unproven", i, i - 1)
            generic = False
        if deadline is not None and deadline():
            return model, []  # time limit spent: abandon wholesale
        if not isinstance(c, Constraint):
            continue
        try:
            found = _squared_soc_row(c, model, work, row_bounds)
            if found is None:
                if generic:
                    try:
                        cone = _qc.detect_quadratic_cone(
                            c,
                            model,
                            _get_ls,
                            qc_work,
                            _get_expr(),
                        )
                    except _ScanExhausted:
                        _LOG.debug("generic cone scan stopped at row %d: budget spent", i)
                        generic = False
                        cone = None
                    if cone is not None and classify_constraint(cone.row, model, cache):
                        if new_constraints is None:
                            new_constraints = list(model._constraints)
                        new_constraints[i] = cone.row
                        reduced.update(cone.reduced_rows)
                        rows.append(
                            SquaredSocRow(
                                index=i,
                                key=c.name if c.name else f"c{i}",
                                sign=cone.sign,
                                dual_scale=2.0 * math.sqrt(cone.k),
                                t_idx=cone.t_idx,
                                t_val=cone.t_val,
                                t_const=0.0,
                                form="squared",
                                generic=True,
                            )
                        )
                continue
            new, sign, dual_scale, t, form, factors = found
            # The classification walk.
            _charge(work, 8 * _term_count(new.body))
        except _ScanExhausted:
            _LOG.debug(
                "squared-SOC scan stopped at row %d of %d: work budget spent",
                i,
                len(model._constraints),
            )
            break
        if any(f[0].size == 0 for f in factors):
            # A constant factor: ``q <= k c**2`` (a ball) or ``q <= k c z`` is a
            # convex quadratic row as written, better left to the quadratic
            # routes. This is the structural stand-in for classifying the
            # original row, which costs an eigendecomposition on the support
            # (9 s on a 5000-term cone).
            continue
        if not classify_constraint(new, model, cache):
            continue
        if new_constraints is None:
            new_constraints = list(model._constraints)
        new_constraints[i] = new
        rows.append(
            SquaredSocRow(
                index=i,
                key=c.name if c.name else f"c{i}",
                sign=sign,
                dual_scale=dual_scale,
                t_idx=t[0],
                t_val=t[1],
                t_const=t[2],
                form=form,
            )
        )
    if new_constraints is None:
        return model, []
    for ci in sorted(reduced):
        # The dual reduction (:mod:`.quadratic_cone` docstring): a down-locked
        # variable's one linear row is tight at an optimum, so it may be an
        # equality; a cone's sheet certificate above relied on that.
        old_row = new_constraints[ci]
        new_constraints[ci] = Constraint(body=old_row.body, sense="==", rhs=0.0, name=old_row.name)
        rows.append(
            SquaredSocRow(
                index=ci,
                key=old_row.name if old_row.name else f"c{ci}",
                sign=0.0,
                dual_scale=0.0,
                t_idx=np.zeros(0, dtype=np.int64),
                t_val=np.zeros(0),
                t_const=0.0,
                form="reduced",
                generic=True,
            )
        )
    new_model = _copy.copy(model)
    new_model._constraints = new_constraints
    # A memoized verdict belongs to the rows it was computed on.
    setattr(new_model, "_convexity_classification_cache", None)
    return new_model, rows


def rewrite_squared_soc(
    model: Model, deadline: Optional[Callable[[], bool]] = None
) -> tuple[Model, bool]:
    """:func:`rewrite_squared_soc_rows`, returning ``(model, changed)``."""
    new_model, rows = rewrite_squared_soc_rows(model, deadline)
    return new_model, bool(rows)


# The rows a solve rewrote, keyed by the model it was called with, so
# ``Model.solve`` can report constraint duals for the rows the caller wrote.
_SOC_ROW_SINK: contextvars.ContextVar[Optional[dict[int, list[SquaredSocRow]]]] = (
    contextvars.ContextVar("discopt_squared_soc_rows", default=None)
)


@contextlib.contextmanager
def collect_squared_soc_rows() -> Iterator[dict[int, list[SquaredSocRow]]]:
    """Within this block, record every solve's rewritten rows by ``id(model)``."""
    sink: dict[int, list[SquaredSocRow]] = {}
    token = _SOC_ROW_SINK.set(sink)
    try:
        yield sink
    finally:
        _SOC_ROW_SINK.reset(token)


def record_squared_soc_rows(model: Model, rows: list[SquaredSocRow]) -> None:
    """Record ``rows`` (rewritten on ``model``) into the active collector, if any."""
    sink = _SOC_ROW_SINK.get()
    if sink is not None and rows:
        sink.setdefault(id(model), []).extend(rows)


def convert_squared_soc_duals(result: Any, model: Model, rows: list[SquaredSocRow]) -> None:
    """Rescale ``result.constraint_duals`` from the norm rows to the rows the caller wrote.

    With ``g = sign * (q - k t**2)`` the caller's body and ``h = sqrt(q) - sqrt(k) t``
    the solved one, ``q - k t**2 = h * (sqrt(q) + sqrt(k) t)``, so where ``h = 0``
    ``grad g = sign * 2 sqrt(k) t * grad h`` and the multiplier that gives the same
    stationarity term is ``lambda_g = sign * lambda_h / (2 sqrt(k) t)``. For the
    rotated form (#2387), ``g = sign * (q - k y z)`` and
    ``h = sqrt(q' + (y - z)**2) - (y + z)`` with ``q' = 4 q / k``, so
    ``g = sign * (k/4) * h * (sqrt(q' + (y - z)**2) + y + z)`` and where ``h = 0``
    ``lambda_g = sign * lambda_h / ((k/2) (y + z))``. Both cases are
    ``sign * lambda_h / (dual_scale * t)`` with the row's ``dual_scale`` and ``t``.
    An inactive row has a zero multiplier in both forms. At the cone's apex (``t = 0``) the
    caller's row has ``grad g = 0`` and no finite multiplier: a nonzero ``lambda_h``
    there cannot be translated, so the constraint duals are withheld (set to
    ``None``) rather than reported against the wrong row.
    """
    duals = getattr(result, "constraint_duals", None)
    if not duals or not rows:
        return
    if any(row.form == "reduced" for row in rows):
        # A row made an equality by the dual reduction (#2387) has a multiplier
        # of either sign, which the caller's inequality cannot carry.
        _LOG.warning(
            "Duals withheld (#2387): presolve tightened a linear row to an equality "
            "by a dual reduction; its multiplier is not the row you wrote."
        )
        result.constraint_duals = None
        return
    x = getattr(result, "x", None)
    if not x:
        result.constraint_duals = None
        return
    x_flat = np.concatenate(
        [np.asarray(x[v.name], dtype=np.float64).ravel() for v in model._variables]
    )
    for row in rows:
        lam = duals.get(row.key)
        if lam is None:
            continue
        lam_f = float(np.asarray(lam, dtype=np.float64).reshape(()))
        if lam_f == 0.0:
            continue
        t_val = float(row.t_val @ x_flat[row.t_idx]) + row.t_const
        if not t_val > 0.0:
            _LOG.warning(
                "Duals withheld (#1933): row %r was solved in its norm form and is "
                "active at the cone's apex (t = %g), where the squared form you "
                "wrote has no finite multiplier.",
                row.key,
                t_val,
            )
            result.constraint_duals = None
            return
        duals[row.key] = np.asarray(row.sign * lam_f / (row.dual_scale * t_val)).reshape(
            np.shape(lam)
        )


__all__ = [
    "SquaredSocRow",
    "collect_squared_soc_rows",
    "convert_squared_soc_duals",
    "record_squared_soc_rows",
    "rewrite_squared_soc",
    "rewrite_squared_soc_rows",
]
