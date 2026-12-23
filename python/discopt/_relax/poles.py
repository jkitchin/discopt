"""Poles of the objective inside the declared box (#1493).

``min 1/x`` over ``x in [-5, 5]`` has no dual bound on any box that contains
``x = 0``: the objective is unbounded below as ``x -> 0-``. The relaxation layer
correctly refuses to bound it -- the ratio envelope keeps an infinite interval
floor -- so the spatial B&B stops with a feasible point and no bound. That exit
is honest under :mod:`discopt.status` (state 3, "feasible, no bound"; ``unbounded``
means *certified* unboundedness, which a relaxation cannot prove at a pole), but
the diagnostic it produced was not: it blamed "a nonlinear term with no envelope"
and advised an epigraph reformulation, which cannot help at a pole. This module
finds the actual cause so the solve can say it.

Only *detection* lives here. It changes no bound, no box and no status.

A denominator whose range over the variable box holds 0 may still be kept away
from 0 by the constraints -- #1616 A-04: ``n_i / sum(n)`` with ``n >= 0`` and a
balance ``n0 + n2 + n4 == 1``, so ``sum(n) >= 1`` at every feasible point. The
relaxation bounds each term on the box, so it still cannot bound the objective,
but "a pole inside the box" is then the wrong account of why. For an affine
denominator :func:`objective_poles` therefore also reports the range an LP over
the model's linear rows implies, and :func:`describe_poles` says which it is.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    Model,
    SumExpression,
    SumOverExpression,
    UnaryOp,
)


@dataclass(frozen=True)
class ObjectivePole:
    """One singular objective subterm: ``term`` divides by ``denominator``."""

    term: str
    denominator: str
    lo: float
    hi: float
    #: Range of an affine ``denominator`` over the LP relaxation of the model's
    #: linear rows and the box (``None`` when it was not computed). Diagnostic
    #: text only -- never used as a bound.
    implied_lo: Optional[float] = None
    implied_hi: Optional[float] = None

    @property
    def excluded_by_constraints(self) -> bool:
        """Whether the linear rows keep the denominator away from 0."""
        tol = 1e-7
        return (self.implied_lo is not None and self.implied_lo > tol) or (
            self.implied_hi is not None and self.implied_hi < -tol
        )


def _children(expr: Expression) -> list[Expression]:
    if isinstance(expr, BinaryOp):
        return [expr.left, expr.right]
    if isinstance(expr, UnaryOp):
        return [expr.operand]
    if isinstance(expr, FunctionCall):
        return list(expr.args)
    if isinstance(expr, IndexExpression):
        return [expr.base]
    if isinstance(expr, SumExpression):
        return [expr.operand]
    if isinstance(expr, SumOverExpression):
        return list(expr.terms)
    if isinstance(expr, MatMulExpression):
        return [expr.left, expr.right]
    return []


def _denominator(expr: Expression) -> Optional[Expression]:
    """The expression whose zero is a pole of ``expr``, or ``None``."""
    if not isinstance(expr, BinaryOp):
        return None
    if expr.op == "/" and not isinstance(expr.right, Constant):
        return expr.right
    if expr.op == "**" and isinstance(expr.right, Constant):
        p = np.asarray(expr.right.value)
        if p.ndim == 0 and float(p) < 0.0 and not isinstance(expr.left, Constant):
            return expr.left
    return None


def denominators(expr: Expression) -> Iterator[tuple[Expression, Expression]]:
    """``(quotient, denominator)`` for every division by an expression in ``expr``."""
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        den = _denominator(node)
        if den is not None:
            yield node, den
        stack.extend(_children(node))


#: Above this many rows or flat variables the LP range is not attempted: the
#: diagnostic runs after a solve and must not cost a second one.
_LP_RANGE_MAX_SIZE = 20_000


class _LinearRows:
    """The model's scalar linear rows as ``A_ub x <= b_ub``, ``A_eq x == b_eq``.

    A row that is not linear, or not scalar, is left out. Dropping a row only
    enlarges the polyhedron, so every range computed over it still contains the
    denominator's true range over the feasible set.
    """

    def __init__(self, model: Model):
        from discopt._relax.problem_classifier import (
            _extract_linear_coefficients_sparse,
            _NotLinearError,
        )
        from discopt.modeling.core import Constraint

        lbs, ubs = [], []
        for v in model._variables:
            lbs.append(np.broadcast_to(np.asarray(v.lb, dtype=np.float64), v.shape).ravel())
            ubs.append(np.broadcast_to(np.asarray(v.ub, dtype=np.float64), v.shape).ravel())
        self.lb = np.concatenate(lbs) if lbs else np.zeros(0)
        self.ub = np.concatenate(ubs) if ubs else np.zeros(0)
        self.n = int(self.lb.size)
        ub_rows: list[dict[int, float]] = []
        ub_rhs: list[float] = []
        eq_rows: list[dict[int, float]] = []
        eq_rhs: list[float] = []
        for c in model._constraints:
            if not isinstance(c, Constraint) or c.sense not in ("<=", ">=", "=="):
                continue
            try:
                terms, const = _extract_linear_coefficients_sparse(c.body, model, self.n)
            except _NotLinearError:
                continue
            if c.sense == "==":
                eq_rows.append(terms)
                eq_rhs.append(-const)
            else:
                sgn = 1.0 if c.sense == "<=" else -1.0
                ub_rows.append({i: sgn * a for i, a in terms.items()})
                ub_rhs.append(-sgn * const)
        self.A_ub, self.b_ub = self._csr(ub_rows), np.asarray(ub_rhs, dtype=np.float64)
        self.A_eq, self.b_eq = self._csr(eq_rows), np.asarray(eq_rhs, dtype=np.float64)

    def _csr(self, rows: list[dict[int, float]]):
        import scipy.sparse as sp

        if not rows:
            return None
        data: list[float] = []
        idx: list[int] = []
        ptr = [0]
        for r in rows:
            idx.extend(r.keys())
            data.extend(r.values())
            ptr.append(len(idx))
        return sp.csr_matrix((data, idx, ptr), shape=(len(rows), self.n))

    @property
    def has_rows(self) -> bool:
        """Whether any linear row was kept. With none, a range is the box's."""
        return self.A_ub is not None or self.A_eq is not None

    def _box_unrepresentable(self) -> bool:
        """A column whose lower bound is at or past ``+1e20`` (or upper at or past
        ``-1e20``): the LP layer's infinity sentinel, so no LP can state this box.

        Such a range is no claim (``(-inf, inf)``), as it was when HiGHS (through
        scipy) read the column as empty. #2431, measured on wallfix at 60 s: node
        boxes reach a lower bound of 2e20-1.5e54, the Rust simplex exits ``ERROR``
        on 388 of 448 such LPs (18 ms each, an infeasibility-proof attempt) and
        drops the bound on 32, and the node rate halved.
        """
        big = 1e20
        return bool(np.any(self.lb >= big) or np.any(self.ub <= -big))

    def _lp(self, c: np.ndarray, bounds: list, time_limit: Optional[float] = None):
        """``min c.x`` over the rows and ``bounds`` on discopt's Rust simplex.

        #2431: this used ``scipy.optimize.linprog(method="highs")``, which validates
        and loads the whole problem on every call and bypasses discopt's own LP
        engines. On the native seed's node FBBT (``BilinearProductEqualityRule``'s
        #1981 sign test, autocorr_bern35-18 at 30 s) the same 200 LPs took 6.9 ms
        each there and 1.5 ms here, with equal objectives; on 40x60 LPs with rows,
        2.2 ms and 0.6 ms. The simplex returns the exact vertex optimum and its row
        duals in HiGHS's order and sign convention (``<=`` rows first).
        """
        from discopt.solvers.lp_simplex import solve_lp

        return solve_lp(
            c,
            A_ub=self.A_ub,
            b_ub=self.b_ub if self.A_ub is not None else None,
            A_eq=self.A_eq,
            b_eq=self.b_eq if self.A_eq is not None else None,
            bounds=bounds,
            time_limit=time_limit,
        )

    def range(self, terms: dict[int, float], const: float) -> tuple[float, float]:
        """``(min, max)`` of ``terms . x + const`` over the rows and the box.

        An endpoint the LP does not solve to optimality is reported as the
        corresponding infinity, so the result never claims more than was shown.
        With no rows (#2431) the LP is the box itself: its optimum is the interval
        sum, computed here without one.
        """
        lo, hi, _ = self.range_until(terms, const, None)
        return lo, hi

    def range_until(
        self, terms: dict[int, float], const: float, deadline: Optional[float]
    ) -> tuple[float, float, bool]:
        """:meth:`range` with each LP bounded by ``deadline`` (#2469).

        ``deadline`` is an absolute ``time.perf_counter()`` value or ``None``. An LP
        stopped by it returns no objective, so its end is reported as the infinity
        :meth:`range` reports for any unsolved end: no claim, never a wrong bound.
        The third value is ``False`` when the deadline stopped (or skipped) an LP, so
        a caller memoizing results can tell a time-dependent answer from the LP's.
        hvb11 (9817 vars, 10251 rows) at 30 s: one such LP ran about 50 s, past the
        whole solve's limit, because the budget never reached it.
        """
        big = 1e20
        if self._box_unrepresentable():
            return -np.inf, np.inf, True
        if not self.has_rows:
            lo = hi = float(const)
            for i, a in terms.items():
                if a == 0.0:
                    continue
                lb_i, ub_i = float(self.lb[i]), float(self.ub[i])
                lo_b = -np.inf if lb_i <= -big else lb_i
                hi_b = np.inf if ub_i >= big else ub_i
                lo += a * lo_b if a > 0 else a * hi_b
                hi += a * hi_b if a > 0 else a * lo_b
            return lo, hi, True
        c = np.zeros(self.n)
        for i, a in terms.items():
            c[i] = a
        bounds = [
            (None if lo <= -big else lo, None if hi >= big else hi)
            for lo, hi in zip(self.lb, self.ub)
        ]
        ends = []
        complete = True
        for sgn in (1.0, -1.0):
            time_limit = None
            if deadline is not None:
                time_limit = deadline - time.perf_counter()
                if time_limit <= 0.0:
                    complete = False
                    ends.append(-sgn * np.inf)
                    continue
            res = self._lp(sgn * c, bounds, time_limit)
            ok = res.objective is not None and np.isfinite(res.objective)
            if not ok and deadline is not None and time.perf_counter() >= deadline:
                complete = False
            ends.append(sgn * float(res.objective) + const if ok else -sgn * np.inf)
        return ends[0], ends[1], complete

    def safe_range(self, terms: dict[int, float], const: float) -> tuple[float, float]:
        """``(lo, hi)`` enclosing ``terms . x + const`` over the rows and the box,
        PROVED by weak duality rather than read off the LP (#2012).

        For ``min c.x`` over ``A_ub x <= b_ub``, ``A_eq x == b_eq``, ``l <= x <= u``,
        every ``y_ub <= 0`` and ``y_eq`` give ``c.x >= y_ub.b_ub + y_eq.b_eq +
        sum_j min(r_j l_j, r_j u_j)`` with ``r = c - A_ubᵀ y_ub - A_eqᵀ y_eq``, at
        every feasible ``x``. The duals come from the LP; any ``y`` is valid, so a
        solver tolerance can only make the bound weaker, never wrong. A reduced cost
        that meets an infinite bound gives ``-inf`` (no claim); the result is widened
        outward by a margin scaled to the magnitude of the summed terms. With no
        rows, or no finite duals, ``y = 0``: the bound is the box's, and no LP is
        solved for it (#2431).
        """
        if self._box_unrepresentable():
            return -np.inf, np.inf
        c = np.zeros(self.n)
        for i, a in terms.items():
            c[i] += a
        big = 1e20
        lb = np.where(self.lb <= -big, -np.inf, self.lb)
        ub = np.where(self.ub >= big, np.inf, self.ub)
        bounds = None
        if self.has_rows:
            bounds = [
                (None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi)
                for lo, hi in zip(lb, ub)
            ]
        m_ub = 0 if self.A_ub is None else self.A_ub.shape[0]
        ends = []
        for sgn in (1.0, -1.0):
            cs = sgn * c
            val = -np.inf
            y_all = None
            if bounds is not None:
                res = self._lp(cs, bounds)
                if res.objective is None:
                    ends.append(-sgn * np.inf)
                    continue
                y_all = res.dual_values
            r = cs.copy()
            terms_mag = 0.0
            tot = 0.0
            if y_all is not None:
                if self.A_ub is not None:
                    y = np.minimum(np.asarray(y_all[:m_ub], dtype=np.float64), 0.0)
                    r -= self.A_ub.T @ y
                    tot += float(y @ self.b_ub)
                    terms_mag += float(np.abs(y) @ np.abs(self.b_ub))
                if self.A_eq is not None:
                    y = np.asarray(y_all[m_ub:], dtype=np.float64)
                    r -= self.A_eq.T @ y
                    tot += float(y @ self.b_eq)
                    terms_mag += float(np.abs(y) @ np.abs(self.b_eq))
            with np.errstate(invalid="ignore"):
                box = np.where(r > 0.0, r * lb, np.where(r < 0.0, r * ub, 0.0))
            if np.all(np.isfinite(box)):
                tot += float(box.sum())
                terms_mag += float(np.abs(box).sum())
                val = tot - 1e-9 * (1.0 + terms_mag)
            ends.append(sgn * val + const if np.isfinite(val) else -sgn * np.inf)
        return float(ends[0]), float(ends[1])


def _implied_range(den: Expression, model: Model, rows: list) -> Optional[tuple[float, float]]:
    """LP range of an affine ``den`` (see :class:`_LinearRows`), else ``None``."""
    from discopt._relax.problem_classifier import (
        _extract_linear_coefficients_sparse,
        _NotLinearError,
    )

    if not rows:
        n = sum(int(v.size) for v in model._variables)
        if max(n, len(model._constraints)) > _LP_RANGE_MAX_SIZE:
            return None
        rows.append(_LinearRows(model))
    lin = rows[0]
    try:
        terms, const = _extract_linear_coefficients_sparse(den, model, lin.n)
    except _NotLinearError:
        return None
    lo, hi = lin.range(terms, const)
    return float(lo), float(hi)


def objective_poles(model: Model, limit: int = 3) -> list[ObjectivePole]:
    """Objective subterms whose denominator's range over the DECLARED box holds 0.

    Uses the sound interval enclosure of each denominator; a denominator whose
    enclosure cannot be computed as a scalar is skipped (never guessed). For an
    affine denominator the range implied by the linear rows is attached as
    ``implied_lo``/``implied_hi`` (#1616 A-04).
    """
    from discopt._relax.convexity.interval_eval import evaluate_interval

    obj = getattr(model, "_objective", None)
    if obj is None or getattr(obj, "expression", None) is None:
        return []
    out: list[ObjectivePole] = []
    rows: list = []
    implied: dict[int, Optional[tuple[float, float]]] = {}
    for term, den in denominators(obj.expression):
        enc = evaluate_interval(den, model)
        lo_arr = np.asarray(enc.lo, dtype=np.float64)
        hi_arr = np.asarray(enc.hi, dtype=np.float64)
        if lo_arr.size != 1 or hi_arr.size != 1:
            continue
        lo = float(lo_arr.reshape(()))
        hi = float(hi_arr.reshape(()))
        if lo <= 0.0 <= hi:
            if id(den) not in implied:
                implied[id(den)] = _implied_range(den, model, rows)
            rng = implied[id(den)]
            ilo, ihi = rng if rng is not None else (None, None)
            out.append(ObjectivePole(repr(term), repr(den), lo, hi, ilo, ihi))
            if len(out) >= limit:
                break
    return out


def describe_poles(poles: list[ObjectivePole]) -> str:
    """One human-readable clause per pole, for the no-bound diagnostic."""

    # Terms sharing a denominator (``n_i / sum(n)``) are reported together.
    groups: dict[str, list[ObjectivePole]] = {}
    for p in poles:
        groups.setdefault(p.denominator, []).append(p)

    def one(ps: list[ObjectivePole]) -> str:
        p = ps[0]
        # Distinct terms only: the twelve residuals of a kinetic fit each hold
        # their own ``k1 / (k2 - k1)`` node with the same text (#1680).
        names = list(dict.fromkeys(q.term for q in ps))
        terms = ", ".join(f"`{t}`" for t in names)
        head = (
            f"{terms} {'divide' if len(names) > 1 else 'divides'} by `{p.denominator}`, "
            f"whose range over the variable box [{p.lo:.6g}, {p.hi:.6g}] contains 0"
        )
        if p.excluded_by_constraints:
            return (
                f"{head}, but the linear constraints keep it in "
                f"[{p.implied_lo:.6g}, {p.implied_hi:.6g}]"
            )
        return head

    return "; ".join(one(ps) for ps in groups.values())
