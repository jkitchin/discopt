"""The extended formulation of block-separable convex rows in an OA master (#2892).

A convex row ``c + sum_k f_k(x_{S_k}) <= 0`` whose blocks ``S_k`` are disjoint is the
projection of ``c + sum_k t_k <= 0``, ``f_k(x_{S_k}) <= t_k``. One outer-approximation cut of
the row fixes the slope of every block at once; tangents of the single ``f_k`` combine
freely, so ``m`` points give the strength of ``m**K`` aggregated cuts
:cite:p:`Hijazi2014,Kronqvist2018`. On MINLPLib ``ibs2`` (10 rows of 300
logarithms each) the root LP reaches the NLP relaxation's value, 4.44299, after 60 rounds
(1.6 s) of block tangents and stands at 4.42817 after 220 rounds (11 s) of aggregated cuts.

**Where.** A row is split only when every nonlinear block has an indicator or an integer
variable (below), so each of its cuts is stronger than a tangent. Splitting any separable
convex row was measured harmful: on the batch and enpro models, whose exponentials have
neither, certificates fell from 8 to 5 of 10 at 30 s (the root bound barely moves and the
tree finds worse points).

**Soundness.** A sum of functions of disjoint variables is convex exactly when each is, so a
row proven convex has convex blocks (its Hessian is block diagonal) and every tangent
``t_k >= f_k(p) + f_k'(p)(x - p)`` holds on the box. The master stays a relaxation of the
feasible set ``{(x, t): x feasible, t_k = f_k(x)}``. The driver takes no aggregated cut of a split
row: the block tangents at the same point add up to it. Each tangent is relaxed for the
rounding in its value and slope (:func:`discopt._relax.tangent_rounding.tangent_slack`).

**Indicators.** Where a block's one variable is switched off by a binary (``0 <= x <= U z``),
its tangent at ``p`` is strengthened to the perspective cut
``t >= f'(p) x + (f(p) - f'(p) p) z + f(0) (1 - z)``: the tangent at ``z = 1``, and
``t >= f(0)`` at ``z = 0``, where ``x = 0``
:cite:p:`FrangioniGentile2006,Bestuzheva2023Perspective`. The point separated is ``p = x / z``.

**Integers.** A block of one integer variable is bounded by its chords between consecutive
integers, which are exact at every integer: one row for a binary.

**Columns.** Where the box bounds a block above by ``U_k`` the column is ``s_k = U_k - t_k``
in ``[0, U_k - L_k]``, so a slack basis (every column at its lower bound) violates the few
aggregate rows and not every tangent. On the ibs2 master the cold LP takes 3.8 s this way
and 27.8 s over ``t``.

:class:`SeparableRowEpigraph` has the interface of ``oa._PerspectiveRowEpigraph``: columns
after the master's other blocks, rows at build time, and a separator.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from discopt import _timing
from discopt._relax._numeric import FLOAT_EPS
from discopt.modeling.core import Constant, Constraint, Expression, Model, SumOverExpression

#: Fewest nonlinear blocks of a row worth splitting: one block is the row itself.
MIN_BLOCKS = 2
#: Most blocks over all rows; each is a master column.
MAX_BLOCKS = 5000
#: Most LP re-solves of :meth:`SeparableRowEpigraph.converge`.
MAX_LP_ROUNDS = 200
#: Largest magnitude of a cut coefficient or right-hand side.
_MAX_COEFF = 1e9
#: Steepest tangent of a one-variable block. ``log(1 + 1e8 x)`` has slope 1e8 at 0, and an LP
#: with such rows beside unit ones ends ``numerical``; past this slope the cut of a
#: block with an indicator is taken where the slope is this.
_MAX_SLOPE = 1e5
#: An indicator coefficient below this times the slope goes into the right-hand side: it is
#: worth less than this much of ``x``, and the MILP engine withdraws the certificate of a row
#: whose entries are more than ten orders apart.
_MIN_COEFF = 1e-8
_OPEN = 1e20


def separable_rows_enabled() -> bool:
    """``DISCOPT_OA_SEPARABLE_ROWS`` (default ON; ``=0`` opts out), read at call time."""
    raw = os.environ.get("DISCOPT_OA_SEPARABLE_ROWS", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw not in ("", "1", "true", "yes", "on"):
        raise ValueError(
            f"DISCOPT_OA_SEPARABLE_ROWS={raw!r} is not recognized (expected "
            "1/true/yes/on or 0/false/no/off)"
        )
    return True


def _summands(expr: Expression) -> list[tuple[float, Expression]]:
    """``expr`` as ``(coefficient, part)`` pairs that add up to it, iteratively: a 300-term
    row parsed from ``.nl`` is a chain 300 deep."""
    from discopt.modeling.core import BinaryOp, UnaryOp

    out: list[tuple[float, Expression]] = []
    stack: list[tuple[float, Expression]] = [(1.0, expr)]
    while stack:
        c, e = stack.pop()
        if isinstance(e, BinaryOp) and e.op in ("+", "-"):
            stack.append((c if e.op == "+" else -c, e.right))
            stack.append((c, e.left))
        elif isinstance(e, UnaryOp) and e.op == "neg":
            stack.append((-c, e.operand))
        elif isinstance(e, SumOverExpression):
            stack.extend((c, t) for t in reversed(e.terms))
        elif isinstance(e, BinaryOp) and e.op == "*" and _scalar(e.left) is not None:
            stack.append((c * _scalar(e.left), e.right))  # type: ignore[operator]
        elif isinstance(e, BinaryOp) and e.op == "*" and _scalar(e.right) is not None:
            stack.append((c * _scalar(e.right), e.left))  # type: ignore[operator]
        else:
            out.append((c, e))
    return out


def _scalar(e: Expression) -> Optional[float]:
    if isinstance(e, Constant) and np.ndim(e.value) == 0:
        return float(e.value)
    return None


def _up(value: float, *parts: float) -> float:
    """``value``, a rounded sum of ``parts``, raised above the exact sum."""
    return value + 4.0 * FLOAT_EPS * (abs(value) + sum(abs(p) for p in parts))


class _Split:
    """One row as ``linear . x + const + sum(blocks) <= 0``."""

    __slots__ = ("blocks", "row")

    def __init__(self, row: int, blocks: list[Expression]):
        self.row = row
        self.blocks = blocks  # the nonlinear blocks; the rest is read off the row


def split_row(body: Expression, sign: float, model: Model) -> Optional[list[Expression]]:
    """The nonlinear blocks of ``sign * body``, over disjoint variables, or ``None``: fewer
    than :data:`MIN_BLOCKS`."""
    from discopt._relax.obbt import _flat_indices, _scalar_flat_index

    parts: list[tuple[set[int], list[Expression]]] = []
    owner: dict[int, int] = {}
    for c, e in _summands(body):
        if _scalar(e) is not None or _scalar_flat_index(e, model) is not None:
            continue  # constant or linear
        cols = _flat_indices(e, model)
        if not cols:
            return None  # reads something this module does not see (a parameter alone)
        term = e if sign * c == 1.0 else Constant(sign * c) * e
        merged = sorted({owner[j] for j in cols if j in owner})
        if merged:
            k = merged[0]
            for other in merged[1:]:
                for j in parts[other][0]:
                    owner[j] = k
                parts[k][0].update(parts[other][0])
                parts[k][1].extend(parts[other][1])
                parts[other] = (set(), [])
        else:
            k = len(parts)
            parts.append((set(), []))
        parts[k][0].update(cols)
        parts[k][1].append(term)
        for j in cols:
            owner[j] = k
    blocks = []
    for _cols, terms in parts:
        if terms:
            total = terms[0]
            for t in terms[1:]:
                total = total + t
            blocks.append(total)
    return blocks if len(blocks) >= MIN_BLOCKS else None


class _RustLp:
    """``min c.x`` over ``rows x <= rhs``, ``eq_rows x == eq_rhs`` and ``bounds`` on the
    in-house simplex, re-solved from the last basis after :meth:`add_rows`."""

    def __init__(self, c, rows, rhs, eq_rows, eq_rhs, bounds):
        m_eq = 0 if eq_rows is None else eq_rows.shape[0]
        self.c = np.asarray(c, dtype=np.float64)
        self.lo = np.array([b[0] for b in bounds], dtype=np.float64)
        self.hi = np.array([b[1] for b in bounds], dtype=np.float64)
        self.body = rows if m_eq == 0 else sp.vstack([rows, eq_rows], format="csr")
        self.rhs = np.asarray(rhs, dtype=np.float64).ravel()
        if m_eq:
            self.rhs = np.concatenate([self.rhs, np.asarray(eq_rhs, dtype=np.float64).ravel()])
        self.slack_hi = np.r_[np.full(rows.shape[0], _OPEN), np.zeros(m_eq)]
        self.basis: tuple = (None, None)

    def add_rows(self, rows, rhs) -> None:
        self.body = sp.vstack([self.body, rows], format="csr")
        self.rhs = np.concatenate([self.rhs, rhs])
        self.slack_hi = np.concatenate([self.slack_hi, np.full(rhs.size, _OPEN)])

    def solve(self, time_limit: float) -> Optional[np.ndarray]:
        """The optimal point, ``None`` when the simplex does not end ``optimal``."""
        from discopt._rust import solve_lp_warm_csc_py

        if time_limit <= 0.0:
            return None
        m, n = self.body.shape
        std = sp.hstack([self.body, sp.identity(m, format="csr")], format="csc")
        with _timing.charge("rust"):
            status, x, _obj, _it, stat, basic, _y, _ray = solve_lp_warm_csc_py(
                np.r_[self.c, np.zeros(m)],
                m,
                n + m,
                std.indptr.astype(np.int64),
                std.indices.astype(np.int64),
                std.data,
                self.rhs,
                np.r_[self.lo, np.zeros(m)],
                np.r_[self.hi, self.slack_hi],
                *self.basis,
                cold_dual=self.basis[0] is None,
                time_limit_s=time_limit,
            )
        if status != "optimal":
            return None
        self.basis = (stat, basic) if len(basic) == m else (None, None)
        return np.asarray(x)[:n]


class _HighsLp:
    """:class:`_RustLp` on HiGHS."""

    def __init__(self, c, rows, rhs, eq_rows, eq_rhs, bounds):
        from discopt._optional_highs import require_highspy

        highspy = require_highspy("the separable-row LP loop")
        self._optimal = highspy.HighsModelStatus.kOptimal
        self._inf = highspy.kHighsInf
        self.h = highspy.Highs()
        self.h.setOptionValue("output_flag", False)
        n = rows.shape[1]
        box = np.asarray(bounds, dtype=np.float64)
        box = np.where(np.abs(box) >= _OPEN, np.copysign(self._inf, box), box)
        self.h.addVars(n, box[:, 0], box[:, 1])
        self.h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, dtype=np.float64))
        self.add_rows(rows, rhs)
        if eq_rows is not None and eq_rows.shape[0]:
            self.add_rows(eq_rows, eq_rhs, equal=True)

    def add_rows(self, rows, rhs, equal: bool = False) -> None:
        rows = rows.tocsr()
        rhs = np.asarray(rhs, dtype=np.float64).ravel()
        self.h.addRows(
            rows.shape[0],
            rhs if equal else np.full(rhs.size, -self._inf),
            rhs,
            rows.nnz,
            rows.indptr[:-1].astype(np.int32),
            rows.indices.astype(np.int32),
            rows.data,
        )

    def solve(self, time_limit: float) -> Optional[np.ndarray]:
        from discopt._optional_highs import run_highs

        if time_limit <= 0.0:
            return None
        # HiGHS counts its time limit over the object's life.
        self.h.setOptionValue("time_limit", self.h.getRunTime() + time_limit)
        run_highs(self.h)
        if self.h.getModelStatus() != self._optimal:
            return None
        return np.asarray(self.h.getSolution().col_value, dtype=np.float64)


class SeparableRowEpigraph:
    """Epigraph columns ``t_k`` of the blocks of some rows of ``evaluator`` and their
    tangents. Build with :meth:`build`."""

    def __init__(self, model: Model, evaluator: Any, splits: list[_Split], signs, lb, ub):
        from discopt._tape_nlp_evaluator import build_evaluator, jax_fallback_evaluator

        self.rows = [s.row for s in splits]
        self._signs = np.asarray(signs, dtype=np.float64)
        self.n_vars = int(evaluator.n_variables)
        self.offsets = np.concatenate([[0], np.cumsum([len(s.blocks) for s in splits])])
        self.n_cols = int(self.offsets[-1])
        # The blocks as the rows of an evaluator over the same columns.
        parts = Model("separable blocks")
        parts._variables = model._variables
        parts._constraints = [Constraint(b, "<=", 0.0) for s in splits for b in s.blocks]
        parts.minimize(Constant(0.0))
        self._ev = build_evaluator(parts, lambda: jax_fallback_evaluator(parts))
        r, c = self._ev.jacobian_structure()
        order = np.argsort(np.asarray(r), kind="stable")
        self._order = order
        self._col = np.asarray(c, dtype=np.intp)[order]
        self._ptr = np.searchsorted(np.asarray(r)[order], np.arange(self.n_cols + 1))
        self._box = (np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64))
        self._fixed = self._aggregate_rows(evaluator, signs) if self._disjoint() else None
        self._indicators(model)
        self._limits()
        self._integers(model)
        #: The cut pool: ``(block, columns, slopes, rhs)`` for ``slopes.x - t <= rhs``.
        self.pool: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        self._seen: set[tuple[int, Any]] = set()
        self.emitted: set[int] = set()
        self.offered = 0
        self.separations = 0
        self.lp_rounds = 0
        #: ``t_k = top_k + side_k * column_k``.
        self._top = np.zeros(self.n_cols)
        self._side = np.ones(self.n_cols)
        self.bounds = self._column_bounds() if self._fixed is not None else []

    @classmethod
    def build(
        cls,
        model: Model,
        evaluator: Any,
        senses: Sequence[str],
        convex: Optional[Sequence[bool]],
        lb: np.ndarray,
        ub: np.ndarray,
        skip: Sequence[int] = (),
        needs_indicator: bool = False,
    ) -> Optional["SeparableRowEpigraph"]:
        """The epigraph of ``evaluator``'s rows that are proven convex (``convex``), not in
        ``skip`` and worth splitting (module docstring); ``None`` when there is none, or
        the check against the row's own values fails. ``needs_indicator`` returns
        ``None`` for a model none of whose blocks has an indicator: the #2895 block carries
        such a model as well."""
        from discopt._relax.block_symmetry import _array_row_sources
        from discopt._relax.tangent_rounding import _base_evaluator, _row_errors

        base = _base_evaluator(evaluator)
        sources = _row_errors(base).sources or _array_row_sources(base)
        if sources is None or convex is None:
            return None
        _model, _objective, _negate, bodies = sources
        splits: list[_Split] = []
        signs: list[float] = []
        total = 0
        for i, sense in enumerate(senses):
            if i in skip or not convex[i] or sense not in ("<=", ">=") or bodies[i] is None:
                continue
            sign = 1.0 if sense == "<=" else -1.0
            blocks = split_row(bodies[i], sign, model)
            if blocks is None:
                continue
            total += len(blocks)
            if total > MAX_BLOCKS:
                return None
            splits.append(_Split(i, blocks))
            signs.append(sign)
        if not splits:
            return None
        out = cls(model, evaluator, splits, signs, lb, ub)
        if out._fixed is None:
            return None
        # Only rows whose every block gets a cut stronger than its tangent.
        strong = (out._ind >= 0) | out._whole
        keep = []
        for k in range(len(splits)):
            part = slice(out.offsets[k], out.offsets[k + 1])
            if strong[part].all():
                keep.append(k)
        if needs_indicator and not any(
            (out._ind[out.offsets[k] : out.offsets[k + 1]] >= 0).any() for k in keep
        ):
            return None
        if len(keep) == len(splits):
            return out
        if not keep:
            return None
        return cls(model, evaluator, [splits[k] for k in keep], [signs[k] for k in keep], lb, ub)

    def _disjoint(self) -> bool:
        """Whether no two blocks of a row share a column, read off the evaluator: the
        expression walk that grouped them does not know every node type."""
        for b0, b1 in zip(self.offsets[:-1], self.offsets[1:]):
            cols = self._col[self._ptr[b0] : self._ptr[b1]]
            if np.unique(cols).size != cols.size:
                return False
        return True

    def _indicators(self, model: Model) -> None:
        """``_ind[k]``: the binary's column of block ``k``, -1 for none; ``_f0[k] <= f_k(0)``;
        ``_cont`` and ``_bin``: the variables read at ``x / z`` and their binaries."""
        from discopt._relax.perspective import _flat_index, _semicontinuity_rows

        self._ind = np.full(self.n_cols, -1, dtype=np.intp)
        self._f0 = np.zeros(self.n_cols)
        found = _semicontinuity_rows(model, exact=True)
        single = np.diff(self._ptr) == 1
        f0, _g = self._at(np.where(self._box[0] >= 0.0, 0.0, self._box[0]))
        pairs = {}
        for k in np.flatnonzero(single):
            j = int(self._col[self._ptr[k]])
            if j not in found or self._box[0][j] < 0.0 or not np.isfinite(f0[k]):
                continue
            var, elem, _u = found[j]
            self._ind[k] = pairs[j] = _flat_index(var, elem, model)
            self._f0[k] = f0[k] - 1e-12 * (1.0 + abs(f0[k]))
        self._cont = np.array(sorted(pairs), dtype=np.intp)
        self._bin = np.array([pairs[j] for j in sorted(pairs)], dtype=np.intp)

    def _limits(self) -> None:
        """``_low[k] <= p <= _high[k]``: where a one-variable block's slope is at most
        :data:`_MAX_SLOPE` in magnitude, by bisection (a convex block's slope increases)."""
        lo, hi = self._box
        single = np.flatnonzero(np.diff(self._ptr) == 1)
        self._low = np.full(self.n_cols, -np.inf)
        self._high = np.full(self.n_cols, np.inf)
        col = self._col[self._ptr[single]]
        # Only with an indicator: its cut stays exact at the switched-off point. Without one
        # a flatter tangent would let the master sit beside a point it can never exclude.
        ok = (lo[col] > -_OPEN) & (hi[col] < _OPEN) & (self._ind[single] >= 0)
        single, col = single[ok], col[ok]
        if single.size == 0:
            return
        for bound, sign in ((self._low, -1.0), (self._high, 1.0)):
            good = (hi if sign < 0 else lo)[col].copy()
            bad = (lo if sign < 0 else hi)[col].copy()
            _f, g, _e = self._at_each(single, col, bad)
            steep = ~(sign * g <= _MAX_SLOPE)
            _f, g, _e = self._at_each(single, col, good)
            steep &= sign * g <= _MAX_SLOPE
            if not steep.any():
                continue
            for _ in range(60):
                mid = 0.5 * (good + bad)
                _f, g, _e = self._at_each(single, col, mid)
                fine = sign * g <= _MAX_SLOPE
                good, bad = np.where(fine, mid, good), np.where(fine, bad, mid)
            bound[single[steep]] = good[steep]

    def _integers(self, model: Model) -> None:
        """``_whole[k]``: block ``k`` reads one integer variable with a finite range."""
        from discopt.modeling.core import VarType

        lo, hi = self._box
        whole = np.concatenate(
            [
                np.full(v.size, v.var_type in (VarType.BINARY, VarType.INTEGER))
                for v in model._variables
            ]
        )
        with np.errstate(all="ignore"):
            whole &= (lo > -_MAX_COEFF) & (hi < _MAX_COEFF) & (np.floor(hi) > np.ceil(lo))
        single = np.diff(self._ptr) == 1
        self._whole = single & whole[self._col[np.minimum(self._ptr[:-1], self._col.size - 1)]]
        self._ind[self._whole] = -1

    def _pool_chords(self, x: np.ndarray, which: np.ndarray, t, tol: float) -> int:
        """Pool the chords of the integer blocks ``which`` around ``x`` (with ``t`` only the
        violated ones)."""
        if which.size == 0:
            return 0
        col = self._col[self._ptr[which]]
        a = np.clip(np.floor(x[col]), np.ceil(self._box[0][col]), np.floor(self._box[1][col]) - 1)
        fresh = np.array([(int(k), float(v)) not in self._seen for k, v in zip(which, a)])
        which, col, a = which[fresh], col[fresh], a[fresh]
        fa, _g, ea = self._at_each(which, col, a, errors=True)
        fb, _g, eb = self._at_each(which, col, a + 1.0, errors=True)
        new = 0
        for k, j, p, f0, f1, e in zip(which.tolist(), col.tolist(), a, fa, fb, ea + eb):
            slope = f1 - f0
            if not np.isfinite(slope) or max(abs(slope), abs(slope * p - f0)) > _MAX_COEFF:
                continue
            if t is not None and f0 + slope * (x[j] - p) - t[k] <= tol * max(1.0, abs(f0)):
                continue
            # The chord lies within the error of its end values wherever it is needed: at
            # the integers, where it is below the function by convexity.
            size = abs(f0) + abs(f1)
            reach = max(abs(self._box[0][j] - p), abs(self._box[1][j] - p))
            err = (1.0 + 2.0 * reach) * e + 8.0 * FLOAT_EPS * size * (1.0 + reach + abs(p))
            if not np.isfinite(err):
                continue
            self._seen.add((k, float(p)))
            rhs = float(slope * p - f0 + err)
            self.pool.append((k, np.array([j], dtype=np.intp), np.array([slope]), rhs))
            new += 1
        return new

    def _at_each(self, which: np.ndarray, col: np.ndarray, p: np.ndarray, errors: bool = False):
        """Values and slopes of one-variable blocks ``which``, each at its own ``p``, and a
        bound on each value's rounding error (0 unless ``errors``)."""
        from discopt._relax.tangent_rounding import TangentErrors

        f_out, g_out, e_out = np.empty(which.size), np.empty(which.size), np.zeros(which.size)
        left = np.arange(which.size)
        base = np.clip(np.zeros(self.n_vars), *self._box)
        while left.size:
            _c, first = np.unique(col[left], return_index=True)
            now = left[first]
            x = base.copy()
            x[col[now]] = p[now]
            f, g = self._at(x)
            f_out[now], g_out[now] = f[which[now]], g[self._ptr[which[now]]]
            if errors:
                at = TangentErrors(self._ev, x, self._box)
                grad = np.zeros(self.n_vars)
                for i in now:
                    # ``tol``: the value's error is charged at a zero slope too.
                    grad[col[i]] = g_out[i]
                    value = float(f_out[i])
                    e_out[i] = at.slack(int(which[i]), value, grad, tol=1e-9 * max(1.0, abs(value)))
                    grad[col[i]] = 0.0
            left = np.delete(left, first)
        return f_out, g_out, e_out

    # ------------------------------------------------------------------ values
    def _at(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every block's value and its gradient entries (in ``_col`` order) at ``x``."""
        with np.errstate(all="ignore"):
            f = np.asarray(self._ev.evaluate_constraints(x), dtype=np.float64).ravel()
            g = np.asarray(self._ev.evaluate_jacobian_values(x), dtype=np.float64).ravel()
        return f, g[self._order]

    def _aggregate_rows(self, evaluator: Any, signs) -> Optional[list]:
        """``(columns, coefficients, rhs)`` of ``linear . x + sum t <= rhs`` per row.

        The linear part is what the row's gradient has beyond its blocks', read at one point
        and checked at another: a split the row does not agree with returns ``None``."""
        lo, hi = self._box
        a = np.where(lo > -_OPEN, lo, np.where(hi < _OPEN, hi, 0.0))
        width = np.where(hi - lo < _OPEN, hi - lo, 1.0)
        rng = np.random.default_rng(2892)
        points = [
            np.where(lo > -_OPEN, a + t * np.minimum(width, 1.0), a - t * np.minimum(width, 1.0))
            for t in (0.25 + 0.5 * rng.random(lo.size), 0.25 + 0.5 * rng.random(lo.size))
        ]
        parts = []
        for x in points:
            f, g = self._at(x)
            with np.errstate(all="ignore"):
                values = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
                jac = evaluator.evaluate_jacobian(x)
            rows = []
            for k, (row, sign) in enumerate(zip(self.rows, signs)):
                b0, b1 = int(self.offsets[k]), int(self.offsets[k + 1])
                line = jac[[row], :]
                line = line.toarray() if hasattr(line, "toarray") else np.asarray(line)
                line = sign * np.asarray(line, dtype=np.float64).ravel()
                size = np.abs(line)
                p0, p1 = self._ptr[b0], self._ptr[b1]
                np.subtract.at(line, self._col[p0:p1], g[p0:p1])
                rows.append((line, size, sign * values[row] - f[b0:b1].sum(), f[b0:b1]))
            parts.append(rows)
        out = []
        reach = np.maximum(np.abs(lo), np.abs(hi))
        for k, ((l0, s0, c0, f0), (l1, s1, c1, f1)) in enumerate(zip(*parts)):
            if not (np.isfinite(l0).all() and np.isfinite(l1).all() and np.isfinite(c0 + c1)):
                return None
            slack = 1e-9 * (1.0 + s0 + s1)
            if np.any(np.abs(l0 - l1) > slack):
                return None
            # A column outside the blocks has its own coefficient, however small. On a block's
            # column a small rest is mostly the round-off of the subtraction: it goes, and the
            # right-hand side pays for the most it can be worth.
            inside = np.zeros(l0.size, dtype=bool)
            inside[
                self._col[self._ptr[int(self.offsets[k])] : self._ptr[int(self.offsets[k + 1])]]
            ] = True
            gone = inside & (np.abs(l0) <= slack) & (l0 != 0.0)
            shut = reach < _OPEN
            if np.any(np.abs(l0[gone & ~shut]) > 1e-14 * (1.0 + s0 + s1)[gone & ~shut]):
                return None
            paid = float(np.abs(l0[gone & shut]) @ reach[gone & shut])
            line = np.where(gone, 0.0, l0)
            const0, const1 = c0 - line @ points[0], c1 - line @ points[1]
            mag = 1.0 + np.abs(f0).sum() + np.abs(f1).sum() + abs(c0) + abs(c1)
            mag += float(np.abs(line) @ (np.abs(points[0]) + np.abs(points[1])))
            if abs(const0 - const1) > 1e-9 * mag:
                return None
            cols = np.flatnonzero(line)
            # The constant is a difference of rounded sums: give the row their spread.
            out.append((cols, line[cols], -min(const0, const1) + 1e-12 * mag + paid))
        return out

    def _column_bounds(self) -> list[tuple[float, float]]:
        """Bounds of the columns from the blocks' ranges over the box, choosing ``_top`` and
        ``_side``: a convex function of one variable is below the larger of its end values
        and above both end tangents."""
        lo, hi = self._box
        single = np.diff(self._ptr) == 1
        out = [(-_OPEN, _OPEN)] * self.n_cols
        x_lo = np.where(lo > -_OPEN, lo, 0.0)
        x_hi = np.where(hi < _OPEN, hi, 0.0)
        f0, g0 = self._at(x_lo)
        f1, g1 = self._at(x_hi)
        for k in np.flatnonzero(single):
            p = self._ptr[k]
            j = self._col[p]
            if not (lo[j] > -_OPEN and hi[j] < _OPEN):
                continue
            a, b, fa, fb, da, db = lo[j], hi[j], f0[k], f1[k], g0[p], g1[p]
            if not np.isfinite([fa, fb, da, db]).all():
                continue
            if da >= 0.0:
                low = fa
            elif db <= 0.0:
                low = fb
            else:  # where the end tangents meet
                at = min(max((fb - fa + da * a - db * b) / (da - db), a), b)
                low = min(fa + da * (at - a), fb + db * (at - b))
            low -= 1e-9 * (1.0 + abs(low) + abs(fa) + abs(fb) + (b - a) * (abs(da) + abs(db)))
            top = max(fa, fb) + 1e-9 * (1.0 + abs(fa) + abs(fb))
            if low > -_MAX_COEFF and top < _MAX_COEFF:
                self._top[k], self._side[k] = top, -1.0
                out[k] = (0.0, float(np.nextafter(top - low, np.inf)))
        return out

    # -------------------------------------------------------------------- pool
    def add_point(self, x, t: Optional[np.ndarray] = None, tol: float = 1e-6) -> int:
        """Pool the tangents at ``x``; with ``t`` (the block columns there) only those it
        violates. Returns how many are new."""
        x = np.clip(np.asarray(x, dtype=np.float64).ravel()[: self.n_vars], *self._box)
        if x.size != self.n_vars or not np.isfinite(x).all():
            return 0
        new = self._pool_chords(x, np.flatnonzero(self._whole), t, tol)
        z = np.where(self._ind >= 0, x[self._ind], 1.0)
        f, g = self._at(x)
        on = x[self._bin] > 1e-6
        if on.any():  # the blocks with an indicator are taken at ``x / z``
            y = x.copy()
            y[self._cont[on]] = np.minimum(
                x[self._cont[on]] / x[self._bin[on]], self._box[1][self._cont[on]]
            )
            fy, gy = self._at(y)
            switched = self._ind >= 0
            new += self._pool_from(y, fy, gy, z, switched, t, tol)
            return new + self._pool_from(x, f, g, z, ~switched, t, tol)
        return new + self._pool_from(x, f, g, z, np.ones(self.n_cols, dtype=bool), t, tol)

    def _pool_from(self, x, f, g, z, among: np.ndarray, t, tol: float) -> int:
        """:meth:`add_point` for the blocks ``among``, taken at ``x``."""
        new = 0
        wanted = among & np.isfinite(f) & (z > (1e-3 if t is None else 1e-6))
        if t is not None:
            with np.errstate(all="ignore"):
                value = np.where(self._ind >= 0, z * f + (1.0 - z) * self._f0, f)
            wanted &= value - t > tol * np.maximum(1.0, np.abs(f))
        wanted_k = np.flatnonzero(wanted & ~self._whole)
        single = np.diff(self._ptr)[wanted_k] == 1
        at = x[self._col[self._ptr[wanted_k]]]
        moved = single & ((at < self._low[wanted_k]) | (at > self._high[wanted_k]))
        new += self._pool_at(x, f, g, wanted_k[~moved])
        left = wanted_k[moved]
        while left.size:  # one block per variable at a time: each has its own point
            col = self._col[self._ptr[left]]
            _c, first = np.unique(col, return_index=True)
            y = x.copy()
            y[col[first]] = np.clip(x[col[first]], self._low[left[first]], self._high[left[first]])
            new += self._pool_at(y, *self._at(y), left[first])
            left = np.delete(left, first)
        return new

    def _pool_at(self, x: np.ndarray, f: np.ndarray, g: np.ndarray, which: np.ndarray) -> int:
        """Pool the cuts of the blocks ``which`` at ``x`` (values ``f``, gradients ``g``)."""
        from discopt._relax.tangent_rounding import TangentErrors, tangent_rhs

        errors = TangentErrors(self._ev, x, self._box)
        grad = np.zeros(self.n_vars)
        new = 0
        for k in which:
            p0, p1 = self._ptr[k], self._ptr[k + 1]
            cols, slopes = self._col[p0:p1], g[p0:p1]
            key = (int(k), x[cols].tobytes())
            if key in self._seen or not np.isfinite(slopes).all():
                continue
            self._seen.add(key)
            grad[cols] = slopes
            rhs, err = tangent_rhs(grad, float(f[k]), x)
            slack = errors.slack(int(k), float(f[k]), grad)
            grad[cols] = 0.0
            rhs = rhs + err + slack
            if not np.isfinite(rhs) or max(abs(rhs), np.abs(slopes).max(initial=0)) > _MAX_COEFF:
                continue
            slopes = slopes.copy()
            if self._ind[k] >= 0:
                f0 = float(self._f0[k])
                drop = _up(rhs + f0, rhs, f0)
                if drop > _MIN_COEFF * max(1.0, abs(float(slopes[0]))):
                    cols = np.append(cols, self._ind[k])
                    slopes = np.append(slopes, -drop)
                    rhs = -f0
                else:
                    rhs = max(rhs, -f0)
            self.pool.append((int(k), cols, slopes, float(rhs)))
            new += 1
        return new

    def _values(self, x: np.ndarray, start: int) -> np.ndarray:
        """``t`` at a master point."""
        return np.asarray(self._top + self._side * x[start : start + self.n_cols])

    def entries(self, start: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Every row for the master build as ``(columns, values, rhs)``; marks them emitted."""
        assert self._fixed is not None
        out = []
        for k, (cols, vals, rhs) in enumerate(self._fixed):
            at = np.arange(self.offsets[k], self.offsets[k + 1])
            shifted = _up(rhs - math.fsum(self._top[at]), rhs, float(np.abs(self._top[at]).sum()))
            out.append((np.concatenate([cols, at + start]), np.r_[vals, self._side[at]], shifted))
        out += [self._entry(i, start) for i in range(len(self.pool))]
        self.emitted.update(range(len(self.pool)))
        return out

    def _entry(self, i: int, start: int) -> tuple[np.ndarray, np.ndarray, float]:
        k, cols, slopes, rhs = self.pool[i]
        top = float(self._top[k])
        return (
            np.append(cols, start + k),
            np.append(slopes, -self._side[k]),
            _up(rhs + top, rhs, top),
        )

    def _matrix(self, which: list[int], n: int, start: int) -> tuple["sp.csr_matrix", np.ndarray]:
        parts = [self._entry(i, start) for i in which]
        ptr = np.concatenate([[0], np.cumsum([p[0].size for p in parts])])
        data = np.concatenate([p[1] for p in parts])
        cols = np.concatenate([p[0] for p in parts])
        rows = sp.csr_matrix((data, cols, ptr), shape=(len(parts), n))
        return rows, np.array([p[2] for p in parts])

    def pending(self, n_master: int, start: int) -> Optional[tuple["sp.csr_matrix", np.ndarray]]:
        """The pooled tangents no master has yet, violated or not; marks them emitted. With
        those at a fixed NLP's solution the master's value for that assignment is the
        NLP's."""
        which = [i for i in range(len(self.pool)) if i not in self.emitted]
        if not which:
            return None
        self.emitted.update(which)
        self.offered += len(which)
        return self._matrix(which, n_master, start)

    def violated(self, master_x, evaluator: Any, tol: float = 1e-6) -> list[int]:
        """The split rows that the model point in ``master_x`` violates."""
        x = np.asarray(master_x, dtype=np.float64).ravel()[: self.n_vars]
        g = self._signs * np.asarray(evaluator.evaluate_constraints(x))[self.rows]
        return [r for r, ok in zip(self.rows, g <= tol) if not ok]

    def scaled_rows(self, x, evaluator: Any, rows: Sequence[int]) -> list[int]:
        """Those of ``rows`` whose own tangent at ``x`` has no slope past
        :data:`_MAX_SLOPE`. A steeper one costs the master its certificate, and leaving a
        tangent out only keeps the master a weaker relaxation."""
        jac = sp.csr_matrix(evaluator.evaluate_jacobian(np.asarray(x, dtype=np.float64)))
        steep = abs(jac).max(axis=1).toarray().ravel()
        return [r for r in rows if steep[r] <= _MAX_SLOPE]

    def separate(
        self, master_x, n_vars: int, n_master: int, start: int, tol: float = 1e-6
    ) -> list[tuple[np.ndarray, float]]:
        """The tangents ``master_x`` violates, as dense master rows."""
        x = np.asarray(master_x, dtype=np.float64).ravel()
        if x.size < start + self.n_cols:
            return []
        self.separations += 1
        t = self._values(x, start)
        self.add_point(x[:n_vars], t, tol)
        out = []
        for i in range(len(self.pool)):
            if i in self.emitted:
                continue
            k, cols, slopes, rhs = self.pool[i]
            if float(slopes @ x[cols]) - t[k] - rhs <= 1e-9 * max(1.0, abs(rhs)):
                continue
            row = np.zeros(n_master)
            at, vals, rhs = self._entry(i, start)
            row[at] = vals
            out.append((row, rhs))
            self.emitted.add(i)
        self.offered += len(out)
        return out

    def converge(
        self,
        c: np.ndarray,
        rows: "sp.csr_matrix",
        rhs: np.ndarray,
        eq_rows: Optional["sp.csr_matrix"],
        eq_rhs: Optional[np.ndarray],
        bounds: Sequence[tuple[float, float]],
        start: int,
        deadline: float,
        use_highs: bool = False,
    ) -> Optional[tuple["sp.csr_matrix", np.ndarray]]:
        """Kelley's method on the master's LP relaxation: re-solve it warm from the last
        basis, adding the tangents its point violates, until none is, a round gives no
        optimum, :data:`MAX_LP_ROUNDS` or ``deadline``. Returns the tangents to append to
        the master, ``None`` for none.

        The LPs only choose where to take tangents, so nothing rests on their verdicts."""
        n = rows.shape[1]
        lp = (_HighsLp if use_highs else _RustLp)(c, rows, rhs, eq_rows, eq_rhs, bounds)
        added: list[sp.csr_matrix] = []
        added_rhs: list[np.ndarray] = []
        for _ in range(MAX_LP_ROUNDS):
            x = lp.solve(deadline - time.perf_counter())
            if x is None:
                break
            self.lp_rounds += 1
            first = len(self.pool)
            self.add_point(x[: self.n_vars], self._values(x, start))
            if len(self.pool) == first:
                break
            fresh = list(range(first, len(self.pool)))
            self.emitted.update(fresh)
            new, new_rhs = self._matrix(fresh, n, start)
            added.append(new)
            added_rhs.append(new_rhs)
            lp.add_rows(new, new_rhs)
        if not added:
            return None
        return sp.vstack(added, format="csr"), np.concatenate(added_rhs)

    def start_values(self, x) -> np.ndarray:
        """The columns at a feasible point, ``t_k = f_k(x)``."""
        f, _g = self._at(np.asarray(x, dtype=np.float64).ravel()[: self.n_vars])
        return np.where(np.isfinite(f), self._side * (f - self._top), 0.0)
