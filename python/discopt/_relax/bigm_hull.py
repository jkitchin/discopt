"""Projected hull cuts for disjunctions written as big-M rows (#2588).

An imported model often encodes "pick one of these modes" with binary selectors
``y`` (``sum_j y_j == 1`` or ``<= 1``) and big-M rows such as
``|z - a_j x| <= M (1 - y_j)``. Each row's continuous relaxation is weak, and
tightening the individual ``M`` coefficients barely moves the bound (#282 stage 2:
``rsyn0805m`` root gap 62.87% to 62.27%). What the rows jointly allow at a
fractional ``y`` is much more than any integer choice allows.

This pass recognizes such a *block* -- a selector group plus every affine row whose
integer columns all lie in that group, the continuous columns those rows touch
(``V``), and the purely continuous affine rows on ``V`` -- and adds valid
inequalities on the **original** columns that describe the convex hull of the
alternatives::

    conv{ (v, e_j) : v in P_j }   (plus (v, 0) for the off state of a "<= 1" group)

the Cayley embedding of the option polytopes ``P_j`` (the block's rows with
``y = e_j``). Its facets are exactly the inequalities ``n.v <= sum_j y_j h_j(n)``
of the issue (``h_j`` the support function of ``P_j``) on the selector simplex.
No column is added, so ``x`` keeps its layout and every route (the convex-MINLP
master, the spatial tree, the MILP engines) reads the rows as ordinary rows.

Construction, per distinct block (identical blocks -- multiperiod copies -- are
computed once and re-indexed):

1. Enumerate the vertices of each ``P_j`` (affine-hull reduction, then
   ``scipy.spatial.HalfspaceIntersection``). An unbounded option skips the block.
2. Lift them to ``(v, e_j)``, reduce to their affine hull and take the facet
   normals of the hull (``scipy.spatial.ConvexHull``), plus both signs of every
   affine-hull equality. These are *candidate directions only*.
3. Keep a direction only if it cuts off part of the block's own LP relaxation
   (big-M rows, column bounds, ``0 <= y <= 1``, the selector row), the strongest
   first, at most :data:`MAX_CUTS_PER_BLOCK`.
4. **Recompute the right-hand side** as the maximum of ``alpha.(v, y)`` over each
   option's tolerance-widened set: every block row relaxed by
   :data:`FEAS_TOL` (relative to ``max(1, |rhs|)``), every column bound by the same,
   the option's selector in ``[1 - INT_TOL, 1]`` and the others in
   ``[0, INT_TOL]``. A point the solver accepts within those tolerances lies in one
   of these sets, so it satisfies the row. Step 2's floating-point error can
   therefore cost tightness, never validity.

Soundness status (read before graduating the flag): step 4's maxima are LP
optima from HiGHS (via ``scipy.optimize.linprog``), padded by
``LP_MARGIN * (1 + |rhs|)``. They are not certified by exact nonnegative
multipliers, which is what the issue asks for before such rows ship by default.
That certificate is the open item listed in ``docs/dev/flag-retirement-audit.md``.

Default **OFF** (``DISCOPT_BIGM_HULL_CUTS=1`` turns it on). Entry experiment and
measurements: ``docs/dev/performance-plan.md`` §158.
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

FLAG = "DISCOPT_BIGM_HULL_CUTS"
#: Name prefix of every row this pass adds; ``Model.solve`` drops their duals.
ROW_PREFIX = "_bigm_hull"

#: A group with more alternatives than this is skipped (the Cayley polytope's
#: dimension is ``|V| + options - 1``, and qhull's cost grows fast with it).
MAX_OPTIONS = 8
#: A block touching more continuous columns than this is skipped.
MAX_CONT = 6
#: Cayley-polytope dimension cap (qhull).
MAX_DIM = 10
#: A block with more affine rows than this is skipped.
MAX_BLOCK_ROWS = 64
#: Candidate facets beyond this mean the block is skipped, not truncated blindly.
MAX_FACETS = 4000
#: Rows kept per block, strongest first.
MAX_CUTS_PER_BLOCK = 32
#: Row feasibility tolerance the right-hand side is widened by (relative to
#: ``max(1, |rhs|)``); discopt's incumbent check uses abs 1e-6.
FEAS_TOL = 1e-6
#: Selector integrality tolerance (discopt's integrality tolerance is 1e-5).
INT_TOL = 1e-5
#: Relative pad on every recomputed right-hand side, for the LP's own tolerances.
LP_MARGIN = 1e-7
#: A candidate must cut the block relaxation by more than this (relative).
MIN_VIOLATION = 1e-6
#: Separation rounds (relaxation solves) at most; each adds the violated pool rows.
MAX_SEPARATION_ROUNDS = 2
#: A pool row is violated at the relaxation point by more than this (relative).
SEPARATION_TOL = 1e-6
#: Declared bounds at or beyond this magnitude mean "no bound" (#1678 sentinel).
_INF = 1e19


def wall_cap(time_limit: Optional[float]) -> float:
    """Seconds the pass may spend: 20% of ``time_limit``, at least 1 s, at most 30 s.

    Measured on the slowest rsyn instance (rsyn0840m04m): the row pool 2.4 s, each
    relaxation solve 2.4 s (5.5 s once rows are added). Past the cap the pass keeps
    the rows it has already selected; each is valid on its own.
    """
    if time_limit is None or not np.isfinite(time_limit):
        return 30.0
    return float(min(max(0.2 * float(time_limit), 1.0), 30.0))


def enabled() -> bool:
    """``DISCOPT_BIGM_HULL_CUTS`` (default OFF; any value but ``"0"`` turns it on)."""
    raw = os.environ.get(FLAG)
    return raw is not None and raw != "0"


@dataclass(frozen=True)
class HullCut:
    """``sum(coefs[i] * x[cols[i]]) <= rhs`` over flat column indices."""

    cols: tuple[int, ...]
    coefs: tuple[float, ...]
    rhs: float


@dataclass
class HullReport:
    """What one call did; ``n_*`` counters always add up (CLAUDE.md §6)."""

    n_groups: int = 0
    n_blocks: int = 0
    n_blocks_with_cuts: int = 0
    n_distinct: int = 0
    n_cuts: int = 0
    #: Rows the geometry produced (``n_cuts`` is how many were added).
    n_pool: int = 0
    #: Relaxation solves the separation loop ran.
    n_rounds: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    abandoned: bool = False
    seconds: float = 0.0


# --------------------------------------------------------------------------- #
# Model access
# --------------------------------------------------------------------------- #


def _flat_columns(model: Any) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per flat column: an expression for it, is-integer, is-binary, lb, ub."""
    from discopt.modeling.core import VarType

    cols: list[Any] = []
    isint: list[bool] = []
    lbs: list[float] = []
    ubs: list[float] = []
    for v in model._variables:
        lb = np.broadcast_to(np.asarray(v.lb, dtype=float), v.shape).ravel()
        ub = np.broadcast_to(np.asarray(v.ub, dtype=float), v.shape).ravel()
        integral = v.var_type in (VarType.BINARY, VarType.INTEGER)
        for k in range(v.size):
            cols.append(v if v.shape == () else v[np.unravel_index(k, v.shape)])
            isint.append(integral)
            lbs.append(float(lb[k]))
            ubs.append(float(ub[k]))
    lb_a = np.array(lbs, dtype=float)
    ub_a = np.array(ubs, dtype=float)
    isint_a = np.array(isint, dtype=bool)
    isbin = isint_a & (lb_a >= 0.0) & (ub_a <= 1.0)
    return cols, isint_a, isbin, lb_a, ub_a


def _linear_rows(model: Any, n: int) -> Optional[list[tuple[dict[int, float], str, float, int]]]:
    """``(terms, sense, rhs, row)`` for each affine row: ``terms.x sense rhs``.

    Read off the model's Rust repr, as ``_early_primal.linear_rows`` does: no Python
    recursion over the expression tree (a recursive walker raised ``RecursionError``
    on ``pedigree_ex1058``'s long sums). ``None`` when there is no repr or its
    columns are not the model's flat columns; the pass then declines.
    """
    from discopt._repr_cache import readonly_model_repr

    try:
        rep = readonly_model_repr(model)
    except Exception as exc:  # noqa: BLE001 -- the repr's refusal; the solve re-raises it
        # Not swallowed (CLAUDE.md §7): the solve path builds the repr again, unguarded,
        # wherever it needs one. Only this optional pass declines, and says so.
        logger.debug("bigm hull: declined; model_to_repr refused: %s: %s", type(exc).__name__, exc)
        return None
    if int(rep.n_vars) != n:
        return None
    rows = []
    for i in range(int(rep.n_constraints)):
        if not rep.is_constraint_linear(i):
            continue
        form = rep.constraint_quadratic_form(i)
        if form is None or len(form[0]) != 0:
            continue
        rhs = float(rep.constraint_rhs(i)) - float(form[5])
        sense = rep.constraint_sense(i)
        if not np.isfinite(rhs) or sense not in ("<=", ">=", "=="):
            continue
        terms: dict[int, float] = defaultdict(float)
        for c, v in zip(form[3], form[4]):
            terms[int(c)] += float(v)
        t = {c: v for c, v in terms.items() if v != 0.0}
        if t:
            rows.append((t, sense, rhs, i))
    return rows


# --------------------------------------------------------------------------- #
# Block recognition
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Block:
    group: tuple[int, ...]  # selector columns, ascending
    eq: bool  # sum y == 1 (else <= 1, with an off state)
    V: tuple[int, ...]  # continuous columns, ascending
    rows: tuple[int, ...]  # indices into the linear-row list


def _selector_groups(rows, isbin) -> dict[tuple[int, ...], tuple[bool, int]]:
    """``{group: (is_equality, row index)}`` for ``sum a*y (<=|==) a``, ``a > 0``."""
    groups: dict[tuple[int, ...], tuple[bool, int]] = {}
    for r_i, (terms, sense, rhs, _ci) in enumerate(rows):
        if len(terms) < 2 or not all(isbin[k] for k in terms):
            continue
        coefs = np.array(list(terms.values()), dtype=float)
        s = -1.0 if sense == ">=" else 1.0
        coefs, r = s * coefs, s * rhs
        if sense == "==" and coefs[0] < 0:
            coefs, r = -coefs, -r
        a = coefs[0]
        if a <= 0 or not np.all(coefs == a) or r != a:
            continue
        g = tuple(sorted(terms))
        eq = sense == "=="
        if g not in groups or (eq and not groups[g][0]):
            groups[g] = (eq, r_i)
    return groups


def find_blocks(model: Any) -> tuple[list[_Block], list, Any, HullReport]:
    """Recognize the selector blocks of ``model`` (no geometry yet)."""
    rep = HullReport()
    cols, isint, isbin, lb, ub = _flat_columns(model)
    rows = _linear_rows(model, len(cols))
    if rows is None:
        rep.skipped["no_repr"] += 1
        return [], [], (cols, lb, ub), rep
    groups = _selector_groups(rows, isbin)
    rep.n_groups = len(groups)

    int_rows: dict[int, list[int]] = defaultdict(list)
    cont_rows: dict[int, list[int]] = defaultdict(list)
    for r_i, (terms, *_rest) in enumerate(rows):
        has_int = False
        for k in terms:
            if isint[k]:
                int_rows[k].append(r_i)
                has_int = True
        if not has_int:
            for k in terms:
                cont_rows[k].append(r_i)

    blocks: list[_Block] = []
    for g, (eq, g_row) in groups.items():
        if len(g) + (0 if eq else 1) > MAX_OPTIONS:
            rep.skipped["too_many_options"] += 1
            continue
        gset = set(g)
        ctrl = set()
        for k in g:
            for r_i in int_rows[k]:
                if r_i == g_row:
                    continue
                if all((not isint[c]) or c in gset for c in rows[r_i][0]):
                    ctrl.add(r_i)
        V = sorted({c for r_i in ctrl for c in rows[r_i][0] if not isint[c]})
        if not V:
            rep.skipped["no_continuous"] += 1
            continue
        if len(V) > MAX_CONT:
            rep.skipped["too_many_continuous"] += 1
            continue
        Vset = set(V)
        cont = {r_i for c in V for r_i in cont_rows[c] if all(k in Vset for k in rows[r_i][0])}
        block_rows = tuple(sorted(ctrl | cont))
        if len(block_rows) > MAX_BLOCK_ROWS:
            rep.skipped["too_many_rows"] += 1
            continue
        blocks.append(_Block(group=g, eq=eq, V=tuple(V), rows=block_rows))
    rep.n_blocks = len(blocks)
    return blocks, rows, (cols, lb, ub), rep


# --------------------------------------------------------------------------- #
# Geometry on one block, in local coordinates p = (v_1..v_n, y_1..y_k)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _LocalBlock:
    n: int
    k: int
    eq: bool
    A: np.ndarray  # (m, n + k) row coefficients
    sense: tuple[str, ...]
    b: np.ndarray  # (m,)
    lb: np.ndarray  # (n,) continuous bounds, +-inf allowed
    ub: np.ndarray


def _local(block: _Block, rows, lb, ub) -> _LocalBlock:
    pos = {c: i for i, c in enumerate(block.V)}
    n = len(block.V)
    pos.update({c: n + j for j, c in enumerate(block.group)})
    A = np.zeros((len(block.rows), n + len(block.group)))
    senses, b = [], []
    for i, r_i in enumerate(block.rows):
        terms, sense, rhs, _ = rows[r_i]
        for c, a in terms.items():
            A[i, pos[c]] += a
        senses.append(sense)
        b.append(rhs)
    lv = np.array([lb[c] for c in block.V], dtype=float)
    uv = np.array([ub[c] for c in block.V], dtype=float)
    lv[lv <= -_INF] = -np.inf
    uv[uv >= _INF] = np.inf
    return _LocalBlock(n, len(block.group), block.eq, A, tuple(senses), np.array(b), lv, uv)


def _signature(L: _LocalBlock) -> tuple:
    rows = sorted((tuple(L.A[i].tolist()), L.sense[i], float(L.b[i])) for i in range(L.A.shape[0]))
    return (L.n, L.k, L.eq, tuple(rows), tuple(L.lb.tolist()), tuple(L.ub.tolist()))


def _options(L: _LocalBlock) -> list[Optional[int]]:
    return list(range(L.k)) + ([] if L.eq else [None])


class _LP:
    """``min c.x`` over one fixed polytope, re-solved for many objectives.

    One persistent HiGHS model per polytope (warm-started across objectives) when
    ``highspy`` imports; otherwise ``scipy.optimize.linprog`` per call. ``solve``
    returns ``(status, fun, x)`` with scipy's codes: 0 optimal, 2 infeasible,
    3 unbounded, anything else unresolved (the callers treat that as "cannot tell"
    and decline, never as a bound).
    """

    def __init__(self, A_ub, b_ub, A_eq, b_eq, bounds) -> None:
        self.n = len(bounds)
        self.args = (A_ub, b_ub, A_eq, b_eq, bounds)
        self.h: Any = None
        from discopt._optional_highs import highs_available

        if not highs_available():
            return
        from discopt._optional_highs import require_highspy

        hp = require_highspy("bigm hull cuts")
        self.hp = hp
        h = hp.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("presolve", "off")
        inf = hp.kHighsInf
        lo = np.array([-inf if b[0] is None else b[0] for b in bounds], dtype=float)
        hi = np.array([inf if b[1] is None else b[1] for b in bounds], dtype=float)
        h.addVars(self.n, lo, hi)
        rows_lo, rows_hi, mats = [], [], []
        if A_ub is not None and len(A_ub):
            mats.append(np.asarray(A_ub, dtype=float))
            rows_lo.append(np.full(len(b_ub), -inf))
            rows_hi.append(np.asarray(b_ub, dtype=float))
        if A_eq is not None and len(A_eq):
            mats.append(np.asarray(A_eq, dtype=float))
            rows_lo.append(np.asarray(b_eq, dtype=float))
            rows_hi.append(np.asarray(b_eq, dtype=float))
        if mats:
            M = np.vstack(mats)
            starts: list[int] = []
            idx: list[int] = []
            vals: list[float] = []
            for row in M:
                nz = np.nonzero(row)[0]
                starts.append(len(idx))
                idx.extend(nz.tolist())
                vals.extend(row[nz].tolist())
            h.addRows(
                M.shape[0],
                np.concatenate(rows_lo),
                np.concatenate(rows_hi),
                len(idx),
                np.array(starts, dtype=np.int32),
                np.array(idx, dtype=np.int32),
                np.array(vals, dtype=float),
            )
        self.h = h
        self.all_idx = np.arange(self.n, dtype=np.int32)

    def solve(self, c) -> tuple[int, float, Optional[np.ndarray]]:
        c = np.asarray(c, dtype=float)
        if self.h is not None:
            from discopt._optional_highs import run_checked

            hp, h = self.hp, self.h
            h.changeColsCost(self.n, self.all_idx, c)
            run_checked(h)
            st = h.getModelStatus()
            if st == hp.HighsModelStatus.kOptimal:
                x = np.array(h.getSolution().col_value, dtype=float)
                return 0, float(h.getInfo().objective_function_value), x
            if st == hp.HighsModelStatus.kInfeasible:
                return 2, np.inf, None
            if st == hp.HighsModelStatus.kUnbounded:
                return 3, -np.inf, None
            # kUnboundedOrInfeasible and the rest: ask the stateless route.
        r = _linprog(c, *self.args)
        return int(r.status), (float(r.fun) if r.status == 0 else np.nan), r.x


def _linprog(c, A_ub, b_ub, A_eq, b_eq, bounds):
    from scipy.optimize import linprog

    return linprog(
        c,
        A_ub=A_ub if A_ub is not None and len(A_ub) else None,
        b_ub=b_ub if b_ub is not None and len(b_ub) else None,
        A_eq=A_eq if A_eq is not None and len(A_eq) else None,
        b_eq=b_eq if b_eq is not None and len(b_eq) else None,
        bounds=bounds,
        method="highs",
    )


def _split(L: _LocalBlock, widen: float = 0.0):
    """Rows as ``A_ub p <= b_ub`` and ``A_eq p == b_eq`` (equalities widened to two
    inequalities when ``widen > 0``)."""
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for a, s, r in zip(L.A, L.sense, L.b):
        tol = widen * max(1.0, abs(r))
        if s == "<=":
            A_ub.append(a)
            b_ub.append(r + tol)
        elif s == ">=":
            A_ub.append(-a)
            b_ub.append(-r + tol)
        elif widen > 0:
            A_ub.extend([a, -a])
            b_ub.extend([r + tol, -r + tol])
        else:
            A_eq.append(a)
            b_eq.append(r)
    f = lambda x: np.array(x, dtype=float) if x else None  # noqa: E731
    return f(A_ub), f(b_ub), f(A_eq), f(b_eq)


def _option_vertices(L: _LocalBlock, j: Optional[int]) -> Optional[np.ndarray]:
    """Vertices of the exact option polytope in ``v``; ``[]`` if empty, None if
    unbounded or numerically unresolvable."""
    from scipy.linalg import null_space
    from scipy.spatial import HalfspaceIntersection

    n = L.n
    y = np.zeros(L.k)
    if j is not None:
        y[j] = 1.0
    A_ub, b_ub, A_eq, b_eq = _split(L)
    Av_ub = A_ub[:, :n] if A_ub is not None else np.zeros((0, n))
    bv_ub = (b_ub - A_ub[:, n:] @ y) if A_ub is not None else np.zeros(0)
    Av_eq = A_eq[:, :n] if A_eq is not None else np.zeros((0, n))
    bv_eq = (b_eq - A_eq[:, n:] @ y) if A_eq is not None else np.zeros(0)
    # Rows with no continuous term are checks on the selector choice alone.
    keep_ub = np.any(Av_ub != 0, axis=1)
    if np.any(bv_ub[~keep_ub] < -1e-9):
        return np.zeros((0, n))
    keep_eq = np.any(Av_eq != 0, axis=1)
    if np.any(np.abs(bv_eq[~keep_eq]) > 1e-9):
        return np.zeros((0, n))
    Av_ub, bv_ub, Av_eq, bv_eq = Av_ub[keep_ub], bv_ub[keep_ub], Av_eq[keep_eq], bv_eq[keep_eq]
    bounds = [
        (None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi)
        for lo, hi in zip(L.lb, L.ub)
    ]
    # Tight box: emptiness / unboundedness / a feasible point, in 2n LPs.
    lo_t, hi_t, x0 = np.empty(n), np.empty(n), None
    box_lp = _LP(Av_ub, bv_ub, Av_eq, bv_eq, bounds)
    for i in range(n):
        for sgn in (1.0, -1.0):
            c = np.zeros(n)
            c[i] = sgn
            st, fun, x = box_lp.solve(c)
            if st == 2:
                return np.zeros((0, n))
            if st != 0:
                return None
            x0 = x if x0 is None else x0
            if sgn > 0:
                lo_t[i] = fun
            else:
                hi_t[i] = -fun
    assert x0 is not None
    # Halfspaces G v <= h with the tight box included (bounded by construction).
    G = np.vstack([Av_ub, np.eye(n), -np.eye(n)])
    h = np.concatenate([bv_ub, hi_t, -lo_t])
    E, e = Av_eq, bv_eq
    scale = 1.0 + float(np.max(np.abs(np.concatenate([hi_t, lo_t]))))
    for _round in range(3):
        N = null_space(E) if E.shape[0] else np.eye(n)
        d = N.shape[1]
        if d == 0:
            return x0.reshape(1, n)
        Gt = G @ N
        ht = h - G @ x0
        nz = np.linalg.norm(Gt, axis=1) > 1e-12
        Gt, ht, Gr = Gt[nz], ht[nz], G[nz]
        hr = h[nz]
        norms = np.linalg.norm(Gt, axis=1)
        # Chebyshev centre in t-space: max r st Gt t + r |Gt_i| <= ht.
        c = np.zeros(d + 1)
        c[-1] = -1.0
        r = _linprog(
            c, np.hstack([Gt, norms[:, None]]), ht, None, None, [(None, None)] * d + [(0, None)]
        )
        if r.status != 0:
            return None
        if r.x[-1] > 1e-9 * scale:
            t0 = r.x[:d]
            break
        # Lower-dimensional: move the implicit equalities into E and retry.
        implicit = []
        slack_lp = _LP(Gt, ht, None, None, [(None, None)] * d)
        for i in range(Gt.shape[0]):
            st, fun, _x = slack_lp.solve(Gt[i])
            if st != 0:
                return None
            if ht[i] - fun <= 1e-9 * scale:
                implicit.append(i)
        if not implicit:
            return None
        E = np.vstack([E, Gr[implicit]])
        e = np.concatenate([e, hr[implicit]])
    else:
        return None
    if d == 1:
        pts = []
        seg_lp = _LP(Gt, ht, None, None, [(None, None)])
        for sgn in (1.0, -1.0):
            st, _fun, x = seg_lp.solve(np.array([sgn]))
            if st != 0 or x is None:
                return None
            pts.append(x)
        T = np.array(pts)
    else:
        hs = HalfspaceIntersection(np.hstack([Gt, -ht[:, None]]), t0)
        T = hs.intersections
    V = x0 + T @ N.T
    return np.unique(np.round(V, 12), axis=0)


def _candidate_directions(points: np.ndarray) -> Optional[np.ndarray]:
    """Facet normals of ``conv(points)`` and both signs of its affine equalities."""
    from scipy.spatial import ConvexHull, QhullError

    c = points.mean(axis=0)
    X = points - c
    U, s, _ = np.linalg.svd(X.T, full_matrices=True)
    tol = 1e-9 * max(1.0, float(s[0]) if s.size else 1.0)
    d = int(np.sum(s > tol))
    dirs = [U[:, i] for i in range(d, U.shape[1])]
    dirs += [-u for u in dirs]
    if d == 1:
        dirs += [U[:, 0], -U[:, 0]]
    elif d >= 2:
        if d > MAX_DIM:
            return None
        Q = X @ U[:, :d]
        try:
            hull = ConvexHull(Q)
        except QhullError:
            try:
                hull = ConvexHull(Q, qhull_options="QJ")
            except QhullError:
                return None
        if hull.equations.shape[0] > MAX_FACETS:
            return None
        dirs += [U[:, :d] @ eq[:-1] for eq in hull.equations]
    if not dirs:
        return np.zeros((0, points.shape[1]))
    D = np.array(dirs)
    D /= np.max(np.abs(D), axis=1, keepdims=True)
    D[np.abs(D) < 1e-9] = 0.0
    return np.unique(np.round(D, 9), axis=0)


def _box(L: _LocalBlock, widen: float, j: Optional[int], relaxed_y: bool):
    out = []
    for lo, hi in zip(L.lb, L.ub):
        lo2 = None if not np.isfinite(lo) else lo - widen * max(1.0, abs(lo))
        hi2 = None if not np.isfinite(hi) else hi + widen * max(1.0, abs(hi))
        out.append((lo2, hi2))
    for i in range(L.k):
        if relaxed_y:
            out.append((0.0, 1.0))
        elif j == i:
            out.append((1.0 - INT_TOL, 1.0))
        else:
            out.append((0.0, INT_TOL))
    return out


def _widened_option_lps(L: _LocalBlock) -> list[_LP]:
    """One LP per option over its tolerance-widened set (see the module docstring)."""
    A_ub, b_ub, _, _ = _split(L, widen=FEAS_TOL)
    return [_LP(A_ub, b_ub, None, None, _box(L, FEAS_TOL, j, relaxed_y=False)) for j in _options(L)]


def _certified_rhs(option_lps: list[_LP], alpha: np.ndarray) -> Optional[float]:
    """``max alpha.p`` over the union of the tolerance-widened options, padded."""
    best = -np.inf
    for lp in option_lps:
        st, fun, _x = lp.solve(-alpha)
        if st == 2:
            continue  # no accepted point selects this option
        if st != 0:
            return None
        best = max(best, -fun)
    if not np.isfinite(best):
        return None
    return best + LP_MARGIN * (1.0 + abs(best))


def _block_relaxation_lp(L: _LocalBlock) -> _LP:
    """The block's own big-M LP relaxation (rows, bounds, ``0 <= y <= 1``, selector)."""
    A_ub, b_ub, A_eq, b_eq = _split(L)
    ones = np.concatenate([np.zeros(L.n), np.ones(L.k)])
    if L.eq:
        A_eq = ones[None, :] if A_eq is None else np.vstack([A_eq, ones])
        b_eq = np.array([1.0]) if b_eq is None else np.append(b_eq, 1.0)
    else:
        A_ub = ones[None, :] if A_ub is None else np.vstack([A_ub, ones])
        b_ub = np.array([1.0]) if b_ub is None else np.append(b_ub, 1.0)
    return _LP(A_ub, b_ub, A_eq, b_eq, _box(L, 0.0, None, relaxed_y=True))


def _relaxation_max(lp: _LP, alpha: np.ndarray) -> float:
    """``max alpha.p`` over the block relaxation; inf if unbounded."""
    st, fun, _x = lp.solve(-alpha)
    if st == 3:
        return np.inf
    if st != 0:
        return -np.inf  # cannot tell: treat as "cuts nothing"
    return -fun


def block_cuts(L: _LocalBlock) -> tuple[list[tuple[np.ndarray, float]], Optional[str]]:
    """Hull cuts ``alpha.p <= rhs`` for one local block, or ``([], reason)``."""
    pts = []
    for j in _options(L):
        Vj = _option_vertices(L, j)
        if Vj is None:
            return [], "option_unbounded_or_unresolved"
        if Vj.shape[0] == 0:
            continue
        y = np.zeros((Vj.shape[0], L.k))
        if j is not None:
            y[:, j] = 1.0
        pts.append(np.hstack([Vj, y]))
    if len(pts) < 2:
        return [], "fewer_than_two_feasible_options"
    P = np.vstack(pts)
    D = _candidate_directions(P)
    if D is None:
        return [], "hull_too_complex"
    relax_lp = _block_relaxation_lp(L)
    scored = []
    for alpha in D:
        est = float(np.max(P @ alpha))  # exact-hull support, uncertified
        relax = _relaxation_max(relax_lp, alpha)
        viol = relax - est
        if viol > MIN_VIOLATION * (1.0 + abs(est)):
            scored.append((viol, alpha))
    scored.sort(key=lambda t: -t[0])
    cuts = []
    option_lps = _widened_option_lps(L) if scored else []
    for _viol, alpha in scored[:MAX_CUTS_PER_BLOCK]:
        rhs = _certified_rhs(option_lps, alpha)
        if rhs is None:
            continue
        # The vertices are points of the exact options: a row they violate is wrong.
        if float(np.max(P @ alpha)) > rhs:
            return [], "certification_contradicts_vertices"
        cuts.append((alpha, rhs))
    return cuts, None if cuts else "no_cut_beyond_relaxation"


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def compute_hull_cuts(
    model: Any,
    *,
    deadline: Optional[Callable[[], bool]] = None,
    max_seconds: Optional[float] = None,
) -> tuple[list[HullCut], HullReport]:
    """All hull cuts for ``model``'s selector blocks, on its flat columns.

    ``deadline`` (the solve's abandon hook) and ``max_seconds`` are checked once per
    block. Stopping early keeps the cuts already computed: each row is valid on its
    own, so a partial set is a weaker relaxation, never an unsound one.
    """
    t0 = time.perf_counter()
    blocks, rows, (_cols, lb, ub), rep = find_blocks(model)
    cache: dict[tuple, tuple[list[tuple[np.ndarray, float]], Optional[str]]] = {}
    cuts: list[HullCut] = []
    for blk in blocks:
        if (deadline is not None and deadline()) or (
            max_seconds is not None and time.perf_counter() - t0 > max_seconds
        ):
            rep.abandoned = True
            break
        L = _local(blk, rows, lb, ub)
        sig = _signature(L)
        # The signature sorts rows, so a cache hit may list them in another order;
        # the cuts are in (V, group) coordinates, which the signature fixes.
        if sig not in cache:
            cache[sig] = block_cuts(L)
        local, reason = cache[sig]
        if reason is not None:
            rep.skipped[reason] += 1
            continue
        rep.n_blocks_with_cuts += 1
        cols_local = blk.V + blk.group
        for alpha, rhs in local:
            nz = np.nonzero(alpha)[0]
            cuts.append(
                HullCut(
                    cols=tuple(int(cols_local[i]) for i in nz),
                    coefs=tuple(float(alpha[i]) for i in nz),
                    rhs=float(rhs),
                )
            )
    rep.n_distinct = len(cache)
    rep.n_cuts = len(cuts)
    rep.seconds = time.perf_counter() - t0
    rep.skipped = dict(rep.skipped)
    return cuts, rep


def _with_rows(model: Any, cols: list[Any], cuts: list[HullCut]) -> Any:
    """A shallow copy of ``model`` with ``cuts`` appended as ``_bigm_hull<i>`` rows."""
    import copy as _copy

    from discopt.modeling.core import Constraint

    new_constraints = list(model._constraints)
    for i, cut in enumerate(cuts):
        expr = sum(coef * cols[c] for c, coef in zip(cut.cols, cut.coefs))
        con = expr <= cut.rhs
        new_constraints.append(
            Constraint(body=con.body, sense=con.sense, rhs=con.rhs, name=f"{ROW_PREFIX}{i}")
        )
    new_model = _copy.copy(model)
    new_model._constraints = new_constraints
    setattr(new_model, "_convexity_classification_cache", None)
    return new_model


def _relaxation_point(model: Any, max_wall: float) -> Optional[np.ndarray]:
    """The continuous relaxation's solution (integrality dropped), or None.

    The same solve the convex-MINLP route starts from (``oa._decompose_model`` +
    ``oa._solve_nlp_relaxation``). On a nonconvex model it is a local solution; the
    point only *selects* rows (each row is valid by construction), so a local point
    can cost strength, never soundness.
    """
    from discopt.solvers.oa import _decompose_model, _solve_nlp_relaxation

    decomp = _decompose_model(model)
    x, _obj = _solve_nlp_relaxation(
        decomp.evaluator, decomp.lb, decomp.ub, "ipm", max_wall_time=max_wall
    )
    if x is None:
        return None
    x = np.asarray(x, dtype=float).ravel()
    return x if np.all(np.isfinite(x)) else None


def _violated(cuts: list[HullCut], x: np.ndarray) -> list[int]:
    out = []
    for i, cut in enumerate(cuts):
        lhs = sum(c * x[j] for j, c in zip(cut.cols, cut.coefs))
        if lhs - cut.rhs > SEPARATION_TOL * (1.0 + abs(cut.rhs)):
            out.append(i)
    return out


def add_hull_cuts(
    model: Any,
    *,
    deadline: Optional[Callable[[], bool]] = None,
    max_seconds: Optional[float] = None,
    separate: bool = True,
) -> tuple[Any, HullReport]:
    """Return ``model`` with hull rows appended, or ``model`` itself if none.

    ``separate=True`` (what the solve uses) adds only the pool rows violated at
    the continuous relaxation's solution, re-solving the relaxation with them for up
    to :data:`MAX_SEPARATION_ROUNDS` rounds. Measured (``performance-plan.md`` §158):
    a row the rest of the model already implies costs LP work at every node and
    moves no bound; on slay/clay none of the pool was violated at the relaxation
    optimum and adding all of it lost two certificates and slowed slay 1.4-2x,
    while rsyn, batchs, csched1a and hda had 9-67% of their pool violated.
    With no relaxation point the pass adds nothing (``no_relaxation_point``).
    ``separate=False`` adds the whole pool (tests, and the measurement above).

    A shallow copy with a fresh ``_constraints`` list, as the other pre-solve
    rewrites build it (``soc_rewrite``, ``objective_epigraph``): the caller's model
    and its constraint objects are never mutated, and the variables are shared, so
    the solution vector keeps its layout.
    """
    t0 = time.perf_counter()
    pool, rep = compute_hull_cuts(model, deadline=deadline, max_seconds=max_seconds)
    rep.n_pool = len(pool)
    if not pool:
        return model, rep
    cols, *_ = _flat_columns(model)
    if not separate:
        chosen = pool
    else:
        chosen = []
        taken: set[int] = set()
        current = model
        for _round in range(MAX_SEPARATION_ROUNDS):
            spent = time.perf_counter() - t0
            if (deadline is not None and deadline()) or (
                max_seconds is not None and spent > max_seconds
            ):
                rep.abandoned = True
                break
            budget = 30.0 if max_seconds is None else max(0.5, max_seconds - spent)
            x = _relaxation_point(current, budget)
            if x is None or x.size < len(cols):
                if _round == 0:
                    rep.skipped["no_relaxation_point"] = (
                        rep.skipped.get("no_relaxation_point", 0) + 1
                    )
                break
            new = [i for i in _violated(pool, x[: len(cols)]) if i not in taken]
            rep.n_rounds += 1
            if not new:
                break
            taken.update(new)
            chosen = [pool[i] for i in sorted(taken)]
            current = _with_rows(model, cols, chosen)
    rep.n_cuts = len(chosen)
    rep.seconds = time.perf_counter() - t0
    rep.skipped = dict(rep.skipped)
    logger.info(
        "bigm hull: %d of %d pool row(s) on %d of %d block(s) (%d distinct), "
        "%d round(s), %.2fs; skipped %s",
        rep.n_cuts,
        rep.n_pool,
        rep.n_blocks_with_cuts,
        rep.n_blocks,
        rep.n_distinct,
        rep.n_rounds,
        rep.seconds,
        rep.skipped,
    )
    if not chosen:
        return model, rep
    return _with_rows(model, cols, chosen), rep


def strip_duals(result: Any) -> None:
    """Drop the added rows' multipliers from ``result.constraint_duals``: the caller
    did not write those rows, so they have no row to report a dual for."""
    duals = getattr(result, "constraint_duals", None)
    if isinstance(duals, dict) and any(str(k).startswith(ROW_PREFIX) for k in duals):
        result.constraint_duals = {
            k: v for k, v in duals.items() if not str(k).startswith(ROW_PREFIX)
        }


__all__ = [
    "FLAG",
    "ROW_PREFIX",
    "HullCut",
    "HullReport",
    "add_hull_cuts",
    "compute_hull_cuts",
    "enabled",
    "strip_duals",
    "wall_cap",
    "find_blocks",
]
