"""Generic quadratic-cone detection with a linear-row half-cone proof (#2387).

A row ``z' Q z + c0 <= 0`` (``c0 >= 0``, no linear part) whose quadratic form has
exactly one negative eigenvalue is a *two-sheeted* cone (a hyperboloid when
``c0 > 0``): the union of a convex set ``K+`` and its mirror ``K-``. When every
feasible point of the model lies in one sheet, the row is the same set as the
convex norm row

    sqrt(sum_k d_k (l_k . z)**2 + c0)  <=  sqrt(|d_n|) * s * (l_n . z),

which the curvature walker proves convex. MINLPLib's ``sssd*persp`` and
``ndcc*persp`` rows (``x b + x t - t b <= 0``, the perspective of
``t >= x / (1 - x)``) are this form; :mod:`.soc_rewrite`'s structural pattern
matcher does not see it (the negative part is not one product of nonnegative
factors), nor does SCIP's ``nlhdlr_soc``, which proves the sheet from variable
bounds only (``nlhdlr_soc.c:1249``) and reports no cone on sssd08-04.

Every step is exact or abstains
-------------------------------
1. **Factorization.** Lagrange's reduction of ``Q`` over ``fractions.Fraction``
   gives ``z' Q z = sum_k d_k (l_k . z)**2`` *identically* (the floats ``Q`` is
   read from are exact rationals). Sylvester's law of inertia makes the signs of
   the ``d_k`` the signs of ``Q``'s eigenvalues: exactly one ``d_n < 0`` is
   required, and at least one ``d_k > 0``.

2. **Which sheet.** Write ``t = l_n . z``, ``u_k = l_k . z``. On the cone
   ``sum d_k u_k**2 <= |d_n| t**2``. For a functional ``w = alpha l_n + sum_k
   beta_k l_k`` with ``alpha > 0`` and ``alpha**2 > |d_n| sum_k beta_k**2 / d_k``,
   Cauchy-Schwarz gives ``w . z <= t (alpha - sqrt(|d_n| sum beta_k**2 / d_k))
   < 0`` whenever ``t < 0``. So a proof that ``w . z >= 0`` on the feasible set is
   a proof that ``t >= 0`` there (``alpha < 0`` mirrors it to ``t <= 0``). Both
   conditions are checked in exact arithmetic.

3. **The proof of ``w . z >= 0``** is a nonnegative combination of the model's
   *linear* rows plus the variable bounds: for multipliers ``y >= 0`` on the
   ``<=`` rows and ``mu`` (any sign) on the equalities, ``w := (A_eq' mu -
   A_ub' y)`` restricted to the cone's support satisfies ``w . z >= mu' b_eq -
   y' b_ub + box_min(off-support residual)``. Any ``y``, ``mu`` give a valid
   bound, so a float LP (HiGHS, through ``scipy.optimize.linprog``) only
   *proposes* them; the functional and its bound are recomputed in exact
   arithmetic from the proposal, and the bound must be ``>= 0`` exactly. The box
   alone (``y = mu = 0``) is tried first. The LP is a guide, never the proof: a
   tolerance here could admit the wrong sheet.

The rewritten row implies the original *everywhere* (square both sides), and
every point satisfying the model's linear rows and the original row satisfies the
rewritten one (step 3 holds there). The linear rows are constraints of the same
model, so the model's feasible set is unchanged. A consumer that drops linear
rows sees a *restriction* of the original row, which is still valid for the
feasible set. The norm row's coefficients are the rationals of step 1 rounded to
``float64`` (and ``sqrt(|d_n|)``), the same last-bit standard as the structural
pass's ``sqrt(k)``.

Dual reduction (``ndcc``)
-------------------------
On ``ndcc*persp`` the sheet is *not* implied by the rows as written: a variable
``x`` with zero cost has one linear row bounding it below (``x >= sum flows``)
and occurs otherwise only in quadratic ``<=`` rows that are nondecreasing in
``x`` on the box. The feasible set then contains points of the wrong sheet
(``x`` above its row), and lowering ``x`` until that row is tight keeps every
row satisfied and the objective unchanged. Turning the row into an equality is
the classical dual (lock-based) reduction -- Gamrath, Koch, Martin, Miltenberger
and Weninger (2015), "Progress in presolving for mixed integer programming" --
extended to nonlinear down-locks by monotonicity on the box. Its premises:
``x`` continuous, absent from the objective, in exactly one linear row with the
down-lock sign, every other row containing it quadratic and monotone in the
right direction on the declared box, and the row's tight value provably above
``x``'s lower bound. Distinct reductions use distinct rows and none contains
another reduced variable, so they hold jointly. A reduction is applied only when
a cone's certificate uses that row *as an equality* (the multiplier has the
sign an inequality would not allow). The reduced model's feasible set is a
subset of the original's with the same optimal value; constraint duals of a
reduced row are not the caller's row's, so :func:`.soc_rewrite.convert_squared_soc_duals`
withholds them.

When the rows are used
----------------------
A cone row helps only when it makes the *whole model* convex: the convex-MINLP
route (#1059) then certifies it, while in a model that stays nonconvex the
spatial route sees a ``sqrt`` row where it had a bilinear one, and the #2387
panel measured that as a loss (batch_nc lost its certificate; pooling_epa1's
bound loosened from -280.86 to -281.15). So :mod:`.soc_rewrite` runs the detector
only when every row the classifier leaves unproven is at least a
:func:`cone_candidate` (``_generic_can_make_model_convex``), and keeps its rows
only when the rewritten model classifies convex
(``_keep_generic_rows_only_if_convex``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

import numpy as np

from discopt.modeling.core import (
    Constraint,
    Expression,
    FunctionCall,
    Model,
    Variable,
    VarType,
)

#: Largest cone support handled (the exact reduction is cubic in it).
_MAX_SUPPORT = 12

#: Flag (#2387): ``DISCOPT_QUAD_CONE_DETECT=0`` turns the generic detector off.
_FLAG = "DISCOPT_QUAD_CONE_DETECT"


def enabled() -> bool:
    """Whether the generic detector runs (default on; ``=0`` opts out)."""
    return os.environ.get(_FLAG, "1") != "0"


# --------------------------------------------------------------------------
# Exact algebra
# --------------------------------------------------------------------------


def lagrange_reduce(Q: list[list[Fraction]]) -> list[tuple[Fraction, list[Fraction]]]:
    """``[(d_k, l_k)]`` with ``z' Q z == sum_k d_k (l_k . z)**2`` exactly.

    Lagrange's reduction: pivot on a nonzero diagonal (complete the square); when
    the remaining diagonal is zero, eliminate a pair ``(i, j)`` with
    ``Q_ij != 0`` using ``2 a b / Q_ij = ((a + b)**2 - (a - b)**2) / (2 Q_ij)``
    with ``a = Q_i . z``, ``b = Q_j . z``. Each step zeroes at least one row, so
    the ``l_k`` are linearly independent and their count is ``rank(Q)``.
    """
    m = len(Q)
    R = [list(row) for row in Q]
    out: list[tuple[Fraction, list[Fraction]]] = []
    while True:
        piv = next((i for i in range(m) if R[i][i] != 0), None)
        if piv is not None:
            d = R[piv][piv]
            ell = [R[piv][j] / d for j in range(m)]
            out.append((d, ell))
            R = [[R[a][b] - d * ell[a] * ell[b] for b in range(m)] for a in range(m)]
            continue
        pair = next(((i, j) for i in range(m) for j in range(i + 1, m) if R[i][j] != 0), None)
        if pair is None:
            return out
        i, j = pair
        q = R[i][j]
        ri, rj = list(R[i]), list(R[j])
        out.append((1 / (2 * q), [ri[k] + rj[k] for k in range(m)]))
        out.append((-1 / (2 * q), [ri[k] - rj[k] for k in range(m)]))
        R = [[R[a][b] - (ri[a] * rj[b] + rj[a] * ri[b]) / q for b in range(m)] for a in range(m)]


def _solve_in_span(basis: list[list[Fraction]], target: list[Fraction]) -> Optional[list[Fraction]]:
    """Exact ``c`` with ``sum_k c_k basis[k] == target``, or ``None`` if none exists.

    ``basis`` rows are linearly independent (from :func:`lagrange_reduce`).
    """
    r, m = len(basis), len(target)
    # Augmented system: m equations (columns of basis) in r unknowns.
    M = [[basis[k][j] for k in range(r)] + [target[j]] for j in range(m)]
    row = 0
    pivots: list[int] = []
    for col in range(r):
        p = next((i for i in range(row, m) if M[i][col] != 0), None)
        if p is None:
            return None  # cannot happen for independent rows; abstain anyway
        M[row], M[p] = M[p], M[row]
        inv = 1 / M[row][col]
        M[row] = [v * inv for v in M[row]]
        for i in range(m):
            if i != row and M[i][col] != 0:
                f = M[i][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[row], strict=True)]
        pivots.append(col)
        row += 1
    if any(M[i][r] != 0 for i in range(row, m)):
        return None  # target not in the span
    return [M[k][r] for k in range(r)]


def sheet_sign(terms: list[tuple[Fraction, list[Fraction]]], neg: int, w: list[Fraction]) -> int:
    """``+1``/``-1`` when ``w . z >= 0`` on the cone pins ``t = l_neg . z`` to that
    sign (module docstring, step 2), else ``0``. Exact."""
    coef = _solve_in_span([ell for _, ell in terms], w)
    if coef is None:
        return 0
    alpha = coef[neg]
    if alpha == 0:
        return 0
    k = -terms[neg][0]
    rest = sum(
        (coef[j] * coef[j] / terms[j][0] for j in range(len(terms)) if j != neg),
        Fraction(0),
    )
    if alpha * alpha <= k * rest:
        return 0
    return 1 if alpha > 0 else -1


# --------------------------------------------------------------------------
# The linear system and the exact certificate
# --------------------------------------------------------------------------


def _frac(v: float) -> Fraction:
    return Fraction(float(v))


@dataclass
class LinearSystem:
    """The model's linear rows as ``A_ub z <= b_ub``, ``A_eq z == b_eq``.

    ``ub_rows``/``eq_rows`` map each matrix row back to the model's constraint
    index. ``reducible`` maps a dual-reduction candidate's constraint index to its
    ``A_ub`` row (see the module docstring); ``reduced`` is a copy with those rows
    as equalities, built on demand.
    """

    n: int
    A_ub: Any
    b_ub: np.ndarray
    ub_rows: list[int]
    A_eq: Any
    b_eq: np.ndarray
    eq_rows: list[int]
    lo: np.ndarray
    hi: np.ndarray
    reducible: dict[int, int] = field(default_factory=dict)
    lp_bounds: Optional[list[tuple[Optional[float], Optional[float]]]] = None
    #: ``reduced -> Highs`` holding this system's LP, built once: only the cost
    #: changes from one row's sheet LP to the next, so each re-solve is warm.
    lp_cache: dict[bool, Any] = field(default_factory=dict)


def flat_scalar_expr(model: Model) -> Any:
    """``j -> Expression`` of the ``j``-th scalar variable in declaration order."""
    starts: list[tuple[int, Variable]] = []
    off = 0
    for v in model._variables:
        starts.append((off, v))
        off += int(v.size)
    offs = np.asarray([o for o, _ in starts], dtype=np.int64)

    def get(j: int) -> Expression:
        k = int(np.searchsorted(offs, j, side="right")) - 1
        o, v = starts[k]
        if v.shape == ():
            return v
        if len(v.shape) == 1:
            idx: Any = int(j - o)
        else:
            idx = tuple(int(i) for i in np.unravel_index(j - o, v.shape))
        out: Expression = v[idx]
        return out

    return get


def build_linear_system(model: Model, work: Any) -> LinearSystem:
    """Collect the linear rows of ``model`` (each one charged to ``work``)."""
    import scipy.sparse as sp

    from .convexity.patterns import _box_bounds, _total_scalar_variables
    from .soc_rewrite import _sparse_affine

    n = _total_scalar_variables(model)
    lo, hi = _box_bounds(model)
    ub_r: list[np.ndarray] = []
    ub_v: list[np.ndarray] = []
    b_ub: list[float] = []
    ub_rows: list[int] = []
    eq_r: list[np.ndarray] = []
    eq_v: list[np.ndarray] = []
    b_eq: list[float] = []
    eq_rows: list[int] = []
    for i, c in enumerate(model._constraints):
        if not isinstance(c, Constraint) or getattr(c.body, "shape", ()) not in ((), (1,)):
            continue
        aff = _sparse_affine(c.body, model, work)
        if aff is None:
            continue
        idx, val, const = aff
        if c.sense in ("<=", ">="):
            s_ = 1.0 if c.sense == "<=" else -1.0
            ub_r.append(idx)
            ub_v.append(s_ * val)
            b_ub.append(-s_ * const)
            ub_rows.append(i)
        elif c.sense == "==":
            eq_r.append(idx)
            eq_v.append(val)
            b_eq.append(-const)
            eq_rows.append(i)

    def _mat(rs, vs):
        if not rs:
            return sp.csr_matrix((0, n))
        rows = np.concatenate([np.full(r.size, k) for k, r in enumerate(rs)])
        return sp.csr_matrix((np.concatenate(vs), (rows, np.concatenate(rs))), shape=(len(rs), n))

    return LinearSystem(
        n=n,
        A_ub=_mat(ub_r, ub_v),
        b_ub=np.asarray(b_ub, dtype=np.float64),
        ub_rows=ub_rows,
        A_eq=_mat(eq_r, eq_v),
        b_eq=np.asarray(b_eq, dtype=np.float64),
        eq_rows=eq_rows,
        lo=np.asarray(lo, dtype=np.float64),
        hi=np.asarray(hi, dtype=np.float64),
    )


def _box_min_exact(idx: np.ndarray, coef: list[Fraction], lo, hi) -> Optional[Fraction]:
    """Exact minimum of ``sum coef_j z_j`` over the box, ``None`` if unbounded."""
    total = Fraction(0)
    for j, a in zip(idx.tolist(), coef, strict=True):
        if a == 0:
            continue
        end = lo[j] if a > 0 else hi[j]
        if not math.isfinite(end) or abs(end) >= 1e20:
            return None
        total += a * _frac(end)
    return total


@dataclass
class Certificate:
    """``w . z_S >= bound`` on the polyhedron; ``used_as_equality`` lists the
    reducible rows (by constraint index) whose multiplier needed the equality."""

    w: list[Fraction]
    bound: Fraction
    used_as_equality: tuple[int, ...]


def exact_certificate(
    ls: LinearSystem,
    support: tuple[int, ...],
    target: list[Fraction],
    y_ub: np.ndarray,
    mu_eq: np.ndarray,
    allow_reduced: bool,
    adopt: bool = False,
) -> Optional[Certificate]:
    """An exact lower bound on ``target . z_S`` over the polyhedron, from the
    multipliers ``y_ub`` (on ``A_ub z <= b_ub``; wanted ``>= 0``) and ``mu_eq``.

    ``target . z_S = acc . z + (target - acc_S) . z_S - acc_off . z_off`` with
    ``acc = A_eq' mu - A_ub' y``; the first term is bounded by the rows, the other
    two by the box (they are the LP's reduced costs). A negative ``y`` on a
    reducible row is admitted (it uses the row as an equality) only when
    ``allow_reduced``; any other negative ``y`` is clipped to zero. Any
    multipliers give a valid bound: the LP only proposes them.

    With ``adopt``, a support residual the box cannot pay for (unbounded, or a
    negative contribution) is removed by proving ``w_j = acc_j`` instead of
    ``target_j``; the returned ``w`` then differs from ``target`` and the caller
    must re-check the sheet condition on it.
    """
    S = set(support)
    acc: dict[int, Fraction] = {}
    bound = Fraction(0)
    used: list[int] = []
    red_rows = {r: ci for ci, r in ls.reducible.items()} if allow_reduced else {}

    def add_row(A, r: int, mult: Fraction) -> None:
        s, e = A.indptr[r], A.indptr[r + 1]
        for j, a in zip(A.indices[s:e].tolist(), A.data[s:e].tolist(), strict=True):
            acc[j] = acc.get(j, Fraction(0)) + mult * _frac(a)

    for r in np.flatnonzero(y_ub).tolist():
        y = float(y_ub[r])
        if y < 0.0:
            if r not in red_rows:
                continue
            used.append(red_rows[r])
        m = _frac(y)
        # y (A z) <= y b  ->  -y A z >= -y b   (for y >= 0; equality otherwise)
        add_row(ls.A_ub, r, -m)
        bound -= m * _frac(ls.b_ub[r])
    for r in np.flatnonzero(mu_eq).tolist():
        m = _frac(float(mu_eq[r]))
        add_row(ls.A_eq, r, m)
        bound += m * _frac(ls.b_eq[r])
    resid: dict[int, Fraction] = {j: -a for j, a in acc.items() if j not in S}
    w: list[Fraction] = list(target)
    for k, (j, t) in enumerate(zip(support, target, strict=True)):
        res = t - acc.get(j, Fraction(0))
        if adopt and res != 0:
            box = _box_min_exact(np.asarray([j], dtype=np.int64), [res], ls.lo, ls.hi)
            if box is None or box < 0:
                # The box cannot pay for this residual -- typically float noise in
                # the LP's duals (0.4999999999999999 for 1/2). Prove the functional
                # the multipliers do combine to instead, ``w_j = acc_j``: that only
                # raises the bound, and the caller re-checks the sheet condition
                # on ``w`` (step 2), exactly.
                w[k] = acc.get(j, Fraction(0))
                res = Fraction(0)
        resid[j] = res
    cols = np.asarray(sorted(j for j, a in resid.items() if a != 0), dtype=np.int64)
    if cols.size:
        bm = _box_min_exact(cols, [resid[j] for j in cols.tolist()], ls.lo, ls.hi)
        if bm is None:
            return None
        bound += bm
    return Certificate(w=w, bound=bound, used_as_equality=tuple(sorted(set(used))))


def _lp_multipliers(
    ls: LinearSystem, support: tuple[int, ...], v: np.ndarray, reduced: bool
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Float LP ``min v . z_S`` over the linear rows; its multipliers, or ``None``."""
    import scipy.sparse as sp
    from scipy.optimize import linprog

    from discopt._optional_highs import highs_available

    cost = np.zeros(ls.n)
    cost[list(support)] = v
    A_ub, b_ub, A_eq, b_eq = ls.A_ub, ls.b_ub, ls.A_eq, ls.b_eq
    red = sorted(ls.reducible.values()) if reduced else []
    if red:
        A_eq = sp.vstack([A_eq, A_ub[red]]).tocsr()
        b_eq = np.concatenate([b_eq, b_ub[red]])
    m_ub = A_ub.shape[0]
    if highs_available():
        duals = _highs_row_duals(ls, reduced, cost, A_ub, b_ub, A_eq, b_eq)
        if duals is None:
            return None
        return _split_multipliers(ls, red, duals[:m_ub], duals[m_ub:])

    if ls.lp_bounds is None:
        # Built once per system: one tuple per column, and a certificate LP per row.
        def _finite(b: float) -> Optional[float]:
            return b if math.isfinite(b) and abs(b) < 1e20 else None

        ls.lp_bounds = [
            (_finite(a), _finite(b)) for a, b in zip(ls.lo.tolist(), ls.hi.tolist(), strict=True)
        ]
    bounds = ls.lp_bounds
    res = linprog(
        cost,
        A_ub=A_ub if A_ub.shape[0] else None,
        b_ub=b_ub if A_ub.shape[0] else None,
        A_eq=A_eq if A_eq.shape[0] else None,
        b_eq=b_eq if A_eq.shape[0] else None,
        bounds=bounds,
        method="highs",
    )
    if res.status != 0:
        return None
    ub_marg = np.asarray(res.ineqlin.marginals, dtype=np.float64) if m_ub else np.zeros(0)
    eq_marg = np.asarray(res.eqlin.marginals, dtype=np.float64) if A_eq.shape[0] else np.zeros(0)
    return _split_multipliers(ls, red, ub_marg, eq_marg)


def _highs_row_duals(
    ls: LinearSystem, reduced: bool, cost: np.ndarray, A_ub: Any, b_ub: Any, A_eq: Any, b_eq: Any
) -> Optional[np.ndarray]:
    """Row duals (``d obj / d rhs``, ``<=``-rows first) of ``min cost . z`` over the
    linear system, from a HiGHS object built once per ``(ls, reduced)``.

    Before, each row's LP went through ``scipy.optimize.linprog``, which re-validated
    and re-loaded the whole system per call: 1,783 calls cost ~27 s on
    radar-2000-10-a-6_lat_7 (13.8 s in option checking alone)."""
    import scipy.sparse as sp

    from discopt._optional_highs import require_highspy, run_checked

    hs = require_highspy("the quadratic-cone sheet LP")
    h = ls.lp_cache.get(reduced)
    if h is None:
        inf = hs.kHighsInf
        A = sp.vstack([A_ub, A_eq]).tocsc() if A_eq.shape[0] else sp.csc_matrix(A_ub)
        n, m = ls.n, A.shape[0]
        lp = hs.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_ = np.zeros(n)
        lo = np.asarray(ls.lo, dtype=np.float64)
        hi = np.asarray(ls.hi, dtype=np.float64)
        lp.col_lower_ = np.where(~np.isfinite(lo) | (lo <= -1e20), -inf, lo)
        lp.col_upper_ = np.where(~np.isfinite(hi) | (hi >= 1e20), inf, hi)
        bu = np.asarray(b_ub, dtype=np.float64)
        be = np.asarray(b_eq, dtype=np.float64)
        lp.row_lower_ = np.concatenate([np.full(bu.size, -inf), be])
        lp.row_upper_ = np.concatenate([bu, be])
        lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = A.indices.astype(np.int32)
        lp.a_matrix_.value_ = A.data.astype(np.float64)
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
        h = hs.Highs()
        h.silent()
        h.setOptionValue("output_flag", False)
        if h.passModel(lp) == hs.HighsStatus.kError:
            raise RuntimeError("HiGHS refused the quadratic-cone sheet LP (passModel)")
        ls.lp_cache[reduced] = h
    n = ls.n
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(cost, dtype=np.float64))
    run_checked(h)
    if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
        return None
    return np.asarray(h.getSolution().row_dual, dtype=np.float64)


def _split_multipliers(
    ls: LinearSystem, red: list[int], ub_marg: np.ndarray, eq_marg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(y, mu)`` from row duals ``d obj / d rhs`` (``<= 0`` on active ``<=`` rows of
    a min problem): ``y = -ub_marg``, with each reduced row's equality dual folded in."""
    y = -ub_marg if ub_marg.size else np.zeros(0)
    mu = eq_marg
    mu_eq = mu[: ls.A_eq.shape[0]]
    # A reduced row's equality multiplier, in A_ub's orientation: a <= row taken
    # as an equality with multiplier mu is the inequality multiplier -mu.
    y = y.copy()
    for k, r in enumerate(red):
        y[r] += -mu[ls.A_eq.shape[0] + k]
    return y, mu_eq


# --------------------------------------------------------------------------
# Dual reduction candidates (module docstring)
# --------------------------------------------------------------------------


def find_reducible_rows(model: Model, ls: LinearSystem, work: Any) -> dict[int, int]:
    """``{constraint index: A_ub row}`` of the rows a dual reduction may make
    equalities (one per reduced variable, jointly valid)."""
    from .quadratic_form import extract_quadratic_support
    from .soc_rewrite import _charge
    from .sparsity import _collect_variable_indices

    # A dual reduction is sound only when every row that mentions a reduced
    # variable is counted. Rows that are not a plain ``Constraint`` (indicator,
    # disjunctive, ...) are not read below, so abstain on any such model here
    # rather than rely on the soc_rewrite pre-gate refusing it (#2387 review).
    if any(not isinstance(c, Constraint) for c in model._constraints):
        return {}
    n = ls.n
    lin_rows = set(ls.ub_rows) | set(ls.eq_rows)
    ub_pos = {ci: r for r, ci in enumerate(ls.ub_rows)}
    occ_lin: dict[int, list[int]] = {}
    for ci_list, A in ((ls.ub_rows, ls.A_ub), (ls.eq_rows, ls.A_eq)):
        for r, ci in enumerate(ci_list):
            for j in A.indices[A.indptr[r] : A.indptr[r + 1]].tolist():
                occ_lin.setdefault(j, []).append(ci)
    # Nonlinear rows: their quadratic data, or "opaque" (a reason to refuse).
    quad: dict[int, tuple[tuple[int, ...], np.ndarray, np.ndarray, str]] = {}
    occ_nl: dict[int, list[int]] = {}
    opaque: set[int] = set()
    for i, c in enumerate(model._constraints):
        if i in lin_rows:
            continue
        _charge(work, 1)
        ext = extract_quadratic_support(c.body, model)
        if ext is None:
            opaque |= _collect_variable_indices(c.body, model)
            continue
        support, Qs, cs, _d = ext
        quad[i] = (support, Qs, cs, c.sense)
        for j in support:
            occ_nl.setdefault(j, []).append(i)
    obj = getattr(model, "_objective", None)
    in_obj = _collect_variable_indices(obj.expression, model) if obj is not None else set()
    flat_types = np.concatenate(
        [np.full(v.size, v.var_type is VarType.CONTINUOUS) for v in model._variables]
    )
    lo, hi = ls.lo, ls.hi
    chosen: dict[int, int] = {}
    reduced_vars: set[int] = set()
    for j in range(n):
        if j in in_obj or j in opaque or not flat_types[j] or not occ_nl.get(j):
            continue
        lrows = occ_lin.get(j, [])
        if len(lrows) != 1 or lrows[0] not in ub_pos:
            continue
        ci = lrows[0]
        r = ub_pos[ci]
        s, e = ls.A_ub.indptr[r], ls.A_ub.indptr[r + 1]
        cols = ls.A_ub.indices[s:e]
        vals = ls.A_ub.data[s:e]
        a = float(vals[cols == j].sum())
        # A_ub z <= b: a down-lock row for x_j is one with a < 0 (lowering x_j
        # raises the left side). Its tight value b - rest)/a must be >= lo_j.
        if not a < 0.0:
            continue
        if math.isfinite(lo[j]) and lo[j] > -1e20:
            # x_j at the tight row: (b - rest . z) / a >= lo_j  <=>  (a < 0)
            # rest . z >= b - a lo_j, needed for every z in the box.
            keep = cols != j
            mn = _box_min_exact(cols[keep], [_frac(v) for v in vals[keep]], lo, hi)
            if mn is None or mn < _frac(ls.b_ub[r]) - _frac(a) * _frac(lo[j]):
                continue
        ok = True
        for qi in occ_nl[j]:
            support, Qs, cs, sense = quad[qi]
            if sense not in ("<=", ">="):
                ok = False
                break
            p = support.index(j)
            # d body / d x_j = 2 Q[p, :] . z_S + c_p, a box lower (or upper) bound.
            grad = [_frac(2.0 * float(q)) for q in Qs[p]]
            sgn = 1 if sense == "<=" else -1
            g = [sgn * x for x in grad]
            mn = _box_min_exact(np.asarray(support, dtype=np.int64), g, lo, hi)
            if mn is None or mn + sgn * _frac(float(cs[p])) < 0:
                ok = False
                break
        if not ok:
            continue
        if ci in chosen or any(int(k) in reduced_vars for k in cols):
            continue
        if any(chosen_ci == ci for chosen_ci in chosen):
            continue
        row_vars = {int(k) for k in cols}
        if any(rv in row_vars for rv in reduced_vars):
            continue
        # No earlier reduced row may contain this variable either.
        if any(j in _row_cols(ls, chosen[c2]) for c2 in chosen):
            continue
        chosen[ci] = r
        reduced_vars.add(j)
    return chosen


def _row_cols(ls: LinearSystem, r: int) -> set[int]:
    return set(ls.A_ub.indices[ls.A_ub.indptr[r] : ls.A_ub.indptr[r + 1]].tolist())


# --------------------------------------------------------------------------
# The row detector
# --------------------------------------------------------------------------


@dataclass
class QuadraticCone:
    """A detected cone row: the norm row and the data for the dual conversion."""

    row: Constraint
    sign: float
    k: float
    t_idx: np.ndarray
    t_val: np.ndarray
    reduced_rows: tuple[int, ...]


def _candidate_directions(
    terms: list[tuple[Fraction, list[Fraction]]], neg: int, Qs: np.ndarray
) -> list[np.ndarray]:
    """Float directions to propose an LP certificate from: the reduction's
    ``l_n``, and the negative eigenvector of ``Q`` raw and under a symmetric
    log-least-squares (Curtis-Reid) scaling. Only proposals: step 3 verifies."""
    out = [np.array([float(x) for x in terms[neg][1]])]
    lam, V = np.linalg.eigh(Qs)
    out.append(V[:, int(np.argmin(lam))])
    m = Qs.shape[0]
    nz = [(i, j) for i in range(m) for j in range(i, m) if Qs[i, j] != 0.0]
    if nz:
        A = np.zeros((len(nz), m))
        b = np.zeros(len(nz))
        for r, (i, j) in enumerate(nz):
            A[r, i] += 1.0
            A[r, j] += 1.0
            b[r] = -math.log(abs(Qs[i, j]))
        dlog = np.linalg.lstsq(A, b, rcond=None)[0]
        d = np.exp(dlog)
        lam_s, V_s = np.linalg.eigh(d[:, None] * Qs * d[None, :])
        out.append(d * V_s[:, int(np.argmin(lam_s))])
    return out


def cone_candidate(c: Constraint, model: Model, work: Any = None) -> Optional[tuple]:
    """Step 1 alone: ``(sign, support, Qs, d0, terms, neg)`` when ``c`` is a quadratic
    row with no linear part and exactly one negative ``d_k``, else ``None``. Exact
    and LP-free, so it is the cheap test of whether a row *could* become a cone."""
    from .quadratic_form import extract_quadratic_support
    from .soc_rewrite import _charge

    if c.sense == "<=":
        sign = 1.0
    elif c.sense == ">=":
        sign = -1.0
    else:
        return None
    if getattr(c.body, "shape", ()) not in ((), (1,)):
        return None
    ext = extract_quadratic_support(c.body, model, max_support=_MAX_SUPPORT)
    if ext is None:
        return None
    support, Qs, cs, d0 = ext
    m = len(support)
    if m < 2 or m > _MAX_SUPPORT or np.any(cs != 0.0) or sign * d0 < 0.0:
        return None
    if not np.all(np.isfinite(Qs)):
        return None
    _charge(work, m * m * m)
    Qf = [[_frac(sign * float(Qs[i, j])) for j in range(m)] for i in range(m)]
    terms = lagrange_reduce(Qf)
    negs = [k for k, (d, _) in enumerate(terms) if d < 0]
    if len(negs) != 1 or len(terms) < 2:
        return None
    return sign, support, Qs, d0, terms, negs[0]


def detect_quadratic_cone(
    c: Constraint,
    model: Model,
    get_ls: Any,
    work: Any,
    scalar_expr: Any,
) -> Optional[QuadraticCone]:
    """The norm form of ``c`` when it is a provably one-sheeted quadratic cone.

    ``get_ls()`` returns the model's :class:`LinearSystem` (built once, lazily);
    ``scalar_expr(j)`` the expression of flat variable ``j``.
    """
    from .soc_rewrite import _charge

    cand = cone_candidate(c, model, work)
    if cand is None:
        return None
    sign, support, Qs, d0, terms, neg = cand
    ls: LinearSystem = get_ls()
    s = 0
    used: tuple[int, ...] = ()
    lo, hi = ls.lo, ls.hi
    sup_arr = np.asarray(support, dtype=np.int64)
    for v in _candidate_directions(terms, neg, sign * Qs):
        for direction in (v, -v):
            # The box alone first (y = mu = 0).
            w = [_frac(x) for x in direction]
            s_dir = sheet_sign(terms, neg, w)
            if not s_dir:
                continue  # this direction cannot pin the sheet, proof or not
            bm = _box_min_exact(sup_arr, w, lo, hi)
            if bm is not None and bm >= 0:
                s = s_dir
                break
            for reduced in (False, True) if ls.reducible else (False,):
                _charge(work, int(ls.A_ub.nnz + ls.A_eq.nnz + ls.n))
                mult = _lp_multipliers(ls, support, direction, reduced)
                if mult is None:
                    continue
                cert = exact_certificate(ls, support, w, mult[0], mult[1], reduced)
                if cert is None or cert.bound < 0:
                    # Float noise in the duals (0.4999999999999999 for 1/2) can leave
                    # a residual the box cannot pay for: prove the functional the
                    # multipliers combine to, if it still pins the same sheet.
                    cert = exact_certificate(ls, support, w, mult[0], mult[1], reduced, adopt=True)
                    if cert is None or cert.bound < 0:
                        continue
                    if sheet_sign(terms, neg, cert.w) != s_dir:
                        continue
                s = s_dir
                used = cert.used_as_equality
                break
            if s:
                break
        if s:
            break
    if not s:
        return None

    # The norm row: sqrt(sum_pos d_k u_k**2 + c0) <= sqrt(|d_n|) * s * t.
    def affine(ell: list[Fraction]) -> Optional[Expression]:
        e: Optional[Expression] = None
        for j, coef in zip(support, ell, strict=True):
            if coef == 0:
                continue
            term = float(coef) * scalar_expr(j)
            e = term if e is None else e + term
        return e

    q: Optional[Expression] = None
    for k, (d, ell) in enumerate(terms):
        if k == neg:
            continue
        a = affine(ell)
        if a is None:
            continue
        term = float(d) * a**2
        q = term if q is None else q + term
    c0 = sign * float(d0)
    if q is None:
        return None
    if c0 > 0.0:
        q = q + c0
    t_expr = affine(terms[neg][1])
    if t_expr is None:
        return None
    k_abs = float(-terms[neg][0])
    sqrt_k = math.sqrt(k_abs)
    rhs = (float(s) * sqrt_k) * t_expr
    row = Constraint(body=FunctionCall("sqrt", q) - rhs, sense="<=", rhs=0.0, name=c.name)
    t_val = np.array([float(s) * float(x) for x in terms[neg][1]], dtype=np.float64)
    keep = t_val != 0.0
    return QuadraticCone(
        row=row,
        sign=sign,
        k=k_abs,
        t_idx=sup_arr[keep],
        t_val=t_val[keep],
        reduced_rows=used,
    )
