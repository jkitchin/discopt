"""
Optimality-Based Bound Tightening (OBBT).

For each variable x_i, solves two LPs to find the tightest possible bounds:
  min x_i  subject to linear constraints  -> tightened lower bound
  max x_i  subject to linear constraints  -> tightened upper bound

The LPs go to an exact oracle, the in-house Rust simplex
(``discopt.solvers.lp_backend``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from discopt import _timing
from discopt._flat_index import resolve_scalar_slot
from discopt._relax._numeric import FLOAT_EPS, ROUNDOFF_OPS
from discopt._relax.scalarize import scalar_leaf_value, sum_is_full_reduction
from discopt.modeling.core import Model
from discopt.solvers import SolveStatus
from discopt.solvers.lp_backend import (
    get_exact_dual_lp_solver,
    get_exact_lp_solver,
    get_lp_solver,
)

logger = logging.getLogger(__name__)

# Beyond this magnitude the McCormick relaxation's LP is too ill-conditioned for
# an OBBT tightening to be rigorous. OBBT shrinks a variable's domain to an LP
# optimum, and a feasibility tolerance ``ftol`` against a constraint coefficient
# of size ``M`` lets the LP vertex sit ~``M*ftol`` past the true feasible point
# in that variable. Once that absolute slack approaches the integrality /
# feasibility tolerances the tightening can cut off a feasible (even optimal)
# point — e.g. the fractional power ``x**-3.5`` near 0 builds envelope slopes
# ~1e14 and OBBT then prunes the true optimum (the nvs08/fp soundness model).
# When the relaxation's largest magnitude exceeds this limit OBBT returns the
# box untightened: skipping is always sound, only weaker. Well-conditioned
# stiff models (e.g. the 1e6-coefficient #145 ratio) stay well under it and are
# still tightened by the exact (Rust simplex / HiGHS) oracle.
_OBBT_COND_LIMIT = 1e10

# OBBT tightens to the LP vertex objective, which is accurate on a well-conditioned
# basis but can drift a few ``ulp * cond`` *above* the true optimum when the
# McCormick coefficient spread makes the basis ill-conditioned (the nvs22
# false-certificate: a 1.000996 vertex for a true min of 1.0, rounded inward to
# prune the optimum). The Neumaier-Shcherbina safe dual bound is a rigorous lower
# bound on that LP min; when the vertex sits this far *above* it (relative), the
# vertex is untrustworthy and OBBT falls back to the safe bound instead of
# over-tightening. The threshold is far above honest vertex noise (~1e-9 on
# well-conditioned LPs) so trustworthy tightenings are preserved bit-for-bit —
# avoiding spurious box perturbations on knife-edge instances (st_e11) — while the
# gross ill-conditioned drift that prunes a feasible optimum is caught.
_OBBT_NS_GUARD = 1e-6


def _obbt_ns_strict() -> bool:
    """``DISCOPT_OBBT_NS_STRICT`` (#1917, default OFF): see ``SolverTuning.obbt_ns_strict``.

    The 1e-6 guard above accepts a vertex up to ~1e-6 above the true LP minimum as a
    bound; the hull eps-perspective lift amplified one such vertex into a false
    certificate. ON, every tightening takes ``min(raw, g)`` and none happens without
    ``g``."""
    from discopt.solver_tuning import current as _tuning

    return bool(_tuning().obbt_ns_strict)


def _ns_select(
    raw: float, g: Optional[float], *, require_ns: bool, strict: bool
) -> Optional[float]:
    """The value an OBBT probe may tighten to, given the vertex ``raw`` and NS bound ``g``.

    ``None`` means "do not tighten". Strict: ``min(raw, g)``, and ``None`` without
    ``g``. Legacy: ``g`` only when ``raw`` exceeds it by the ``_OBBT_NS_GUARD``
    margin, else ``raw``; without ``g`` the raw vertex unless ``require_ns``.

    ``require_ns`` (the relaxation is past ``_OBBT_COND_LIMIT``) also takes
    ``min(raw, g)`` with the flag OFF (#2088). That LP is only allowed to tighten
    because ``g`` is rigorous; its vertex is exactly the value the conditioning
    guard says not to trust, so the 1e-6 guard's tolerance cannot apply to it.
    Measured on the eps-perspective hull of GDPlib clay0303 (``_cond`` ~1e16 from
    the ``1/eps`` lift): a min probe returned raw 1.25e-7 against g = -6.9e-7, the
    guard accepted the vertex, the column's lb left the feasible value 0, and the
    solve certified 28351.42 for an optimum of 26669.11."""
    if g is None:
        return None if (strict or require_ns) else raw
    if strict or require_ns:
        return min(float(raw), float(g))
    if raw > g + _OBBT_NS_GUARD * (1.0 + abs(raw)):
        return float(g)
    return float(raw)


def _ns_safe_lp_lower_bound(c, dual_values, A_ub, b_ub, lo, hi, *, rc_snap_tol=0.0, n_eq=0):
    """Neumaier-Shcherbina rigorous lower bound on ``min c^T x`` over the box LP.

    The LP is ``min c^T x  s.t.  A_ub x <= b_ub,  lo <= x <= hi``. For *any*
    ``y >= 0`` (multipliers on the ``<=`` rows), weak duality gives

        g(y) = -b^T y + sum_j  min_{x_j in [lo_j, hi_j]} (c + A^T y)_j x_j

    and ``g(y) <= true min c^T x``. We take ``y = max(-row_dual, 0)`` from the
    LP's reported duals: HiGHS returns ``row_dual <= 0`` on an active ``<=`` row,
    so ``-row_dual`` is the non-negative multiplier and ``g(y)`` reproduces the
    LP optimum *exactly* on a well-conditioned solve. The crucial property is
    that ``g(y) <= true min`` holds for the clamped ``y`` regardless of how the
    duals were obtained, so when the simplex basis is ill-conditioned (a wide
    McCormick coefficient spread) and the reported vertex objective drifts a few
    ``ulp * cond`` *above* the true minimum, ``g(y)`` stays a sound under-estimate
    rather than an over-tightening that could prune the global optimum (the
    nvs22 false-certificate). Tightening OBBT bounds to ``g(y)`` instead of the
    raw vertex objective is therefore sound at any conditioning, and loses no
    tightness where the LP is well-behaved.

    The float64 value minus a magnitude-scaled margin is capped by the enclosed
    ``milp_simplex.rigorous_ns_bound_std`` on the slack-augmented system
    ``[A_ub | I] (x, s) = b_ub`` (``s >= 0`` on inequality rows, ``s = 0`` on
    equality rows): a margin cannot cover a reduced cost that cancels to ``0`` in
    float64 and drops its ``rc·bound`` term (#1956 sweep, ``-1e-10`` reported for an
    LP whose minimum is ``-0.0555``). Returns ``None`` when no usable or no proved
    lower bound exists.

    ``rc_snap_tol`` (default ``0.0`` -> disabled, exact legacy behaviour) enables
    the reduced-cost snap needed to consume an *interior-point* dual (POUNCE)
    instead of a vertex dual. A column whose binding bound is infinite must have
    ``rc == 0`` in any dual-feasible point (otherwise the LP is unbounded in that
    direction), so a vertex solver reports exactly 0 there and this term drops
    out. An IPM reports a small convergence *residual* instead, and ``rc * inf``
    then blows ``g`` to ``-inf`` -> the whole bound is discarded as ``None`` (seen
    on nvs05 / nvs22 / st_e36, whose lifted LPs carry free columns). When
    ``rc_snap_tol > 0`` we snap ``|rc| <= rc_snap_tol`` to 0 **only** where the
    binding bound is infinite, recovering the KKT value the residual masks. This
    is rigorous iff ``rc_snap_tol`` dominates the solver's dual-infeasibility
    residual: tie it to POUNCE's reported ``final_unscaled_dual_inf``
    (pounce#174) for a certificate; a fixed tol is a well-motivated heuristic
    (same epistemic class as the float margin above) until that lands. A genuine
    nonzero reduced cost on an infinite-bound column exceeds the tol, is NOT
    snapped, and correctly yields ``None`` -- so the tol also guards against
    masking real unboundedness.

    ``n_eq`` (default ``0``) marks the last ``n_eq`` rows of ``(A_ub, b_ub)`` as
    *equality* rows (``A_eq x == b_eq``, appended after the inequality rows —
    the simplex/HiGHS ``dual_values`` order). An equality contributes
    ``v^T(A_eq x - b_eq) == 0`` for every feasible ``x`` regardless of the sign
    of ``v``, so its multiplier is *free*: only the leading inequality block is
    clamped to ``>= 0``. Clamping an equality multiplier would still be sound
    (it just picks a different valid ``y``) but needlessly weakens ``g``; leaving
    it free keeps the bound as tight as the vertex duals allow.
    """
    import scipy.sparse as sp

    if dual_values is None:
        return None
    y = np.array(dual_values, dtype=np.float64)  # copy: must not mutate caller's duals
    if y.size == 0:
        return None
    # HiGHS reports ``rc = c - A^T·dual`` so the weak-duality multiplier is
    # ``-dual``. Inequality (``<=``) rows require a non-negative multiplier for
    # ``g(y) <= min`` to hold; the trailing ``n_eq`` equality rows carry a
    # free-sign multiplier and are left unclamped.
    y = -y
    n_ub = y.size - int(n_eq)
    if n_ub > 0:
        np.clip(y[:n_ub], 0.0, None, out=y[:n_ub])  # inequality rows: max(-dual, 0)
    c = np.asarray(c, dtype=np.float64)
    if A_ub is None or b_ub is None:
        rc = c.copy()
        const = 0.0
    else:
        b_arr = np.asarray(b_ub, dtype=np.float64)
        if y.shape[0] != b_arr.shape[0]:
            return None
        At_y = (A_ub.T @ y) if sp.issparse(A_ub) else (np.asarray(A_ub).T @ y)
        rc = c + np.asarray(At_y).ravel()
        const = -float(b_arr @ y)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    # min_{x_j in [lo_j,hi_j]} rc_j x_j  = lo_j if rc_j>0, hi_j if rc_j<0, else 0
    # (the rc_j==0 case contributes 0 even when that bound is infinite).
    contrib = np.zeros_like(rc)
    pos = rc > 0.0
    neg = rc < 0.0
    if rc_snap_tol > 0.0:
        # Snap a near-zero reduced cost to 0 only where the binding bound is
        # infinite (a finite-bound column never traps), recovering the KKT value
        # an interior-point residual masks. See the docstring for the rigor
        # argument and the pounce#174 dependency.
        snap = (pos & (rc <= rc_snap_tol) & ~np.isfinite(lo)) | (
            neg & (-rc <= rc_snap_tol) & ~np.isfinite(hi)
        )
        pos = pos & ~snap
        neg = neg & ~snap
    contrib[pos] = rc[pos] * lo[pos]
    contrib[neg] = rc[neg] * hi[neg]
    g = const + float(contrib.sum())
    if not np.isfinite(g):
        return None
    # Margin >> the float64 rounding error of the two dot products above
    # (~n * eps * magnitude); keeps g a rigorous under-estimate.
    margin = 1e-10 * (1.0 + abs(const) + float(np.abs(contrib).sum()))
    if rc_snap_tol > 0.0:
        # The snap replaces a reduced cost by 0 on an open side, which no enclosure
        # can prove; this arm stays the heuristic the docstring describes.
        return g - margin
    proved = _rigorous_ns_slack_form(c, y, A_ub, b_ub, lo, hi, n_ub)
    if proved is None:
        return None
    return min(g - margin, proved)


def _rigorous_ns_slack_form(c, y, A_ub, b_ub, lo, hi, n_ub):
    """Proved lower bound of ``_ns_safe_lp_lower_bound``'s ``g(y)`` (``None`` if none).

    ``A_ub x <= b_ub`` becomes ``[A_ub | I] (x, s) = b_ub`` with ``s >= 0`` on the
    leading ``n_ub`` inequality rows and ``s = 0`` on the equality rows; the standard
    form multiplier is ``-y``, so ``c - [A|I]ᵀ(-y) = (c + Aᵀy, y)`` and ``bᵀ(-y)`` are
    exactly this function's reduced costs and constant. A slack's reduced cost is
    ``y_i >= 0`` against a lower bound of ``0`` (or a fixed ``0``), so it adds nothing.
    """
    import scipy.sparse as sp

    from discopt.solvers.milp_simplex import rigorous_ns_bound_std

    n = c.shape[0]
    if A_ub is None or b_ub is None:
        a_std = sp.csc_matrix((0, n))
        b_std = np.zeros(0)
        y_std = np.zeros(0)
        lb, ub = lo, hi
    else:
        m = int(np.asarray(b_ub).shape[0])
        a_std = sp.hstack([sp.csc_matrix(A_ub), sp.identity(m, format="csc")], format="csc")
        b_std = np.asarray(b_ub, dtype=np.float64)
        y_std = -y
        s_hi = np.zeros(m)
        s_hi[:n_ub] = np.inf
        lb = np.concatenate([lo, np.zeros(m)])
        ub = np.concatenate([hi, s_hi])
        c = np.concatenate([c, np.zeros(m)])
    return rigorous_ns_bound_std(y_std, c, a_std, b_std, lb, ub)


def _max_abs(x) -> float:
    """Largest finite absolute entry of ``x`` (0.0 for ``None``/empty).

    Used to gauge an OBBT projection LP's conditioning (coefficient spread) so
    the caller can require the rigorous NS-safe bound on ill-conditioned systems.
    """
    if x is None:
        return 0.0
    import scipy.sparse as sp

    if sp.issparse(x):
        return float(np.abs(x.data).max()) if x.nnz else 0.0
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    finite = arr[np.isfinite(arr)]
    return float(np.abs(finite).max()) if finite.size else 0.0


def _equilibrate_rows(A_ub, b_ub):
    """Row-equilibrate an inequality system ``A x <= b`` for an OBBT projection LP.

    Returns ``(A_s, b_s)`` where each row ``i`` is scaled by a positive factor
    ``d_i = 1 / max(||A[i,:]||_inf, |b_i|, 1)``. Multiplying a ``<=`` row by a
    positive constant is an *exact equivalence* — it leaves the feasible set, and
    therefore the optimum of every ``min/max x_j`` projection, unchanged in exact
    arithmetic. What it changes is the *floating-point* conditioning of the
    simplex basis: an OBBT relaxation can mix coefficients spanning many orders of
    magnitude (cleared-denominator / lifted-monomial rows reach ~1e9), and solving
    an ill-conditioned basis ``B y = b`` amplifies the unit roundoff by ``cond(B)``,
    so the reported vertex — and hence ``min/max x_j`` — can sit ~``cond(B)*u`` past
    the true projection. On an *integer* variable that sub-unit slack rounds inward
    to a full unit and can prune the global optimum, producing a certified-WRONG
    answer (nvs22). Equilibrating the rows to unit infinity-norm removes that
    spurious spread before the exact solve, so the vertex the simplex returns is
    accurate and the tightening is rigorous. The objective ``c`` (a unit ``±e_j``)
    and the variable bounds are untouched, so the returned objective is directly
    the bound; a warm basis stays valid because row scaling does not change which
    constraints are active.
    """
    import scipy.sparse as sp

    if A_ub is None or b_ub is None:
        return A_ub, b_ub
    b_arr = np.asarray(b_ub, dtype=np.float64)
    if sp.issparse(A_ub):
        A_csr = A_ub.tocsr()
        # Per-row infinity norm: abs() makes all stored entries non-negative, so
        # the row max (which also accounts for implicit zeros) is ||A[i,:]||_inf.
        row_inf = np.abs(A_csr).max(axis=1).toarray().ravel()
        scale = np.maximum.reduce([row_inf, np.abs(b_arr), np.ones_like(row_inf)])
        d = 1.0 / scale
        return (sp.diags(d) @ A_csr).tocsr(), b_arr * d
    A_arr = np.asarray(A_ub, dtype=np.float64)
    row_inf = np.abs(A_arr).max(axis=1) if A_arr.size else np.zeros(A_arr.shape[0])
    scale = np.maximum.reduce([row_inf, np.abs(b_arr), np.ones_like(row_inf)])
    d = 1.0 / scale
    return A_arr * d[:, None], b_arr * d


def _simplex_available() -> bool:
    """Whether the pure-Rust CSC warm-start simplex binding is importable."""
    try:
        from discopt.solvers.lp_simplex import SIMPLEX_AVAILABLE

        return bool(SIMPLEX_AVAILABLE)
    except ImportError:
        return False


class _PersistentProbeLP:
    """A per-sweep OBBT projection LP whose structure is assembled **once**.

    Within one OBBT sweep the inequality system ``A_ub x <= b_ub`` (already
    equilibrated, cutoff row appended) is *fixed* — only the objective ``c``
    (``+e_j`` / ``-e_j`` per probe) and, as tightenings accumulate, the variable
    box change. Building the standard form ``[A_ub | I_m] z = b`` in CSC once and
    re-solving per probe with a swapped objective (T2.2(a)) removes the
    per-probe ``sp.csc_matrix`` / dense ``a_std`` marshalling that dominated the
    OBBT wall clock (bottleneck-profile B1: scipy CSR realloc per solve ≈ 33% of
    wall).

    Each :meth:`solve` optionally ingests the previous probe's optimal basis
    ``(col_status, basic_vars)`` (T2.2(b)); because consecutive probes differ
    only in the objective over a (weakly) shrinking box, that basis is usually
    still **primal-feasible**, so the Rust ``solve_lp_cols_warm`` path finishes
    in a primal phase-2 (a handful of pivots) — and, whenever the warm basis is
    unusable or a box tightening made it primal-infeasible, falls to the trusted
    cold two-phase solve on the same matrix. The returned objective is the exact
    vertex optimum either way, so warming can only change speed, never the
    tightening (the differential-neutrality invariant). A non-``optimal`` status
    is surfaced unchanged; the caller then drops the warm basis for that probe.

    This entry is used only when the pure-Rust simplex binding is importable
    (the exact-oracle requirement of OBBT); the caller keeps the seam-based
    fallback for the POUNCE-only / no-backend configurations.
    """

    __slots__ = ("_n", "_m", "_indptr", "_indices", "_data", "_b")

    def __init__(self, A_ub, b_ub, n_total: int):
        import scipy.sparse as sp

        n = int(n_total)
        if A_ub is not None and b_ub is not None and np.size(b_ub) > 0:
            a_struct = (
                sp.csc_matrix(A_ub)
                if sp.issparse(A_ub)
                else sp.csc_matrix(np.asarray(A_ub, dtype=np.float64).reshape(-1, n))
            )
            b_vec = np.asarray(b_ub, dtype=np.float64).ravel()
        else:
            a_struct = sp.csc_matrix((0, n), dtype=np.float64)
            b_vec = np.zeros(0, dtype=np.float64)
        m = a_struct.shape[0]
        # Standard form ``[A_ub | I_m] z = b`` (one slack per inequality row),
        # assembled once in CSC and reused for every probe in the sweep.
        if m > 0:
            a_std = sp.hstack(
                [a_struct, sp.identity(m, format="csc", dtype=np.float64)], format="csc"
            ).tocsc()
        else:
            a_std = a_struct.tocsc()
        self._n = n
        self._m = m
        self._indptr = np.ascontiguousarray(a_std.indptr, dtype=np.int64)
        self._indices = np.ascontiguousarray(a_std.indices, dtype=np.int64)
        self._data = np.ascontiguousarray(a_std.data, dtype=np.float64)
        self._b = np.ascontiguousarray(b_vec, dtype=np.float64)

    def solve(self, c, lb_arr, ub_arr, warm_basis, time_limit_s=None):
        """Solve ``min c^T x  s.t.  A_ub x <= b_ub, lb <= x <= ub`` at this box.

        ``time_limit_s`` (seconds, ``None`` = unbounded) is this one LP's wall-clock
        budget, forwarded to the simplex's polled deadline; a solve it cuts short is
        non-optimal and so tightens nothing (#2006: without it a single root-OBBT
        probe on QPLIB_5875 ran 49.6 s inside a 5 s phase budget). The sweep passes
        its remaining ``deadline`` here, not the caller's ``time_limit_per_lp``
        (#2065; see :func:`run_obbt_on_relaxation`).

        Returns ``(status, objective, dual_values, basis, wall_time)`` — ``status``
        a :class:`SolveStatus`, ``objective``/``dual_values`` ``None`` on any
        non-optimal exit, ``basis`` the optimal ``(col_status, basic_vars)`` tuple
        to thread into the next probe, ``wall_time`` the elapsed solve seconds.
        """
        import time as _time

        from discopt._rust import solve_lp_warm_csc_py

        n, m = self._n, self._m
        c_std = np.concatenate([np.asarray(c, dtype=np.float64).ravel(), np.zeros(m)])
        lb_std = np.concatenate([np.asarray(lb_arr, dtype=np.float64), np.zeros(m)])
        ub_std = np.concatenate(
            [np.asarray(ub_arr, dtype=np.float64), np.full(m, 1e20, dtype=np.float64)]
        )
        if warm_basis is not None:
            cs0 = np.ascontiguousarray(warm_basis[0], dtype=np.int8)
            bv0 = np.ascontiguousarray(warm_basis[1], dtype=np.int64)
        else:
            cs0 = None
            bv0 = None
        t0 = _time.perf_counter()
        with _timing.charge("rust"):
            status, _x_full, obj, _iters, cs, bv, dual, _ray = solve_lp_warm_csc_py(
                np.ascontiguousarray(c_std),
                m,
                n + m,
                self._indptr,
                self._indices,
                self._data,
                self._b,
                np.ascontiguousarray(lb_std),
                np.ascontiguousarray(ub_std),
                cs0,
                bv0,
                1e-9,
                100_000,
                time_limit_s,
            )
        wall = _time.perf_counter() - t0
        status_map = {
            "optimal": SolveStatus.OPTIMAL,
            "infeasible": SolveStatus.INFEASIBLE,
            "unbounded": SolveStatus.UNBOUNDED,
            "iter_limit": SolveStatus.ITERATION_LIMIT,
            "numerical": SolveStatus.ERROR,
        }
        st = status_map.get(status, SolveStatus.ERROR)
        if st != SolveStatus.OPTIMAL:
            return st, None, None, None, wall
        # Row duals in HiGHS order (inequality rows, then the appended cutoff row);
        # the equilibration is folded into the CSC matrix, so ``dual`` matches the
        # ``A_ub``/``b_ub`` the caller holds. Attach only when finite (a consumer
        # degrades to the raw vertex when a multiplier is non-finite).
        y = np.asarray(dual, dtype=np.float64)
        dual_values = y if (y.shape[0] == m and np.all(np.isfinite(y))) else None
        basis = (np.asarray(cs, dtype=np.int8), np.asarray(bv, dtype=np.int64))
        return SolveStatus.OPTIMAL, float(obj), dual_values, basis, wall


def solve_lp(**kwargs):
    """Module-level default LP solve (in-house Rust simplex, POUNCE fallback).

    Indirected through the backend selector so discopt runs POUNCE-only
    and so tests can monkeypatch this symbol. Resolved lazily — importing
    this module never requires a solver to be installed.
    """
    return get_lp_solver(prefer_pounce=False)(**kwargs)


@dataclass
class ObbtResult:
    """Result of running OBBT on a model."""

    tightened_lb: np.ndarray
    tightened_ub: np.ndarray
    n_lp_solves: int
    n_tightened: int
    total_lp_time: float


def _extract_linear_constraints(
    model: Model,
    sparse: bool = False,
) -> tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    int,
]:
    """Extract linear inequality and equality constraints from a model.

    Walks each constraint, extracts coefficients for linear constraints.
    Non-linear constraints are skipped (OBBT uses only the LP relaxation).

    Returns:
        (A_ub, b_ub, A_eq, b_eq, n_vars) or (None, None, None, None, n_vars)
        if no linear constraints found.

    With ``sparse=True`` the two matrices are ``scipy.sparse.csr_matrix`` with
    sorted column indices and no stored zeros -- exactly
    ``csr_matrix(dense)`` of the default output, which is what
    :func:`discopt.solvers.lp_simplex.solve_lp` builds from a dense input, so a
    caller that hands them to the exact LP oracle solves the identical LP. The
    dense form of a GDPlib model can be gigabytes at 0.02% density (#1917:
    stranded_gas, 14887 x 57810, 6.4 GiB), and re-sparsifying it on every LP is
    what made mbigm lowering take more than 600 s.
    """
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        Constraint,
        Expression,
        IndexExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    n_vars = sum(v.size for v in model._variables)

    def _compute_var_offset(var: Variable) -> int:
        # Memoized O(1) prefix-sum lookup; see Model._flat_var_offset (#654, #863).
        return model._flat_var_offset(var)

    def _extract_coeffs(
        expr: Expression,
    ) -> Optional[tuple[dict[int, float], float]]:
        """Extract linear coefficients. Returns (var_idx -> coeff, offset)."""
        if isinstance(expr, (Constant, Parameter)):
            # #1825: an array-valued leaf makes the body several rows. Summing it
            # turned ``x >= [5, 1]`` into ``x >= 6`` and OBBT tightened past the
            # optimum ``x = 5``; the row is declined instead.
            value = scalar_leaf_value(expr)
            return None if value is None else ({}, value)

        if isinstance(expr, Variable):
            offset = _compute_var_offset(expr)
            if expr.size == 1:
                return {offset: 1.0}, 0.0
            return None

        if isinstance(expr, BinaryOp):
            if expr.op == "+":
                left = _extract_coeffs(expr.left)
                right = _extract_coeffs(expr.right)
                if left is None or right is None:
                    return None
                lc, lo = left
                rc, ro = right
                merged = dict(lc)
                for k, v in rc.items():
                    merged[k] = merged.get(k, 0.0) + v
                return merged, lo + ro

            if expr.op == "-":
                left = _extract_coeffs(expr.left)
                right = _extract_coeffs(expr.right)
                if left is None or right is None:
                    return None
                lc, lo = left
                rc, ro = right
                merged = dict(lc)
                for k, v in rc.items():
                    merged[k] = merged.get(k, 0.0) - v
                return merged, lo - ro

            if expr.op == "*":
                left = _extract_coeffs(expr.left)
                right = _extract_coeffs(expr.right)
                if left is None or right is None:
                    return None
                lc, lo = left
                rc, ro = right
                if not lc:
                    # Left is constant
                    return {k: v * lo for k, v in rc.items()}, lo * ro
                if not rc:
                    # Right is constant
                    return {k: v * ro for k, v in lc.items()}, lo * ro
                return None

            if expr.op == "/":
                left = _extract_coeffs(expr.left)
                right = _extract_coeffs(expr.right)
                if left is None or right is None:
                    return None
                lc, lo = left
                rc, ro = right
                if not rc and abs(ro) > 1e-30:
                    inv = 1.0 / ro
                    return {k: v * inv for k, v in lc.items()}, lo * inv
                return None

            return None

        if isinstance(expr, UnaryOp):
            if expr.op == "neg":
                inner = _extract_coeffs(expr.operand)
                if inner is None:
                    return None
                coeffs, offset = inner
                return {k: -v for k, v in coeffs.items()}, -offset
            return None

        if isinstance(expr, IndexExpression):
            # #941: `base_offset + idx` took a negative index literally, naming a
            # slot that belongs to a different variable. Shared resolver.
            slot = resolve_scalar_slot(expr, model)
            if slot is not None:
                return {slot: 1.0}, 0.0
            return None

        if isinstance(expr, SumExpression):
            # Only a full reduction is the single row this returns. An axis
            # reduction stands for one row per surviving element, and merging
            # their coefficients would hand OBBT a constraint the model does not
            # contain -- an invalid tightening, not just a weak one (#1160).
            if not sum_is_full_reduction(expr):
                return None
            if isinstance(expr.operand, (Constant, Parameter)):
                # The full reduction of a bare constant is exactly its sum. Only
                # the bare leaf qualifies: ``sum(x0 + [1, 2])`` is ``2*x0 + 3``,
                # which a per-leaf fold would get wrong (#1825).
                return {}, float(np.sum(expr.operand.value))
            return _extract_coeffs(expr.operand)

        if isinstance(expr, SumOverExpression):
            merged: dict[int, float] = {}
            total_offset = 0.0
            for t in expr.terms:
                result = _extract_coeffs(t)
                if result is None:
                    return None
                coeffs, offset = result
                total_offset += offset
                for k, v in coeffs.items():
                    merged[k] = merged.get(k, 0.0) + v
            return merged, total_offset

        return None

    ub_rows: list[tuple[dict[int, float], float]] = []
    eq_rows: list[tuple[dict[int, float], float]] = []

    for constr in model._constraints:
        if not isinstance(constr, Constraint):
            continue

        result = _extract_coeffs(constr.body)
        if result is None:
            continue

        coeffs, offset = result
        adjusted_rhs = constr.rhs - offset

        if constr.sense == "<=":
            ub_rows.append((coeffs, adjusted_rhs))
        elif constr.sense == "==":
            eq_rows.append((coeffs, adjusted_rhs))
        elif constr.sense == ">=":
            # a >= b  <=>  -a <= -b
            neg_coeffs = {k: -v for k, v in coeffs.items()}
            ub_rows.append((neg_coeffs, -adjusted_rhs))

    # #1979: the affine domain rows of the model's functions (``log(t)`` needs
    # ``t >= 0``, ...), ``terms . x + const >= lo`` -> ``-terms . x <= const - lo``.
    from discopt._relax.function_domains import affine_domain_rows, function_domains_enabled

    if function_domains_enabled():
        for _dterms, _dconst, _dlo in affine_domain_rows(model):
            ub_rows.append(({j: -a for j, a in _dterms.items()}, _dconst - _dlo))

    if sparse:
        A_ub_s, b_ub_s = _rows_to_csr(ub_rows, n_vars)
        A_eq_s, b_eq_s = _rows_to_csr(eq_rows, n_vars)
        return A_ub_s, b_ub_s, A_eq_s, b_eq_s, n_vars

    A_ub = None
    b_ub = None
    if ub_rows:
        A_ub = np.zeros((len(ub_rows), n_vars), dtype=np.float64)
        b_ub = np.zeros(len(ub_rows), dtype=np.float64)
        for i, (coeffs, rhs) in enumerate(ub_rows):
            for var_idx, coeff in coeffs.items():
                if var_idx < n_vars:
                    A_ub[i, var_idx] = coeff
            b_ub[i] = rhs

    A_eq = None
    b_eq = None
    if eq_rows:
        A_eq = np.zeros((len(eq_rows), n_vars), dtype=np.float64)
        b_eq = np.zeros(len(eq_rows), dtype=np.float64)
        for i, (coeffs, rhs) in enumerate(eq_rows):
            for var_idx, coeff in coeffs.items():
                if var_idx < n_vars:
                    A_eq[i, var_idx] = coeff
            b_eq[i] = rhs

    return A_ub, b_ub, A_eq, b_eq, n_vars


def _rows_to_csr(rows: list[tuple[dict[int, float], float]], n_vars: int):
    """``(dict-row, rhs)`` pairs as a CSR matrix and rhs vector, or ``(None, None)``.

    Matches ``csr_matrix`` of the dense matrix the default path of
    :func:`_extract_linear_constraints` builds: columns past ``n_vars`` are dropped
    as there, each row's columns are sorted, and zero coefficients are not stored.
    """
    import scipy.sparse as sp

    if not rows:
        return None, None
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    b = np.zeros(len(rows), dtype=np.float64)
    for i, (coeffs, rhs) in enumerate(rows):
        for var_idx in sorted(coeffs):
            coeff = float(coeffs[var_idx])
            if var_idx < n_vars and coeff != 0.0:
                indices.append(var_idx)
                data.append(coeff)
        indptr.append(len(indices))
        b[i] = rhs
    A = sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float64),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(len(rows), n_vars),
    )
    return A, b


def _internal_cutoff_row(model: Model, obj_coeffs: np.ndarray) -> np.ndarray:
    """The row of the internal-space cutoff ``row @ x <= z_internal``.

    ``obj_coeffs`` are the coefficients ``c`` of the *user's* objective
    ``f(x) = c'x``.  Every cutoff parameter in this layer carries the incumbent
    in the **internal minimization space** — ``z = -f(x_inc)`` for a MAXIMIZE
    model, which is what ``tree.incumbent()[1]`` and AMP's ``UB`` hold — so the
    row expressing "no worse than the incumbent" is the *internal* objective's
    row, ``sign * c`` with ``sign = objective_sense_sign(model)``, and the
    right-hand side is the cutoff verbatim in both senses:

    * minimize: ``c'x <= z``, i.e. ``f(x) <= f(x_inc)``;
    * maximize: ``-c'x <= z``, i.e. ``f(x) >= -z = f(x_inc)``.

    Getting this wrong is issue #1373.  Negating the right-hand side on the
    maximize arm (which is what this did, while every caller handed it an
    internal value) gives ``-c'x <= -z``, i.e. ``f(x) >= z = -f(x_inc)`` — a
    cut at the *reflected* incumbent.  Whenever ``f(x_inc) < 0`` that is
    strictly tighter than valid and excludes the optimum; measured on
    ``max -2x - 3y`` s.t. ``x + y >= 5`` it empties the feasible region outright,
    so the cutoff was silently dead on every maximize model rather than helpful.
    The sign itself comes from the one definition of it (#1299), never rewritten
    by hand here.
    """
    from discopt.modeling.core import objective_sense_sign

    sign = objective_sense_sign(model)
    return sign * np.asarray(obj_coeffs, dtype=np.float64).reshape(1, -1)


def _internal_cutoff_rhs(model: Model, incumbent_cutoff: float, obj_offset: float) -> float:
    """The right-hand side pairing :func:`_internal_cutoff_row`.

    The internal objective of ``f(x) = c'x + k`` is ``sign * (c'x + k)``, so
    "no worse than the incumbent" is ``sign * c'x <= z - sign * k``. The row
    carries no constant column, so ``k`` must move to the right-hand side.
    Dropping it (the cutoff used to be ``z`` verbatim) is valid only for
    ``k = 0``: with ``sign * k < 0`` the row is strictly tighter than valid and
    excludes the optimum -- measured on ``min x - 2`` s.t. ``x**2 >= 9``, ``x >= 0``
    with the optimum as incumbent, ``obbt_tighten_root`` on ``x <= inf`` returned
    ``x <= 1`` against the optimum ``x = 3``.
    """
    from discopt.modeling.core import objective_sense_sign

    return float(incumbent_cutoff) - objective_sense_sign(model) * float(obj_offset)


def _extract_linear_objective(
    model: Model,
    n_vars: int,
) -> Optional[np.ndarray]:
    """Extract linear objective coefficients, or None if nonlinear.

    The objective constant is discarded; a caller that compares ``c'x`` with an
    objective *value* needs :func:`_extract_linear_objective_with_offset`.
    """
    res = _extract_linear_objective_with_offset(model, n_vars)
    return None if res is None else res[0]


def _extract_linear_objective_with_offset(
    model: Model,
    n_vars: int,
) -> Optional[tuple[np.ndarray, float]]:
    """``(c, k)`` with ``f(x) = c'x + k``, or None if the objective is nonlinear."""
    if model._objective is None:
        return None
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        Expression,
        IndexExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    def _compute_var_offset(var: Variable) -> int:
        # Memoized O(1) prefix-sum lookup; see Model._flat_var_offset (#654, #863).
        return model._flat_var_offset(var)

    def _extract(expr: Expression) -> Optional[tuple[dict[int, float], float]]:
        if isinstance(expr, (Constant, Parameter)):
            # #1825: see the sibling extractor above.
            value = scalar_leaf_value(expr)
            return None if value is None else ({}, value)
        if isinstance(expr, Variable):
            offset = _compute_var_offset(expr)
            if expr.size == 1:
                return {offset: 1.0}, 0.0
            return None
        if isinstance(expr, BinaryOp):
            if expr.op == "+":
                le = _extract(expr.left)
                ri = _extract(expr.right)
                if le is None or ri is None:
                    return None
                merged = dict(le[0])
                for k, v in ri[0].items():
                    merged[k] = merged.get(k, 0.0) + v
                return merged, le[1] + ri[1]
            if expr.op == "-":
                le = _extract(expr.left)
                ri = _extract(expr.right)
                if le is None or ri is None:
                    return None
                merged = dict(le[0])
                for k, v in ri[0].items():
                    merged[k] = merged.get(k, 0.0) - v
                return merged, le[1] - ri[1]
            if expr.op == "*":
                le = _extract(expr.left)
                ri = _extract(expr.right)
                if le is None or ri is None:
                    return None
                if not le[0]:
                    return {k: v * le[1] for k, v in ri[0].items()}, le[1] * ri[1]
                if not ri[0]:
                    return {k: v * ri[1] for k, v in le[0].items()}, le[1] * ri[1]
                return None
            return None
        if isinstance(expr, UnaryOp) and expr.op == "neg":
            inner = _extract(expr.operand)
            if inner is None:
                return None
            return {k: -v for k, v in inner[0].items()}, -inner[1]
        if isinstance(expr, IndexExpression):
            # #941: see the note in the sibling extractor above. Also resolves a
            # chained integer index, `x[k][s]` (#2293).
            slot = resolve_scalar_slot(expr, model)
            if slot is not None:
                return {slot: 1.0}, 0.0
            if isinstance(expr.base, Variable):
                return None
        if isinstance(expr, SumExpression):
            # See the sibling extractor above: an axis reduction is several rows,
            # not one (#1160).
            if not sum_is_full_reduction(expr):
                return None
            if isinstance(expr.operand, (Constant, Parameter)):
                return {}, float(np.sum(expr.operand.value))
            return _extract(expr.operand)
        if isinstance(expr, SumOverExpression):
            merged: dict[int, float] = {}
            total = 0.0
            for t in expr.terms:
                r = _extract(t)
                if r is None:
                    return None
                total += r[1]
                for k, v in r[0].items():
                    merged[k] = merged.get(k, 0.0) + v
            return merged, total
        return None

    result = _extract(model._objective.expression)
    if result is None:
        return None
    coeffs, offset = result
    c = np.zeros(n_vars, dtype=np.float64)
    for idx, coeff in coeffs.items():
        if idx < n_vars:
            c[idx] = coeff
    return c, float(offset)


def _get_var_bounds(
    model: Model,
) -> tuple[np.ndarray, np.ndarray]:
    """Get flat variable bounds from the model."""
    lbs = []
    ubs = []
    for v in model._variables:
        lbs.append(v.lb.flatten())
        ubs.append(v.ub.flatten())
    lb = np.concatenate(lbs).astype(np.float64)
    ub = np.concatenate(ubs).astype(np.float64)
    return lb, ub


def run_obbt(
    model: Model,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    min_width: float = 1e-6,
    time_limit_per_lp: Optional[float] = None,
    total_time_limit: Optional[float] = None,
    incumbent_cutoff: Optional[float] = None,
    prefer_pounce: bool = False,
) -> ObbtResult:
    """Run OBBT to tighten variable bounds.

    For each variable with sufficiently wide bounds, solves two LPs
    (min and max) subject to the model's linear constraints to find
    the tightest possible bounds.

    When ``incumbent_cutoff`` is provided, the constraint ``f_int(x) <= z*`` is
    added (using the objective's linear coefficients), which can dramatically
    tighten bounds by excluding regions that cannot improve on the incumbent.
    ``z*`` is in the **internal minimization space** — ``-f(x_inc)`` for a
    MAXIMIZE model, the space ``tree.incumbent()`` and AMP's ``UB`` carry (see
    :func:`_internal_cutoff_row`; #1373).

    Args:
        model: The optimization model.
        lb: Initial lower bounds. If None, uses model variable bounds.
        ub: Initial upper bounds. If None, uses model variable bounds.
        min_width: Skip variables whose bound width is below this threshold.
        time_limit_per_lp: Time limit per LP solve in seconds.
        total_time_limit: Wall-clock limit for the whole OBBT pass in seconds.
        incumbent_cutoff: If provided, adds the internal-space cutoff row
            ``sign * c'x <= incumbent_cutoff`` as an additional inequality
            constraint (using linear objective coefficients), where ``sign`` is
            ``objective_sense_sign(model)``. The value is in the internal
            minimization space, NOT the user's sense (#1373). Only effective
            when the objective is linear.

    Returns:
        ObbtResult with tightened bounds and statistics.
    """
    if total_time_limit is not None and total_time_limit < 0.0:
        raise ValueError("total_time_limit must be non-negative")

    # OBBT requires an EXACT LP oracle for sound tightening — see
    # ``run_obbt_on_relaxation`` / ``get_exact_lp_solver`` (issue #145). The IPM
    # is never used here; if no exact (Rust simplex / HiGHS) oracle is available
    # the pass is a sound no-op. ``prefer_pounce`` is kept for compatibility.
    # Prefer the dual-exposing exact oracle: its vertex duals let every
    # tightening be clamped to the rigorous Neumaier-Shcherbina safe bound
    # (C-15), so an ill-conditioned LP whose reported vertex drifts *above* the
    # true projection can no longer over-tighten and cut feasible points.
    _dual_lp = get_exact_dual_lp_solver()
    _lp = _dual_lp or get_exact_lp_solver()
    _use_ns = _dual_lp is not None
    if _lp is None:
        eff_lb = lb if lb is not None else _get_var_bounds(model)[0].copy()
        eff_ub = ub if ub is not None else _get_var_bounds(model)[1].copy()
        return ObbtResult(
            tightened_lb=np.asarray(eff_lb, dtype=np.float64),
            tightened_ub=np.asarray(eff_ub, dtype=np.float64),
            n_lp_solves=0,
            n_tightened=0,
            total_lp_time=0.0,
        )
    model_lb, model_ub = _get_var_bounds(model)
    if lb is None:
        lb = model_lb.copy()
    else:
        lb = np.maximum(lb, model_lb)
    if ub is None:
        ub = model_ub.copy()
    else:
        ub = np.minimum(ub, model_ub)

    n_vars = len(lb)
    A_ub, b_ub, A_eq, b_eq, _ = _extract_linear_constraints(model)

    # --- Add incumbent cutoff constraint: c'x <= z* ---
    if incumbent_cutoff is not None and model._objective is not None:
        obj_lin = _extract_linear_objective_with_offset(model, n_vars)
        if obj_lin is not None:
            obj_coeffs, obj_offset = obj_lin
            # ``incumbent_cutoff`` is in the INTERNAL minimization space, and the
            # rhs is that value in BOTH senses (#1373 -- the maximize arm used to
            # negate it, cutting at the reflected incumbent), less the objective
            # constant the row cannot carry (``_internal_cutoff_rhs``).
            cutoff_row = _internal_cutoff_row(model, obj_coeffs)
            cutoff_rhs = np.array([_internal_cutoff_rhs(model, incumbent_cutoff, obj_offset)])
            if A_ub is not None and b_ub is not None:
                A_ub = np.vstack([A_ub, cutoff_row])
                b_ub = np.concatenate([b_ub, cutoff_rhs])
            else:
                A_ub = cutoff_row
                b_ub = cutoff_rhs

    if A_ub is None and A_eq is None:
        return ObbtResult(
            tightened_lb=lb,
            tightened_ub=ub,
            n_lp_solves=0,
            n_tightened=0,
            total_lp_time=0.0,
        )

    # Conditioning guard + NS-safe clamp setup (C-15). The reported LP vertex
    # can drift *above* the true projection on an ill-conditioned system and
    # over-tighten a bound, cutting feasible (possibly optimal) points. Every
    # tightening below is clamped to the rigorous Neumaier-Shcherbina bound ``g``
    # (sound at any conditioning); on an ill-conditioned LP we additionally
    # *require* that safe bound, leaving a variable untightened rather than
    # trusting a non-rigorous vertex. ``dual_values`` are ordered inequality rows
    # then equality rows, so the NS eval stacks ``[A_ub; A_eq]`` and marks the
    # ``A_eq`` rows as free-multiplier via ``n_eq``.
    _bound_vals = np.concatenate([lb, ub]) if n_vars else np.array([], dtype=np.float64)
    _cond = max(
        _max_abs(A_ub),
        _max_abs(b_ub),
        _max_abs(A_eq),
        _max_abs(b_eq),
        _max_abs(_bound_vals),
    )
    require_ns = _cond > _OBBT_COND_LIMIT
    _strict = _obbt_ns_strict()
    if require_ns and not _use_ns:
        return ObbtResult(
            tightened_lb=lb,
            tightened_ub=ub,
            n_lp_solves=0,
            n_tightened=0,
            total_lp_time=0.0,
        )
    _ns_parts_A = [p for p in (A_ub, A_eq) if p is not None]
    _ns_parts_b = [p for p in (b_ub, b_eq) if p is not None]
    _ns_A = np.vstack(_ns_parts_A) if _ns_parts_A else None
    _ns_b = (
        np.concatenate([np.asarray(p, dtype=np.float64) for p in _ns_parts_b])
        if _ns_parts_b
        else None
    )
    _ns_neq = 0 if A_eq is None else int(np.asarray(A_eq).shape[0])

    # Identify candidate variables
    candidates = []
    for i in range(n_vars):
        width = ub[i] - lb[i]
        if width > min_width and np.isfinite(lb[i]) and np.isfinite(ub[i]):
            candidates.append(i)

    n_lp_solves = 0
    n_tightened = 0
    total_lp_time = 0.0
    warm_basis = None
    deadline = time.perf_counter() + total_time_limit if total_time_limit is not None else None

    bounds_list = [(float(lb[i]), float(ub[i])) for i in range(n_vars)]

    def _remaining_time() -> Optional[float]:
        if deadline is None:
            return None
        return max(0.0, deadline - time.perf_counter())

    def _lp_time_limit() -> Optional[float]:
        remaining = _remaining_time()
        if remaining is not None and remaining <= 0.0:
            return None
        if remaining is None:
            return time_limit_per_lp
        if time_limit_per_lp is None:
            return remaining
        return min(time_limit_per_lp, remaining)

    def _ns_clamp(c_vec: np.ndarray, raw: float, result) -> Optional[float]:
        """Clamp a raw LP-vertex objective ``min c_vec^T x`` to the NS-safe bound.

        Returns the value to tighten to (the raw vertex when it is trustworthy,
        else the rigorous under-estimate ``g``), or ``None`` when no safe bound
        is available on an ill-conditioned LP (``require_ns``) — the caller then
        leaves the bound untightened. See ``_ns_safe_lp_lower_bound``.
        """
        if not _use_ns:
            # Strict: no NS oracle means no rigorous bound, so no tightening.
            return None if _strict else raw
        g = _ns_safe_lp_lower_bound(
            c_vec, getattr(result, "dual_values", None), _ns_A, _ns_b, lb, ub, n_eq=_ns_neq
        )
        return _ns_select(raw, g, require_ns=require_ns, strict=_strict)

    for var_idx in candidates:
        lp_time_limit = _lp_time_limit()
        if lp_time_limit is None and deadline is not None:
            break

        # Minimize x_i
        c = np.zeros(n_vars, dtype=np.float64)
        c[var_idx] = 1.0

        result = _lp(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds_list,
            warm_basis=warm_basis,
            time_limit=lp_time_limit,
        )
        n_lp_solves += 1
        total_lp_time += result.wall_time

        if result.status == SolveStatus.OPTIMAL and result.objective is not None:
            warm_basis = result.basis
            new_lb = _ns_clamp(c, float(result.objective), result)
            if new_lb is not None and new_lb > lb[var_idx] + 1e-8:
                lb[var_idx] = min(new_lb, ub[var_idx])  # never cross the upper bound
                bounds_list[var_idx] = (float(lb[var_idx]), float(ub[var_idx]))
                n_tightened += 1

        # Maximize x_i (minimize -x_i)
        lp_time_limit = _lp_time_limit()
        if lp_time_limit is None and deadline is not None:
            break

        c[var_idx] = -1.0

        result = _lp(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds_list,
            warm_basis=warm_basis,
            time_limit=lp_time_limit,
        )
        n_lp_solves += 1
        total_lp_time += result.wall_time

        if result.status == SolveStatus.OPTIMAL and result.objective is not None:
            warm_basis = result.basis
            # ``g`` bounds ``min(-x_i)`` from below, so ``-g`` is the sound
            # (looser) upper bound on ``x_i`` when the vertex is untrustworthy.
            lp_min = _ns_clamp(c, float(result.objective), result)
            if lp_min is not None:
                new_ub = -lp_min
                if new_ub < ub[var_idx] - 1e-8:
                    ub[var_idx] = max(new_ub, lb[var_idx])  # never cross the lower bound
                    bounds_list[var_idx] = (float(lb[var_idx]), float(ub[var_idx]))
                    n_tightened += 1

    return ObbtResult(
        tightened_lb=lb,
        tightened_ub=ub,
        n_lp_solves=n_lp_solves,
        n_tightened=n_tightened,
        total_lp_time=total_lp_time,
    )


def run_obbt_on_relaxation(
    relaxation,
    n_orig: int,
    candidate_idxs: Optional[list[int]] = None,
    time_limit_per_lp: Optional[float] = 1.0,
    incumbent_cutoff: Optional[float] = None,
    min_width: float = 1e-6,
    eps: float = 1e-7,
    deadline: Optional[float] = None,
    prefer_pounce: bool = False,
    full_result: bool = False,
    top_k: Optional[int] = None,
) -> ObbtResult:
    """OBBT over the LP relaxation of a MILP relaxation envelope.

    For each candidate variable solves min/max x_i subject to the MILP
    relaxation's linear constraints (with integrality dropped), and tightens
    the variable's bound when the LP optimum is strictly inside the prior box.
    The LP feasible region contains the MILP feasible region, which contains
    the original MINLP feasible region, so any tightened bound is valid.

    When ``incumbent_cutoff`` is provided, the constraint
    ``c_obj^T x <= incumbent_cutoff - obj_offset`` is added (using the
    relaxation's objective row), excluding regions that cannot beat the best
    known feasible objective and often delivering a bigger tightening than
    the structural envelopes alone.  ``relaxation._c`` / ``_obj_offset`` are
    built in the **minimize convention** (a maximize objective is negated —
    ``uniform_relax.build_uniform_relaxation``), so the cutoff must be in that
    same internal space, not the user's sense (#1373).

    Parameters
    ----------
    relaxation : MilpRelaxationModel
        Built by ``build_milp_relaxation``.
    n_orig : int
        Number of original (non-aux) columns; only these are returned.
    candidate_idxs : list[int], optional
        Subset of column indices to tighten.  Defaults to all original columns.
    time_limit_per_lp : float, optional
        Per-LP time limit in seconds.  ``None`` for no limit.  Honored by the
        seam-oracle probes and the ``top_k`` scoring LP.  **The default
        persistent probe path (Rust simplex binding available) deliberately
        does not apply it**: each persistent probe is bounded only by the
        remaining ``deadline`` (#2006), or runs to convergence when ``deadline``
        is ``None``.  Applying the cap there is bound-changing (a probe stopped
        at the cap tightens nothing).  #2065 measured it on the in-repo corpus and
        MINLPLib up to 2000 vars/cons, then ran it as a default-OFF flag through
        the CLAUDE.md section 5 ON/OFF panel: sound, but no certificate gained
        and no bound or wall-time change beyond run-to-run noise, so the flag was
        retired.  QPLIB was not measured.  Figures:
        ``docs/dev/data/issue2065-obbt-probe-cap.txt``; verdict:
        ``docs/dev/flag-retirement-audit.md``.  What would change this: a class
        where capping persistent probes gains certificates or wall time in a
        repeated, interleaved panel.  A single runaway probe is the
        ``deadline``'s job, not this cap's.
    incumbent_cutoff : float, optional
        Cutoff on ``c_obj^T x + obj_offset`` — the relaxation objective, which
        is in the **internal minimization space** (``-f`` for a maximize model),
        NOT the user's sense (#1373).
    min_width : float
        Skip variables whose box width is below this.
    deadline : float, optional
        Absolute ``time.perf_counter()`` deadline; pass to abort early.
    full_result : bool, optional
        When ``True`` the returned ``tightened_lb`` / ``tightened_ub`` span all
        ``n_total`` columns (original + auxiliary), not just the first ``n_orig``.
        Used by the OBBT-on-aux diagnostic (#208) to *capture* the tightening of
        the lifted (product/ratio) aux columns that the default path discards.
        Does not change the default (``False``) behavior for solve-path callers.
    top_k : int, optional
        When set, run OBBT only on the ``top_k`` most promising candidate
        columns instead of every candidate in index order (T2.5). Candidates are
        ranked by the standard ``bound-width × |reduced cost|`` heuristic: a wide
        variable with a large marginal is where a min/max probe pays. Reduced
        costs come from a single extra objective LP over the same relaxation
        polytope (the DBBT LP); if no dual-exposing oracle is available the score
        degrades to width alone. Selecting *which* variables to tighten never
        changes the soundness of each tightening (every probe is still NS-safe),
        only the number of probes — so this is a pure affordability lever that
        lets per-node OBBT engage on large (n > 100) spatial models that the
        all-columns sweep made too expensive to run. ``None`` (default) keeps the
        legacy all-candidates-in-index-order behavior byte-for-byte.
    """
    import time as _time

    import scipy.sparse as sp

    # OBBT must solve its min/max subproblems with an EXACT LP oracle: the
    # tightened bound is taken from the LP optimum, so an inexact optimum (the
    # POUNCE IPM's analytic-center objective, which can be grossly wrong on
    # ill-conditioned LPs while still reporting OPTIMAL) yields an unsound
    # tightening that cuts off feasible points (issue #145). ``prefer_pounce``
    # is accepted for signature compatibility but never honoured here — when no
    # exact (Rust simplex / HiGHS) oracle is available we return the box
    # untightened rather than risk an unsound shrink.
    # Prefer the dual-exposing (HiGHS) oracle: OBBT tightens to a Neumaier-
    # Shcherbina *safe* dual bound (``_ns_safe_lp_lower_bound``) rather than the
    # raw vertex objective, which is sound at any conditioning and cannot prune a
    # feasible optimum (the nvs22 false-certificate). Without a dual oracle we
    # fall back to the exact vertex value (the conditioning guard below keeps that
    # path from over-tightening on the worst LPs).
    _dual_lp = get_exact_dual_lp_solver()
    _lp = _dual_lp or get_exact_lp_solver()
    _use_ns = _dual_lp is not None
    if _lp is None:
        return ObbtResult(
            tightened_lb=np.array([b[0] for b in relaxation._bounds[:n_orig]], dtype=np.float64),
            tightened_ub=np.array([b[1] for b in relaxation._bounds[:n_orig]], dtype=np.float64),
            n_lp_solves=0,
            n_tightened=0,
            total_lp_time=0.0,
        )
    A_ub = relaxation._A_ub
    b_ub = relaxation._b_ub
    bounds = list(relaxation._bounds)
    n_total = len(bounds)
    c_obj = relaxation._c
    obj_offset = float(relaxation._obj_offset)

    # Refuse to tighten over a numerically ill-conditioned relaxation: an OBBT
    # bound from such an LP is not rigorous and can prune feasible points (see
    # ``_OBBT_COND_LIMIT``). Returning the box untightened is sound.
    _bound_vals = np.array([v for pair in bounds for v in pair], dtype=np.float64)
    _cond = max(_max_abs(A_ub), _max_abs(b_ub), _max_abs(_bound_vals))
    # Conditioning guard. The raw vertex objective from an ill-conditioned LP can
    # drift *above* the true minimum and over-tighten (the nvs22 false-certificate),
    # so without a rigorous safe-bound oracle we abstain entirely. WITH the NS-safe
    # dual path (``_use_ns``) every tightening below is clamped to the rigorous
    # Neumaier-Shcherbina bound ``g`` -- valid for any dual ``y >= 0`` by weak
    # duality, hence sound at ANY conditioning. So rather than abstain we only
    # *require* that rigorous bound (``require_ns``): a variable whose safe bound is
    # unavailable is left untightened instead of being trusted to its vertex. This
    # lets OBBT engage on ill-conditioned factorable relaxations the bare guard
    # disabled -- e.g. nvs05, whose 1e15-coefficient term drives ``_cond ~ 2e13``
    # yet whose boxes (x5,x6 spanning [~0, 1.36e4]) only shrink once OBBT runs --
    # while never tightening from a non-rigorous value.
    require_ns = _cond > _OBBT_COND_LIMIT
    _strict = _obbt_ns_strict()
    if require_ns and not _use_ns:
        return ObbtResult(
            tightened_lb=np.array([b[0] for b in bounds[:n_orig]], dtype=np.float64),
            tightened_ub=np.array([b[1] for b in bounds[:n_orig]], dtype=np.float64),
            n_lp_solves=0,
            n_tightened=0,
            total_lp_time=0.0,
        )

    if incumbent_cutoff is not None and c_obj is not None:
        cutoff_row = np.asarray(c_obj, dtype=np.float64).reshape(1, -1)
        cutoff_rhs = np.array([float(incumbent_cutoff) - obj_offset], dtype=np.float64)
        if A_ub is not None and b_ub is not None:
            if sp.issparse(A_ub):
                A_ub = sp.vstack([A_ub, sp.csr_matrix(cutoff_row)], format="csr")
            else:
                A_ub = np.vstack([np.asarray(A_ub), cutoff_row])
            b_ub = np.concatenate([np.asarray(b_ub, dtype=np.float64), cutoff_rhs])
        else:
            A_ub = cutoff_row
            b_ub = cutoff_rhs

    # Row-equilibrate the projection LP so an ill-conditioned (wide-coefficient)
    # relaxation cannot return an inaccurate vertex that over-tightens — and, on
    # an integer variable, rounds inward to prune the global optimum (the nvs22
    # false-certificate). Exact equivalence on the feasible set; see
    # ``_equilibrate_rows``. Done once here (after the cutoff row is appended) and
    # reused for every min/max solve in this box.
    A_ub, b_ub = _equilibrate_rows(A_ub, b_ub)

    lb_arr = np.array([b[0] for b in bounds], dtype=np.float64)
    ub_arr = np.array([b[1] for b in bounds], dtype=np.float64)

    if candidate_idxs is None:
        candidate_idxs = list(range(min(n_orig, n_total)))
    else:
        candidate_idxs = [i for i in candidate_idxs if 0 <= i < n_total]

    n_lp_solves = 0
    n_tightened = 0
    total_lp_time = 0.0
    warm_basis = None

    # T2.5 candidate scoring: when ``top_k`` is set, rank candidates by the
    # standard ``width × |reduced cost|`` heuristic and probe only the top-k. A
    # single objective LP over the (equilibrated) polytope yields the reduced
    # costs; the marginal |d_i| says how strongly the relaxation objective pushes
    # x_i against a bound, and width says how much room there is to shrink — their
    # product is where a min/max probe pays. This selects *which* variables to
    # tighten, never *how* (each surviving probe is still NS-safe below), so the
    # subset is a pure affordability lever with no soundness effect. Without a
    # dual-exposing oracle the score degrades to width alone (still far better
    # than index order for the same budget). The scoring LP time is folded into
    # ``total_lp_time`` so the budget accounting stays honest.
    if top_k is not None and 0 <= top_k < len(candidate_idxs):
        width_arr = ub_arr - lb_arr
        rc = None
        if c_obj is not None:
            # #1520: no except. the exact LP oracle declines by status (reduced costs are read only
            # on ``OPTIMAL``), so a raise is a defect, not "no scoring duals".
            _score_res = _lp(
                c=np.asarray(c_obj, dtype=np.float64),
                A_ub=A_ub,
                b_ub=b_ub,
                bounds=[(float(lb_arr[i]), float(ub_arr[i])) for i in range(n_total)],
                time_limit=time_limit_per_lp,
            )
            total_lp_time += getattr(_score_res, "wall_time", 0.0) or 0.0
            n_lp_solves += 1
            if _score_res.status == SolveStatus.OPTIMAL:
                _rc = getattr(_score_res, "reduced_costs", None)
                if _rc is not None:
                    rc = np.asarray(_rc, dtype=np.float64)

        def _score(i: int) -> float:
            w = float(width_arr[i]) if np.isfinite(width_arr[i]) else 0.0
            if w <= min_width:
                return 0.0
            if rc is not None and i < rc.shape[0] and np.isfinite(rc[i]):
                return w * abs(float(rc[i]))
            # No reduced cost for this column: fall back to width, but rank it
            # below any RC-scored candidate of comparable width so scored ones win
            # the budget. Width alone is still a sound, sensible ordering.
            return w if rc is None else 0.0

        # Stable top-k: sort by descending score, keep index order among ties so
        # the selection is deterministic (byte-reproducible verdicts).
        ranked = sorted(candidate_idxs, key=lambda i: (-_score(i), i))
        candidate_idxs = ranked[:top_k]

    def _bounds_list() -> list[tuple[float, float]]:
        return [(float(lb_arr[i]), float(ub_arr[i])) for i in range(n_total)]

    # T2.2(a)/(b): assemble the std-form CSC once per sweep (the box is fixed
    # modulo the tightenings this loop accumulates) and warm-start each probe
    # from the previous probe's optimal basis. Used only with the exact Rust
    # simplex oracle; POUNCE-only / no-binding configurations keep the seam-based
    # cold path below. The persistent LP folds the equilibrated ``A_ub``/``b_ub``
    # (cutoff row already appended) into a CSC built once; per probe only the
    # objective and (as bounds tighten) the box change. The warm basis is
    # primal-checked in Rust and falls to a cold two-phase solve when unusable,
    # so warming can only change speed, never the (differential-neutral) bound.
    _probe_lp = _PersistentProbeLP(A_ub, b_ub, n_total) if _simplex_available() else None

    def _solve_probe(c):
        """Solve ``min c^T x`` over the current box; returns ``(status, obj, duals)``.

        Threads the warm basis probe→probe (persistent path) and accumulates the
        LP wall time. Non-optimal exits drop the warm basis so the next probe
        cold-starts. Signature-compatible objective/dual reporting across both the
        persistent CSC path and the seam fallback, so the NS-clamp logic below is
        identical regardless of which oracle ran.
        """
        nonlocal warm_basis, n_lp_solves, total_lp_time
        # #2006: the sweep's ``deadline`` also bounds each probe LP. Polling it only
        # between probes let one probe that started just inside the deadline run
        # unbounded past it. Capped by the remaining time only, so a sweep that
        # finishes inside its deadline is unchanged. An exhausted budget skips the
        # probe outright (non-optimal, tightens nothing) rather than handing a backend
        # a zero limit it might read as "no limit". #2065: the persistent path
        # deliberately does not also apply ``time_limit_per_lp`` (see this function's
        # docstring).
        budget = None if deadline is None else deadline - _time.perf_counter()
        if budget is not None and budget <= 0.0:
            return SolveStatus.TIME_LIMIT, None, None
        n_lp_solves += 1
        if _probe_lp is not None:
            st, obj, duals, basis, wall = _probe_lp.solve(
                c, lb_arr, ub_arr, warm_basis, time_limit_s=budget
            )
            total_lp_time += wall
            if st == SolveStatus.OPTIMAL and obj is not None:
                warm_basis = basis
                return st, obj, duals
            warm_basis = None
            return st, None, None
        result = _lp(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=_bounds_list(),
            warm_basis=warm_basis,
            time_limit=(
                time_limit_per_lp
                if budget is None
                else (budget if time_limit_per_lp is None else min(time_limit_per_lp, budget))
            ),
        )
        total_lp_time += result.wall_time
        if result.status == SolveStatus.OPTIMAL and result.objective is not None:
            warm_basis = result.basis
            return result.status, float(result.objective), getattr(result, "dual_values", None)
        return result.status, None, None

    for var_idx in candidate_idxs:
        if deadline is not None and _time.perf_counter() >= deadline:
            break
        width = ub_arr[var_idx] - lb_arr[var_idx]
        if width <= min_width:
            continue
        if not (np.isfinite(lb_arr[var_idx]) and np.isfinite(ub_arr[var_idx])):
            continue

        # min x_i
        c = np.zeros(n_total, dtype=np.float64)
        c[var_idx] = 1.0
        status, objective, dual_values = _solve_probe(c)
        if status == SolveStatus.OPTIMAL and objective is not None:
            new_lb = objective
            if _use_ns:
                # Legacy: distrust the vertex only when the rigorous safe bound sits
                # well below it (ill-conditioned basis); otherwise keep it
                # bit-for-bit. Strict (#1917): ``min(raw, g)``, nothing without ``g``.
                g = _ns_safe_lp_lower_bound(c, dual_values, A_ub, b_ub, lb_arr, ub_arr)
                new_lb = _ns_select(new_lb, g, require_ns=require_ns, strict=_strict)
            elif _strict:
                new_lb = None
            if new_lb is not None and new_lb > lb_arr[var_idx] + eps:
                # Don't cross the upper bound.
                lb_arr[var_idx] = min(new_lb, ub_arr[var_idx])
                n_tightened += 1

        if deadline is not None and _time.perf_counter() >= deadline:
            break

        # max x_i (minimize -x_i)
        c[var_idx] = -1.0
        status, objective, dual_values = _solve_probe(c)
        if status == SolveStatus.OPTIMAL and objective is not None:
            lp_min = objective  # = min(-x_i) = -max(x_i)
            if _use_ns:
                # Same selection: ``g`` bounds ``min(-x_i)`` from below, so the safe
                # bound ``-g`` is the sound (looser) upper bound on ``x_i``.
                g = _ns_safe_lp_lower_bound(c, dual_values, A_ub, b_ub, lb_arr, ub_arr)
                lp_min = _ns_select(lp_min, g, require_ns=require_ns, strict=_strict)
            elif _strict:
                lp_min = None
            if lp_min is not None:
                new_ub = -lp_min
                if new_ub < ub_arr[var_idx] - eps:
                    ub_arr[var_idx] = max(new_ub, lb_arr[var_idx])
                    n_tightened += 1

    keep = n_total if full_result else n_orig
    return ObbtResult(
        tightened_lb=lb_arr[:keep].copy(),
        tightened_ub=ub_arr[:keep].copy(),
        n_lp_solves=n_lp_solves,
        n_tightened=n_tightened,
        total_lp_time=total_lp_time,
    )


def dbbt_on_relaxation(
    relaxation,
    n_orig: int,
    incumbent_cutoff: float,
    *,
    rc_tol: float = 1e-7,
    eps: float = 1e-7,
    time_limit_per_lp: Optional[float] = 1.0,
) -> ObbtResult:
    """Duality-based bound tightening (DBBT) from the relaxation LP reduced costs.

    Solves the McCormick LP relaxation once, minimizing the objective, to obtain
    a valid dual bound ``z_lp`` and exact reduced costs ``d``. With a valid
    incumbent ``z_inc = incumbent_cutoff`` (an upper bound on the optimum), LP
    duality gives, for every feasible point with objective ``<= z_inc``,

        d_j * (x_j - bound_j) <= z_inc - z_lp =: gap   (>= 0),

    where complementary slackness presses a variable with ``d_j > 0`` to its
    lower bound and one with ``d_j < 0`` to its upper bound. Hence

        d_j >  rc_tol:  x_j <= lb_j + gap / d_j
        d_j < -rc_tol:  x_j >= ub_j - gap / |d_j|.

    This is the continuous analogue of integer reduced-cost fixing. The
    relaxation is an OUTER approximation and ``z_lp`` / ``z_inc`` are valid
    bounds, so the true optimum satisfies these — DBBT never removes it. A single
    LP solve tightens every variable at once, far cheaper than OBBT's ``2n``
    solves. Tightening only: any failure (no exact oracle, ill-conditioned LP,
    non-optimal solve, missing reduced costs, or no finite cutoff) returns the
    box unchanged, so it can never make the solve unsound.
    """
    import scipy.sparse as sp

    bounds = list(relaxation._bounds)
    base_lb = np.array([b[0] for b in bounds[:n_orig]], dtype=np.float64)
    base_ub = np.array([b[1] for b in bounds[:n_orig]], dtype=np.float64)

    def _noop() -> ObbtResult:
        return ObbtResult(base_lb.copy(), base_ub.copy(), 0, 0, 0.0)

    if incumbent_cutoff is None or not np.isfinite(incumbent_cutoff):
        return _noop()
    # DBBT needs exact *reduced costs*; only a dual-exposing exact oracle (HiGHS)
    # qualifies. With none available it no-ops soundly (OBBT still runs).
    _lp = get_exact_dual_lp_solver()
    if _lp is None:
        return _noop()
    c_obj = relaxation._c
    if c_obj is None:
        return _noop()
    A_ub = relaxation._A_ub
    b_ub = relaxation._b_ub
    obj_offset = float(relaxation._obj_offset)

    # Same conditioning guard as OBBT: reduced costs from an ill-conditioned LP
    # are not rigorous, so abstain (sound) rather than risk an unsound tightening.
    def _max_abs(x) -> float:
        if x is None:
            return 0.0
        if sp.issparse(x):
            return float(np.abs(x.data).max()) if x.nnz else 0.0
        arr = np.asarray(x, dtype=np.float64)
        finite = arr[np.isfinite(arr)] if arr.size else arr
        return float(np.abs(finite).max()) if finite.size else 0.0

    _bound_vals = np.array([v for pair in bounds for v in pair], dtype=np.float64)
    if max(_max_abs(A_ub), _max_abs(b_ub), _max_abs(_bound_vals)) > _OBBT_COND_LIMIT:
        return _noop()

    # One LP: minimize the relaxation objective over the full polytope. We do NOT
    # append the cutoff row here — we want the relaxation's own reduced costs and
    # use the cutoff only to size the gap.
    result = _lp(
        c=np.asarray(c_obj, dtype=np.float64),
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=list(bounds),
        time_limit=time_limit_per_lp,
    )
    if (
        result.status != SolveStatus.OPTIMAL
        or result.objective is None
        or getattr(result, "reduced_costs", None) is None
    ):
        return _noop()

    d = np.asarray(result.reduced_costs, dtype=np.float64)
    # Per-column round-off bound on ``d_j``; zero on the legacy path.
    d_slack = np.zeros(d.shape[0], dtype=np.float64)
    if _obbt_ns_strict():
        # #1917 strict: ``z_lp`` must be the NS-safe bound (the
        # ``node_reduce._dbbt_from_reduced_costs`` contract), and the reduced costs
        # must come from the SAME multiplier ``y``: for every x in the box with
        # ``A_ub x <= b_ub``, ``c^T x - g(y) >= sum_j d_j (x_j - bound_j)`` with
        # ``d = c + A_ub^T y``, which is exactly the inequality DBBT divides. No
        # safe bound -> abstain.
        dual = getattr(result, "dual_values", None)
        lo_all = np.array([b[0] for b in bounds], dtype=np.float64)
        hi_all = np.array([b[1] for b in bounds], dtype=np.float64)
        c_arr = np.asarray(c_obj, dtype=np.float64)
        g = _ns_safe_lp_lower_bound(c_arr, dual, A_ub, b_ub, lo_all, hi_all)
        if g is None:
            return _noop()
        y = np.clip(-np.asarray(dual, dtype=np.float64), 0.0, None)
        if sp.issparse(A_ub):
            d = c_arr + np.asarray(A_ub.T @ y).ravel()
            absum = np.abs(c_arr) + np.asarray(abs(A_ub).T @ y).ravel()
        else:
            A_dense = np.asarray(A_ub, dtype=np.float64)
            d = c_arr + A_dense.T @ y
            absum = np.abs(c_arr) + np.abs(A_dense).T @ y
        d_slack = ROUNDOFF_OPS * FLOAT_EPS * absum
        z_lp = float(g) + obj_offset
    else:
        z_lp = float(result.objective) + obj_offset
    gap = float(incumbent_cutoff) - z_lp
    if not np.isfinite(gap) or gap < 0.0:
        # gap < 0 means the relaxation already excludes the incumbent value; the
        # caller's OBBT-with-cutoff pass detects emptiness. Stay tightening-only.
        return _noop()
    # Safety margin so any residual dual tolerance cannot over-tighten.
    gap += 1e-6 * (1.0 + abs(float(incumbent_cutoff)))

    lb = base_lb.copy()
    ub = base_ub.copy()
    n_tightened = 0
    for j in range(min(n_orig, d.shape[0])):
        dj = float(d[j])
        if not np.isfinite(dj):
            continue
        # Divide by the smallest |d_true| consistent with the computed d_j
        # (``d_slack`` is 0 on the legacy path, so this is bit-for-bit there).
        d_safe = abs(dj) - float(d_slack[j])
        if not np.isfinite(d_safe):
            continue
        if dj > rc_tol and d_safe > rc_tol:
            new_ub = lb[j] + gap / d_safe
            if new_ub < ub[j] - eps:
                ub[j] = max(lb[j], new_ub)
                n_tightened += 1
        elif dj < -rc_tol and d_safe > rc_tol:
            new_lb = ub[j] - gap / d_safe
            if new_lb > lb[j] + eps:
                lb[j] = min(ub[j], new_lb)
                n_tightened += 1

    return ObbtResult(
        tightened_lb=lb,
        tightened_ub=ub,
        n_lp_solves=1,
        n_tightened=n_tightened,
        total_lp_time=float(getattr(result, "wall_time", 0.0)),
    )


@dataclass
class RootObbtResult:
    """Result of a structural root OBBT pass over the McCormick relaxation."""

    lb: np.ndarray
    ub: np.ndarray
    n_tightened: int
    n_rounds: int
    total_lp_time: float
    infeasible: bool = False


def _scalar_flat_index(expr, model) -> Optional[int]:
    """Flat column index if *expr* is a single scalar variable reference.

    Returns the flat index (matching :func:`_get_var_bounds` ordering) for a
    scalar ``Variable`` or a scalar ``IndexExpression`` over a variable, else
    ``None``.

    #941: this open-coded ``offset + idx``, which resolves ``v[-1]`` to the slot
    before ``v``. OBBT tightens the bound of whatever slot it is handed, so a
    wrong slot tightens the wrong variable's box.
    """
    return resolve_scalar_slot(expr, model)


def _flat_indices(expr, model) -> set:
    """Conservative set of flat variable indices referenced anywhere in *expr*.

    A scalar reference contributes its single index; a whole multi-element
    variable or an unresolved index contributes its entire flat range.  Used to
    verify the isolated variable appears in no other additive term — erring
    toward *over*-inclusion (it may skip a valid isolation, never assert a false
    one).
    """
    from discopt.modeling.core import (
        BinaryOp,
        FunctionCall,
        IndexExpression,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    def _offset(var) -> int:
        # Memoized O(1) prefix-sum lookup; see Model._flat_var_offset (#654, #863).
        return int(model._flat_var_offset(var))

    out: set = set()

    def walk(e) -> None:
        scalar = _scalar_flat_index(e, model)
        if scalar is not None:
            out.add(scalar)
            return
        if isinstance(e, Variable):
            base = _offset(e)
            out.update(range(base, base + e.size))
            return
        if isinstance(e, IndexExpression) and isinstance(e.base, Variable):
            base = _offset(e.base)
            out.update(range(base, base + e.base.size))
            return
        if isinstance(e, BinaryOp):
            walk(e.left)
            walk(e.right)
            return
        if isinstance(e, UnaryOp):
            walk(e.operand)
            return
        if isinstance(e, FunctionCall):
            for a in e.args:
                walk(a)
            return
        if isinstance(e, SumExpression):
            walk(e.operand)
            return
        if isinstance(e, SumOverExpression):
            for t in e.terms:
                walk(t)
            return

    walk(expr)
    return out


def _additive_terms(expr, sign: float = 1.0):
    """Flatten the top-level additive structure into ``(coeff, subexpr)`` pairs.

    Descends through ``+``, ``-`` and unary ``neg`` only; a ``coeff * leaf`` or
    ``leaf * coeff`` product contributes its constant scale.  Anything else is
    returned as a single ``(sign, expr)`` leaf.  Used to spot a constraint of
    the form ``c*v + g(other vars) == rhs`` so ``v`` can be isolated.
    """
    from discopt.modeling.core import BinaryOp, Constant, UnaryOp

    if isinstance(expr, BinaryOp):
        if expr.op == "+":
            return _additive_terms(expr.left, sign) + _additive_terms(expr.right, sign)
        if expr.op == "-":
            return _additive_terms(expr.left, sign) + _additive_terms(expr.right, -sign)
        if expr.op == "*":
            if isinstance(expr.left, Constant) and expr.left.value.ndim == 0:
                return _additive_terms(expr.right, sign * float(expr.left.value))
            if isinstance(expr.right, Constant) and expr.right.value.ndim == 0:
                return _additive_terms(expr.left, sign * float(expr.right.value))
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        return _additive_terms(expr.operand, -sign)
    return [(sign, expr)]


def propagate_equality_defined_bounds(
    model: Model,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    max_passes: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Finitize equality-defined variables by forward interval propagation.

    A ``.nl`` model commonly defines an intermediate quantity with an equality
    ``v == g(x)`` (encoded as ``c*v + (-g) == rhs``), where ``g`` is a division,
    log, exp or other expression that interval FBBT in the Rust core does not
    propagate through — so ``v`` keeps its declared ``±inf`` bound even though
    ``g`` has a finite range once the variables it depends on are bounded.  This
    pass closes that gap: for every equality constraint that is *linear in a
    single open variable* ``v`` (``c*v + g == rhs`` with ``v`` appearing nowhere
    else in the row), it bounds ``v == (rhs - g)/c`` by evaluating ``g``'s
    interval over the current box and tightens ``v``.

    This is sound: the equality is exact, so the propagated interval is the
    variable's true reachable range under that constraint — the pass can only
    shrink the box.  It runs to a fixpoint (``max_passes``) because finitizing
    one variable can unlock another (e.g. ``v == g(w)`` once ``w`` is finite).

    Pairs with :func:`bootstrap_finite_bounds`: the bootstrap finitizes the
    variables reachable from *linear* constraints, which then become finite
    inputs to the ``g`` expressions this pass propagates through.

    Returns ``(lb, ub, n_finitized)``.  A row it cannot bound is skipped.
    """
    lb = np.asarray(lb, dtype=np.float64).copy()
    ub = np.asarray(ub, dtype=np.float64).copy()
    n_vars = len(lb)

    if np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)):
        return lb, ub, 0

    # #1520: no except around the pass. ``_bound_expression`` answers ``(-inf, inf)`` for
    # anything it cannot bound; its one numeric failure (a Python-float ``**`` overflow) is
    # narrowed at the call below, and the model's bounds are restored by the ``finally`` on
    # every exit. Any other raise is a defect and propagates.
    from discopt._relax.gdp_reformulate import _bound_expression
    from discopt.modeling.core import Constraint, VarType

    # _bound_expression reads bounds off the model's Variable nodes, so drive
    # it with the current box by temporarily writing (lb, ub) onto the model
    # and restoring the originals afterwards.
    saved = [(v.lb, v.ub) for v in model._variables]
    is_int = np.zeros(n_vars, dtype=bool)

    def _apply_box() -> None:
        off = 0
        for v in model._variables:
            sz = v.size
            v.lb = lb[off : off + sz].reshape(v.lb.shape)
            v.ub = ub[off : off + sz].reshape(v.ub.shape)
            off += sz

    off = 0
    for v in model._variables:
        flag = v.var_type in (VarType.BINARY, VarType.INTEGER)
        for _ in range(v.size):
            if off < n_vars:
                is_int[off] = flag
            off += 1

    eq_constraints = [
        c for c in model._constraints if isinstance(c, Constraint) and c.sense == "=="
    ]

    n_finitized = 0
    try:
        for _ in range(max(1, max_passes)):
            _apply_box()
            changed = False
            for c in eq_constraints:
                terms = _additive_terms(c.body)
                rhs = float(c.rhs) if np.ndim(c.rhs) == 0 else None
                if rhs is None:
                    continue
                for pos, (coeff, sub) in enumerate(terms):
                    # ``(rhs - rest) / coeff`` below: a noise coefficient (HiGHS's
                    # ``small_matrix_value`` 1e-9, ``HighsOptions.h:787``) makes the
                    # round-off of ``rest`` the bound, past the relative margin (#2362).
                    if abs(coeff) <= 1e-9:
                        continue
                    vi = _scalar_flat_index(sub, model)
                    if vi is None or vi >= n_vars:
                        continue
                    if np.isfinite(lb[vi]) and np.isfinite(ub[vi]):
                        continue
                    # v must not appear in any other term of the row.
                    others = [t for k, t in enumerate(terms) if k != pos]
                    if any(vi in _flat_indices(t[1], model) for t in others):
                        continue
                    # v == (rhs - sum(others)) / coeff
                    rest_lo, rest_hi = 0.0, 0.0
                    ok = True
                    for ocoeff, oexpr in others:
                        # #1520: no ``except``. ``_bound_expression`` returns an
                        # infinite range to decline (an integer power that overflows
                        # float is a signed inf since #1520), which the non-finite
                        # check below turns into "skip the row".
                        elo, ehi = _bound_expression(oexpr, model)
                        if ocoeff >= 0:
                            rest_lo += ocoeff * elo
                            rest_hi += ocoeff * ehi
                        else:
                            rest_lo += ocoeff * ehi
                            rest_hi += ocoeff * elo
                        if not (np.isfinite(rest_lo) and np.isfinite(rest_hi)):
                            ok = False
                            break
                    if not ok:
                        continue
                    num_lo = rhs - rest_hi
                    num_hi = rhs - rest_lo
                    if coeff > 0:
                        v_lo, v_hi = num_lo / coeff, num_hi / coeff
                    else:
                        v_lo, v_hi = num_hi / coeff, num_lo / coeff
                    if not (np.isfinite(v_lo) and np.isfinite(v_hi)):
                        continue
                    margin = 1e-6 * (1.0 + max(abs(v_lo), abs(v_hi)))
                    v_lo -= margin
                    v_hi += margin
                    if is_int[vi]:
                        v_lo = np.ceil(v_lo - 1e-7)
                        v_hi = np.floor(v_hi + 1e-7)
                    new_lb = max(lb[vi], v_lo) if np.isfinite(lb[vi]) else v_lo
                    new_ub = min(ub[vi], v_hi) if np.isfinite(ub[vi]) else v_hi
                    if (
                        new_lb > lb[vi] + 1e-12
                        or new_ub < ub[vi] - 1e-12
                        or (not np.isfinite(lb[vi]) or not np.isfinite(ub[vi]))
                    ):
                        if (np.isfinite(new_lb) != np.isfinite(lb[vi])) or (
                            np.isfinite(new_ub) != np.isfinite(ub[vi])
                        ):
                            changed = True
                        lb[vi] = new_lb
                        ub[vi] = new_ub
                        n_finitized += 1
            if not changed:
                break
    finally:
        for v, (olb, oub) in zip(model._variables, saved):
            v.lb = olb
            v.ub = oub

    return lb, ub, n_finitized


def bootstrap_finite_bounds(
    model: Model,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    deadline: Optional[float] = None,
    time_limit_per_lp: float = 0.2,
    incumbent_cutoff: Optional[float] = None,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Finitize open variable bounds via LP over the model's linear subsystem.

    Both OBBT and the rounding/diving primal heuristics need a finite box:
    :func:`obbt_tighten_root` bails the moment any bound is ``±inf`` (it cannot
    build McCormick envelopes on an open variable), and a heuristic cannot
    sample an unbounded box.  A model whose only finite information about a
    variable flows through *nonlinear* constraints (which interval FBBT cannot
    propagate tightly) therefore stalls — OBBT could derive a finite bound, but
    it refuses to start because the box is not already finite.

    This bootstrap breaks that chicken-and-egg by deriving finite bounds for
    the open variables directly from the model's *linear* constraints.  The
    linear feasible region is a polyhedral OUTER approximation of the MINLP
    feasible set, so ``max x_i`` / ``min x_i`` over it is a rigorously valid
    bound on the true problem — the pass can only ever shrink the admissible
    region, never cut off a feasible point.

    For each variable with ``ub == +inf`` we maximize ``x_i``; for ``lb ==
    -inf`` we minimize ``x_i``.  A bounded LP optimum (plus a small outward
    safety margin that keeps the bound rigorous under float / LP-conditioning
    error) becomes the new finite bound; an unbounded direction leaves the
    bound open.  Integer bounds are rounded inward.

    Returns ``(lb, ub, n_finitized, total_lp_time)``.  An LP that does not reach
    ``OPTIMAL`` leaves that bound open — it can never make the solve unsound.
    """
    lb = np.asarray(lb, dtype=np.float64).copy()
    ub = np.asarray(ub, dtype=np.float64).copy()
    n_vars = len(lb)

    open_lb = ~np.isfinite(lb)
    open_ub = ~np.isfinite(ub)
    if not (open_lb.any() or open_ub.any()):
        # Common case: box already finite, nothing to bootstrap.
        return lb, ub, 0, 0.0

    # OBBT-grade soundness requires an EXACT LP oracle: the finitized bound is
    # the LP optimum, so an inexact optimum could cut off a feasible point
    # (issue #145).  Without one this is a sound no-op.
    _lp = get_exact_lp_solver()
    if _lp is None:
        return lb, ub, 0, 0.0

    # #1520: no except. ``_extract_linear_constraints`` is structural and the exact LP oracle
    # declines by status; a raise is a defect, not "nothing to finitize".
    from discopt.modeling.core import VarType

    A_ub, b_ub, A_eq, b_eq, _ = _extract_linear_constraints(model)

    # Optimality-based finitization: fold the incumbent cutoff into the
    # polytope so an open variable that can only grow by worsening the
    # objective gets a finite bound from the cutoff alone.
    if incumbent_cutoff is not None and model._objective is not None:
        obj_lin = _extract_linear_objective_with_offset(model, n_vars)
        if obj_lin is not None and np.any(obj_lin[0]):
            obj_coeffs, obj_offset = obj_lin
            # Internal minimization space, exactly as in ``run_obbt`` (#1373).
            cutoff_row = _internal_cutoff_row(model, obj_coeffs)
            cutoff_rhs = np.array([_internal_cutoff_rhs(model, incumbent_cutoff, obj_offset)])
            if A_ub is not None and b_ub is not None:
                A_ub = np.vstack([A_ub, cutoff_row])
                b_ub = np.concatenate([b_ub, cutoff_rhs])
            else:
                A_ub = cutoff_row
                b_ub = cutoff_rhs

    if A_ub is None and A_eq is None:
        # No linear structure to bound against.
        return lb, ub, 0, 0.0

    is_int = np.zeros(n_vars, dtype=bool)
    flat_idx = 0
    for v in model._variables:
        flag = v.var_type in (VarType.BINARY, VarType.INTEGER)
        for _ in range(v.size):
            if flat_idx < n_vars:
                is_int[flat_idx] = flag
            flat_idx += 1

    bounds_list = [(float(lb[i]), float(ub[i])) for i in range(n_vars)]
    n_finitized = 0
    total_lp_time = 0.0
    warm_basis = None

    # Only variables that are open in at least one direction are targets.
    targets = np.where(open_lb | open_ub)[0]
    for var_idx in targets:
        if deadline is not None and time.perf_counter() >= deadline:
            break

        # Lower bound: minimize x_i (only when currently open below).
        if open_lb[var_idx]:
            c = np.zeros(n_vars, dtype=np.float64)
            c[var_idx] = 1.0
            result = _lp(
                c=c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds_list,
                warm_basis=warm_basis,
                time_limit=time_limit_per_lp,
            )
            total_lp_time += result.wall_time
            if (
                result.status == SolveStatus.OPTIMAL
                and result.objective is not None
                and np.isfinite(result.objective)
            ):
                warm_basis = result.basis
                margin = 1e-6 * (1.0 + abs(result.objective))
                new_lb = result.objective - margin
                if is_int[var_idx]:
                    new_lb = np.ceil(new_lb - eps)
                lb[var_idx] = new_lb
                bounds_list[var_idx] = (float(lb[var_idx]), float(ub[var_idx]))
                n_finitized += 1

        if deadline is not None and time.perf_counter() >= deadline:
            break

        # Upper bound: maximize x_i (minimize -x_i) when currently open above.
        if open_ub[var_idx]:
            c = np.zeros(n_vars, dtype=np.float64)
            c[var_idx] = -1.0
            result = _lp(
                c=c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds_list,
                warm_basis=warm_basis,
                time_limit=time_limit_per_lp,
            )
            total_lp_time += result.wall_time
            if (
                result.status == SolveStatus.OPTIMAL
                and result.objective is not None
                and np.isfinite(result.objective)
            ):
                warm_basis = result.basis
                new_ub = -result.objective
                margin = 1e-6 * (1.0 + abs(new_ub))
                new_ub = new_ub + margin
                if is_int[var_idx]:
                    new_ub = np.floor(new_ub + eps)
                ub[var_idx] = new_ub
                bounds_list[var_idx] = (float(lb[var_idx]), float(ub[var_idx]))
                n_finitized += 1

    return lb, ub, n_finitized, total_lp_time


def obbt_tighten_root(
    model: Model,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    rounds: int = 3,
    deadline: Optional[float] = None,
    build_deadline: Optional[float] = None,
    abort_deadline: Optional[float] = None,
    time_limit_per_lp: float = 0.2,
    min_width: float = 1e-6,
    eps: float = 1e-7,
    incumbent_cutoff: Optional[float] = None,
    prefer_pounce: bool = False,
    cascade_aux: bool = False,
    top_k: Optional[int] = None,
    min_improvement: Optional[float] = None,
) -> RootObbtResult:
    """Structural root OBBT over the LP-form McCormick relaxation.

    For each original variable, solves ``min x_i`` and ``max x_i`` subject to
    the McCormick LP relaxation of the model at the current bound box, and
    tightens the variable's bound to the LP optimum.  The LP feasible region is
    a polyhedral OUTER approximation of the nonconvex MINLP feasible set, so any
    tightened bound is rigorously valid — OBBT never removes a feasible point.
    Tightening shrinks the box, which strengthens the McCormick envelopes, so
    the pass is iterated up to ``rounds`` times (stopping early at a fixpoint).

    Unlike :func:`run_obbt` (which only sees the model's *linear* constraints
    and is therefore a no-op for models whose only constraints are nonlinear),
    this builds the full relaxation and so tightens bounds from the bilinear /
    trilinear / monomial / fractional-power envelopes themselves.

    The pass is purely a tightening: the returned box is always a subset of the
    input box (intersected, never loosened), integer bounds are rounded inward,
    and a pass that cannot proceed (no exact oracle, an open box, a failed
    envelope build -- reported at WARNING) returns the box tightened so far. An
    exception from inside is a defect and propagates (#1520) rather than reading
    as "OBBT tightened nothing".

    Parameters
    ----------
    model : Model
        The (already reformulated) MINLP model.
    lb, ub : np.ndarray
        Current flat variable bounds (length = number of scalar variables).
    rounds : int
        Maximum OBBT sweeps; each sweep rebuilds the envelope at the tightened
        box.  Stops early when a sweep tightens nothing.
    deadline : float, optional
        Absolute ``time.perf_counter()`` budget; the loop aborts when reached.
    build_deadline : float, optional
        Absolute ``time.perf_counter()`` budget for the per-round ENVELOPE BUILD
        (issue #1152). ``deadline`` is polled between rounds and between LPs, but a
        round's ``build_milp_relaxation`` is uninterruptible once started, so a build
        entered just inside ``deadline`` runs past it (measured: casctanks spends
        1.85 s in a build entered with 0.61 s left). Passing this stops the build's
        constraint-row loop when spent (the #694/#832 anytime mechanism). Sound: a
        relaxation with fewer rows is a LARGER polytope, so every OBBT bound read off
        it is weaker, never invalid. The #208 aux cascade is skipped on a truncated
        build — its carried bounds are keyed by column index and a truncated build
        has a different lifted layout.
    incumbent_cutoff : float, optional
        If a feasible objective is known, add ``obj_internal <= cutoff`` to the
        polytope (optimality-based tightening) — often a much larger reduction.
        The value is in the **internal minimization space** (``-f(x_inc)`` for a
        MAXIMIZE model), the space ``tree.incumbent()`` carries; every consumer
        this forwards to — :func:`bootstrap_finite_bounds`,
        :func:`dbbt_on_relaxation`, :func:`run_obbt_on_relaxation` — reads it
        in that one space (#1373: they did not, and the mismatch cut the optimum
        out of the box on a maximize model).
    cascade_aux : bool, default False
        Capture OBBT's tightening of the lifted *auxiliary* (product/ratio)
        columns and propagate it back onto the original variables through the
        nonlinear term definitions — reverse FBBT (#208). This recovers the
        hyperbolic/root bounds the linear McCormick rows cannot express, and is
        sound by construction (an OBBT aux bound is valid over the relaxation
        polytope, which outer-approximates the MINLP feasible set, and reverse
        FBBT only removes term-infeasible points). The extra aux min/max LPs are
        **budgeted** (:func:`cascade_reachable_aux`): only aux columns whose
        reverse-FBBT can reach an original variable at the current box are probed,
        which is bound-neutral vs probing every aux column but drops ~87% of the
        aux LPs on the vendored corpus. **Graduated default-ON** on the real solve
        path (``DISCOPT_OBBT_CASCADE_AUX``, default ``1``, ``=0`` to opt out) per
        #208: the graduation gate (``design/ab_cascade_aux.py``, 65-instance corpus
        at a fair 30 s budget) returned cert-clean (0 differential soundness
        violations, 0 optimum mismatches, 0 cert regressions, +1 gain: tls2 F→T) and
        net-positive with 0 regression — node-neutral on the convergent integer-heavy
        majority and helpful on the continuous spatial-branch class (tspn08/10/12 →
        1 node, heatexch_gen3 208→31 s wall). ``cascade_aux=False`` here is only the
        *function* default; the solve path passes the env-resolved value.
    top_k : int, optional
        Forwarded to :func:`run_obbt_on_relaxation` — probe only the ``top_k``
        highest ``width × |reduced cost|`` variables per sweep instead of all
        original columns (T2.5). This bounds the per-sweep probe count so per-node
        OBBT stays affordable on large spatial models; soundness of each surviving
        tightening is unchanged. ``None`` keeps the all-columns behavior.
    min_improvement : float, optional
        Convergence early-stop for the iterate-to-fixpoint OBBT loop (#282). On a
        wide-box dense QCQP, tightening ``x_i`` shrinks the McCormick envelopes,
        which enables tightening ``x_j`` — so the root bound only converges after
        *many* sweeps (nvs24: ~30 sweeps drive the box ``[0,200]^10 -> ~[0,24]^10``
        and the McCormick LP bound ``-782k -> -14k``; the ``rounds=3`` default
        stops at ``-394k``). Raising ``rounds`` alone lets the existing
        ``sweep_tight == 0`` fixpoint break run to convergence, but on other
        instances the tail sweeps can shave only a sliver each; ``min_improvement``
        caps that cost by stopping once a sweep's *relative box-width reduction*
        (summed over finite-width original columns) falls below this threshold.
        Purely an additional early termination — ``None`` (default) preserves the
        legacy behavior byte-for-byte (only the ``sweep_tight == 0`` break and the
        ``rounds`` cap terminate the loop). Never affects the soundness of any
        individual tightening (each is still NS-safe); only *when* the loop stops.
    """
    from discopt.modeling.core import VarType

    lb = np.asarray(lb, dtype=np.float64).copy()
    ub = np.asarray(ub, dtype=np.float64).copy()
    n_orig = len(lb)

    # Per-variable integrality, to round integer bounds inward after each sweep.
    is_int = np.zeros(n_orig, dtype=bool)
    flat_idx = 0
    for v in model._variables:
        flag = v.var_type in (VarType.BINARY, VarType.INTEGER)
        for _ in range(v.size):
            if flat_idx < n_orig:
                is_int[flat_idx] = flag
            flat_idx += 1

    total_tight = 0
    total_lp_time = 0.0
    n_rounds = 0

    # #2081: round the INCOMING integer bounds too, with the integrality
    # tolerance a solution is accepted at (``_INTEGER_BOX_TOL``, never tighter
    # than this pass's ``eps``), so rounding cannot cut an accepted integer
    # value. Rounding only what this
    # pass tightens let a non-integral input bound (a binary handed in at
    # ``[0, 1 - 1.6e-13]`` by floating-point FBBT) sit next to a rounded one: the
    # sweep raised ``lb`` to 1, ``ub`` stayed below it, and the next envelope
    # build raised ``Interval lo > hi``. Integer columns hold integers, so this
    # removes no feasible point; a column left with no integer is a proof.
    if np.any(is_int):
        from discopt._relax.nonlinear_bound_tightening import _INTEGER_BOX_TOL

        in_tol = max(float(eps), _INTEGER_BOX_TOL)
        with np.errstate(invalid="ignore"):
            lb[is_int] = np.ceil(lb[is_int] - in_tol)
            ub[is_int] = np.floor(ub[is_int] + in_tol)
        if np.any(lb[is_int] > ub[is_int]):
            return RootObbtResult(lb, ub, 0, 0, 0.0, True)

    def _finite_box_width() -> float:
        """Total width over finite-width original columns (min-improvement metric)."""
        w = ub[:n_orig] - lb[:n_orig]
        w = w[np.isfinite(w)]
        return float(w.sum()) if w.size else 0.0

    # Bootstrap: if the box is not fully finite, derive finite bounds for the
    # open variables before the round loop, which otherwise bails immediately on
    # its finite-box guard (it cannot build a McCormick envelope on an open
    # variable).  Two complementary rigorous passes, interleaved to a fixpoint
    # because each unlocks the other:
    #   * ``bootstrap_finite_bounds`` — LP over the linear subsystem, finitizing
    #     variables reachable from linear constraints;
    #   * ``propagate_equality_defined_bounds`` — forward interval propagation
    #     through equality-defined quantities (``v == g(x)``: divisions, logs,
    #     …) whose inputs the bootstrap just made finite.
    # Both only shrink the box, so the result is always a sound subset.
    for _ in range(2):
        if np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)):
            break
        lb, ub, n_boot, boot_time = bootstrap_finite_bounds(
            model,
            lb,
            ub,
            deadline=deadline,
            time_limit_per_lp=time_limit_per_lp,
            incumbent_cutoff=incumbent_cutoff,
            eps=eps,
        )
        total_tight += n_boot
        total_lp_time += boot_time
        lb, ub, n_prop = propagate_equality_defined_bounds(model, lb, ub)
        total_tight += n_prop
        if n_boot == 0 and n_prop == 0:
            break

    # #1520: no except. ``obbt_tighten_root`` returns the input (or partially tightened, every step
    # sound) box whenever it cannot proceed; each LP, the DBBT pass and the envelope builds decline
    # on their own terms, so an exception reaching here is a defect and propagates rather than
    # reading as "OBBT tightened nothing".
    from discopt._relax.canonical_expr import RelaxationBuildAborted
    from discopt._relax.mccormick_lp import (
        MccormickLPRelaxer,
        build_milp_relaxation,
    )
    from discopt._relax.uniform_relax import perspective_oa_suppressed

    # OBBT uses only the relaxer's model/terms/disc to cold-build the envelope
    # (it never calls ``solve_at_node``), so skip the incremental fast-path
    # structure build + its row-for-row validation (a wasted handful of cold
    # builds — they re-derive the relaxation only to validate it).
    # Constructor failure is the one relaxer decline no status can carry. The
    # solver's node-loop and root-bound relaxer setups keep it as a sound
    # fallback (#1514), so root OBBT does the same: no sweep, the box so far
    # (every step above sound), reported once per solve. Only the constructor is
    # guarded; a defect inside the sweep still propagates (#1520).
    try:
        relaxer = MccormickLPRelaxer(model, build_incremental=False, terms_deadline=deadline)
    except Exception as exc:  # noqa: BLE001 - see above
        from discopt._relax._fallback import warn_fallback_once

        warn_fallback_once("McCormick LP relaxer setup (root OBBT)", exc, "skipping the OBBT sweep")
        return RootObbtResult(lb, ub, total_tight, 0, total_lp_time)
    if not relaxer.has_relaxable_nonlinearity:
        return RootObbtResult(lb, ub, 0, 0, 0.0)

    # #208 cascade: carry OBBT-tightened auxiliary-column bounds across rounds.
    # Intersecting a previously captured (valid) aux bound into a freshly built
    # relaxation keeps it a valid outer approximation and lets the tighter aux
    # box cascade onto the original variables via the McCormick rows.
    #
    # #1586: a carried bound is keyed by the QUANTITY its column represents --
    # ``(varmap kind, term key)``, e.g. ``("bilinear", (i, j))`` is x_i*x_j --
    # never by raw column index. Column indices are NOT stable across rebuilds:
    # a term whose arguments become fixed at the tightened box is no longer
    # lifted, so every later aux column shifts (measured 69 -> 66 -> 52 columns
    # in one call on nvs22). Index keying applied x_a*x_b's bound to x_c*x_d and
    # the cascade cut the optimum out of the box. Columns no varmap entry names
    # are not carried: weaker, never unsound.
    carried_aux: dict[tuple, list[float]] = {}

    def _apply_carried_aux(milp, varmap) -> None:
        if not (cascade_aux and carried_aux):
            return
        # #1152: the index correspondence above holds only across WHOLE builds.
        # A ``build_deadline``-truncated build stopped part-way through the
        # constraint loop, so its lifted columns are a prefix of the full layout
        # and column ``c`` need not be the same quantity it was last round.
        # Applying a carried bound by index there could tighten the wrong
        # column — an unsound cut, not merely a weaker one — so skip it.
        if bool(getattr(milp, "_build_truncated", False)):
            return
        n_total = len(milp._bounds)
        for col, term in _aux_column_terms(varmap, n_orig, n_total).items():
            carried = carried_aux.get(term)
            if carried is not None:
                lo, hi = milp._bounds[col]
                milp._bounds[col] = (max(float(lo), carried[0]), min(float(hi), carried[1]))

    def _capture_aux(milp, varmap, res) -> None:
        if not cascade_aux:
            return
        # #1152, the mirror of ``_apply_carried_aux``: never record an aux bound
        # against a column index that a truncated build assigned.
        if bool(getattr(milp, "_build_truncated", False)):
            return
        n_total = len(milp._bounds)
        tl, tu = res.tightened_lb, res.tightened_ub
        if len(tl) < n_total:  # not a full_result run; nothing to capture
            return
        for col, term in _aux_column_terms(varmap, n_orig, n_total).items():
            alo, ahi = float(tl[col]), float(tu[col])
            if not (np.isfinite(alo) and np.isfinite(ahi)):
                continue
            cur = carried_aux.get(term)
            if cur is not None:
                carried_aux[term] = [max(cur[0], alo), min(cur[1], ahi)]
            else:
                carried_aux[term] = [alo, ahi]

    for _ in range(max(1, rounds)):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        # OBBT requires a finite box to build the envelopes; bail (return
        # whatever tightening prior rounds achieved) if any bound is open.
        if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
            break
        # Box width at the start of this sweep, for the #282 min-improvement
        # convergence early-stop (measured only when the caller opts in).
        _width_before = _finite_box_width() if min_improvement is not None else 0.0
        try:
            # #1662: OBBT tightens on the relaxation the perspective-OA flag
            # leaves alone (see ``uniform_relax.perspective_oa_suppressed``).
            with perspective_oa_suppressed():
                milp, varmap = build_milp_relaxation(
                    relaxer._model,
                    relaxer._terms,
                    relaxer._disc,
                    bound_override=(lb, ub),
                    build_deadline=build_deadline,
                    abort_deadline=abort_deadline,
                )
        except RelaxationBuildAborted:
            # #2462: the round's build outlived ``abort_deadline`` (the objective
            # walk, which ``build_deadline`` cannot truncate). A planned stop, not a
            # crashed builder: end OBBT with the tightening already proven.
            logger.debug("root OBBT: relaxation build passed its abort deadline; stopping")
            break
        except Exception as exc:  # noqa: BLE001 - keeps the tightening found so far
            # #1520: kept as a sound fallback, aligned with the node relaxer's cold
            # build (``MccormickLPRelaxer._solve_at_node_impl`` reports the same
            # builder failure at WARNING and returns no bound). Ending OBBT keeps only
            # tightenings already proven, so the box is looser, never wrong. What made
            # this a defect was the DEBUG log: "OBBT tightened nothing" read as a
            # statement about the model when it was a crashed builder.
            from discopt._relax._fallback import warn_fallback_once

            warn_fallback_once(
                "root OBBT envelope build (build_milp_relaxation)",
                exc,
                "root OBBT ends with the tightening found so far",
            )
            break
        _apply_carried_aux(milp, varmap)

        # Duality-based bound tightening first: one objective LP yields
        # reduced costs that tighten every variable at once (cheap), before
        # OBBT's 2n min/max solves. Both tighten against the same relaxation,
        # so their results intersect soundly. DBBT only fires with a cutoff.
        if incumbent_cutoff is not None:
            # #1520: no except. ``dbbt_on_relaxation`` declines by return value (a no-op result
            # on a non-optimal solve, missing reduced costs or no finite cutoff), so a raise is
            # a defect, not "DBBT tightened nothing".
            dbbt_res = dbbt_on_relaxation(
                milp,
                relaxer._n_orig,
                incumbent_cutoff,
                eps=eps,
                time_limit_per_lp=time_limit_per_lp,
            )
            total_lp_time += dbbt_res.total_lp_time
            if dbbt_res.n_tightened > 0:
                m = min(n_orig, len(dbbt_res.tightened_lb))
                new_lb = dbbt_res.tightened_lb[:m]
                new_ub = dbbt_res.tightened_ub[:m]
                if np.any(is_int[:m]):
                    new_lb = np.where(is_int[:m], np.ceil(new_lb - eps), new_lb)
                    new_ub = np.where(is_int[:m], np.floor(new_ub + eps), new_ub)
                lb[:m] = np.maximum(lb[:m], new_lb)
                ub[:m] = np.minimum(ub[:m], new_ub)
                total_tight += int(dbbt_res.n_tightened)
                if np.any(lb[:m] > ub[:m] + 1e-9):
                    return RootObbtResult(lb, ub, total_tight, n_rounds, total_lp_time, True)
                # Rebuild the envelope at the DBBT-tightened box so OBBT
                # below sees the strengthened relaxation. #1586: keep THIS build's
                # varmap -- the layout can differ from the round's first build, and
                # the cascade below reads aux columns through it.
                try:
                    with perspective_oa_suppressed():  # #1662, as above
                        milp, varmap = build_milp_relaxation(
                            relaxer._model,
                            relaxer._terms,
                            relaxer._disc,
                            bound_override=(lb, ub),
                            build_deadline=build_deadline,
                        )
                except Exception as exc:  # noqa: BLE001 - keeps the bounds already found
                    # #1520: kept as a sound fallback (same builder and policy as the
                    # root envelope build above): the DBBT bounds already applied are
                    # proven, and ending the round only forgoes further tightening.
                    from discopt._relax._fallback import warn_fallback_once

                    warn_fallback_once(
                        "root DBBT envelope rebuild (build_milp_relaxation)",
                        exc,
                        "root OBBT ends with the DBBT bounds already applied",
                    )
                    break
                _apply_carried_aux(milp, varmap)

        # Include the aux columns as OBBT candidates (and request the full
        # column vector) when cascading, so their tightening is captured and
        # carried instead of discarded. Budget the extra probes (#208): only the
        # aux columns whose reverse-FBBT can actually reach an original variable
        # at the current box are candidates — probing the rest spends min/max LPs
        # whose tightening can never cascade (bound-neutral to skip, ~87% of aux
        # probes on the vendored corpus), which is what made the blanket cascade
        # net-negative on integer-heavy instances.
        n_total = len(milp._bounds)
        if cascade_aux:
            reach = cascade_reachable_aux(varmap, lb, ub, n_orig, n_total, eps=eps)
            obbt_candidates = list(range(n_orig)) + reach
        else:
            obbt_candidates = None
        res = run_obbt_on_relaxation(
            milp,
            relaxer._n_orig,
            candidate_idxs=obbt_candidates,
            time_limit_per_lp=time_limit_per_lp,
            incumbent_cutoff=incumbent_cutoff,
            min_width=min_width,
            eps=eps,
            deadline=deadline,
            prefer_pounce=prefer_pounce,
            full_result=cascade_aux,
            # T2.5: probe only the top-k width×|RC| candidates when requested.
            # Not combined with the aux-cascade candidate set (originals + the
            # reachable aux subset) — cascade has its own full-column contract.
            top_k=None if cascade_aux else top_k,
        )
        total_lp_time += res.total_lp_time
        n_rounds += 1
        _capture_aux(milp, varmap, res)

        sweep_tight = 0
        for i in range(min(n_orig, len(res.tightened_lb))):
            new_lo = res.tightened_lb[i]
            new_hi = res.tightened_ub[i]
            if is_int[i]:
                new_lo = np.ceil(new_lo - eps)
                new_hi = np.floor(new_hi + eps)
            if new_lo > lb[i] + eps:
                lb[i] = new_lo
                sweep_tight += 1
            if new_hi < ub[i] - eps:
                ub[i] = new_hi
                sweep_tight += 1
            if lb[i] > ub[i] + 1e-9:
                # The tightened box is empty -> the (sub)problem is infeasible.
                return RootObbtResult(
                    lb, ub, total_tight + sweep_tight, n_rounds, total_lp_time, True
                )

        # #208 cascade: propagate the freshly tightened aux-column bounds back
        # through the nonlinear term definitions (reverse FBBT). This is the
        # step that actually shrinks the *original* box — the hyperbolic/root
        # bounds the linear McCormick rows can't express — turning the captured
        # aux tightening into a real reduction instead of a self-implied no-op.
        if cascade_aux and len(res.tightened_lb) >= len(milp._bounds):
            fb = reverse_fbbt_from_aux(
                lb,
                ub,
                np.asarray(res.tightened_lb, dtype=np.float64),
                np.asarray(res.tightened_ub, dtype=np.float64),
                varmap,
                is_int=is_int,
                eps=eps,
            )
            sweep_tight += fb
            if np.any(lb[:n_orig] > ub[:n_orig] + 1e-9):
                return RootObbtResult(
                    lb, ub, total_tight + sweep_tight, n_rounds, total_lp_time, True
                )

        total_tight += sweep_tight
        if sweep_tight == 0:
            break
        # #282 convergence early-stop: once a sweep shrinks the box by less
        # than ``min_improvement`` (relative, over finite-width columns) the
        # remaining tail is not worth its 2n projection LPs. Purely bounds
        # cost — every tightening already applied stays; only the loop stops.
        if min_improvement is not None and _width_before > 0.0:
            _rel = (_width_before - _finite_box_width()) / _width_before
            if _rel < min_improvement:
                break

    return RootObbtResult(lb, ub, total_tight, n_rounds, total_lp_time)


# ---------------------------------------------------------------------------
# Reverse FBBT from tightened auxiliary bounds (#208 cascade)
# ---------------------------------------------------------------------------


def _interval_mul(al: float, au: float, bl: float, bu: float) -> tuple[float, float]:
    ps = (al * bl, al * bu, au * bl, au * bu)
    return min(ps), max(ps)


def _interval_div(nl: float, nu: float, dl: float, du: float) -> Optional[tuple[float, float]]:
    """``[nl, nu] / [dl, du]`` when ``0`` is not in the denominator interval."""
    if dl <= 0.0 <= du:
        return None  # denominator straddles zero -> unbounded, no tightening
    return _interval_mul(nl, nu, 1.0 / du, 1.0 / dl)


def _interval_prod(intervals: list[tuple[float, float]]) -> Optional[tuple[float, float]]:
    """Interval product ``∏ [lo_k, hi_k]``; ``None`` if any bound is non-finite."""
    lo, hi = 1.0, 1.0
    for a, b in intervals:
        if not (np.isfinite(a) and np.isfinite(b)):
            return None
        lo, hi = _interval_mul(lo, hi, a, b)
    return lo, hi


def cascade_reachable_aux(
    varmap: dict,
    lb: np.ndarray,
    ub: np.ndarray,
    n_orig: int,
    n_total: int,
    *,
    eps: float = 1e-7,
) -> list[int]:
    """Aux columns whose :func:`reverse_fbbt_from_aux` *could* tighten an original.

    The #208 aux cascade only ever shrinks the original box through
    :func:`reverse_fbbt_from_aux` — carrying an aux bound back through the *linear*
    McCormick rows is self-implied (the Part-1 no-op finding). So OBBT-probing an
    aux column whose reverse-FBBT step is structurally incapable of reaching an
    original variable (a bilinear/product partner interval that straddles zero, a
    ratio divisor that straddles zero, …) spends min/max LPs whose result can never
    cascade — pure wasted cost. On the vendored corpus that waste is ~87% of the aux
    probes and is exactly what made the blanket cascade net-negative on
    integer-heavy instances (extra LPs cost more than they save when nothing
    cascades). Restricting the aux candidate set to this reachable subset is
    **bound-neutral** vs probing all aux columns: every column that reverse-FBBT
    could tighten from is retained (the predicate below is a *superset* of the
    reverse-FBBT deduction guards — it only ever over-includes, never under-includes),
    so the propagated original box is identical while the LP count drops sharply.

    The predicate is evaluated at the *current* box, so an aux that only becomes
    reachable after a partner's interval turns sign-definite in a later round
    re-enters the candidate set on that round (obbt_tighten_root recomputes it per
    sweep). Returns the sorted aux column indices (all ``>= n_orig``).
    """

    def _excl0(a: float, b: float) -> bool:
        # Interval [a, b] excludes zero (strictly, to a tolerance).
        return a > eps or b < -eps

    def _prod_excl0(cols) -> bool:
        # Interval product ``∏ [lb[c], ub[c]]`` excludes zero iff every factor does.
        return all(_excl0(float(lb[c]), float(ub[c])) for c in cols)

    reachable: set[int] = set()

    def _is_aux(cw) -> bool:
        return isinstance(cw, (int, np.integer)) and n_orig <= int(cw) < n_total

    for (i, j), cw in varmap.get("bilinear", {}).items():
        if not _is_aux(cw):
            continue
        # a = w / b needs 0 ∉ [b]; b = w / a needs 0 ∉ [a].
        if (0 <= i < n_orig and _excl0(float(lb[j]), float(ub[j]))) or (
            0 <= j < n_orig and _excl0(float(lb[i]), float(ub[i]))
        ):
            reachable.add(int(cw))

    for (i, p), cw in varmap.get("monomial", {}).items():
        # a**p (p>=2) always yields a p-th-root box on the original — no divisor.
        if _is_aux(cw) and 0 <= i < n_orig and p >= 2:
            reachable.add(int(cw))

    for mapname in ("trilinear", "multilinear"):
        for cols, cw in varmap.get(mapname, {}).items():
            if not _is_aux(cw):
                continue
            cols = tuple(int(c) for c in cols)
            for t, ct in enumerate(cols):
                if 0 <= ct < n_orig and _prod_excl0([cols[s] for s in range(len(cols)) if s != t]):
                    reachable.add(int(cw))
                    break

    for (num, den), cw in varmap.get("ratio", {}).items():
        if not _is_aux(cw) or not num or not den:
            continue
        num = tuple(int(c) for c in num)
        den = tuple(int(c) for c in den)
        hit = False
        for t, ca in enumerate(num):
            if 0 <= ca < n_orig and _prod_excl0([num[s] for s in range(len(num)) if s != t]):
                hit = True
                break
        if not hit:
            for t, cb in enumerate(den):
                if 0 <= cb < n_orig and _prod_excl0([den[s] for s in range(len(den)) if s != t]):
                    hit = True
                    break
        if hit:
            reachable.add(int(cw))

    return sorted(reachable)


_CASCADE_TERM_KINDS = ("bilinear", "monomial", "trilinear", "multilinear", "ratio")


def _aux_column_terms(varmap: dict, n_orig: int, n_total: int) -> dict[int, tuple]:
    """Map each aux column of one relaxation build to the term it represents.

    Returns ``{col: (kind, key)}`` for the varmap kinds whose entries name a single
    column (the kinds the #208 cascade reads). ``(kind, key)`` identifies the
    quantity -- e.g. ``("bilinear", (i, j))`` is x_i*x_j -- and so is comparable
    across builds where the column index is not (#1586). A column named by two
    entries is ambiguous and dropped; dropping a carried bound is sound.
    """
    out: dict[int, tuple] = {}
    ambiguous: set[int] = set()
    for kind in _CASCADE_TERM_KINDS:
        for key, col in varmap.get(kind, {}).items():
            if not isinstance(col, (int, np.integer)):
                continue
            c = int(col)
            if not (n_orig <= c < n_total):
                continue
            if c in out:
                ambiguous.add(c)
            out[c] = (kind, key)
    for c in ambiguous:
        del out[c]
    return out


def reverse_fbbt_from_aux(
    lb: np.ndarray,
    ub: np.ndarray,
    aux_lb: np.ndarray,
    aux_ub: np.ndarray,
    varmap: dict,
    *,
    is_int: Optional[np.ndarray] = None,
    eps: float = 1e-7,
) -> int:
    """Propagate tightened aux-column bounds back onto the original variables.

    The McCormick LP relaxation links a lifted aux ``w`` to its arguments only
    through *linear* envelope rows, so a tightened ``w`` box does not, on its own,
    tighten the arguments inside that same LP (the bound is self-implied — this is
    the "frozen envelope blocks the cascade" gap of #208). Propagating it back
    through the *nonlinear definition* of the term, however, yields **hyperbolic /
    root** bounds the linear rows cannot represent:

    * bilinear ``w = a*b`` with ``w in [wl, wu]`` and ``0`` not in ``[bl, bu]``
      gives ``a in [wl, wu] / [bl, bu]`` (interval division), and symmetrically
      for ``b``;
    * monomial ``w = a**p`` with ``w in [wl, wu]`` gives the ``p``-th-root box
      (sign-aware for even ``p``);
    * trilinear / multilinear ``w = ∏ x_c`` gives, for each factor,
      ``x_c in [wl, wu] / ∏_{s≠c} x_s`` when that product-of-the-others does not
      straddle zero — the same hyperbolic deduction as bilinear, generalized to
      any arity (#208 follow-up);
    * ratio-of-products ``w = (∏ x_a) / (∏ x_b)`` (the #185 / #309 quotient aux)
      gives, for each numerator factor ``x_a = w·(∏ x_b) / ∏_{s≠a} x_num[s]`` and
      each denominator factor ``x_b = (∏ x_num) / (w·∏_{s≠b} x_den[s])``, again
      only when the relevant divisor does not straddle zero.

    Every such deduction is a sound FBBT step (it only removes values that cannot
    satisfy the term equation for any admissible partner), so the box stays a
    valid enclosure. Mutates ``lb`` / ``ub`` in place over the original columns
    and returns the number of bounds tightened.
    """
    n_orig = len(lb)

    def _tighten(col: int, lo: float, hi: float) -> int:
        if col >= n_orig or not (np.isfinite(lo) and np.isfinite(hi)):
            return 0
        if is_int is not None and is_int[col]:
            lo = np.ceil(lo - eps)
            hi = np.floor(hi + eps)
        c = 0
        if lo > lb[col] + eps:
            lb[col] = min(lo, ub[col])
            c += 1
        if hi < ub[col] - eps:
            ub[col] = max(hi, lb[col])
            c += 1
        return c

    n_tight = 0
    for (i, j), cw in varmap.get("bilinear", {}).items():
        if not (0 <= i < n_orig and 0 <= j < n_orig and 0 <= cw < len(aux_lb)):
            continue
        wl, wu = float(aux_lb[cw]), float(aux_ub[cw])
        if not (np.isfinite(wl) and np.isfinite(wu)):
            continue
        # a = w / b
        d = _interval_div(wl, wu, float(lb[j]), float(ub[j]))
        if d is not None:
            n_tight += _tighten(i, d[0], d[1])
        # b = w / a
        d = _interval_div(wl, wu, float(lb[i]), float(ub[i]))
        if d is not None:
            n_tight += _tighten(j, d[0], d[1])

    for (i, p), cw in varmap.get("monomial", {}).items():
        if not (0 <= i < n_orig and 0 <= cw < len(aux_lb)):
            continue
        wl, wu = float(aux_lb[cw]), float(aux_ub[cw])
        if not (np.isfinite(wl) and np.isfinite(wu)) or p < 2:
            continue
        if p % 2 == 0:
            if wu < 0:
                continue  # a**even < 0 infeasible; leave it to the LP/feasibility
            root = wu ** (1.0 / p)
            inner = (max(wl, 0.0)) ** (1.0 / p)  # |a| >= inner
            al, au = float(lb[i]), float(ub[i])
            if al >= 0:
                n_tight += _tighten(i, inner, root)
            elif au <= 0:
                n_tight += _tighten(i, -root, -inner)
            else:
                n_tight += _tighten(i, -root, root)  # straddles 0: only |a| <= root
        else:
            lo = -((-wl) ** (1.0 / p)) if wl < 0 else wl ** (1.0 / p)
            hi = -((-wu) ** (1.0 / p)) if wu < 0 else wu ** (1.0 / p)
            n_tight += _tighten(i, lo, hi)

    def _aux_box(cw: int) -> Optional[tuple[float, float]]:
        if not (0 <= cw < len(aux_lb)):
            return None
        wl, wu = float(aux_lb[cw]), float(aux_ub[cw])
        if not (np.isfinite(wl) and np.isfinite(wu)):
            return None
        return wl, wu

    # Higher-arity products ``w = ∏ x_c``: divide the aux box by the interval
    # product of the *other* factors, exactly as bilinear does with its single
    # partner. Distinct-original keys, so every factor is an original column.
    for mapname in ("trilinear", "multilinear"):
        for cols, cw in varmap.get(mapname, {}).items():
            wb = _aux_box(cw)
            if wb is None or len(cols) < 2:
                continue
            cols = tuple(int(c) for c in cols)
            for t, ct in enumerate(cols):
                if not (0 <= ct < n_orig):
                    continue
                others = _interval_prod(
                    [(float(lb[cols[s]]), float(ub[cols[s]])) for s in range(len(cols)) if s != t]
                )
                if others is None:
                    continue
                d = _interval_div(wb[0], wb[1], others[0], others[1])
                if d is not None:
                    n_tight += _tighten(ct, d[0], d[1])

    # Ratio-of-products ``w = (∏ x_num) / (∏ x_den)`` (#185 / #309 quotient aux).
    # ``num`` / ``den`` are tuples of original columns (repeated per exponent), so
    # "the other factors" is taken over occurrences to handle powers correctly.
    for (num, den), cw in varmap.get("ratio", {}).items():
        wb = _aux_box(cw)
        if wb is None or not num or not den:
            continue
        num = tuple(int(c) for c in num)
        den = tuple(int(c) for c in den)
        num_box = _interval_prod([(float(lb[c]), float(ub[c])) for c in num])
        den_box = _interval_prod([(float(lb[c]), float(ub[c])) for c in den])
        if num_box is None or den_box is None:
            continue
        # Numerator factor:  x_a = w · (∏ x_den) / ∏_{s≠a} x_num[s]
        for t, ca in enumerate(num):
            if not (0 <= ca < n_orig):
                continue
            rhs = _interval_mul(wb[0], wb[1], den_box[0], den_box[1])
            others = _interval_prod(
                [(float(lb[num[s]]), float(ub[num[s]])) for s in range(len(num)) if s != t]
            )
            if others is None:
                continue
            d = _interval_div(rhs[0], rhs[1], others[0], others[1])
            if d is not None:
                n_tight += _tighten(ca, d[0], d[1])
        # Denominator factor:  x_b = (∏ x_num) / (w · ∏_{s≠b} x_den[s])
        for t, cb in enumerate(den):
            if not (0 <= cb < n_orig):
                continue
            others = _interval_prod(
                [(float(lb[den[s]]), float(ub[den[s]])) for s in range(len(den)) if s != t]
            )
            if others is None:
                continue
            divisor = _interval_mul(wb[0], wb[1], others[0], others[1])
            d = _interval_div(num_box[0], num_box[1], divisor[0], divisor[1])
            if d is not None:
                n_tight += _tighten(cb, d[0], d[1])
    return n_tight


# ---------------------------------------------------------------------------
# OBBT-on-auxiliaries diagnostic (#208 decision gate)
# ---------------------------------------------------------------------------


@dataclass
class AuxTighteningReport:
    """How much OBBT *would* tighten the lifted (aux) columns, currently discarded.

    The McCormick envelope rows are baked over the build-time aux bounds and never
    regenerated, so any OBBT tightening of an aux column (e.g. a ratio aux ``r``)
    is thrown away. This report measures that discarded tightening **without
    touching the solve path** — it is a pure diagnostic for the #208 decision gate
    ("is the envelope-rebuild worth building?"). Soundness is not at stake: nothing
    here feeds back into the relaxation.

    Attributes:
        n_aux: Number of auxiliary (lifted) columns in the relaxation.
        n_aux_tightened: Aux columns whose lb or ub strictly tightened.
        mean_rel_reduction: Mean over *finite-width* aux columns of
            ``(old_width - new_width) / old_width`` in ``[0, 1]``.
        max_rel_reduction: Worst-case relative width reduction.
        aux_rel_reductions: Per-aux relative width reduction (finite-width only).
        n_lp_solves: OBBT LP solves spent on the aux columns.
        lp_time: Wall time of those LP solves.
    """

    n_aux: int
    n_aux_tightened: int
    mean_rel_reduction: float
    max_rel_reduction: float
    aux_rel_reductions: list[float]
    n_lp_solves: int
    lp_time: float


def measure_discarded_aux_tightening(
    model: Model,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    time_limit_per_lp: float = 0.2,
    incumbent_cutoff: Optional[float] = None,
    deadline: Optional[float] = None,
) -> Optional[AuxTighteningReport]:
    """Measure the OBBT tightening of the lifted aux columns that #208 discards.

    Builds the McCormick relaxation at the box ``[lb, ub]``, runs OBBT over the
    **auxiliary** columns (indices ``n_orig .. n_total``), and reports how much
    their bounds shrink. This is the cheap, no-risk decision-gate step the issue
    prescribes before investing in the envelope-rebuild (part 2): if many aux
    columns shrink a lot, the discarded tightening is worth cascading back.

    Returns ``None`` when the model has no relaxable nonlinearity / no aux columns
    / the box is not finite (nothing to measure), else an
    :class:`AuxTighteningReport`. Never raises into the caller (pure diagnostic).
    """
    lb = np.asarray(lb, dtype=np.float64).copy()
    ub = np.asarray(ub, dtype=np.float64).copy()
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        return None
    try:
        from discopt._relax.mccormick_lp import MccormickLPRelaxer, build_milp_relaxation
        from discopt._relax.uniform_relax import perspective_oa_suppressed

        # OBBT uses only the relaxer's model/terms/disc to cold-build the envelope
        # (it never calls ``solve_at_node``), so skip the incremental fast-path
        # structure build + its row-for-row validation (a wasted handful of cold
        # builds — they re-derive the relaxation only to validate it).
        relaxer = MccormickLPRelaxer(model, build_incremental=False, terms_deadline=deadline)
        if not relaxer.has_relaxable_nonlinearity:
            return None
        with perspective_oa_suppressed():  # #1662: the OBBT relaxation
            milp, _ = build_milp_relaxation(
                relaxer._model,
                relaxer._terms,
                relaxer._disc,
                bound_override=(lb, ub),
            )
        n_orig = relaxer._n_orig
        n_total = len(milp._bounds)
        if n_total <= n_orig:
            return None  # no auxiliary columns

        old = np.asarray(milp._bounds, dtype=np.float64)
        old_w = old[:, 1] - old[:, 0]
        aux_idxs = list(range(n_orig, n_total))

        res = run_obbt_on_relaxation(
            milp,
            n_orig,
            candidate_idxs=aux_idxs,
            time_limit_per_lp=time_limit_per_lp,
            incumbent_cutoff=incumbent_cutoff,
            deadline=deadline,
            full_result=True,
        )
        new_lb = np.asarray(res.tightened_lb, dtype=np.float64)
        new_ub = np.asarray(res.tightened_ub, dtype=np.float64)
        new_w = new_ub - new_lb

        rels: list[float] = []
        n_tight = 0
        for j in aux_idxs:
            ow = old_w[j]
            if not np.isfinite(ow) or ow <= 1e-12:
                continue
            r = float((ow - new_w[j]) / ow)
            r = max(0.0, min(1.0, r))  # clamp round-off
            rels.append(r)
            if r > 1e-6:
                n_tight += 1
        return AuxTighteningReport(
            n_aux=len(aux_idxs),
            n_aux_tightened=n_tight,
            mean_rel_reduction=float(np.mean(rels)) if rels else 0.0,
            max_rel_reduction=float(np.max(rels)) if rels else 0.0,
            aux_rel_reductions=rels,
            n_lp_solves=res.n_lp_solves,
            lp_time=res.total_lp_time,
        )
    except Exception:
        return None
