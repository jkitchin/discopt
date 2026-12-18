"""Nonconvex feasibility pump (#2441 item 3).

The pump of :cite:t:`DAmbrosio2010` for nonconvex MINLP alternates two projections
until they meet (their Algorithm 1):

* **(P1), the NLP projection.** ``xbar = argmin ||x_I - x^_I||_2`` over the
  continuous relaxation (every row and box of the model, integrality dropped), on
  the NLP backend (POUNCE). When it fails to reach distance 0 the paper solves
  (P1fix): ``x_I`` fixed at ``x^_I``, the original objective. That is
  :func:`~discopt._relax.primal_heuristics.subnlp`, run here on every MILP point.
* **(P2), the MILP projection.** ``x^ = argmin ||x_I - xbar_I||_1`` over a linear
  outer approximation with the integer columns integral, on the engine
  ``DISCOPT_LP_ENGINE`` names for a pure MILP (HiGHS under ``auto``, the Rust engine
  :func:`discopt.solvers.milp_simplex.solve_milp` otherwise; #2491,
  :func:`projection_engine_follows_switch`).

The pump stops at the first point (P1fix) verifies feasible, as the paper's does.
An integral NLP point is not trusted on its own (a local NLP projection can end
integral but infeasible, stopped at its iteration cap): its integers go through
(P1fix) like a MILP point's, and if that fails the assignment is cut and the pump
goes on.

Where this differs from the paper, and why:

* **The outer approximation of (P2)** is discopt's McCormick relaxation
  (:func:`~discopt._relax.milp_relaxation.build_milp_relaxation`, the one the
  spatial tree bounds with), which is valid for nonconvex rows too. The paper uses
  OA cuts of the rows it can certify convex only, so its (P2) ignores every
  nonconvex row; ours sees all of them, at the price of no OA refinement between
  iterations.
* **(P1) is one local solve.** The paper runs a multistart to raise the chance of
  reaching the global optimum of (P1). Here (P1fix) runs on every MILP point
  instead, which is what a zero-distance (P1) would have led to.
* **Cycling.** The paper keeps a tabu list of (P2) integer parts, enforced through
  CPLEX's incumbent callback, and adds a no-good cut when the root point is tabu.
  Here every MILP point is remembered: a repeat is a *cycle*, its binary part is
  excluded by a no-good cut, and the point is perturbed by the flip rule of
  :cite:t:`Fischetti2005` (general integers step by one). A projection that comes
  no closer to the integer set (a *stall*) is a restart too, and its assignment is
  cut, so between restarts the NLP point's distance to its MILP point strictly
  decreases. The per-iteration trace in :class:`PumpStats` records both.
* **The no-good cut covers the binary columns only**, as the paper's does, so
  cutting an assignment also excludes every general-integer completion of its
  binary pattern, including ones never tried. The pump can therefore miss a
  feasible point that differs from a cut one only in its general integers. A
  model with no binaries gets no cuts; it relies on the perturbation.
* **Termination** also has an iteration cap (:data:`MAX_ITERATIONS`) and each MILP
  projection a node cap (:data:`MILP_PROJECTION_MAX_NODES`), so the pump's work is
  bounded by counts, not the clock, and is the same on any machine under
  ``deterministic=True`` (the wall clock only ends it early).

How it differs from the two pumps discopt already has:

* :func:`~discopt._relax.lp_feasibility_pump.lp_feasibility_pump` (#2436) is the
  MIP pump of :cite:t:`Fischetti2005` on the same relaxation: it rounds, projects
  onto the *LP* (no integrality) and never solves an NLP projection.
* :func:`~discopt._relax.primal_heuristics.round_and_fix` (named
  ``feasibility_pump`` until this item) rounds and perturbs at random, with no
  projection at all.

Soundness: nothing here is trusted. The relaxation only steers; every point leaves
as a candidate the caller verifies against the original model.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import scipy.sparse as sp

from discopt._heuristic_ledger import attributed
from discopt.modeling.core import Model

logger = logging.getLogger(__name__)

#: Pump iterations (MILP + NLP projection pairs) before the pump gives up, so it
#: ends under ``deterministic=True`` and does the same work on any machine.
#: D'Ambrosio et al. report their pump stopping within tens of iterations.
MAX_ITERATIONS = 50
#: Branch-and-bound node cap and relative gap of one MILP projection. A projection
#: needs a nearby integer point, not a proven nearest one, and the cap is a
#: deterministic work bound (the wall clock only stops it at the caller's
#: deadline). Measured on the 123-instance item-3 panel set with the engine's
#: defaults (1e6 nodes, gap 1e-4): projections took a median of 2 nodes, 282 at
#: the 90th percentile and 1480 at most, and 81 of 373 were cut off by the wall.
MILP_PROJECTION_MAX_NODES = 500
MILP_PROJECTION_GAP = 0.05
#: An NLP point within this of an integer on every integer column has met the
#: integer set (``validation.feasibility.INT_TOL``).
_INT_TOL = 1e-5


def projection_engine_follows_switch() -> bool:
    """``DISCOPT_NCPUMP_PROJECTION_ENGINE`` (#2491), read at call time. Default ON:
    the MILP projection runs on the engine ``DISCOPT_LP_ENGINE`` names for a pure
    MILP (:func:`discopt.solver._lp_milp_backend`: ``DISCOPT_LP_MILP_BACKEND`` when
    set, else HiGHS under ``auto`` when ``highspy`` imports, else the in-house Rust
    engine), as every other pure MILP does. ``=0`` keeps the projection on the Rust
    engine, the route before #2491.

    Why: the projection is a feasibility MILP over the McCormick relaxation, and on
    the in-house engine it often returns no point inside its node cap, which ends the
    pump. Measured alone, 10 s from the box midpoint, on #2491's instances: the pump
    found a verified point on tls7, all five ``p_ball_*_h`` and deb9 with HiGHS
    projections, against carton9, tls7 and the two ``crudeoil_lee*_08`` with Rust
    ones; seven of the Rust failures stopped at "MILP projection: no point".
    """
    return os.environ.get("DISCOPT_NCPUMP_PROJECTION_ENGINE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def lean_relaxation_enabled() -> bool:
    """``DISCOPT_NCPUMP_LEAN_RELAXATION`` (#2491), read at call time. Default ON:
    the pump builds its McCormick relaxation with ``skip_convex_lift=True``, so no
    multivariate curvature certificate (interval Hessians over a sub-box partition)
    is proved for it; ``=0`` builds the full relaxation the tree bounds with.

    The relaxation only steers the pump: every point it yields is a sub-NLP solution
    of the original model, verified by the caller. Skipping the lift leaves a valid,
    possibly weaker outer approximation, so it still contains every feasible point.
    Measured alone, 7 s from the box midpoint, HiGHS projections: the build took
    3.99 -> 0.36 s on p_ball_30b_5p_2d_h and 2.51 -> 0.25 s on p_ball_10b_7p_3d_h,
    with the same points found in the same number of iterations there and on tls7;
    inside the 30 s solve's heuristics-first phase the full build of
    p_ball_30b_5p_2d_h took 7.0 s, the pump's whole share, and the pump declined.
    """
    return os.environ.get("DISCOPT_NCPUMP_LEAN_RELAXATION", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


#: #2614: the largest finite magnitude (bound, right-hand side or coefficient) a MILP
#: projection may carry and still go to HiGHS; a larger one goes to the Rust engine.
#:
#: **Why.** highspy 1.16.0 and 1.16.1 segfault, ending the whole process, on
#: projections of hull lowerings whose eps-perspective rows (a non-polynomial row
#: keeps ``v / ((1 - eps) y + eps)``, ``eps = 1e-8``) put bounds and right-hand sides
#: near ``1e16`` and coefficients near ``1e14`` into the McCormick relaxation.
#: Measured on the ``test_1858_disjunct_rhs`` battery under ``gdp_method="hull"``:
#: 10 of seeds 0-119 crashed in ``solve_milp_point``; the captured MILPs (largest
#: bound 2e16 to 6e16) crash standalone HiGHS 1.16.x under its default options and
#: are ``Infeasible`` under 1.15.1 and 1.14.0, and a 14 x 14 reduction crashes too.
#: The same seeds with Rust projections return the big-M optimum. HiGHS's own
#: assessment of such a model is "badly scaled ... may compromise the ... reliability
#: of solvers in HiGHS". The projection reads only the point, which the pump
#: verifies, so the engine choice cannot affect a certificate. ``1e12`` leaves every
#: projection with ordinary magnitudes on HiGHS (``ub / eps`` alone is ``>= 1e8``,
#: and the crashing ones are past ``1e15``).
HIGHS_PROJECTION_SCALE_LIMIT = 1e12


def _projection_scale(A: Any, b: np.ndarray, bounds: list) -> float:
    """The largest finite ``|value|`` among ``A``'s entries, ``b`` and ``bounds``."""
    vals = [0.0]
    data = np.abs(np.asarray(A.data, dtype=np.float64)) if A.nnz else np.zeros(0)
    if data.size:
        vals.append(float(np.max(data)))
    bb = np.abs(np.asarray(b, dtype=np.float64))
    bb = bb[np.isfinite(bb)]
    if bb.size:
        vals.append(float(np.max(bb)))
    for lo, hi in bounds:
        for v in (lo, hi):
            if v is not None and math.isfinite(float(v)):
                vals.append(abs(float(v)))
    return max(vals)


def _rust_projection_milp() -> Callable[..., Any]:
    from discopt.solvers.milp_simplex import solve_milp as rust_milp

    return rust_milp


def _projection_milp_solvers() -> tuple[tuple[str, Callable[..., Any]], ...]:
    """The ``solve_milp`` engines a projection tries, in order (#2491).

    With :func:`projection_engine_follows_switch` and the seam naming HiGHS, HiGHS
    first and, under ``DISCOPT_LP_ENGINE=auto`` with no ``DISCOPT_LP_MILP_BACKEND``
    set, the Rust engine when HiGHS answers ``error`` (the switch's own fallback
    rule, :func:`discopt.solver._lp_engine_falls_back`). Otherwise Rust only.
    """
    from discopt.solvers.milp_simplex import solve_milp as rust_milp

    if projection_engine_follows_switch():
        from discopt.solver import _lp_engine_falls_back, _lp_milp_backend

        if _lp_milp_backend() == "highs":
            # The point-only entry: the projection never uses a bound, so the #1634
            # presolve-free cross-solve is not run (it also crashed highspy, #2491).
            from discopt.solvers.milp_highs import solve_milp_point as highs_milp

            if _lp_engine_falls_back("DISCOPT_LP_MILP_BACKEND"):
                return (("highs", highs_milp), ("rust", rust_milp))
            return (("highs", highs_milp),)
    return (("rust", rust_milp),)


@dataclass
class PumpStats:
    """What one pump run did; ``trace`` holds one row per iteration."""

    built: bool = False
    iterations: int = 0
    milp_solves: int = 0
    nlp_projections: int = 0
    subnlps: int = 0
    no_good_cuts: int = 0
    cycles: int = 0
    perturbations: int = 0
    #: Integral NLP points whose fix-and-solve failed (each is then excluded and
    #: the pump restarts instead of stopping).
    converged_infeasible: int = 0
    #: Iterations that began a new segment (a cycle, a stall or a failed NLP
    #: projection); between two, the NLP point's distance to the MILP point strictly
    #: decreases.
    restarts: int = 0
    yielded: int = 0
    stop: str = ""
    #: Branch-and-bound nodes and status of each MILP projection, in order.
    milp_nodes: list[int] = field(default_factory=list)
    milp_status: list[str] = field(default_factory=list)
    #: The engine that answered each MILP projection (``"highs"`` or ``"rust"``), and
    #: how many projections moved to the next engine after an ``error`` (#2491).
    milp_engines: list[str] = field(default_factory=list)
    engine_fallbacks: int = 0
    #: Projections kept off HiGHS because their scale is past
    #: :data:`HIGHS_PROJECTION_SCALE_LIMIT` (#2614).
    highs_screened: int = 0
    #: Per iteration: ``(L1 distance of the MILP point to the previous NLP point on
    #: the integer columns, L2 distance of the new NLP point to the MILP point, event)``
    #: where ``event`` is ``""``, ``"cycle"``, ``"stall"`` or ``"no projection"``; a
    #: non-empty event starts a new segment.
    trace: list[tuple[float, float, str]] = field(default_factory=list)
    #: The integer part of every MILP projection, as returned (before any
    #: perturbation), and each assignment a no-good cut excluded, with the number
    #: of MILP projections made before the cut: the instruments of the cycling
    #: invariants.
    assignments: list[tuple[float, ...]] = field(default_factory=list)
    excluded: list[tuple[int, tuple[float, ...]]] = field(default_factory=list)
    #: The integer part of each perturbed point, one per cycle. A later MILP point
    #: equal to one of these is also a cycle: the pump has visited it.
    perturbed: list[tuple[float, ...]] = field(default_factory=list)


class _DistanceEvaluator:
    """``evaluator``'s rows and box with the objective ``1/2 ||x_I - t||^2``.

    Every row, Jacobian and constraint-Hessian call is the wrapped evaluator's; only
    the objective, its gradient and its (diagonal) Hessian are replaced. The
    Lagrangian Hessian's structure is the wrapped one plus any diagonal entry of an
    integer column it lacks.
    """

    def __init__(self, evaluator, idx: np.ndarray, target: np.ndarray):
        self._ev = evaluator
        self._idx = np.asarray(idx, dtype=np.int64)
        self._t = np.asarray(target, dtype=np.float64)
        rows, cols = evaluator.hessian_structure()
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        diag_at = {int(r): k for k, (r, c) in enumerate(zip(rows, cols)) if r == c}
        extra = [int(j) for j in self._idx if int(j) not in diag_at]
        self._n_base = rows.shape[0]
        self._rows = np.concatenate([rows, np.asarray(extra, dtype=np.int64)])
        self._cols = np.concatenate([cols, np.asarray(extra, dtype=np.int64)])
        pos = dict(diag_at)
        for k, j in enumerate(extra):
            pos[j] = self._n_base + k
        self._diag_pos = np.asarray([pos[int(j)] for j in self._idx], dtype=np.int64)

    def set_target(self, target: np.ndarray) -> None:
        self._t = np.asarray(target, dtype=np.float64)

    def __getattr__(self, name: str) -> Any:
        # Rows, Jacobians, bounds, counts and timing are the wrapped evaluator's.
        return getattr(self._ev, name)

    def evaluate_objective(self, x: np.ndarray) -> float:
        d = np.asarray(x, dtype=np.float64)[self._idx] - self._t
        return 0.5 * float(d @ d)

    def evaluate_gradient(self, x: np.ndarray) -> np.ndarray:
        g = np.zeros(self._ev.n_variables, dtype=np.float64)
        g[self._idx] = np.asarray(x, dtype=np.float64)[self._idx] - self._t
        return g

    def hessian_structure(self) -> tuple[np.ndarray, np.ndarray]:
        return self._rows, self._cols

    def evaluate_hessian_values(
        self, x: np.ndarray, obj_factor: float, lambda_: np.ndarray
    ) -> np.ndarray:
        base = np.asarray(self._ev.evaluate_hessian_values(x, 0.0, lambda_), dtype=np.float64)
        out = np.zeros(self._rows.shape[0], dtype=np.float64)
        out[: self._n_base] = base
        np.add.at(out, self._diag_pos, float(obj_factor))
        return out

    def evaluate_lagrangian_hessian(
        self, x: np.ndarray, obj_factor: float, lambda_: np.ndarray
    ) -> np.ndarray:
        full = np.asarray(
            self._ev.evaluate_lagrangian_hessian(x, 0.0, lambda_), dtype=np.float64
        ).copy()
        full[self._idx, self._idx] += float(obj_factor)
        return full

    def evaluate_hessian(self, x: np.ndarray) -> np.ndarray:
        n = self._ev.n_variables
        h = np.zeros((n, n), dtype=np.float64)
        h[self._idx, self._idx] = 1.0
        return h


def _l1_objective(
    n_cols: int,
    idx: np.ndarray,
    target: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, list[int], list[float]]:
    """``sum_j |x_j - target_j|`` over the integer columns as a linear objective.

    A column whose box is ``{lo, lo + 1}`` (a binary, after shifting) needs no
    auxiliary: on its two values ``|x - a| = a - lo + (1 - 2 (a - lo)) (x - lo)``,
    linear in ``x``. Any other integer column gets an auxiliary ``d_j >= |x_j - a_j|``
    (two rows, appended by the caller); the returned ``aux`` lists those columns.
    """
    c = np.zeros(n_cols, dtype=np.float64)
    aux: list[int] = []
    aux_t: list[float] = []
    for k, j in enumerate(idx):
        a = float(target[k])
        if hi[k] - lo[k] <= 1.0 + 1e-9:
            c[j] = 1.0 - 2.0 * (a - lo[k])
        else:
            aux.append(int(j))
            aux_t.append(a)
    return c, aux, aux_t


def nonconvex_pump(
    model: Model,
    deadline: float,
    *,
    evaluator=None,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    x_start: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    max_iterations: int = MAX_ITERATIONS,
    seed: int = 0,
    stats: Optional[PumpStats] = None,
) -> Iterator[np.ndarray]:
    """Yield candidate points (flat, ``model``'s columns), all unverified.

    ``x_start`` is the first NLP point (default: one NLP relaxation solve). ``lb`` /
    ``ub`` is the box to relax over (default the evaluator's). Stops after
    ``max_iterations`` pump iterations, at ``deadline``, when the relaxation cannot
    be built or a MILP projection finds no point (every binary assignment cut off),
    or at the first point fix-and-solve verifies feasible (that point is yielded).
    An integral NLP point is fixed and solved like a MILP point; if that fails it
    is cut off and the pump continues.
    """
    from discopt._relax import primal_heuristics as ph
    from discopt._relax.canonical_expr import RelaxationBuildAborted
    from discopt._relax.discretization import DiscretizationState
    from discopt._relax.milp_relaxation import build_milp_relaxation
    from discopt._relax.term_classifier import classify_nonlinear_terms
    from discopt.solvers import SolveStatus
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds
    from discopt.validation.feasibility import model_integer_mask

    st = stats if stats is not None else PumpStats()
    ev = evaluator if evaluator is not None else ph.cached_evaluator(model)
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    e_lb, e_ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    lb = e_lb if lb is None else np.maximum(np.asarray(lb, dtype=np.float64), e_lb)
    ub = e_ub if ub is None else np.minimum(np.asarray(ub, dtype=np.float64), e_ub)
    n = lb.shape[0]
    is_int = np.asarray(model_integer_mask(model), dtype=bool)[:n]
    idx = np.flatnonzero(is_int & (ub - lb > 0.5))
    if idx.size == 0:
        st.stop = "no free integer column"
        return
    # #2469: the McCormick relaxation reads every constraint's algebraic body, and
    # an SOS, logical, indicator or disjunctive constraint has none (it raised
    # ``AttributeError`` on waters/watersbp). Decline with the reason, before the
    # build, rather than project onto a relaxation that drops those constraints.
    from discopt.modeling.core import Constraint as _Constraint

    _other = sorted(
        {type(c).__name__ for c in model._constraints if not isinstance(c, _Constraint)}
    )
    if _other:
        st.stop = f"non-algebraic constraints ({', '.join(_other)}) are not supported"
        return
    lo_i = np.ceil(lb[idx] - 1e-9)
    hi_i = np.floor(ub[idx] + 1e-9)
    binary = hi_i - lo_i <= 1.0 + 1e-9

    def left() -> float:
        return deadline - time.perf_counter()

    def cap() -> Optional[float]:
        # ``None`` when there is no deadline: the iteration cap bounds the work.
        t = left()
        return max(1e-3, t) if math.isfinite(t) else None

    def nlp_opts() -> dict:
        opts: dict[str, Any] = {"print_level": 0, "max_iter": 500}
        if nlp_options:
            opts.update(nlp_options)
        c = cap()
        if c is not None:
            opts["max_wall_time"] = min(c, float(opts.get("max_wall_time", math.inf)))
        return opts

    try:
        relax, _varmap = build_milp_relaxation(
            model,
            classify_nonlinear_terms(model),
            DiscretizationState(),
            bound_override=(lb, ub),
            skip_convex_lift=lean_relaxation_enabled(),
            build_deadline=deadline,
            abort_deadline=deadline,
        )
    except RelaxationBuildAborted:
        st.stop = "relaxation build aborted"
        return
    milp_solvers = _projection_milp_solvers()
    A0 = relax._A_ub
    A0 = sp.csr_matrix(A0) if A0 is not None else sp.csr_matrix((0, len(relax._bounds)))
    b0 = np.asarray(relax._b_ub, dtype=np.float64) if relax._b_ub is not None else np.zeros(0)
    bounds0 = list(relax._bounds)
    n_cols = len(bounds0)
    if n_cols < n:
        st.stop = f"relaxation has {n_cols} columns for {n} variables"
        return
    st.built = True
    integrality0 = np.zeros(n_cols, dtype=np.int64)
    integrality0[idx] = 1

    # The first NLP point: the caller's, or the NLP relaxation's optimum.
    if x_start is not None:
        xbar = np.clip(np.asarray(x_start, dtype=np.float64)[:n], lb, ub)
    else:
        lb_c, ub_c = np.clip(lb, -1e4, 1e4), np.clip(ub, -1e4, 1e4)
        r = backend(ev, 0.5 * (lb_c + ub_c), options=nlp_opts())
        xr = getattr(r, "x", None)
        if xr is None:
            st.stop = "NLP relaxation returned no point"
            return
        xbar = np.clip(np.asarray(xr, dtype=np.float64)[:n], lb, ub)

    dist_ev = _DistanceEvaluator(ev, idx, np.zeros(idx.size))
    cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(ev))
    cbounds = list(zip(cl.tolist(), cu.tolist()))
    cut_rows: list[np.ndarray] = []  # no-good cuts on the binary columns, dense in idx
    cut_rhs: list[float] = []
    seen: set[bytes] = set()
    failed: set[bytes] = set()  # integer assignments whose fix-and-solve failed
    rng = np.random.default_rng(seed)
    prev = math.inf  # distance of the last NLP point to its MILP point

    cut_keys: set[bytes] = set()  # binary patterns already cut

    def add_no_good(v_full: np.ndarray) -> None:
        # sum_{x^_j = lo_j} (x_j - lo_j) + sum_{x^_j = hi_j} (hi_j - x_j) >= 1 over
        # the binary columns, written as a <= row on the integer columns. A
        # pattern already cut is not cut again (an integral NLP point can return
        # to an assignment that failed before).
        if not binary.any():
            return
        v = v_full[idx]
        at_hi = binary & (v >= hi_i - 0.5)
        key = at_hi[binary].tobytes()
        if key in cut_keys:
            return
        cut_keys.add(key)
        at_lo = binary & ~at_hi
        row = np.zeros(idx.size)
        row[at_lo] = -1.0
        row[at_hi] = 1.0
        st.excluded.append((len(st.assignments), tuple(float(u) for u in v)))
        cut_rows.append(row)
        cut_rhs.append(-1.0 - float(np.sum(lo_i[at_lo])) + float(np.sum(hi_i[at_hi])))
        st.no_good_cuts += 1

    def perturb(v_full: np.ndarray, ref: np.ndarray) -> np.ndarray:
        out = v_full.copy()
        b = np.flatnonzero(binary)
        if b.size:
            # Fischetti et al.'s flip of the T binaries farthest from the NLP
            # point, T uniform in [T0/2, 3 T0/2] with T0 = 10.
            t = min(int(b.size), max(1, int(rng.integers(5, 16))))
            far = b[np.argsort(-np.abs(ref[idx[b]] - v_full[idx[b]]), kind="stable")[:t]]
            out[idx[far]] = lo_i[far] + hi_i[far] - v_full[idx[far]]
        g = np.flatnonzero(~binary)
        if g.size:
            step = rng.choice([-1.0, 1.0], size=g.size)
            out[idx[g]] = np.clip(v_full[idx[g]] + step, lo_i[g], hi_i[g])
        return out

    for it in range(max_iterations):
        if left() <= 0.0:
            st.stop = "deadline"
            return
        st.iterations = it + 1
        frac = np.abs(xbar[idx] - np.round(xbar[idx]))
        if float(frac.max(initial=0.0)) <= _INT_TOL:
            # The NLP point is integral: the projections have met. A local NLP
            # projection can end integral but infeasible (stopped at its iteration
            # cap), so the point is not trusted: its integers go through
            # fix-and-solve like a MILP point's. If that fails (or already failed
            # for this assignment), the point is excluded and the pump goes on.
            pt = xbar.copy()
            pt[idx] = np.clip(np.round(pt[idx]), lo_i, hi_i)
            key = pt[idx].tobytes()
            if key not in failed:
                st.subnlps += 1
                cand = ph.subnlp(
                    model,
                    pt,
                    evaluator=ev,
                    backend=backend,
                    nlp_options=nlp_options,
                    time_budget=cap(),
                    bound_refutation=True,
                )
                if cand is not None and cand[0] is not None:
                    st.yielded += 1
                    st.stop = "converged"
                    yield np.asarray(cand[0], dtype=np.float64)
                    return
                failed.add(key)
            add_no_good(pt)
            prev = math.inf
            st.restarts += 1
            st.converged_infeasible += 1

        # MILP projection: min L1 distance to xbar on the integer columns.
        target = xbar[idx]
        c, aux, aux_t = _l1_objective(n_cols, idx, target, lo_i, hi_i)
        n_aux = len(aux)
        rows = [A0]
        rhs = [b0]
        if n_aux:
            # d_k >= x_j - a_k and d_k >= a_k - x_j, with d_k in new columns.
            A0e = sp.hstack([A0, sp.csr_matrix((A0.shape[0], n_aux))]).tocsr()
            rows = [A0e]
            r_i, c_i, v_i = [], [], []
            for k, (j, a) in enumerate(zip(aux, aux_t)):
                r_i += [2 * k, 2 * k, 2 * k + 1, 2 * k + 1]
                c_i += [j, n_cols + k, j, n_cols + k]
                v_i += [1.0, -1.0, -1.0, -1.0]
                rhs.append(np.array([a, -a]))
            rows.append(sp.csr_matrix((v_i, (r_i, c_i)), shape=(2 * n_aux, n_cols + n_aux)))
            c = np.concatenate([c, np.ones(n_aux)])
        if cut_rows:
            C = np.zeros((len(cut_rows), n_cols + n_aux))
            for k, row in enumerate(cut_rows):
                C[k, idx] = row
            rows.append(sp.csr_matrix(C))
            rhs.append(np.asarray(cut_rhs, dtype=np.float64))
        A = sp.vstack(rows).tocsr()
        b = np.concatenate(rhs)
        bounds = bounds0 + [(0.0, float("inf"))] * n_aux
        integrality = np.concatenate([integrality0, np.zeros(n_aux, dtype=np.int64)])
        st.milp_solves += 1
        engines = milp_solvers
        scale = _projection_scale(A, b, bounds) if engines[0][0] == "highs" else 0.0
        if scale > HIGHS_PROJECTION_SCALE_LIMIT:
            # #2614: HiGHS 1.16 segfaults on such projections; see the constant.
            engines = tuple(e for e in milp_solvers if e[0] != "highs") or (
                ("rust", _rust_projection_milp()),
            )
            st.highs_screened += 1
        for k, (engine, solve_milp) in enumerate(engines):
            if k > 0:
                st.engine_fallbacks += 1
            res = solve_milp(
                c,
                A_ub=A,
                b_ub=b,
                bounds=bounds,
                integrality=integrality,
                time_limit=cap(),
                gap_tolerance=MILP_PROJECTION_GAP,
                max_nodes=MILP_PROJECTION_MAX_NODES,
            )
            # Only an ``error`` moves to the next engine: a node or time limit has
            # spent the projection's budget, and a verdict is the engine's answer.
            if getattr(res, "status", None) != SolveStatus.ERROR or left() <= 0.0:
                break
        st.milp_engines.append(engine)
        st.milp_nodes.append(int(getattr(res, "node_count", 0) or 0))
        st.milp_status.append(str(getattr(res, "status", "")))
        xm = getattr(res, "x", None)
        if xm is None:
            st.stop = f"MILP projection: no point ({getattr(res, 'status', '')})"
            return
        xhat = np.clip(np.asarray(xm, dtype=np.float64)[:n], lb, ub)
        xhat[idx] = np.clip(np.round(xhat[idx]), lo_i, hi_i)
        d1 = float(np.sum(np.abs(xhat[idx] - xbar[idx])))

        # Cycle: the MILP projection returned an assignment it returned before.
        # Exclude it with a no-good cut on its binary part (D'Ambrosio et al.) and
        # perturb (Fischetti et al.): flip the binaries farthest from the NLP point
        # and step general integers by one.
        event = ""
        st.assignments.append(tuple(float(v) for v in xhat[idx]))
        if xhat[idx].tobytes() in seen:
            event = "cycle"
            st.cycles += 1
            add_no_good(xhat)
            xhat = perturb(xhat, xbar)
            st.perturbations += 1
            st.perturbed.append(tuple(float(v) for v in xhat[idx]))
        seen.add(xhat[idx].tobytes())

        # Fix and solve: the MILP point's integers, continuous columns by sub-NLP.
        if left() <= 0.0:
            st.stop = "deadline"
            return
        cand = None
        if xhat[idx].tobytes() not in failed:
            st.subnlps += 1
            cand = ph.subnlp(
                model,
                xhat,
                evaluator=ev,
                backend=backend,
                nlp_options=nlp_options,
                time_budget=cap(),
                bound_refutation=True,
            )
        if cand is not None and cand[0] is not None:
            # ``subnlp`` returns only points it verified feasible: the pump has
            # found what it looks for, and stops as D'Ambrosio et al.'s does.
            st.yielded += 1
            st.stop = "found"
            yield np.asarray(cand[0], dtype=np.float64)
            return
        failed.add(xhat[idx].tobytes())

        # NLP projection: min 1/2 ||x_I - x^_I||^2 over the model's rows.
        if left() <= 0.0:
            st.stop = "deadline"
            return
        dist_ev.set_target(xhat[idx])
        st.nlp_projections += 1
        r = backend(dist_ev, xhat, constraint_bounds=cbounds, options=nlp_opts())
        xp = getattr(r, "x", None)
        if xp is None or not np.all(np.isfinite(xp)):
            # No projection: restart from the MILP point itself, which is then
            # excluded so the next MILP projection moves (after a cycle it was
            # excluded already, and ``xhat`` is the perturbed point).
            xbar = xhat.copy()
            if not event:
                add_no_good(xhat)
            st.restarts += 1
            st.trace.append((d1, float("nan"), event or "no projection"))
            prev = math.inf
            continue
        xbar = np.clip(np.asarray(xp, dtype=np.float64)[:n], lb, ub)
        d2 = float(np.linalg.norm(xbar[idx] - xhat[idx]))
        if not event and d2 >= prev - 1e-9 * max(1.0, prev):
            # Stall: the NLP point came no closer to the integer set. Restart:
            # exclude this assignment so the next projection must move.
            event = "stall"
            add_no_good(xhat)
        if event:
            st.restarts += 1
        st.trace.append((d1, d2, event))
        prev = d2
    st.stop = "iteration limit"


@attributed("nonconvex_pump", declined=list)
def nonconvex_pump_candidates(
    evaluator,
    x: np.ndarray,
    *,
    model: Model,
    lift=None,
    backend=None,
    time_budget: Optional[float] = None,
    deadline: Optional[float] = None,
    nlp_options: Optional[dict] = None,
) -> list[np.ndarray]:
    """In-solve pump (#2441 item 3): candidate points, unverified.

    ``x`` is the first NLP point (the relaxation solution); ``evaluator`` and
    ``model`` are the source model's. ``lift=(lift_evaluator, lift_x)`` is for a
    solve on a factorable lift whose first ``len(x)`` columns are the source model:
    each candidate's aux columns are recomputed from their defining rows, and a
    candidate whose completion fails is dropped (as in
    :func:`~discopt._relax.undercover.undercover_candidates`). Inside a solve it
    runs only when the ``nonconvex_pump`` heuristic is on (the default since its §5
    panel; ``off`` opts out); the caller verifies.

    It stops at ``deadline`` (the solve's) or after ``time_budget`` seconds,
    whichever is first. Under ``deterministic=True`` the solver's slice
    (``_role2_budget``) is the time left in the root's budget, not ``None``, so the
    clock can still end the pump early; what makes its work machine-independent is
    that :data:`MAX_ITERATIONS` and :data:`MILP_PROJECTION_MAX_NODES` bound it by
    counts.
    """
    from discopt._relax.primal_heuristics import complete_dependent_columns

    stop = math.inf if deadline is None else float(deadline)
    if time_budget is not None:
        stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))
    cands = list(
        nonconvex_pump(
            model,
            stop,
            evaluator=evaluator,
            backend=backend,
            nlp_options=nlp_options,
            x_start=x,
        )
    )
    if lift is None:
        return cands
    lift_ev, lift_x = lift
    lifted = []
    for cand in cands:
        full = np.asarray(lift_x, dtype=np.float64)[: lift_ev.n_variables].copy()
        n = cand.shape[0]
        full[:n] = cand
        pt = complete_dependent_columns(lift_ev, full, np.arange(full.shape[0]) >= n)
        if pt is not None:
            lifted.append(pt)
    return lifted
