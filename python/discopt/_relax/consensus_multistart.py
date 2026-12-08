"""Constraint-consensus multistart (#2441 item 6): SCIP's ``heur_multistart.c``.

Derived from SCIP 10.0.2 ``src/scip/heur_multistart.c`` (Copyright 2002-2026 Zuse
Institute Berlin, Apache License 2.0; see ``THIRD_PARTY_NOTICES.md``). This is an
independent Python port of its four steps, not a translation of its data
structures: SCIP's NLP rows are the rows of discopt's NLP evaluator, its
expression gradients are the evaluator's sparse Jacobian, and its sub-NLP
heuristic is :func:`discopt._relax.primal_heuristics.subnlp`.

The heuristic, as SCIP runs it with its default parameters:

1. **Sample** ``nrndpoints`` (100) points uniformly in the box. A column with an
   infinite bound is sampled in ``[lb, lb + maxboundsize]``, ``[ub - maxboundsize,
   ub]`` or ``[-maxboundsize/2, maxboundsize/2]`` (``maxboundsize`` 2e4); a fixed
   column takes its value; an integer column is rounded. With an incumbent of
   (minimisation-sense) objective ``f*``, a point is kept only when its objective is
   at most ``0.95 f*``; up to ``3 nrndpoints`` draws are made.
2. **Improve** each point with the constraint consensus method of
   Chinneck (2004). Every violated row ``g_i`` proposes the
   Newton step onto its own linearisation,
   ``d_i = -v_i / ||grad g_i||^2 * grad g_i`` (``v_i`` the signed violation), and the
   point moves by the sum of the proposals divided by the number of violated rows,
   then is clipped to the box. At most ``maxiter`` (300) steps; every ``minimpriter``
   (10) steps the point is abandoned when its smallest row feasibility
   ``minfeas`` has not improved by the relative factor ``minimprfac`` (0.05), or is
   at most ``-1e4``. A vanishing gradient ends the point. The work over all points
   is capped by ``gradlimit`` (5e6) in SCIP's gradient-cost units: each violated
   row's gradient costs ``1 x`` its linear columns ``+ 3 x`` its expression's nodes.
3. **Filter and cluster.** Points are sorted by ``minfeas``, best first. Unless all
   are feasible, the list is cut at the first infeasible point whose ``minfeas`` is
   at most ``1.05`` times the shifted geometric mean of all ``minfeas`` (shift
   ``1 - min``) or at most ``-1e4``. The survivors are clustered greedily: the first
   unassigned point opens a cluster that takes every later unassigned point within
   relative distance ``maxreldist`` (0.15; the mean over columns of
   ``|x_j - y_j| / max(1, ub_j - lb_j)``, infinite bounds replaced as in step 1), at
   most ``maxncluster`` (3) clusters. Smith, Chinneck and Aitken (2013) motivate
   the clusters: points that the consensus concentrates near one feasible region
   share a start.
4. **Sub-NLP per cluster.** Each cluster's mean, integers rounded to the nearest
   value in their box, starts a sub-NLP (integers fixed); the sub-NLP decides
   feasibility.

SCIP runs it once, at the root (``HEUR_FREQ 0``, ``HEUR_TIMING AFTERNODE``), and with
``onlynlps = TRUE`` only on problems without integer variables.

Where this differs from SCIP, and why:

* **The random numbers** come from numpy's generator seeded with SCIP's 131, so the
  points are not SCIP's points.
* **The objective** is a function here, not a row: SCIP moves a nonlinear objective
  into an epigraph row over an auxiliary column, which is then sampled and pushed by
  the consensus like any other. Here the objective filter of step 1 evaluates
  ``f`` directly and the consensus sees the constraint rows only.
* **Gradients** come from one sparse Jacobian evaluation per step instead of one
  expression-gradient evaluation per violated row. The step is the same; the
  gradient-cost budget is still charged per violated row as SCIP charges it, with
  the expression-node count read from the constraint body (shared between the rows
  of an array-valued constraint).
* **Rounding** of the cluster mean is nearest-integer rounding (SCIP's fallback
  when its lock-based ``SCIProundSol`` fails); it only matters with
  ``only_nlps=False``.
* **A wall-clock deadline** bounds the whole call on top of SCIP's work limits.

Soundness: nothing here is trusted. The consensus only moves start points; every
point leaves as a candidate the caller verifies against the original model.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from discopt._heuristic_ledger import attributed
from discopt.modeling.core import Model

#: SCIP's defaults (``heur_multistart.c``).
RANDSEED = 131
N_RND_POINTS = 100
MAX_BOUND_SIZE = 2e4
MAX_ITER = 300
MIN_IMPR_FAC = 0.05
MIN_IMPR_ITER = 10
MAX_REL_DIST = 0.15
GRAD_LIMIT = 5e6
MAX_N_CLUSTER = 3
ONLY_NLPS = True
#: ``MINFEAS``: a point at or below it is abandoned (and filtered out).
MIN_FEAS = -1e4
#: ``MINIMPRFAC``: sampled points must beat ``0.95 *`` the incumbent's objective.
OBJ_IMPR_FAC = 0.95
GRADCOSTFAC_LINEAR = 1.0
GRADCOSTFAC_NONLINEAR = 3.0

_INFINITY = 1e20  # SCIP's infinity; also discopt's bound sentinel
_FEASTOL = 1e-6  # SCIP's feastol
_EPS = 1e-9  # SCIP's epsilon
_HUGE = 1e15  # SCIP's hugeval


@dataclass
class MultistartStats:
    """What one call did."""

    sampled: int = 0
    draws: int = 0
    #: Points the consensus was run on (the gradient budget may stop it early).
    improved: int = 0
    consensus_steps: int = 0
    grad_cost: float = 0.0
    #: Points with ``minfeas >= -feastol`` after the consensus.
    feasible_after_consensus: int = 0
    useful: int = 0
    clusters: int = 0
    cluster_sizes: list = field(default_factory=list)
    nlp_solves: int = 0
    yielded: int = 0
    stop: str = ""
    #: ``minfeas`` of each improved point before and after the consensus.
    minfeas_before: list = field(default_factory=list)
    minfeas_after: list = field(default_factory=list)


def _is_inf(v: float) -> bool:
    return abs(v) >= _INFINITY


def sample_points(
    lb: np.ndarray,
    ub: np.ndarray,
    is_int: np.ndarray,
    n_points: int,
    rng: np.random.Generator,
    *,
    max_bound_size: float = MAX_BOUND_SIZE,
    objective: Optional[Callable[[np.ndarray], float]] = None,
    best_obj: float = math.inf,
    stats: Optional[MultistartStats] = None,
) -> list[np.ndarray]:
    """SCIP's ``sampleRandomPoints``: at most ``n_points`` points in at most
    ``3 n_points`` draws, keeping those whose objective is at most ``best_obj``."""
    lo = np.minimum(lb, ub)
    hi = np.maximum(lb, ub)
    n = lo.shape[0]
    points: list[np.ndarray] = []
    draws = 0
    while draws < 3 * n_points and len(points) < n_points:
        draws += 1
        x = np.empty(n, dtype=np.float64)
        for j in range(n):
            a, b = float(lo[j]), float(hi[j])
            if not _is_inf(a) and not _is_inf(b) and _feas_eq(a, b):
                v = 0.5 * (a + b)
            elif not _is_inf(a) and not _is_inf(b):
                v = rng.uniform(a, b)
            elif not _is_inf(a):
                v = a + rng.uniform(0.0, max_bound_size)
            elif not _is_inf(b):
                v = b - rng.uniform(0.0, max_bound_size)
            else:
                v = rng.uniform(-0.5 * max_bound_size, 0.5 * max_bound_size)
            if is_int[j]:
                v = float(np.floor(v + 0.5))
            x[j] = v
        if objective is not None and math.isfinite(best_obj):
            f = objective(x)
            # SCIPisLE(f, bestobj); a NaN objective compares false and is dropped.
            if not (f <= best_obj + _EPS * max(1.0, abs(f), abs(best_obj))):
                continue
        points.append(x)
    if stats is not None:
        stats.draws += draws
        stats.sampled += len(points)
    return points


class _Rows:
    """The evaluator's rows in the form the consensus needs."""

    def __init__(self, evaluator, model: Optional[Model]):
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        self.ev = evaluator
        self.m = int(evaluator.n_constraints)
        self.n = int(evaluator.n_variables)
        if self.m:
            cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(evaluator))
            self.rows, self.cols = (
                np.asarray(a, dtype=np.int64) for a in evaluator.jacobian_structure()
            )
        else:
            cl = cu = np.zeros(0)
            self.rows = self.cols = np.zeros(0, dtype=np.int64)
        self.cl, self.cu = cl, cu
        self.has_lo = cl > -_INFINITY
        self.has_up = cu < _INFINITY
        self.cost = self._grad_costs(model)

    def _grad_costs(self, model: Optional[Model]) -> np.ndarray:
        """SCIP's per-row gradient cost: ``1 x`` linear columns ``+ 3 x`` expression
        nodes. The nodes are the constraint body's (split evenly over the rows of an
        array-valued constraint); a body without nonlinear columns has none."""
        nnz = np.bincount(self.rows, minlength=self.m).astype(np.float64)
        cost = GRADCOSTFAC_LINEAR * nnz
        if model is None or not self.m:
            return cost
        from discopt._relax.factorable_reform import _expr_node_count
        from discopt._relax.sparsity import _collect_nonlinear_columns

        try:
            row_map = self.ev.constraint_row_map()
        except (AttributeError, NotImplementedError):
            return cost
        for start, stop, con in row_map:
            nonlin: set[int] = set()
            try:
                _collect_nonlinear_columns(con.body, model, nonlin)
            except TypeError:
                nonlin = {-1}  # an unknown node: treat the body as nonlinear
            if not nonlin:
                continue
            nodes = _expr_node_count(con.body) / max(1, stop - start)
            for r in range(start, stop):
                k = self.rows == r
                n_nl = int(np.isin(self.cols[k], list(nonlin)).sum())
                cost[r] = GRADCOSTFAC_LINEAR * (nnz[r] - n_nl) + GRADCOSTFAC_NONLINEAR * nodes
        return cost

    def activity(self, x: np.ndarray) -> np.ndarray:
        if not self.m:
            return np.zeros(0)
        return np.asarray(self.ev.evaluate_constraints(x), dtype=np.float64)

    def feasibility(self, g: np.ndarray) -> np.ndarray:
        """``SCIPgetNlRowSolFeasibility``: ``min(g - lhs, rhs - g)`` over finite sides;
        NaN where the row cannot be evaluated (SCIP's ``SCIP_INVALID``)."""
        f = np.full(self.m, np.inf)
        f = np.where(self.has_lo, np.minimum(f, g - self.cl), f)
        f = np.where(self.has_up, np.minimum(f, self.cu - g), f)
        f[~np.isfinite(g)] = np.nan
        return f

    def min_feas(self, feas: np.ndarray) -> float:
        """``getMinFeas``: ``-infinity`` when a row cannot be evaluated."""
        if not self.m:
            return _INFINITY
        if np.any(np.isnan(feas)):
            return -_INFINITY
        return float(min(np.min(feas), _INFINITY))


def _feas_eq(a: float, b: float) -> bool:
    """``SCIPisFeasEQ(a, b)`` for finite values."""
    return abs(a - b) / max(abs(a), abs(b), 1.0) <= _FEASTOL


def _feas_lt0(v: float) -> bool:
    """``SCIPisFeasLT(v, 0)``."""
    return v / max(abs(v), 1.0) < -_FEASTOL


def improve_point(
    rows: _Rows,
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    max_iter: int = MAX_ITER,
    min_impr_fac: float = MIN_IMPR_FAC,
    min_impr_iter: int = MIN_IMPR_ITER,
    deadline: float = math.inf,
) -> tuple[np.ndarray, float, float, int]:
    """SCIP's ``improvePoint``: constraint-consensus steps from ``x``.

    Returns ``(x, minfeas, gradcosts, steps)`` with ``x`` a new array and ``steps``
    the number of moves made.
    """
    x = np.array(x, dtype=np.float64)
    g = rows.activity(x)
    feas = rows.feasibility(g)
    minfeas = rows.min_feas(feas)
    gradcosts = 0.0
    steps = 0
    if not _feas_lt0(minfeas):
        return x, minfeas, gradcosts, steps
    last = minfeas
    n = x.shape[0]
    r = 0
    while r < max_iter and _feas_lt0(minfeas) and time.perf_counter() < deadline:
        # The rows SCIP visits: evaluable and violated (``!SCIPisFeasGE(feas, 0)``).
        viol = np.flatnonzero(~np.isnan(feas) & (feas / np.maximum(np.abs(feas), 1.0) < -_FEASTOL))
        vals = np.asarray(rows.ev.evaluate_jacobian_values(x), dtype=np.float64)
        bad = np.zeros(rows.m, dtype=bool)
        finite = np.isfinite(vals)
        if not np.all(finite):
            bad[np.unique(rows.rows[~finite])] = True  # gradient INVALID: row skipped
            vals = np.where(finite, vals, 0.0)
        sq = np.bincount(rows.rows, weights=vals * vals, minlength=rows.m)
        # Rows are visited in order: a vanishing gradient ends the point there,
        # after the rows before it (and it) are charged, as SCIP's ``goto TERMINATE``.
        zero = viol[~bad[viol] & (sq[viol] < _EPS)]
        if zero.size:
            gradcosts += float(rows.cost[viol[viol <= zero[0]]].sum())
            break
        gradcosts += float(rows.cost[viol].sum())
        use = viol[~bad[viol]]
        if use.size == 0:
            break  # no violated differentiable row: no direction
        # scale = -feas / ||grad||^2, negated when the activity is above a finite rhs.
        scale = -feas[use] / sq[use]
        cu = rows.cu[use]
        gu = g[use]
        above = rows.has_up[use] & (
            (gu - cu) / np.maximum(np.maximum(np.abs(gu), np.abs(cu)), 1.0) > _EPS
        )
        scale[above] *= -1.0
        keep = (np.abs(scale) > _EPS) & (np.abs(scale) < _HUGE)
        w = np.zeros(rows.m)
        w[use[keep]] = scale[keep]
        upd = np.bincount(rows.cols, weights=w[rows.rows] * vals, minlength=n)
        # Divided by every violated differentiable row, kept or not (SCIP counts a
        # row before its scale test).
        x = np.clip(x + upd / float(use.size), lb, ub)
        steps += 1
        g = rows.activity(x)
        feas = rows.feasibility(g)
        minfeas = rows.min_feas(feas)
        if r % min_impr_iter == 0 and r > 0:
            if (
                minfeas <= MIN_FEAS
                or (minfeas - last) / max(abs(minfeas), abs(last)) < min_impr_fac
            ):
                break
            last = minfeas
        r += 1
    return x, minfeas, gradcosts, steps


def filter_points(points: list[np.ndarray], feas: list[float]) -> tuple[list, list, int]:
    """SCIP's ``filterPoints``: sort by ``minfeas`` (best first) and count the useful
    prefix. Returns ``(points, feasibilities, n_useful)``, both lists sorted."""
    order = sorted(range(len(points)), key=lambda k: -feas[k])
    pts = [points[k] for k in order]
    fs = [float(feas[k]) for k in order]
    if not pts:
        return pts, fs, 0
    fmin = fs[-1]
    if not _feas_lt0(fmin):
        return pts, fs, len(pts)
    # Shifted geometric mean, shift ``1 - minfeas``.
    mean = 1.0
    for f in fs:
        mean *= (f - fmin + 1.0) ** (1.0 / len(fs))
    mean += fmin - 1.0
    useful = 0
    for f in fs:
        if _feas_lt0(f) and (
            f <= 1.05 * mean or f <= MIN_FEAS + _EPS * max(1.0, abs(f), abs(MIN_FEAS))
        ):
            break
        useful += 1
    return pts, fs, useful


def _distance_box(
    lb: np.ndarray, ub: np.ndarray, max_bound_size: float
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array(lb, dtype=np.float64)
    hi = np.array(ub, dtype=np.float64)
    both = (lo <= -_INFINITY) & (hi >= _INFINITY)
    lo_inf = (lo <= -_INFINITY) & ~both
    hi_inf = (hi >= _INFINITY) & ~both
    lo[both] = -0.5 * max_bound_size
    hi[both] = 0.5 * max_bound_size
    lo[lo_inf] = hi[lo_inf] - max_bound_size
    hi[hi_inf] = lo[hi_inf] + max_bound_size
    return lo, hi


def rel_distance(
    x: np.ndarray, y: np.ndarray, lb: np.ndarray, ub: np.ndarray, max_bound_size: float
) -> float:
    """SCIP's ``getRelDistance``: mean over columns of ``|x_j - y_j| / max(1, ub_j -
    lb_j)``, both points projected on the box (infinite bounds replaced)."""
    n = x.shape[0]
    if n == 0:
        return 0.0
    lo, hi = _distance_box(lb, ub, max_bound_size)
    xs = np.minimum(np.maximum(x, lo), hi)
    ys = np.minimum(np.maximum(y, lo), hi)
    return float(np.sum(np.abs(xs - ys) / np.maximum(1.0, hi - lo)) / n)


def cluster_points_greedy(
    points: list[np.ndarray],
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    max_bound_size: float = MAX_BOUND_SIZE,
    max_rel_dist: float = MAX_REL_DIST,
    max_n_cluster: int = MAX_N_CLUSTER,
) -> list[list[int]]:
    """SCIP's ``clusterPointsGreedy``: clusters as lists of point indices, in the
    order they were opened; points left when ``max_n_cluster`` is reached are in
    none."""
    assigned = [False] * len(points)
    clusters: list[list[int]] = []
    for i in range(len(points)):
        if len(clusters) >= max_n_cluster:
            break
        if assigned[i]:
            continue
        assigned[i] = True
        members = [i]
        for j in range(i + 1, len(points)):
            if (
                not assigned[j]
                and rel_distance(points[i], points[j], lb, ub, max_bound_size) <= max_rel_dist
            ):
                assigned[j] = True
                members.append(j)
        clusters.append(members)
    return clusters


def consensus_multistart(
    model: Model,
    deadline: float,
    *,
    evaluator=None,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    n_rnd_points: int = N_RND_POINTS,
    max_bound_size: float = MAX_BOUND_SIZE,
    max_iter: int = MAX_ITER,
    min_impr_fac: float = MIN_IMPR_FAC,
    min_impr_iter: int = MIN_IMPR_ITER,
    max_rel_dist: float = MAX_REL_DIST,
    grad_limit: float = GRAD_LIMIT,
    max_n_cluster: int = MAX_N_CLUSTER,
    only_nlps: bool = ONLY_NLPS,
    propagate: bool = True,
    incumbent_obj: Optional[float] = None,
    seed: int = RANDSEED,
    stats: Optional[MultistartStats] = None,
) -> Iterator[np.ndarray]:
    """One call of SCIP's multistart heuristic; yields the sub-NLP points, unverified.

    ``lb``/``ub`` narrow the evaluator's box (SCIP samples the node's local box).
    ``incumbent_obj`` (minimisation sense, as the evaluator's objective) enables the
    sampling filter ``f(x) <= 0.95 f*``. ``grad_limit = 0`` means no limit, as in
    SCIP. With ``only_nlps`` (SCIP's default) a model with an integer column yields
    nothing. ``propagate`` first tightens the box with discopt's FBBT, as SCIP's
    root propagation has tightened the box it samples. Stops at ``deadline``
    (absolute ``perf_counter``).
    """
    from discopt._relax import primal_heuristics as ph
    from discopt.validation.feasibility import model_integer_mask

    st = stats if stats is not None else MultistartStats()
    for name, val in (("n_rnd_points", n_rnd_points), ("max_iter", max_iter)):
        if int(val) < 0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")
    if int(min_impr_iter) < 1:
        raise ValueError(f"min_impr_iter must be >= 1, got {min_impr_iter!r}")
    if not max_bound_size > 0.0:
        raise ValueError(f"max_bound_size must be > 0, got {max_bound_size!r}")
    if not max_rel_dist >= 0.0 or not grad_limit >= 0.0 or int(max_n_cluster) < 0:
        raise ValueError("max_rel_dist, grad_limit and max_n_cluster must be >= 0")
    ev = evaluator if evaluator is not None else ph.cached_evaluator(model)
    n = int(ev.n_variables)
    is_int = np.asarray(model_integer_mask(model), dtype=bool)[:n]
    if only_nlps and bool(np.any(is_int)):
        st.stop = "model has integer variables (only_nlps)"
        return
    if n_rnd_points == 0:
        st.stop = "no points requested"
        return
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    e_lb, e_ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    lb0 = e_lb if lb is None else np.maximum(np.asarray(lb, dtype=np.float64)[:n], e_lb)
    ub0 = e_ub if ub is None else np.minimum(np.asarray(ub, dtype=np.float64)[:n], e_ub)
    if propagate:
        # SCIP samples the node's local box, which root propagation has already
        # tightened; discopt's Rust FBBT does that here (a no-op on a model it cannot
        # represent). A refuted box has no point to find.
        from discopt._relax.undercover import _BoxPropagator

        prop = _BoxPropagator(model, lb0, ub0, is_int)
        if not prop.start(deadline):
            st.stop = "box refuted by propagation"
            return
        lb0, ub0 = prop.lb.copy(), prop.ub.copy()
    rng = np.random.default_rng(seed)
    rows = _Rows(ev, model)

    best = math.inf
    if incumbent_obj is not None and math.isfinite(float(incumbent_obj)):
        # SCIP's rule, kept as is (``heur_multistart.c``: ``MINIMPRFAC * cutoff``):
        # with a negative incumbent, 0.95 f* is *above* f*, so the filter admits
        # slightly worse points rather than demanding a 5% improvement. Deliberate:
        # the filter only prunes sampled points, and SCIP's behaviour is the baseline.
        best = OBJ_IMPR_FAC * float(incumbent_obj)

    def objective(x: np.ndarray) -> float:
        try:
            return float(ev.evaluate_objective(x))
        except (ValueError, FloatingPointError, OverflowError):
            return math.nan

    # 1. sample
    points = sample_points(
        lb0,
        ub0,
        is_int,
        int(n_rnd_points),
        rng,
        max_bound_size=max_bound_size,
        objective=objective,
        best_obj=best,
        stats=st,
    )
    if not points:
        st.stop = "no sampled point passed the objective filter"
        return

    # 2. improve by consensus, until the gradient budget is spent.
    limit = math.inf if grad_limit == 0.0 else float(grad_limit)
    improved: list[np.ndarray] = []
    feas: list[float] = []
    with np.errstate(all="ignore"):
        for p in points:
            if limit < 0 or time.perf_counter() >= deadline:
                break
            before = rows.min_feas(rows.feasibility(rows.activity(p)))
            xi, mf, cost, steps = improve_point(
                rows,
                p,
                lb0,
                ub0,
                max_iter=int(max_iter),
                min_impr_fac=min_impr_fac,
                min_impr_iter=int(min_impr_iter),
                deadline=deadline,
            )
            limit -= cost
            st.grad_cost += cost
            st.consensus_steps += steps
            st.minfeas_before.append(before)
            st.minfeas_after.append(mf)
            improved.append(xi)
            feas.append(mf)
    st.improved = len(improved)
    st.feasible_after_consensus = sum(1 for f in feas if not _feas_lt0(f))
    if not improved:
        st.stop = "deadline before the consensus"
        return

    # 3. filter and cluster
    pts, _fs, useful = filter_points(improved, feas)
    st.useful = useful
    if useful == 0:
        st.stop = "no useful point"
        return
    clusters = cluster_points_greedy(
        pts[:useful],
        lb0,
        ub0,
        max_bound_size=max_bound_size,
        max_rel_dist=max_rel_dist,
        max_n_cluster=int(max_n_cluster),
    )
    st.clusters = len(clusters)
    st.cluster_sizes = [len(c) for c in clusters]

    # 4. a sub-NLP from each cluster's mean
    for members in clusters:
        left = deadline - time.perf_counter()
        if left <= 0.0:
            st.stop = "deadline"
            return
        ref = np.mean(np.stack([pts[k] for k in members]), axis=0)
        if np.any(is_int):
            ref[is_int] = np.clip(np.floor(ref[is_int] + 0.5), lb0[is_int], ub0[is_int])
        opts = dict(nlp_options or {})
        budget = left if math.isfinite(left) else None
        st.nlp_solves += 1
        with model.saved_bounds():
            from discopt._relax.nlp_diving import _write_box

            if lb is not None or ub is not None:
                _write_box(model, lb0, ub0)
            out = ph.subnlp(
                model,
                ref,
                evaluator=ev,
                backend=backend,
                nlp_options=opts,
                time_budget=budget,
            )
        if out is not None and out[0] is not None:
            st.yielded += 1
            yield np.asarray(out[0], dtype=np.float64)
    st.stop = st.stop or "done"


@attributed("consensus_multistart", declined=list)
def consensus_multistart_candidates(
    evaluator,
    *,
    model: Model,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    lift=None,
    backend=None,
    time_budget: Optional[float] = None,
    deadline: Optional[float] = None,
    nlp_options: Optional[dict] = None,
    incumbent_obj: Optional[float] = None,
    stats: Optional[MultistartStats] = None,
) -> list[np.ndarray]:
    """In-solve constraint-consensus multistart (#2441 item 6): candidates, unverified.

    ``evaluator`` and ``model`` are the source model's; ``lb``/``ub`` its box at
    the root. ``lift=(lift_evaluator, lift_x)`` is for a solve on a factorable lift
    whose first columns are the source model: each candidate's aux columns are
    recomputed from their defining rows, and one whose completion fails is dropped.
    Inside a solve it runs unless the ``consensus_multistart`` heuristic is off;
    the caller verifies. Stops at ``deadline`` or after ``time_budget`` seconds.
    """
    from discopt._relax.primal_heuristics import complete_dependent_columns

    stop = math.inf if deadline is None else float(deadline)
    if time_budget is not None:
        stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))
    cands = list(
        consensus_multistart(
            model,
            stop,
            evaluator=evaluator,
            backend=backend,
            nlp_options=nlp_options,
            lb=lb,
            ub=ub,
            incumbent_obj=incumbent_obj,
            stats=stats,
        )
    )
    if lift is None:
        return cands
    lift_ev, lift_x = lift
    lifted = []
    for cand in cands:
        full = np.asarray(lift_x, dtype=np.float64)[: lift_ev.n_variables].copy()
        k = cand.shape[0]
        full[:k] = cand
        pt = complete_dependent_columns(lift_ev, full, np.arange(full.shape[0]) >= k)
        if pt is not None:
            lifted.append(pt)
    return lifted
