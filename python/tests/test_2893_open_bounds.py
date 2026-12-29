"""#2893: bounds left open on convex models whose optimum discopt already holds.

W4: the "convex up to a charge" acceptance (#1682) measured the charge against the
absolute gap tolerance only, on the declared box only.
W5: a convex model with a norm whose single NLP iterates at a kink ended without a bound.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model
from discopt._early_primal import EarlySeed, seed_scope
from discopt._relax.convexity import certificate
from discopt._relax.convexity.certificate import (
    _linear_row_box,
    certify_quadratic_objective_convex,
    charged_gap_tolerance,
    convexity_charge_scope,
    set_charge_scope_abs_gap_tol,
)
from discopt.modeling.core import SolveResult
from discopt.solvers.convex_cutting_plane import combined_bound, solve_convex_by_tangents

# --- W4 -------------------------------------------------------------------------------


def _gram_data():
    rng = np.random.default_rng(0)
    K = rng.normal(size=(40, 35))
    K[:, -1] = K[:, 0] + K[:, 1]
    return K, 50.0 * rng.normal(size=40)


def _gram_model(free_states=False):
    """Least squares through a rank-deficient ``K``: ``K'K`` is PSD but for rounding."""
    K, b = _gram_data()
    m = Model("gram")
    x = m.continuous("x", shape=(35,), lb=-300, ub=300)
    q = x
    if free_states:
        q = m.continuous("s", shape=(35,))
        for i in range(35):
            m.subject_to(q[i] - 2.0 * x[i] == 1.0)
    m.minimize(q @ (K.T @ K) @ q - 2 * ((K.T @ b) @ q) + float(b @ b))
    return m


def _seed(value):
    return EarlySeed(x=np.zeros(1), objective=value, source="test", wall=0.0)


def test_charge_is_measured_against_the_relative_tolerance(monkeypatch):
    m = _gram_model()
    monkeypatch.setattr(certificate, "_positive_objective_floor", lambda *_a: 0.0)
    with convexity_charge_scope():
        set_charge_scope_abs_gap_tol(1e-9, 1e-4)
        # No size known: only the absolute tolerance counts, and it is too tight.
        assert certify_quadratic_objective_convex(m) is False
    with convexity_charge_scope() as scope, seed_scope(_seed(1e4)):
        set_charge_scope_abs_gap_tol(1e-9, 1e-4)
        assert certify_quadratic_objective_convex(m) is True
        assert 1e-10 < scope.total <= 0.1 * 1e-4 * 1e4
        # The engine leaves room for the charge.
        assert charged_gap_tolerance(1e-4) == pytest.approx(0.9e-4)
    with convexity_charge_scope(), seed_scope(_seed(1e-6)):
        set_charge_scope_abs_gap_tol(1e-9, 1e-4)
        assert certify_quadratic_objective_convex(m) is False
        assert charged_gap_tolerance(1e-4) == 1e-4


def test_charge_opt_out_measures_against_the_absolute_tolerance(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONVEX_CHARGE_REL", "0")
    with convexity_charge_scope() as scope, seed_scope(_seed(1e4)):
        set_charge_scope_abs_gap_tol(1e-9, 1e-4)
        assert scope.limit(1e6) == pytest.approx(1e-10)
        scope.record(Model("m"), 1.0)
        assert charged_gap_tolerance(1e-4) == 1e-4


def test_charge_uses_the_box_the_linear_rows_imply():
    """``watercontamination0202r``: every quadratic column is declared free."""
    m = _gram_model(free_states=True)
    with convexity_charge_scope() as scope, seed_scope(_seed(1e4)):
        set_charge_scope_abs_gap_tol(1e-6, 1e-4)
        assert certify_quadratic_objective_convex(m) is True
        assert scope.total > 0.0


def test_objective_floor_is_the_unconstrained_minimum():
    from discopt._relax.problem_classifier import dense_Q, extract_qp_data

    K, b = _gram_data()
    qd = extract_qp_data(_gram_model())
    exact = float(np.sum((K @ np.linalg.lstsq(K, b, rcond=None)[0] - b) ** 2))
    got = certificate._positive_objective_floor(dense_Q(qd.Q), qd)
    assert exact > 1.0 and got == pytest.approx(exact, rel=1e-6)


def test_a_truly_indefinite_objective_is_still_refused():
    m = Model("indef")
    x = m.continuous("x", shape=(2,), lb=-1, ub=1)
    m.minimize(x[0] ** 2 - 1e-4 * x[1] ** 2 + 1e3)
    with convexity_charge_scope() as scope, seed_scope(_seed(1.0)):
        set_charge_scope_abs_gap_tol(1e-6, 1e-4)
        assert certify_quadratic_objective_convex(m) is False
        assert scope.total == 0.0


def test_linear_row_box_holds_every_feasible_point():
    rng = np.random.default_rng(0)
    checked = finite = 0
    for _ in range(40):
        n, k = 6, 3
        a = np.hstack([np.round(rng.normal(size=(k, n)), 1), np.eye(k)])
        b = rng.normal(size=k)
        lo = np.r_[rng.uniform(-3, 0, n), np.full(k, -1e20)]
        hi = np.r_[rng.uniform(0, 3, n), np.full(k, 1e20)]
        box = _linear_row_box(a, b, lo, hi)
        assert box is not None
        finite += int(np.all(np.abs(box[0]) < 1e19) and np.all(np.abs(box[1]) < 1e19))
        for corner in (lo[:n], hi[:n], *rng.uniform(lo[:n], hi[:n], size=(20, n))):
            p = np.r_[corner, b - a[:, :n] @ corner]
            assert np.all(p >= box[0]) and np.all(p <= box[1])
            checked += 1
    assert checked == 40 * 22 and finite == 40


def test_linear_row_box_reports_a_contradiction():
    assert _linear_row_box(np.array([[1.0, 1.0]]), [5.0], [0.0, 0.0], [1.0, 1.0]) is None


def test_solve_certifies_a_large_valued_gram_objective_soundly():
    m = _gram_model(free_states=True)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    # Reference: the same least squares, bounded, by scipy.
    from scipy.optimize import lsq_linear

    K, b = _gram_data()
    ref = 2.0 * lsq_linear(2.0 * K, b - K @ np.ones(35), bounds=(-300, 300), tol=1e-13).cost
    assert r.objective == pytest.approx(ref, rel=1e-4)
    assert r.bound <= ref * (1 + 1e-9)


# --- W5 -------------------------------------------------------------------------------


def test_combined_bound_repairs_a_slope_lost_to_rounding():
    """``x >= 0`` open above, minimize ``x`` with the cut ``-x <= 0``.

    Weights a hair too large on the cut give a slope of ``-1e-13`` toward the open side:
    ``-inf`` as they stand. Scaling the cut down is a valid choice and proves 0.
    """
    a = sp.csr_matrix(np.array([[1.0], [-1.0]]))
    obj = np.array([True, False])
    lo, hi = np.array([0.0]), np.array([1e20])
    got = combined_bound(a, np.zeros(2), obj, np.array([1.0, 1.0 + 1e-13]), lo, hi)
    assert -1e-9 < got <= 0.0
    # Nothing can repair an objective that really decreases toward the open side.
    down = sp.csr_matrix(np.array([[-1.0], [1.0]]))
    assert combined_bound(down, np.zeros(2), obj, np.array([1.0, 0.0]), lo, hi) == -np.inf


def test_combined_bound_is_valid_for_any_weights():
    rng = np.random.default_rng(1)
    finite = 0
    for _ in range(300):
        n, k = 4, 7
        a = np.round(rng.normal(size=(k, n)), 2)
        inside = rng.uniform(0.0, 1.0, n)
        obj = np.arange(k) < 2
        b = np.where(obj, rng.normal(size=k), a @ inside + rng.uniform(0, 1, k))
        lo, hi = np.zeros(n), np.where(rng.random(n) < 0.3, 1e20, 2.0)
        got = combined_bound(sp.csr_matrix(a), b, obj, rng.exponential(size=k), lo, hi)
        # ``t`` at the feasible point ``inside`` is the larger objective tangent.
        assert got <= np.max(a[obj] @ inside - b[obj]) + 1e-12
        finite += np.isfinite(got)
    assert finite > 50


def _median_model(points, weights):
    """Weighted distance sum from one free centre: the optimum can sit on a point."""
    m = Model("median")
    c = m.continuous("c", shape=(2,))
    d = m.continuous("d", shape=(len(points),), lb=0)
    for i, p in enumerate(points):
        m.subject_to(dm.norm(c - np.asarray(p, dtype=float), 2) <= d[i])
    m.minimize(sum(w * d[i] for i, w in enumerate(weights)))
    return m


@pytest.mark.usefixtures("other_routes")
def test_optimum_at_a_kink_with_open_columns_is_certified_by_tangents(monkeypatch):
    """The NLP's failure at the kink is forced, so the tangent solve must certify."""
    from discopt import solver as sv

    # Weight 10 on the first point outweighs the rest: the centre sits on it.
    pts = [(1.0, 2.0), (4.0, 6.0), (-2.0, 2.0), (1.0, -3.0)]
    m = _median_model(pts, [10.0, 1.0, 1.0, 1.0])
    optimum = 5.0 + 3.0 + 5.0

    real, calls = sv._solve_continuous, []

    def stalled(model, *args, **kwargs):
        calls.append(1)
        out = real(model, *args, **kwargs)
        out.status, out.bound, out.gap_certified, out.gap = "iteration_limit", None, False, None
        return out

    monkeypatch.setattr(sv, "_solve_continuous", stalled)
    r = m.solve(time_limit=60)
    assert calls, "the convex NLP route did not run"
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(optimum, rel=1e-4)
    assert r.bound <= optimum + 1e-9


@pytest.mark.usefixtures("other_routes")
def test_a_norm_model_gives_the_nlp_a_slice_that_its_certificate_obeys(monkeypatch):
    """``emfl100_3_3``: the NLP took 0.7 s and its certificate's exact repair 22 s, because
    only the solve's own deadline stopped it. The slice must reach that deadline, and a
    model the tangents do not close goes back to the NLP with all the time left."""
    from discopt import solver as sv

    m = _median_model([(1.0, 2.0), (4.0, 6.0), (-2.0, 2.0)], [10.0, 1.0, 1.0])
    real, seen = sv._solve_continuous, []

    def sliced(model, limit, options, t_start, *args, **kwargs):
        seen.append((limit, sv._role1_deadline() - t_start))
        out = real(model, limit, options, t_start, *args, **kwargs)
        if len(seen) == 1:
            out.status, out.bound, out.gap_certified, out.gap = "time_limit", None, False, None
        return out

    monkeypatch.setattr(sv, "_solve_continuous", sliced)
    monkeypatch.setattr(sv, "_convex_tangent_resolve", lambda *a, **k: None)
    monkeypatch.setattr(sv, "_CONVEX_NORM_NLP_SLICE", 1e-4)  # spent before the NLP returns
    m.solve(time_limit=6)
    assert len(seen) >= 2
    assert seen[1][0] > 4.5
    assert seen[0][0] == pytest.approx(1e-4 * seen[1][0])
    assert seen[0][1] <= seen[0][0] + 1e-9
    assert seen[1][1] > 4.5


class _Ball:
    """``min -x - y`` over ``||(x, y)|| <= 1`` padded with free linear columns."""

    def __init__(self, n):
        self.n_variables, self.n_constraints = n, 1 + (n - 2)

    def evaluate_objective(self, x):
        return float(-x[0] - x[1])

    def evaluate_gradient(self, x):
        g = np.zeros(self.n_variables)
        g[:2] = -1.0
        return g

    def evaluate_constraints(self, x):
        return np.r_[np.hypot(x[0], x[1]), x[2:] - x[0]]

    def evaluate_jacobian(self, x):
        r = np.hypot(x[0], x[1])
        j = np.zeros((self.n_constraints, self.n_variables))
        j[0, :2] = np.array([x[0], x[1]]) / r if r > 0 else np.nan
        for k in range(2, self.n_variables):
            j[k - 1, k], j[k - 1, 0] = 1.0, -1.0
        return j


def test_tangent_solve_handles_equalities_and_more_than_300_columns():
    n = 400
    lo, hi = np.r_[-5.0, -5.0, np.full(n - 2, -1e20)], np.r_[5.0, 5.0, np.full(n - 2, 1e20)]
    zero = np.zeros(n - 2)
    out = solve_convex_by_tangents(
        _Ball(n),
        lo,
        hi,
        np.r_[-1e20, zero],
        np.r_[1.0, zero],
        [np.zeros(n)],
        lambda f, b: f - b <= 1e-6,
        deadline=1e18,
    )
    assert out is not None
    assert out.bound <= -np.sqrt(2.0) + 1e-12
    assert out.objective == pytest.approx(-np.sqrt(2.0), abs=2e-6)


def test_bound_never_passes_the_cutoff_its_box_was_cut_with():
    """The value of a point that misses a row by 1e-8 can be below the optimum. Every
    feasible point is then outside the box, and only the cap at the value is proved."""
    box = np.r_[-5.0, -5.0], np.r_[5.0, 5.0]
    args = _Ball(2), *box, np.r_[-1e20], np.r_[1.0], [np.zeros(2)], lambda f, b: f - b <= 1e-5
    cutoff = -np.sqrt(2.0) - 3e-6
    out = solve_convex_by_tangents(*args, deadline=1e18, cutoff=cutoff)
    assert out is not None and out.bound <= cutoff
    assert solve_convex_by_tangents(*args, deadline=1e18, cutoff=-1.5) is None


@pytest.mark.usefixtures("other_routes")
def test_norm_slices_opt_out_gives_the_nlp_the_whole_budget(monkeypatch):
    from discopt import solver as sv

    m = _median_model([(1.0, 2.0), (4.0, 6.0)], [10.0, 1.0])
    real, seen, boxes = sv._solve_continuous, [], []

    def stalled(model, limit, *args, **kwargs):
        seen.append(limit)
        out = real(model, limit, *args, **kwargs)
        out.status, out.bound, out.gap_certified, out.gap = "iteration_limit", None, False, None
        return out

    box = sv._fbbt_implied_box
    monkeypatch.setattr(sv, "_solve_continuous", stalled)
    monkeypatch.setattr(
        sv, "_fbbt_implied_box", lambda *a, **k: (boxes.append(k.get("incumbent")), box(*a, **k))[1]
    )
    monkeypatch.setenv("DISCOPT_CONVEX_NORM_SLICES", "0")
    m.solve(time_limit=5)
    assert seen and seen[0] > 4.0
    assert boxes and all(b is None for b in boxes)


class _Misjudged:
    """``x`` less a hair of curvature and a deep dip that no tangent is taken in: not
    convex, and its tangents pass the point -1 by ``bend``."""

    n_variables = n_constraints = 1

    def __init__(self, bend):
        self.bend = bend

    def evaluate_objective(self, x):
        v, dip = float(x[0]), 0.0
        if 0.3 < v < 0.7:
            dip = 5.0 * np.exp(25.0 - 1.0 / ((v - 0.3) * (0.7 - v)))
        return v - self.bend * v * v - dip

    def evaluate_gradient(self, x):
        assert not 0.3 < x[0] < 0.7
        return np.array([1.0 - 2.0 * self.bend * x[0]])

    def evaluate_constraints(self, x):
        return np.array([x[0]])

    def evaluate_jacobian(self, x):
        return np.ones((1, 1))


@pytest.mark.parametrize(
    "bend, miss, refused", [(4e-8, 0.0, True), (4e-8, 9e-9, True), (0.0, 0.0, False)]
)
def test_a_bound_past_a_feasible_point_is_refused_however_narrowly(bend, miss, refused):
    """The point -1 misses the row by ``miss``, which still counts as feasible. A bound
    2e-8 (relative) above it once certified it; the optimum is near -4.5."""
    model = _Misjudged(bend)
    assert model.evaluate_objective(np.array([0.5])) < -4.0
    out = solve_convex_by_tangents(
        model,
        np.array([-1.0]),
        np.array([1.0]),
        np.array([-1.0 + miss]),
        np.array([1e20]),
        [np.array([0.0]), np.array([-1.0])],
        lambda f, b: f - b <= 1e-6,
        deadline=1e18,
    )
    # ``bend = 0`` keeps the test honest: nothing contradicts the premise there.
    assert (out is None) == refused


@pytest.mark.parametrize("switch", ["0", "1"])
def test_norm_slices_opt_out_runs_the_solve_as_it_was(monkeypatch, switch):
    from discopt import solver as sv
    from discopt.solvers import convex_cutting_plane, convex_cutting_plane_legacy

    ran = []
    for mod in (convex_cutting_plane, convex_cutting_plane_legacy):
        monkeypatch.setattr(
            mod, "solve_convex_by_tangents", lambda *a, _m=mod, **k: ran.append(_m) and None
        )
    monkeypatch.setenv("DISCOPT_CONVEX_NORM_SLICES", switch)
    m = _median_model([(1.0, 2.0), (4.0, 6.0)], [10.0, 1.0])
    start = SolveResult(status="iteration_limit")
    assert sv._convex_tangent_resolve(m, start, 5.0, time.perf_counter(), 1e-4, 1e-6) is None
    assert ran == [convex_cutting_plane if switch == "1" else convex_cutting_plane_legacy]


def test_deterministic_takes_no_wall_clock_slice(monkeypatch):
    LIMIT = 30.0
    from discopt import solver as sv

    m = _median_model([(1.0, 2.0), (4.0, 6.0)], [10.0, 1.0])
    real, seen = sv._solve_continuous, []

    def spy(mdl, lim, *a, **k):
        seen.append((lim, time.perf_counter() - start))
        return real(mdl, lim, *a, **k)

    monkeypatch.setattr(sv, "_solve_continuous", spy)
    start = time.perf_counter()
    m.solve(time_limit=LIMIT, deterministic=True)
    assert seen
    lim, spent = seen[0]
    # The whole remainder of the limit, not a share of it. Since #2972 the Rust crate is
    # asked first under ``deterministic`` and declines this model after its convexity
    # proof (~1.8 s idle, past 5 s on a loaded machine, so the limit is generous), and the
    # remainder is what is left after that. Without the mode the share is about a quarter.
    assert lim >= LIMIT - spent - 0.05, (lim, spent)


def test_incumbent_cutoff_box_keeps_the_points_at_least_as_good():
    from discopt.tightening import fbbt_box

    m = Model("cut")
    x = m.continuous("x", shape=(2,), lb=0)
    m.minimize(x[0] + 2 * x[1])
    m.subject_to(x[0] + x[1] >= 1)
    assert fbbt_box(m).ub[0] > 1e19
    box = fbbt_box(m, incumbent=4.0)
    assert 4.0 <= box.ub[0] <= 4.0 + 1e-6 and 2.0 <= box.ub[1] <= 2.0 + 1e-6

    m2 = Model("cutmax")
    y = m2.continuous("y", lb=0)
    m2.maximize(-3 * y)
    assert 2.0 <= fbbt_box(m2, incumbent=-6.0).ub[0] <= 2.0 + 1e-6


# --- Quotients with a constant numerator (DISCOPT_RECIPROCAL_ATOMS) ---------------------


def _rewrite(expr, m):
    from discopt._relax import factorable_reform as fr

    return fr._reciprocal_atoms(expr, m, fr._Lifter(m))


def _call_names(e, out=None):
    out = [] if out is None else out
    if hasattr(e, "func_name"):
        out.append(e.func_name)
        for a in e.args:
            _call_names(a, out)
    for f in ("left", "right", "operand"):
        if hasattr(e, f):
            _call_names(getattr(e, f), out)
    return out


def _value(expr, m, x):
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval

    pt = np.asarray(x, dtype=float)
    iv = evaluate_interval(expr, m, box={m._variables[0]: Interval(pt, pt)})
    lo, hi = float(np.min(iv.lo)), float(np.max(iv.hi))
    assert hi - lo <= 1e-9 * (1.0 + abs(lo))
    return 0.5 * (lo + hi)


@pytest.mark.parametrize(
    "make, tanh",
    [
        (lambda x: 2.0 / (dm.exp(2.0 * x) + 1.0), True),
        (lambda x: 3.0 / (0.5 + dm.exp(-1.0 * x)), True),
        (lambda x: -4.0 / (0.25 * dm.exp(x) + 2.0), True),
        (lambda x: dm.exp(1.0 / (1.0 + dm.exp(x))), True),
        (lambda x: 1.0 / (x**2 + 1.0), False),
        (lambda x: 5.0 / (x - 9.0), False),
        (lambda x: 1.0 / (dm.exp(x) - 9000.0), False),
        # ``1 - tanh(t)`` has no relative accuracy left for a large ``t``.
        (lambda x: dm.log(1.0 / (1.0 + dm.exp(x))), False),
        (lambda x: 1.0 / (1.0 + 1.0 / (1.0 + dm.exp(x))), False),
    ],
)
def test_reciprocal_atoms_are_value_identical(make, tanh):
    m = Model("q")
    x = m.continuous("x", lb=-4, ub=4)
    m.minimize(x)
    e = make(x)
    new = _rewrite(e, m)
    assert new is not e
    assert "/" not in str(new)
    assert ("tanh" in _call_names(new)) is tanh
    for t in np.linspace(-4, 4, 41):
        assert _value(new, m, t) == pytest.approx(_value(e, m, t), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize(
    "make",
    [
        lambda x: 1.0 / x,  # the sign of the denominator is not fixed on the box
        lambda x: 1.0 / (x**2),
        lambda x: x / (x**2 + 1.0),  # a variable numerator: a product either way
        lambda x: x / 3.0,
    ],
)
def test_reciprocal_atoms_leave_other_quotients(make):
    m = Model("q")
    x = m.continuous("x", lb=-4, ub=4)
    m.minimize(x)
    e = make(x)
    assert _rewrite(e, m) is e


def _sigmoid_net(seed):
    """Two hidden layers of ``tanh`` written ``1 - 2/(exp(2a) + 1)``, as in ``ann_*_exp``."""
    r = np.random.default_rng(seed)
    m = Model("net")
    v = [m.continuous(f"x{i}", lb=-1, ub=1) for i in range(2)]
    for k in range(2):
        out = []
        for j in range(3):
            a = m.continuous(f"a{k}_{j}", lb=-50, ub=50)
            z = m.continuous(f"z{k}_{j}", lb=-1, ub=1)
            w = r.uniform(-2, 2, len(v))
            m.subject_to(a == float(r.uniform(-1, 1)) + sum(float(c) * t for c, t in zip(w, v)))
            m.subject_to(z == 1 - 2 / (dm.exp(2 * a) + 1))
            out.append(z)
        v = out
    m.minimize(sum(float(c) * t for c, t in zip(r.uniform(-1, 1, 3), v)))
    return m


@pytest.mark.usefixtures("other_routes")
def test_sigmoid_network_needs_few_nodes(monkeypatch):
    """791 nodes with the quotients cleared, 157 as ``tanh`` atoms, 21 when a bound on an
    atom's value is also carried back to its argument (``DISCOPT_KERNEL_UNI_REVERSE``)."""
    monkeypatch.setenv("DISCOPT_RECIPROCAL_ATOMS", "0")
    old = _sigmoid_net(0).solve(time_limit=60, max_nodes=200)
    monkeypatch.delenv("DISCOPT_RECIPROCAL_ATOMS")
    new = _sigmoid_net(0).solve(time_limit=60)
    assert new.status == "optimal" and not old.gap_certified
    for r in (old, new):
        assert r.bound <= min(old.objective, new.objective) + 1e-6
    assert new.node_count <= 60 < 200 <= old.node_count


def test_a_row_with_a_variable_quotient_keeps_no_reciprocal_atom():
    """``ex7_2_3``: the row is multiplied through by ``x*y`` anyway, and an atom of the
    other quotient would only be one more factor (bound 6,697 -> 2,882 at 10 s)."""
    from discopt._relax.factorable_reform import factorable_reformulate

    def powers(mixed):
        m = Model("row")
        x, y, z = (m.continuous(n, lb=1.0, ub=9.0) for n in "xyz")
        m.minimize(x + y + z)
        body = 100.0 / (x + 1.0)
        m.subject_to((z / (x * y) if mixed else z) + body <= 20.0)
        return sum("**" in str(c.body) for c in factorable_reformulate(m)._constraints)

    assert powers(mixed=False) == 1
    assert powers(mixed=True) == 0
