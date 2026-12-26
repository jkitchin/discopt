"""#2591: shared-service perspective cuts (``discopt._relax.shared_service``).

Recognition of the three capacity forms, the issue's worked example, validity of
every cut at integer points and at tolerance-accepted points, and the premises that
must make the pass decline.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import shared_service as SS

# These look inside the convex route that the Rust crate stands in for (#2914).
pytestmark = pytest.mark.usefixtures("other_routes")

pytest.importorskip("discopt._rust")


def _model(form: str = "rational", n: int = 2, packing_rhs: float = 1.0, alpha=1.0, c=1.0, M=1.0):
    """``n`` modes sharing ``s``: ``sum y <= packing_rhs``, ``t_j <= M y_j``, a capacity
    row per mode in ``form``; minimize ``s - sum t`` (so loads want to be large)."""
    m = dm.Model("svc")
    y = m.binary("y", shape=(n,))
    t = m.continuous("t", shape=(n,), lb=0.0, ub=10.0)
    s = m.continuous("s", lb=0.0, ub=100.0)
    m.subject_to(dm.sum(y) <= packing_rhs)
    for j in range(n):
        m.subject_to(t[j] - M * y[j] <= 0)
        if form == "rational":
            m.subject_to(t[j] - alpha * s / (c + s) <= 0)
        elif form == "rational_ge":
            m.subject_to(alpha * s / (c + s) - t[j] >= 0)
        elif form == "polynomial":
            m.subject_to(2.0 * (t[j] * s + c * t[j] - alpha * s) <= 0)
        elif form == "persp":
            m.subject_to(t[j] * s + c * t[j] * y[j] - alpha * s * y[j] <= 0)
        else:
            raise ValueError(form)
    m.minimize(s - 0.5 * dm.sum(t))
    return m


def _cols(model):
    """Flat column of y_j, t_j and s (model order: y, t, s)."""
    n = model._variables[0].size
    return list(range(n)), list(range(n, 2 * n)), 2 * n


@pytest.mark.parametrize("form", ["rational", "rational_ge", "polynomial", "persp"])
def test_each_capacity_form_is_recognized(form):
    model = _model(form, alpha=2.0, c=3.0, M=1.5)
    groups, _cols_lb_ub, rep = SS.find_groups(model)
    assert len(groups) == 1, rep
    g = groups[0]
    ys, ts, s = _cols(model)
    assert g.s == s
    assert [m.y for m in g.members] == ys and [m.t for m in g.members] == ts
    for mb in g.members:
        assert mb.persp == (form == "persp")
        assert mb.alpha == pytest.approx(2.0) and mb.c == pytest.approx(3.0)
        assert mb.M == pytest.approx(1.5)


def test_issue_example_needs_independent_tangents():
    """c = alpha = M = 1, y = (1/2, 1/2), t = (1/4, 3/8), s = 7/4: ``(k1, k2) = (2, 4)``
    gives ``s >= 2``; no common ``k`` separates (its best is 5/3)."""
    model = _model("rational")
    (g,), _, _ = SS.find_groups(model)
    x = np.zeros(5)
    x[[0, 1]] = 0.5
    x[[2, 3]] = [0.25, 0.375]
    x[4] = 1.75
    coefs, rhs = SS.cut(g, [2.0, 4.0])
    assert sum(v * x[k] for k, v in coefs.items()) + x[4] == pytest.approx(2.0)  # rhs side
    assert SS._violation(coefs, rhs, x) == pytest.approx(0.25 - rhs)
    assert SS._violation(coefs, rhs, x) > 0.2
    best_common = max(
        SS._violation(*SS.cut(g, [k, k]), x) for k in np.linspace(1.0, SS.K_MAX, 2000)
    )
    assert best_common < 0.0
    # The separator picks the per-mode tangents at t/y: (2, 4) exactly.
    assert [SS._k_at(mb, x) for mb in g.members] == [pytest.approx(2.0), pytest.approx(4.0)]


def _random_ks(rng, n):
    return list(rng.uniform(1.0, SS.K_MAX, n))


@pytest.mark.parametrize("form", ["rational", "polynomial", "persp"])
def test_no_cut_removes_a_feasible_point(form):
    """Every integer-feasible point (all off, or one mode on with any load the
    capacity allows) satisfies every cut, for random per-mode tangents."""
    alpha, c, M = 2.0, 3.0, 1.5
    model = _model(form, n=3, alpha=alpha, c=c, M=M)
    (g,), _, _ = SS.find_groups(model)
    rng = np.random.default_rng(2591)
    checked = 0
    for on in (None, 0, 1, 2):
        for _ in range(60):
            x = np.zeros(7)
            sv = float(rng.choice([0.0, rng.uniform(0, 100.0)]))
            x[6] = sv
            if on is not None:
                x[on] = 1.0
                cap = min(M, alpha * sv / (c + sv))
                x[3 + on] = cap * float(rng.choice([1.0, rng.uniform()]))
            coefs, rhs = SS.cut(g, _random_ks(rng, 3))
            assert SS._violation(coefs, rhs, x) <= 0.0, (on, x, coefs, rhs)
            checked += 1
    assert checked == 240


@pytest.mark.parametrize("form", ["rational", "polynomial", "persp"])
def test_tolerance_accepted_points_are_kept(form):
    """Points the solver accepts within its tolerances: selectors off by INT_TOL,
    inactive loads at ``M * INT_TOL + FEAS_TOL``, the active capacity row violated
    by FEAS_TOL, ``s`` at its tangent point (where a cut is tightest)."""
    alpha, c, M = 1.0, 1.0, 1.0
    model = _model(form, n=3, alpha=alpha, c=c, M=M)
    (g,), _, _ = SS.find_groups(model)
    tau, eps = SS.INT_TOL, SS.FEAS_TOL
    checked = 0
    for k in (1.0, 1.5, 2.0, 4.0, 10.0, 50.0):
        for on, ysign in itertools.product((0, 1, 2), (-1.0, 1.0)):
            x = np.zeros(7)
            sv = c * (k - 1.0)  # the tangent point of this k
            x[6] = sv
            for j in range(3):
                if j == on:
                    yj = 1.0 + ysign * tau
                    x[j] = yj
                    if form == "persp":
                        x[3 + j] = (alpha * sv * yj + eps) / (c * yj + sv)
                    elif form == "polynomial":
                        x[3 + j] = (alpha * sv + eps / 2.0) / (c + sv)
                    else:
                        x[3 + j] = alpha * sv / (c + sv) + eps
                else:
                    x[j] = tau
                    x[3 + j] = M * tau + eps
            coefs, rhs = SS.cut(g, [k] * 3)
            assert SS._violation(coefs, rhs, x) <= 0.0, (k, on, ysign)
            checked += 1
    assert checked == 36


def test_two_modes_allowed_is_declined():
    """``sum y <= 2``: two modes can be on together (the issue's counterexample:
    s = 1, t = (1/2, 1/2) satisfies both unit capacities, ``k = 2`` would demand 2)."""
    model = _model("rational", packing_rhs=2.0)
    groups, _, rep = SS.find_groups(model)
    assert groups == [] and rep.n_packing == 0


def test_capacity_on_another_selector_is_declined():
    m = dm.Model("svc")
    y = m.binary("y", shape=(2,))
    z = m.binary("z")
    t = m.continuous("t", shape=(2,), lb=0.0, ub=1.0)
    s = m.continuous("s", lb=0.0, ub=10.0)
    m.subject_to(y[0] + y[1] <= 1)
    for j in range(2):
        m.subject_to(t[j] - y[j] <= 0)
        m.subject_to(t[j] * s + t[j] * z - s * z <= 0)  # z, not t's selector y[j]
    m.minimize(s)
    groups, _, _ = SS.find_groups(m)
    assert groups == []


def test_two_loads_on_one_selector_are_declined():
    m = dm.Model("svc")
    y = m.binary("y", shape=(2,))
    t = m.continuous("t", shape=(3,), lb=0.0, ub=1.0)
    s = m.continuous("s", lb=0.0, ub=10.0)
    m.subject_to(y[0] + y[1] <= 1)
    for j, sel in enumerate((0, 0, 1)):
        m.subject_to(t[j] - y[sel] <= 0)
        m.subject_to(t[j] - s / (1 + s) <= 0)
    m.minimize(s)
    groups, _, rep = SS.find_groups(m)
    assert groups == [] and rep.skipped.get("selector_with_two_loads") == 1


def test_free_service_column_is_declined():
    m = _model("rational")
    m._variables[2].lb = np.asarray(-1.0)
    groups, _, rep = SS.find_groups(m)
    assert groups == [] and rep.skipped.get("premise") == 1


def test_solve_with_cuts_keeps_the_optimum_and_drops_their_duals(monkeypatch):
    """The 3-mode rational model, solved with and without the pass."""
    results = {}
    reports = []
    real = SS.add_service_cuts

    def spy(*a, **k):
        out = real(*a, **k)
        reports.append(out[1])
        return out

    monkeypatch.setattr(SS, "add_service_cuts", spy)
    for flag in ("0", "1"):
        monkeypatch.setenv(SS.FLAG, flag)
        r = _model("rational", n=3).solve(time_limit=60)
        assert r.status == "optimal", r.status
        results[flag] = r
        duals = getattr(r, "constraint_duals", None) or {}
        assert not any(str(k).startswith(SS.ROW_PREFIX) for k in duals)
    assert len(reports) == 1 and reports[0].n_groups == 1 and reports[0].n_cuts >= 3, reports
    assert results["1"].objective == pytest.approx(results["0"].objective, abs=1e-6)


def test_detect_skips_gdp_disjunctions():
    """A GDP model's ``_constraints`` holds ``_DisjunctiveConstraint`` entries with
    no ``sense``. With the cuts on by default, the recognizer read ``con.sense`` on
    every entry and a default solve of any GDP model with a big-M off link raised
    ``AttributeError`` (caught by CI on PR #2606)."""
    import discopt.modeling as dm
    from discopt._relax import shared_service as SS
    from discopt.modeling.core import Constraint

    m = dm.Model("gdp_svc")
    x = m.continuous("x", lb=0.1, ub=4)
    V = [m.continuous(f"V{k}", lb=0, ub=50) for k in range(2)]
    Y = m.boolean("Y", shape=2)
    m.either_or(
        [[V[0] >= 3 * x, Y.variable[0] == 1], [V[1] >= 2 * x, Y.variable[1] == 1]],
        name="d",
    )
    for k in range(2):
        m.subject_to(V[k] <= 50 * Y.variable[k])
    m.subject_to(Y.variable[0] + Y.variable[1] <= 1)
    m.minimize(V[0] + V[1] + x)
    assert any(not isinstance(c, Constraint) for c in m._constraints)  # the case (§6)
    groups, rep, n = SS.detect(m)
    assert groups == [] and n >= 5, (groups, rep, n)
