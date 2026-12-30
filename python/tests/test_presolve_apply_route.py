"""``DISCOPT_PRESOLVE_APPLY``: solve the substituted model, lift and verify its point.

The route (``discopt/modeling/_presolve_apply.py``) builds the model's Rust repr,
runs the linear substitution to a fixed point, solves the reduced model and maps
the point back through the postsolve chain. These tests pin:

* the flag is default ON (``=0`` opts out) and the route records itself in
  ``algorithm_route``;
* the lifted point holds every ORIGINAL row and its objective equals the reduced
  one (min and max sense, scalar and vector variables);
* a column that sits inside a nonlinear term is not eliminated by an affine map
  (the dependency-effect fix in ``substitute.rs``), so such a model declines;
* integer doubletons with an integral map and column singletons of long
  equalities (SCIP's multi-aggregation) are reduced, and the lifted point is
  integral and feasible;
* the reduced model keeps the declared starting point, on the columns it keeps;
* a reduced ``infeasible`` falls back to the original solve;
* a lifted point the original rejects is not reported: the original is solved while
  time is left, and the point is withheld (#772 guard) once it is not.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling import _presolve_apply as PA
from discopt.validation.feasibility import VerifyResult, verify_point

PREFIX = "[presolve-apply"


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv(PA.FLAG, "1")


def _flat(m, x):
    return np.concatenate([np.ravel(np.asarray(x[v.name], dtype=float)) for v in m._variables])


def _chain(sense="min"):
    """y and z are defined by linear rows over x and appear only linearly; the
    nonlinearity sits on x alone, so y and z are substituted out."""
    m = dm.Model("chain")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    y = m.continuous("y", lb=-20.0, ub=20.0)
    z = m.continuous("z", shape=(2,), lb=-50.0, ub=50.0)
    m.subject_to(y - 2.0 * x == 1.0)
    m.subject_to(z[0] - y == 0.5)
    m.subject_to(z[1] + 3.0 * x == 2.0)
    m.subject_to(y + z[1] <= 6.0)
    # ``exp`` keeps it an NLP (the route declines LP and MILP).
    obj = (x - 1.2) ** 2 + dm.exp(0.2 * x) + 0.1 * y - 0.05 * z[0] + 0.2 * z[1]
    if sense == "min":
        m.minimize(obj)
    else:
        m.maximize(-obj)
    return m


def test_flag_is_default_on_and_opts_out(monkeypatch):
    monkeypatch.delenv(PA.FLAG, raising=False)
    assert PA.apply_enabled()
    assert str(_chain().solve(time_limit=30).algorithm_route).startswith(PREFIX)
    monkeypatch.setenv(PA.FLAG, "0")
    assert not PA.apply_enabled()
    r = _chain().solve(time_limit=30)
    assert not str(r.algorithm_route or "").startswith(PREFIX)


def test_the_reduced_model_keeps_the_declared_start(flag_on, monkeypatch):
    """The early point search tries the start of the model it is given, and that is the reduced
    one. Without its start MINLPLib ``camcns`` had no point after 30 s, with it one in 0.3 s."""
    from discopt import _early_primal

    seen = []

    def look(model, **kwargs):
        seen.append(([v.name for v in model._variables], dict(model._initial_point)))

    monkeypatch.setattr(_early_primal, "run", look)
    m = _chain()
    m.minimize(0.0)  # a point is all it asks for
    x, y, z = m._variables
    # Nonlinear, so that it is no LP, and through the declared point.
    m.subject_to(x * x * x - x <= 0.4)
    m.set_initial_point({x: 1.25, y: 3.5, z: [4.0, -1.75]})
    r = m.solve(time_limit=30)
    assert str(r.algorithm_route).startswith(PREFIX), r.algorithm_route
    assert r.status == "optimal"
    [(names, start)] = seen
    assert 0 < len(names) < 3
    assert start == {k: v for k, v in m._initial_point.items() if k[0] in names}
    assert start


@pytest.mark.parametrize("sense", ["min", "max"])
def test_route_fires_and_lifted_point_is_feasible(flag_on, monkeypatch, sense):
    m = _chain(sense)
    on = m.solve(time_limit=30)
    assert str(on.algorithm_route).startswith(PREFIX), on.algorithm_route
    assert (
        on.solver_stats["presolve_apply/columns_after"]
        < on.solver_stats["presolve_apply/columns_before"]
    )
    assert on.status == "optimal" and on.x is not None
    check = verify_point(m, _flat(m, on.x), with_objective=True)
    assert check.ok, check.reason
    assert check.objective == pytest.approx(on.objective, rel=1e-9, abs=1e-9)

    monkeypatch.setenv(PA.FLAG, "0")
    off = _chain(sense).solve(time_limit=30)
    assert not str(off.algorithm_route or "").startswith(PREFIX)
    assert on.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)
    # Each defining row holds at the lifted point.
    x, y, z = (np.asarray(on.x[k], dtype=float) for k in ("x", "y", "z"))
    assert y == pytest.approx(2.0 * x + 1.0, abs=1e-7)
    assert z[0] == pytest.approx(y + 0.5, abs=1e-7)
    assert z[1] == pytest.approx(2.0 - 3.0 * x, abs=1e-7)


def test_nonlinear_column_is_not_eliminated(flag_on):
    """Every column appears in a nonlinear term, so the linear-only rule leaves
    nothing to substitute and the original model is solved as usual."""
    m = dm.Model("nl")
    x = m.continuous("x", lb=0.5, ub=3.0)
    y = m.continuous("y", lb=0.5, ub=7.0)
    m.subject_to(y - 2.0 * x == 1.0)
    m.minimize(x * y + dm.exp(-y))
    r = m.solve(time_limit=30)
    assert not str(r.algorithm_route or "").startswith(PREFIX), r.algorithm_route
    assert r.status == "optimal"


def test_reduced_infeasible_falls_back_to_the_original(flag_on):
    m = dm.Model("inf")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(y - x == 5.0)  # y = x + 5 lies outside y's box
    m.minimize((x - 0.3) ** 2 + y + dm.exp(0.1 * x))
    r = m.solve(time_limit=30)
    assert r.status == "infeasible"
    assert not str(r.algorithm_route or "").startswith(PREFIX)


@pytest.mark.parametrize("time_left", [True, False])
def test_lifted_point_rejected_by_the_original_is_not_reported(flag_on, monkeypatch, time_left):
    import discopt.validation.feasibility as F

    if not time_left:
        monkeypatch.setattr(PA, "_RESOLVE_SHARE", 1.0)

    m = _chain()
    real = F.verify_point
    refused = []

    def fail_on_original(model, *a, **k):
        # Only the route's (first) check of the ORIGINAL model fails; the solves'
        # own guards see the real verifier.
        if model is m and not refused:
            refused.append(1)
            return VerifyResult(False, None, "forced")
        return real(model, *a, **k)

    monkeypatch.setattr(F, "verify_point", fail_on_original)
    r = m.solve(time_limit=30)
    assert refused
    if time_left:
        assert not str(r.algorithm_route or "").startswith(PREFIX)
        assert r.status == "optimal" and real(m, _flat(m, r.x)).ok
        return
    assert str(r.algorithm_route).startswith(PREFIX)
    assert r.x is None and r.objective is None
    assert r.status == "error" and not r.gap_certified
    assert r.solver_stats["presolve_apply/lifted_point_refused"] == 1.0


def test_declines_declared_logic():
    m = _chain()
    assert PA._decline_reason(m) is None
    m2 = dm.Model("noobj")
    m2.continuous("x", lb=0.0, ub=1.0)
    assert PA._decline_reason(m2) == "no objective"
    m3 = dm.Model("lp")
    u = m3.continuous("u", lb=0.0, ub=1.0)
    v = m3.continuous("v", lb=0.0, ub=1.0)
    m3.subject_to(u - v == 0.25)
    m3.minimize(u + 2.0 * v)
    assert "LP/MILP" in str(PA._decline_reason(m3))


def test_integer_doubleton_and_multi_aggregation(flag_on, monkeypatch):
    """n = 2k + 1 (integer doubleton, integral map) and a slack s that occurs only
    in ``a + b + 2c + s == 10`` (multi-aggregated into a range on a + b + 2c)."""

    def build():
        m = dm.Model("ma")
        k = m.integer("k", lb=0, ub=6)
        n = m.integer("n", lb=0, ub=9)
        a = m.continuous("a", lb=0.0, ub=4.0)
        b = m.continuous("b", lb=0.0, ub=4.0)
        c = m.continuous("c", lb=0.0, ub=4.0)
        s = m.continuous("s", lb=0.0, ub=3.0)
        m.subject_to(n - 2 * k == 1)
        m.subject_to(a + b + 2 * c + s == 10.0)
        m.subject_to(a - b <= n)
        m.subject_to(b * c >= 1.0)
        m.minimize((a - 1.5) ** 2 + (b - 2.0) ** 2 + c + 0.3 * n + 0.1 * s)
        return m

    m = build()
    on = m.solve(time_limit=60)
    assert str(on.algorithm_route).startswith(PREFIX), on.algorithm_route
    st = on.solver_stats
    assert st["presolve_apply/columns_before"] - st["presolve_apply/columns_after"] == 2
    assert on.status == "optimal"
    check = verify_point(m, _flat(m, on.x), with_objective=True)
    assert check.ok, check.reason
    n_val = float(np.asarray(on.x["n"]))
    assert n_val == round(n_val)
    assert n_val == 2 * float(np.asarray(on.x["k"])) + 1

    monkeypatch.setenv(PA.FLAG, "0")
    off = build().solve(time_limit=60)
    assert off.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-5, abs=1e-6)


def _all_fixed():
    m = dm.Model("allfixed")
    x = m.continuous("x", lb=0.0, ub=5.0)
    y = m.continuous("y", lb=0.0, ub=5.0)
    m.subject_to(x == 1.0)
    m.subject_to(y - x == 1.0)
    m.subject_to(dm.exp(0.1 * x) <= 5.0)  # an NLP; empty once x and y are fixed
    m.minimize(3.0 * x + y)
    return m


def test_presolve_that_fixes_every_column_solves_the_empty_model(flag_on):
    """Regression: the reduced model has no column. HiGHS's empty-LP answer
    (#1385) carried no duals, and the dual mapping crashed on ``None``
    (``IndexError`` on MINLPLib nemhaus); the lift then failed on an empty
    concatenation."""
    m = _all_fixed()
    r = m.solve(time_limit=30)
    assert str(r.algorithm_route).startswith(PREFIX + " 2->0 cols"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(5.0)
    assert float(np.asarray(r.x["x"])) == 1.0 and float(np.asarray(r.x["y"])) == 2.0


@pytest.mark.requires_highs
def test_empty_lp_outcome_carries_empty_duals():
    import scipy.sparse as sp
    from discopt.solvers.lp_milp_highs import StdForm, solve_lp_std

    z = np.zeros(0)
    sf = StdForm.from_arrays(z, sp.csc_matrix((0, 0)), z, z, z, 4.5)
    out = solve_lp_std(sf, engine="highs")
    assert out.status == "optimal" and out.objective == 4.5
    assert out.row_dual is not None and out.row_dual.size == 0
    assert out.col_dual is not None and out.col_dual.size == 0


def test_reduced_model_is_recentred(flag_on, monkeypatch):
    """The reduced model is the caller's solve one level down: it is recentred
    like a top-level solve. Without it the native kernel refused MINLPLib st_e16's
    reduced model, which then ran on the Python tree (certified in 1 s unreduced)."""
    from discopt.modeling import _recentre

    seen = []
    real = _recentre.recentre

    def spy(model, *a, **k):
        seen.append(bool(getattr(model, "_presolve_reduced", False)))
        return real(model, *a, **k)

    monkeypatch.setattr(_recentre, "recentre", spy)
    r = _chain().solve(time_limit=30)
    assert r.algorithm_route.startswith(PREFIX), r.algorithm_route
    assert True in seen, f"the reduced model was never offered to recentring: {seen}"


def test_build_respects_its_time_budget():
    """``substitute(time_limit=0)`` runs no sweep: the route's build budget is a
    hard stop between passes (acopf_caseactivsg25k_qcqp took 42 s of a 30 s limit
    before), and a stopped chain is still an exact, empty reduction."""
    from discopt._rust import model_to_repr

    m = _chain()
    rep = model_to_repr(m, getattr(m, "_builder", None))
    _, full = rep.substitute(8)
    assert full.n_sweeps >= 1 and full.variables_eliminated > 0
    _, none = rep.substitute(8, time_limit=0.0)
    assert none.n_sweeps == 0 and none.variables_eliminated == 0


def test_a_small_reduction_declines(flag_on):
    """Below ``_MIN_REDUCTION`` of the columns the route was never measured
    (kall_congruentcircles_c51, 1 of 14, went from <20k to 514k nodes): it declines."""
    m = dm.Model("small")
    x = m.continuous("x", shape=(19,), lb=-1.0, ub=1.0)
    y = m.continuous("y", lb=-10.0, ub=10.0)
    m.subject_to(y - 2.0 * x[0] == 0.5)  # the one doubleton: 1 of 20 columns
    m.subject_to(dm.sum(x) + y <= 3.0)
    m.minimize(dm.sum((x - 0.3) ** 2) + 0.1 * y)
    r = m.solve(time_limit=30)
    assert not str(r.algorithm_route or "").startswith(PREFIX), r.algorithm_route
    assert r.status == "optimal"


def test_build_budget_is_inert_under_deterministic(monkeypatch):
    """#912/#1187: the build's share of the time left decides which reduced model is
    solved, so under ``deterministic`` it is the whole role-1 remainder."""
    monkeypatch.delenv("DISCOPT_DETERMINISTIC", raising=False)
    assert not PA._deterministic({})
    assert PA._role2_build_budget(2.5, 10.0, PA._deterministic({})) == 2.5
    assert PA._deterministic({"deterministic": True})
    assert PA._role2_build_budget(2.5, 10.0, True) == 10.0
    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "1")
    assert PA._deterministic({})


def test_presolve_false_declines(monkeypatch):
    """``solve(presolve=False)`` asks for the model as written; this route is a presolve."""
    calls = []
    monkeypatch.setattr(PA, "_decline_reason", lambda m: calls.append(m) or "probe")
    m = dm.Model("probe")
    assert PA.try_solve(m, {"presolve": False}, 0.0) is None
    assert calls == []
    assert PA.try_solve(m, {}, 0.0) is None
    assert len(calls) == 1


class _IdentityChain:
    def postsolve(self, x):
        return list(x)


def _two_col(const, sense="min"):
    m = dm.Model("probe")
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=-1.0, ub=5.0)
    obj = dm.exp(0.1 * x) + 3.0 * y + const
    m.minimize(obj) if sense == "min" else m.maximize(obj)
    return m


def test_objective_mismatch_is_caught_before_the_solve():
    """A reduced solve that returns a bound and no point is reported as is, so the
    objectives are compared at a lifted probe point before solving."""
    chain = _IdentityChain()
    assert PA._objective_mismatch(_two_col(1.0), _two_col(1.0), chain) is None
    assert "reduced" in PA._objective_mismatch(_two_col(1.0), _two_col(0.0), chain)
    assert PA._objective_mismatch(_two_col(1.0), _two_col(1.0, "max"), chain) is not None


# --- found by the full suite when the route became the default ------------------------


def test_a_whole_array_model_is_not_rebuilt(flag_on):
    """``model_from_repr`` has no form for slices and reductions; it raised."""
    m = dm.Model("arrays")
    x = m.continuous("x", shape=(3,), lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=-9.0, ub=9.0)
    m.subject_to(y == 2.0 * x[0] + 1.0)
    m.subject_to(dm.sum(x[:] ** 2) <= 2.0)
    m.minimize(dm.sum(dm.exp(x)) + y)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and verify_point(m, _flat(m, r.x)).ok
    assert not str(r.algorithm_route or "").startswith(PREFIX)


def test_every_column_fixed_with_a_row_left_over(flag_on):
    m = dm.Model("point")
    x = m.continuous("x", lb=1.0, ub=10.0)
    m.subject_to((x - 3.0) ** 2 <= 0.0)
    m.minimize(x)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == 3.0 and r.bound == 3.0


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("integer", [False, True])
def test_the_result_reports_what_the_plain_solve_reports(monkeypatch, sense, integer):
    """The route used to return a bare result: no duals, no bound source."""

    def build():
        m = _chain(sense)
        if integer:
            k = m.integer("k", lb=0, ub=3)
            m.subject_to(k + m._variables[0] >= 1.5)
        return m

    res = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(PA.FLAG, flag)
        res[flag] = build().solve(time_limit=30)
    off, on = res["0"], res["1"]
    assert str(on.algorithm_route).startswith(PREFIX)
    assert on.bound_source == off.bound_source and on.bound_valid == off.bound_valid
    assert on.termination == off.termination
    assert off.constraint_duals and set(on.constraint_duals) == set(off.constraint_duals)
    for name in ("constraint_duals", "bound_duals_lower", "bound_duals_upper"):
        a, b = getattr(on, name), getattr(off, name)
        for key in b:
            np.testing.assert_allclose(a[key], b[key], atol=1e-5, err_msg=f"{name}[{key}]")


def _network(convex: bool):
    """Two short chains of defined columns, one per term of a convex or nonconvex sum."""
    m = dm.Model("network")
    n = 6
    x = [[m.continuous(f"x{k}_{i}", lb=-5.0, ub=5.0) for i in range(n)] for k in range(2)]
    y = m.binary("y", shape=(2,))
    for k in range(2):
        for i in range(n - 1):
            m.subject_to(x[k][i + 1] == 0.9 * x[k][i] + 0.1)
        m.subject_to(x[k][0] <= 4.0 * y[k] - 1.0)
    m.subject_to(x[0][n - 1] + x[1][n - 1] >= 0.4)
    sign = 1.0 if convex else -1.0
    m.minimize((x[0][0] - 1.7) ** 2 + sign * (x[1][0] + 0.5) ** 2 + 0.8 * y[0] + y[1])
    return m


@pytest.mark.parametrize("convex", [True, False])
def test_a_large_convex_model_is_only_substituted(monkeypatch, convex):
    """#2895: no box is stored and no row dropped there; any other model gets the full pass."""
    monkeypatch.setenv(PA.FLAG, "0")
    off = _network(convex).solve(time_limit=60)
    monkeypatch.delenv(PA.FLAG)
    monkeypatch.setattr(PA, "_CONVEX_MIN_COLUMNS", 10)
    m = _network(convex)
    on = m.solve(time_limit=60)
    assert str(on.algorithm_route).startswith(PREFIX)
    assert ("presolve_apply/rounds" in on.solver_stats) is not convex
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, abs=1e-4)
    assert on.bound <= off.objective + 1e-6
    assert verify_point(m, _flat(m, on.x), with_objective=True).ok


@pytest.mark.parametrize("width", [3e-6, 2.4e-7])
def test_a_narrow_range_under_a_steep_objective_is_not_collapsed(monkeypatch, width):
    """Fixing a column restricts the model, so no width is a tolerance: ``x`` within 16 units
    of round-off was fixed at its middle and 1.72 was certified for an optimum of 0.29."""
    monkeypatch.delenv(PA.FLAG, raising=False)
    a = 1e9
    m = dm.Model("narrow")
    x = m.continuous("x", lb=a, ub=a + width)
    y = m.continuous("y", lb=0.0, ub=2.0)
    z = m.continuous("z", lb=-10.0, ub=10.0)
    m.subject_to(z == 2 * y + 1)
    m.subject_to(dm.exp(y) >= 1.5)
    m.minimize(1e6 * (dm.exp(x - a) - 1) + (y - 1) ** 2 + 0.1 * z)
    r = m.solve(time_limit=60)
    assert str(r.algorithm_route).startswith(PREFIX)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.29, abs=1e-4)
    assert r.bound <= 0.29 + 1e-6
