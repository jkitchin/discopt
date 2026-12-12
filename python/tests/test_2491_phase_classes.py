"""#2491: the heuristics-first phase on two classes where it found no point.

* Every constraint linear, some column integer (watercontamination0202/0303): the
  MILP of :func:`linear_rounding` keeps every row, so its point is feasible by
  itself. ``linear_rounding`` now returns it when no sub-NLP point is found, and
  the phase runs ``linear_rounding`` first on that class
  (``DISCOPT_HEUR_FIRST_LINEAR_ROWS``).
* No integer column (parabol5_2_2/2_3, elec200): :func:`feasibility_nlp` solves the
  rows with the objective dropped, run first on that class when switched on
  (``DISCOPT_HEUR_FEASIBILITY_NLP``, default OFF pending its panel).

Plus the vectorized :func:`check_variable_bounds`, which must return the verdict
and reason of the per-variable test it replaced.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


def _linear_rows_minlp():
    """Integer and continuous columns, every row linear, a nonlinear objective."""
    m = dm.Model("linrows")
    x = m.continuous("x", shape=(4,), lb=0.0, ub=10.0)
    y = m.integer("y", shape=(3,), lb=0, ub=5)
    m.subject_to(x[0] + x[1] + y[0] >= 3.0)
    m.subject_to(x[2] - 2.0 * y[1] <= 1.0)
    m.subject_to(y[0] + y[1] + y[2] == 4)
    m.subject_to(x[3] + y[2] >= 2.5)
    m.minimize(dm.exp(0.1 * x[0]) + (x[1] - 2.0) ** 2 + x[2] * x[3] + y[0] * y[1])
    return m


def _sphere_points():
    """Points on the unit sphere minimising the inverse-distance energy: at the box
    midpoint every point is the origin, where the objective is singular."""
    m = dm.Model("sphere")
    n = 4
    p = m.continuous("p", shape=(n, 3), lb=-1.0, ub=1.0)
    for i in range(n):
        m.subject_to(p[i, 0] ** 2 + p[i, 1] ** 2 + p[i, 2] ** 2 == 1.0)
    m.minimize(
        dm.sum(
            1.0
            / dm.sqrt(
                (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2
            )
            for i in range(n)
            for j in range(i + 1, n)
        )
    )
    return m


# ------------------------------------------------------------- linear_rounding
def test_linear_rounding_returns_the_milp_point_when_no_sub_nlp_does(monkeypatch):
    from discopt._relax import primal_heuristics as ph
    from discopt.validation.feasibility import verify_point

    m = _linear_rows_minlp()
    calls = []

    def no_point(*a, **k):
        calls.append(1)
        return None

    monkeypatch.setattr(ph, "subnlp", no_point)
    r = H.linear_rounding(m, start=H._clipped_midpoint(m), time_limit=30)
    assert r.status == "found", r.reason
    assert r.stats["milp_point_feasible"] is True
    assert r.stats["start"] == "milp_point"
    # Only the polish from the MILP's point runs once that point is feasible.
    assert len(calls) == 1
    assert verify_point(m, r.x_flat).ok


def test_linear_rounding_returns_the_milp_point_with_no_time_for_a_sub_nlp(monkeypatch):
    from discopt._relax import primal_heuristics as ph

    m = _linear_rows_minlp()
    real = ph._linear_rounding_milp
    calls = []

    def milp_then_late(model, ref, int_mask, deadline, **_kw):
        x = real(model, ref, int_mask, None)
        # The MILP returns at its own deadline; make the call's deadline pass too.
        monkeypatch.setattr(ph, "_now", lambda: float("inf"))
        return x

    monkeypatch.setattr(ph, "_linear_rounding_milp", milp_then_late)
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: calls.append(1))
    st: dict = {}
    out = ph.linear_rounding(
        m,
        H._clipped_midpoint(m),
        evaluator=H._evaluator(m),
        backend=H._backend({}),
        deadline=1e18,
        stats=st,
    )
    assert out is not None, st
    assert st["stop"] == "time limit" and not calls


# ---------------------------------------------------------- the phase schedule
def test_schedule_by_class(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    assert S._heur_first_base_schedule(_linear_rows_minlp()) == S._HEUR_FIRST_LINEAR_ROWS_SCHEDULE
    assert S._HEUR_FIRST_LINEAR_ROWS_SCHEDULE[0] == ("linear_rounding", 1.0)
    assert S._heur_first_base_schedule(_sphere_points()) == S._HEUR_FIRST_CONTINUOUS_SCHEDULE
    assert S._HEUR_FIRST_CONTINUOUS_SCHEDULE[0][0] == "feasibility_nlp"
    nonlinear_row = _linear_rows_minlp()
    x = nonlinear_row._variables[0]
    nonlinear_row.subject_to(x[0] * x[1] <= 50.0)
    assert S._heur_first_base_schedule(nonlinear_row) == S._HEUR_FIRST_SCHEDULE
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", "0")
    assert S._heur_first_base_schedule(_linear_rows_minlp()) == S._HEUR_FIRST_SCHEDULE
    # Every schedule names the same heuristics, once each.
    names = sorted(h for h, _ in S._HEUR_FIRST_SCHEDULE)
    assert sorted(h for h, _ in S._HEUR_FIRST_LINEAR_ROWS_SCHEDULE) == names
    assert sorted(h for h, _ in S._HEUR_FIRST_CONTINUOUS_SCHEDULE) == sorted(
        names + ["feasibility_nlp"]
    )


def test_phase_runs_linear_rounding_first_on_linear_rows(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    # Main's pre-phase (LP-only undercover, the LP pump; #2492) runs before the
    # schedule under test; it is not the subject here.
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    order: list[str] = []
    for name, _ in S._HEUR_FIRST_SCHEDULE:
        real = getattr(H, name)

        def spy(*a, _real=real, _name=name, **k):
            order.append(_name)
            return _real(*a, **k)

        monkeypatch.setattr(H, name, spy)
    out = S._heur_first_point(_linear_rows_minlp(), 30.0)
    assert out is not None and out[2] == "linear_rounding"
    assert order == ["linear_rounding"]


# ------------------------------------------------------------- feasibility_nlp
def test_feasibility_nlp_is_default_on(monkeypatch):
    """Graduated on its section 5 panel (2026-12-11); ``off`` opts out."""
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS, SolverTuning

    monkeypatch.delenv("DISCOPT_HEUR_FEASIBILITY_NLP", raising=False)
    assert "feasibility_nlp" in HEURISTIC_KEYS
    assert "feasibility_nlp" not in DEFAULT_OFF_HEURISTICS
    assert SolverTuning().heuristic_runs("feasibility_nlp")
    monkeypatch.setenv("DISCOPT_HEUR_FEASIBILITY_NLP", "off")
    assert not SolverTuning().heuristic_runs("feasibility_nlp")


def test_feasibility_nlp_finds_a_point_where_the_objective_is_singular():
    from discopt.validation.feasibility import verify_point

    m = _sphere_points()
    r = H.feasibility_nlp(m, time_limit=30)
    assert r.status == "found", (r.reason, r.stats)
    vr = verify_point(m, r.x_flat, with_objective=True)
    assert vr.ok and np.isfinite(vr.objective)
    assert vr.objective == pytest.approx(r.objective)
    assert r.stats["start"] == "midpoint"


def test_feasibility_nlp_fixes_the_integers_and_restores_the_box():
    from discopt.validation.feasibility import verify_point

    m = _linear_rows_minlp()
    before = [(np.array(v.lb), np.array(v.ub)) for v in m._variables]
    start = H._clipped_midpoint(m)
    start[4:7] = [1.2, 2.0, 2.4]  # rounds to (1, 2, 2): y0 + y1 + y2 == 4 fails
    r = H.feasibility_nlp(m, start=start, time_limit=30)
    assert r.status != "found"
    start[4:7] = [0.8, 1.7, 1.4]  # rounds to (1, 2, 1): every row can hold
    r = H.feasibility_nlp(m, start=start, time_limit=30)
    assert r.status == "found", (r.reason, r.stats)
    assert np.allclose(r.x_flat[4:7], [1, 2, 1])
    assert verify_point(m, r.x_flat).ok
    for v, (lb, ub) in zip(m._variables, before):
        assert np.array_equal(v.lb, lb) and np.array_equal(v.ub, ub)


def test_zero_objective_proxy():
    m = _sphere_points()
    ev = H._evaluator(m)
    z = H._ZeroObjective(ev)
    x = np.linspace(-0.9, 0.9, ev.n_variables)
    lam = np.linspace(1.0, 2.0, ev.n_constraints)
    assert z.evaluate_objective(x) == 0.0
    assert not np.any(z.evaluate_gradient(x))
    assert np.array_equal(z.evaluate_constraints(x), ev.evaluate_constraints(x))
    assert z.variable_bounds[0].shape == ev.variable_bounds[0].shape
    assert np.allclose(
        z.evaluate_hessian_values(x, 1.0, lam), ev.evaluate_hessian_values(x, 0.0, lam)
    )
    assert z.timing_bucket == ev.timing_bucket


def test_phase_runs_feasibility_nlp_first_when_switched_on(monkeypatch):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FEASIBILITY_NLP", "on")
    out = S._heur_first_point(_sphere_points(), 30.0)
    assert out is not None and out[2] == "feasibility_nlp"


# ------------------------------------------------------- check_variable_bounds
def _bounds_model():
    m = dm.Model("bounds")
    m.continuous("a", shape=(3,), lb=[0.0, -1.0, 2.0], ub=[1.0, 1.0, 1e4])
    m.integer("b", shape=(2, 2), lb=-3, ub=3)
    m.binary("c", shape=(2,))
    m.continuous("d", lb=-np.inf, ub=5.0)
    m.integer("e", lb=99990, ub=100000)
    return m


def _per_variable(model, x):
    from discopt.validation.feasibility import VerifyResult, _check_one_variable

    off = 0
    for v in model._variables:
        k = int(v.size)
        vals = x[off : off + k]
        if vals.shape[0] != k:
            return VerifyResult(False, None, f"length mismatch at variable {v.name!r}")
        res = _check_one_variable(v, vals)
        if not res.ok:
            return res
        off += k
    return VerifyResult(True)


def test_check_variable_bounds_matches_the_per_variable_test():
    from discopt.validation.feasibility import check_variable_bounds

    m = _bounds_model()
    n = H._n_vars(m)
    base = np.array([0.5, 0.0, 3.0, 1, -2, 0, 3, 0, 1, 4.0, 99995.0])
    assert base.size == n
    rng = np.random.default_rng(7)
    executed = 0
    cases = [base, base[:-2], base[:3], np.append(base, 7.0)]
    for _ in range(400):
        x = base.copy()
        for j in rng.choice(n, size=rng.integers(1, 3), replace=False):
            x[j] += rng.choice([-1e-7, 1e-7, 0.3, -0.5, 2.0, -7.0, 1e-4, 0.5])
        cases.append(x)
    for x in cases:
        got = check_variable_bounds(m, x)
        want = _per_variable(m, x)
        assert (got.ok, got.reason) == (want.ok, want.reason), x
        executed += 1
    oks = sum(check_variable_bounds(m, x).ok for x in cases)
    assert executed == len(cases) and 0 < oks < executed


def _leaf_model():
    m = dm.Model("leaf2491")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x + y >= 1.5)
    m.minimize((x - 0.3) ** 2 + y)
    return m


@pytest.mark.parametrize(
    "flag, first",
    [(None, "limited-memory"), ("1", "limited-memory"), ("0", None)],
)
def test_nl_dive_leaf_tries_limited_memory_first(monkeypatch, flag, first):
    """The leaf NLP's first attempt is the limited-memory Hessian (#2491); ``=0``
    restores the defaults first."""
    if flag is None:
        monkeypatch.delenv("DISCOPT_NL_DIVE_LBFGS_FIRST", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_NL_DIVE_LBFGS_FIRST", flag)
    from discopt.solvers.nlp_backend import get_nlp_solver

    inner = get_nlp_solver("auto")
    seen = []

    def backend(evaluator, x0, *a, options=None, **k):
        seen.append(dict(options or {}))
        return inner(evaluator, x0, *a, options=options, **k)

    r = H.nl_dive(_leaf_model(), time_limit=20.0, backend=backend)
    assert r.status == "found", r.reason
    assert seen, "no leaf NLP ran"
    assert seen[0].get("hessian_approximation") == first
    # The first attempt gets half the time left, the last all of it.
    assert seen[0]["max_wall_time"] <= 10.0 + 1e-9


# ---------------------------------------------------------------- SOS pinning
def _sos_model():
    """Pick one size per slot (SOS1 over each slot's members, a one-hot row), cover a
    demand with a nonlinear row; the relaxation spreads every slot across sizes."""
    m = dm.Model("sos2491")
    s = m.continuous("s", shape=(2, 4), lb=0.0, ub=1.0)
    q = m.continuous("q", shape=(2,), lb=0.0, ub=10.0)
    caps = np.array([1.0, 2.0, 3.0, 4.0])
    for i in range(2):
        m.subject_to(dm.sum(s[i, j] for j in range(4)) == 1.0)
        m.subject_to(q[i] <= dm.sum(caps[j] * s[i, j] for j in range(4)))
        m.sos1([s[i, j] for j in range(4)], name=f"slot{i}")
    m.subject_to(q[0] * q[1] >= 5.0)
    m.minimize(dm.sum(caps[j] * (s[0, j] + s[1, j]) for j in range(4)) + 0.01 * (q[0] + q[1]))
    return m


def test_sos_zero_columns_keeps_the_largest_member():
    from discopt._relax.primal_heuristics import _sos_zero_columns

    m = _sos_model()
    x = np.zeros(10)
    x[:8] = [0.1, 0.5, 0.3, 0.1, 0.0, 0.0, 0.6, 0.4]
    cols = set(_sos_zero_columns(m, x).tolist())
    assert cols == {0, 2, 3, 4, 5, 7}


def test_subnlp_completion_respects_sos1():
    from discopt._relax import primal_heuristics as ph
    from discopt.validation.feasibility import verify_point

    m = _sos_model()
    x = np.zeros(10)
    x[:8] = [0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4]
    x[8:] = [2.0, 2.5]
    out = ph.subnlp(m, x)
    assert out is not None
    assert verify_point(m, out[0]).ok
    # Each slot kept its largest member (column 3 and column 7).
    assert out[0][3] == pytest.approx(1.0) and out[0][7] == pytest.approx(1.0)


# ------------------------------------------------------------ start repair
def _lmtd_model():
    """A log-mean-temperature-style row, 0/0 at the box midpoint (beuster's class)."""
    m = dm.Model("lmtd2491")
    t = m.continuous("t", shape=(3,), lb=0.0, ub=10.0)
    k = m.integer("k", lb=0, ub=3)
    m.subject_to(dm.log((t[0] - t[2]) / (t[1] - t[2])) >= 0.2)
    m.subject_to(t[1] - t[2] >= 1.0)
    m.subject_to(t[0] + k >= 6.0)
    m.minimize(t[0] + 2.0 * k)
    return m


def test_finite_start_moves_off_an_undefined_midpoint():
    from discopt._relax.primal_heuristics import _finite_start

    m = _lmtd_model()
    ev = H._evaluator(m)
    mid = H._clipped_midpoint(m)
    with np.errstate(all="ignore"):
        assert not np.all(np.isfinite(ev.evaluate_constraints(mid)))
    x = _finite_start(ev, mid, frozen=np.array([False, False, False, True]))
    assert np.all(np.isfinite(ev.evaluate_constraints(x)))
    assert x[3] == mid[3]  # a frozen column is not moved
    # deterministic
    assert np.array_equal(x, _finite_start(ev, mid, frozen=np.array([False] * 3 + [True])))
    # already finite: unchanged object values
    assert np.array_equal(_finite_start(ev, x), x)


def _strict_backend(calls):
    """POUNCE as it behaves on beuster: ``ERROR`` before a step when a row is
    undefined at the start, the real solve otherwise."""
    from discopt.solvers import NLPResult, SolveStatus
    from discopt.solvers.nlp_pounce import solve_nlp

    def backend(evaluator, x0, **kw):
        with np.errstate(all="ignore"):
            g = evaluator.evaluate_constraints(np.asarray(x0, dtype=float))
        calls.append(bool(np.all(np.isfinite(g))))
        if not calls[-1]:
            return NLPResult(status=SolveStatus.ERROR, x=np.asarray(x0), iterations=0)
        return solve_nlp(evaluator, x0, **kw)

    return backend


@pytest.mark.parametrize("repair, found", [("1", True), ("0", False)])
def test_subnlp_retries_from_a_finite_start(monkeypatch, repair, found):
    pytest.importorskip("pounce")
    from discopt._relax import primal_heuristics as ph
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv("DISCOPT_NLP_START_REPAIR", repair)
    m = _lmtd_model()
    calls: list = []
    out = ph.subnlp(m, H._clipped_midpoint(m), backend=_strict_backend(calls))
    assert calls[0] is False
    assert (out is not None) is found
    if found:
        assert calls == [False, True]
        assert verify_point(m, out[0]).ok
    else:
        assert calls == [False]


@pytest.mark.parametrize("repair", ["1", "0"])
def test_shared_start_is_moved_off_an_undefined_midpoint(monkeypatch, repair):
    monkeypatch.setenv("DISCOPT_NLP_START_REPAIR", repair)
    m = _lmtd_model()
    ev = H._evaluator(m)
    seen: list = []

    def backend(evaluator, x0, **kw):
        seen.append(np.asarray(x0, dtype=float).copy())
        from discopt.solvers import NLPResult, SolveStatus

        return NLPResult(status=SolveStatus.ERROR, x=np.asarray(x0), iterations=5)

    x, how = H._relaxation_start(m, ev, backend, None)
    assert how == "midpoint"
    with np.errstate(all="ignore"):
        finite = bool(np.all(np.isfinite(ev.evaluate_constraints(seen[0]))))
    assert finite is (repair == "1")
    assert np.array_equal(x, seen[0])


def test_subnlp_retry_shares_one_cap(monkeypatch):
    """The undefined start gets a short slice and the repaired start what is left:
    two attempts never take two full caps (routing: two 4.76 s NLPs on a 5 s cap)."""
    from discopt._relax import primal_heuristics as ph
    from discopt.solvers import NLPResult, SolveStatus

    monkeypatch.setenv("DISCOPT_NLP_START_REPAIR", "1")
    clock = [0.0]
    monkeypatch.setattr(ph, "_now", lambda: clock[0])
    caps: list = []

    def backend(evaluator, x0, options=None, **kw):
        cap = options["max_wall_time"]
        caps.append(cap)
        clock[0] += cap  # burn the whole cap, as POUNCE does before -13
        return NLPResult(status=SolveStatus.ERROR, x=np.asarray(x0), iterations=0)

    m = _lmtd_model()
    ph.subnlp(m, H._clipped_midpoint(m), backend=backend, nlp_options={"max_wall_time": 8.0})
    assert len(caps) == 2
    assert caps[0] == pytest.approx(1.0)
    assert sum(caps) == pytest.approx(8.0)


@pytest.mark.parametrize("polish", ["1", "0"])
def test_feasibility_nlp_polishes_its_point_with_the_objective(monkeypatch, polish):
    """The feasibility NLP drops the objective, so its point is only feasible; the
    polish re-solves from it with the objective and keeps the better verified point
    (elec200: 20017.5 -> 18439.0)."""
    pytest.importorskip("pounce")
    monkeypatch.setenv("DISCOPT_FEASIBILITY_NLP_POLISH", polish)
    m = dm.Model("polish")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.continuous("y", lb=0.0, ub=10.0)
    m.subject_to(x * y >= 4.0)
    m.minimize(x + y)
    r = H.feasibility_nlp(m, time_limit=10.0)
    assert r.status == "found"
    if polish == "1":
        assert r.objective == pytest.approx(4.0, abs=1e-4)
        assert r.stats["polish_kept"] is True
    else:
        assert r.objective > 4.5  # feasible only: 13.55 measured
        assert "polish" not in r.stats


def test_polish_never_returns_a_worse_point(monkeypatch):
    from discopt.solvers import NLPResult, SolveStatus

    monkeypatch.setenv("DISCOPT_FEASIBILITY_NLP_POLISH", "1")
    m = dm.Model("polish_worse")
    x = m.continuous("x", lb=0.0, ub=10.0)
    m.subject_to(x * x >= 4.0)
    m.minimize(x)
    real = H._backend

    def backend_factory(*a, **k):
        be = real(*a, **k)

        def be2(evaluator, x0, options=None, **kw):
            if (options or {}).get("hessian_approximation") == "limited-memory":
                return NLPResult(status=SolveStatus.OPTIMAL, x=np.array([9.0]), iterations=3)
            return be(evaluator, x0, options=options, **kw)

        return be2

    monkeypatch.setattr(H, "_backend", backend_factory)
    r = H.feasibility_nlp(m, time_limit=10.0)
    assert r.status == "found" and r.objective < 9.0
    assert r.stats["polish_kept"] is False


# ------------------------------------------------- the merge with #2492's pre-phase
def _mixed_model():
    """Integer columns and a nonlinear row: the general schedule."""
    m = _linear_rows_minlp()
    x = m._variables[0]
    m.subject_to(x[0] * x[1] <= 50.0)
    return m


@pytest.mark.parametrize("which, pre", [("linear", False), ("continuous", False), ("mixed", True)])
def test_lp_only_undercover_runs_ahead_only_on_the_general_schedule(monkeypatch, which, pre):
    """#2492's pre-start heuristics run on the general schedule only: on parabol5_2_2
    (no integer column) LP-only undercover took the whole phase, and on
    watercontamination0202 (all rows linear) it ran 19.8 s of a 9 s phase."""
    import discopt.solver as S
    from discopt.heuristics import HeuristicResult

    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "1")
    calls: list = []

    def fake(name):
        def run(model, **kw):
            calls.append((name, kw.get("lp_reference")))
            return HeuristicResult(name, "not_found", reason="fake")

        return run

    for name in {n for n, _ in S._HEUR_FIRST_SCHEDULE} | {"lp_feasibility_pump", "feasibility_nlp"}:
        monkeypatch.setattr(H, name, fake(name))
    m = {"linear": _linear_rows_minlp, "continuous": _sphere_points, "mixed": _mixed_model}[which]()
    S._heur_first_point(m, 30.0)
    assert (("undercover", "only") in calls) is pre
    if not pre:
        first = S._heur_first_base_schedule(m)[0][0]
        assert calls[0][0] == first


@pytest.mark.parametrize("linear", [True, False])
def test_linear_rows_milp_gets_the_budget_only_when_every_row_is_linear(monkeypatch, linear):
    from discopt._relax import primal_heuristics as ph
    from discopt.solvers import milp_simplex

    seen: list = []
    real = milp_simplex.solve_milp

    def spy(*a, **k):
        seen.append(k.get("time_limit"))
        return real(*a, **k)

    monkeypatch.setattr(milp_simplex, "solve_milp", spy)
    m = _linear_rows_minlp()
    if not linear:
        x = m._variables[0]
        m.subject_to(x[0] * x[1] <= 50.0)
    ev = H._evaluator(m)
    now = ph._now()
    ph._linear_rounding_milp(
        m,
        H._clipped_midpoint(m),
        ph._get_integer_mask(m),
        now + 0.5,
        all_linear_deadline=now + 50.0,
        n_rows=int(ev.n_constraints),
    )
    assert seen
    assert (seen[0] > 10.0) is linear


@pytest.mark.parametrize("timed_out", [True, False])
def test_nl_dive_reports_a_dive_cut_short_as_a_time_limit(timed_out, monkeypatch):
    """A dive whose time share ran out before any leaf ended at a time limit, so the
    phase's second pass can rerun it with a larger cap; a dive that exhausted its
    search without a leaf found nothing (#2491, primary after the pre-phase)."""
    import discopt._repr_cache as RC

    real = RC.readonly_model_repr

    class _Repr:
        def __init__(self, rep):
            self._rep = rep

        def __getattr__(self, name):
            return getattr(self._rep, name)

        def nl_dive(self, *a):
            return [], {"timed_out": timed_out, "nodes": 3}

    monkeypatch.setattr(RC, "readonly_model_repr", lambda m: _Repr(real(m)))
    m = _mixed_model()
    r = H.nl_dive(m, time_limit=5.0)
    assert r.status == ("time_limit" if timed_out else "not_found")
    assert r.x_flat is None
