"""#2441 item 5: the MPEC heuristic for binary MINLP, ported from SCIP's ``heur_mpec.c``.

Layer 1 (soundness), layer 2 (the method's invariants) and layer 3 (adversarial
models and SCIP's own successes) of ``docs/dev/minlp-primal-heuristics-plan.md``.
Before this change ``discopt._relax.mpec_heuristic`` and ``discopt.heuristics.mpec``
did not exist.

The invariants are checked against instruments that do not share the heuristic's
code path: ``verify_point`` for every point, a recording backend that sees each
regularized NLP exactly as the solver does (its bounds and its returned point), finite
differences for the regularized evaluator's derivatives, and a scripted backend that
drives SCIP's state machine through every branch.
"""

from __future__ import annotations

import math
import os
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import mpec_heuristic as mp
from discopt.modeling import from_nl
from discopt.solvers import NLPResult, SolveStatus
from discopt.validation.feasibility import verify_point

CORPUS = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _corpus(name):
    return from_nl(os.path.join(CORPUS, f"{name}.nl"))


def _facility():
    """Binary MINLP whose relaxation is fractional: open ``y`` to ship ``x <= 4 y``,
    a convex cost in ``x`` and a fixed cost per opened site."""
    m = dm.Model("mp_fac")
    y = [m.binary(f"y{i}") for i in range(3)]
    x = [m.continuous(f"x{i}", lb=0, ub=4) for i in range(3)]
    for i in range(3):
        m.subject_to(x[i] <= 4 * y[i])
    m.subject_to(x[0] + x[1] + x[2] >= 5)
    m.minimize(sum((i + 1) * x[i] * x[i] for i in range(3)) + 3 * (y[0] + y[1] + y[2]))
    return m


def _infeasible():
    """``y0 + y1 >= 1.5`` with ``y0*y1 <= 0.5`` and binaries: no point exists."""
    m = dm.Model("mp_infeasible")
    y0 = m.binary("y0")
    y1 = m.binary("y1")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(y0 + y1 >= 1.5)
    m.subject_to(y0 * y1 + x * x <= 0.5)
    m.minimize(x)
    return m


def _run(m, deadline=None, **kw):
    st = mp.MpecStats()
    d = time.perf_counter() + 60.0 if deadline is None else deadline
    pts = list(mp.mpec(m, d, stats=st, **kw))
    return pts, st


#: Corpus binary MINLPs the heuristic solves fast: a point from the first NLP
#: (ex1221, tspn05), from the end of a theta ladder (syn05hfsg) and alan.
CORPUS_FOUND = ["ex1221", "tspn05", "syn05hfsg", "alan"]


# --------------------------------------------------------------------------- layer 1


@pytest.mark.parametrize("build", [_facility, _infeasible])
def test_every_point_the_heuristic_reports_is_verified(build):
    m = build()
    r = heuristics.mpec(m, time_limit=60)
    if r.status == "found":
        assert r.verified
        assert verify_point(m, r.x_flat).ok
    else:
        assert r.x_flat is None


def test_the_infeasible_model_yields_no_verified_point():
    m = _infeasible()
    pts, st = _run(m)
    assert st.nlp_solves >= 1
    assert not any(verify_point(m, p).ok for p in pts)
    assert heuristics.mpec(m, time_limit=60).status != "found"


@pytest.mark.parametrize("name", CORPUS_FOUND)
def test_corpus_points_verify(name):
    m = _corpus(name)
    r = heuristics.mpec(m, time_limit=60)
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok


@pytest.mark.parametrize("name", ["syn05hfsg", "ex1221"])
def test_points_pass_scips_absolute_check(name):
    """The independent oracle: SCIP's ``SCIPcheckSol`` (absolute 1e-6, its own .nl
    reader) accepts every point the heuristic reports found."""
    pyscipopt = pytest.importorskip("pyscipopt")
    path = os.path.join(CORPUS, f"{name}.nl")
    m = from_nl(path)
    r = heuristics.mpec(m, time_limit=60)
    assert r.status == "found", r.reason
    s = pyscipopt.Model()
    s.hideOutput()
    s.readProblem(path)
    sol = s.createSol()
    x = dict(zip([v.name for v in m._variables], r.x_flat.tolist()))
    checked = 0
    linear = 0.0
    epi = None
    for v in s.getVars():
        if v.name == "nlobjvar":
            epi = v
            continue
        val = v.getLbOriginal() if v.name == "objconstant" else x["x" + v.name[1:]]
        s.setSolVal(sol, v, val)
        linear += v.getObj() * val
        checked += v.name != "objconstant"
    if epi is not None:
        s.setSolVal(sol, epi, (r.objective - linear) / epi.getObj())
    assert checked == len(x)
    assert s.checkSol(sol, completely=True, original=True)


def test_model_is_not_modified():
    m = _corpus("syn05hfsg")
    before = [(v.lb.copy(), v.ub.copy()) for v in m._variables]
    n_cons = len(m._constraints)
    _run(m)
    assert len(m._constraints) == n_cons
    for v, (lo, hi) in zip(m._variables, before):
        np.testing.assert_array_equal(v.lb, lo)
        np.testing.assert_array_equal(v.ub, hi)


# --------------------------------------------------------------------------- layer 2


class _Recorder:
    """The real NLP backend, recording each regularized solve as the solver saw it."""

    def __init__(self):
        from discopt.solvers.nlp_backend import get_nlp_solver

        self._fn = get_nlp_solver("auto")
        self.calls = []

    def __call__(self, ev, x0, constraint_bounds=None, options=None):
        res = self._fn(ev, x0, constraint_bounds=constraint_bounds, options=options)
        if isinstance(ev, mp._ScholtesEvaluator):
            lb, ub = (np.asarray(v, dtype=float).copy() for v in ev.variable_bounds)
            self.calls.append((list(constraint_bounds), lb, ub, res))
        return res


@pytest.mark.parametrize("name", ["syn05hfsg", "heatexch_gen1"])
def test_each_solve_is_scholtes_regularization_at_its_theta(name):
    """Every regularized NLP carries ``z_k - z_k^2 <= theta`` on exactly the free
    binaries, ``theta`` follows ``0.125 * 0.5^k`` with ``k`` the feasible solves
    before it, and a feasible point lies in Scholtes's set: ``min(z, 1-z) <=
    (1 - sqrt(1 - 4 theta)) / 2``, the two disjoint pieces of ``[0, 1]``. Wrong if the
    rows were on the wrong columns, theta shrank after an infeasible solve, or the
    rows were dropped (then the first NLP's point would be the fractional relaxation)."""
    m = _corpus(name)
    rec = _Recorder()
    # From the NLP relaxation's point (the standalone default), as in the solve.
    r = heuristics.mpec(m, time_limit=60, backend=rec)
    trace, nlp_solves = r.stats["trace"], r.stats["nlp_solves"]
    from discopt._relax.primal_heuristics import _get_variable_bounds
    from discopt.validation.feasibility import model_integer_mask

    lb, ub = _get_variable_bounds(m)
    binary = np.flatnonzero(np.asarray(model_integer_mask(m), bool) & (ub - lb > 0.5))
    assert len(rec.calls) == nlp_solves >= 2
    n_rows = len(rec.calls[0][0])
    nb = binary.size
    checked = 0
    for k, ((bounds, blb, bub, res), entry) in enumerate(zip(rec.calls, trace)):
        theta = entry[0]
        assert len(bounds) == n_rows
        assert all(lo == -math.inf and hi == theta for lo, hi in bounds[-nb:])
        n_feasible_before = sum(1 for e in trace[:k] if e[4] == "shrink")
        assert theta == pytest.approx(mp.INIT_THETA * mp.SIGMA**n_feasible_before)
        if entry[1] in ("locopt", "feasible"):
            z = np.asarray(res.x)[binary]
            assert np.all(z - z * z <= theta + 1e-6)
            assert np.max(np.minimum(z, 1 - z)) <= (1 - math.sqrt(1 - 4 * theta)) / 2 + 1e-6
            checked += 1
    assert checked >= 1


def test_the_sequence_converges_to_binaries():
    """syn05hfsg's NLPs stay feasible while theta halves: the largest binary
    violation falls with theta, down to the sub-NLP trigger, where the rounded
    point is offered and verifies."""
    m = _corpus("syn05hfsg")
    pts, st = _run(m)
    viol = [e[2] for e in st.trace]
    assert [e[4] for e in st.trace[:-1]] == ["shrink"] * (len(st.trace) - 1)
    assert all(b < a for a, b in zip(viol, viol[1:]))
    assert viol[-1] <= mp.SUBNLP_TRIGGER
    assert st.subnlp_calls == 1 and st.stop == "sub-NLP found a point"
    assert verify_point(m, pts[-1]).ok


def test_regularized_evaluator_derivatives_match_finite_differences():
    """The wrapper's Jacobian and Lagrangian Hessian (cutoff row included) against
    central differences of its own rows."""
    m = _facility()
    from discopt._relax.primal_heuristics import cached_evaluator

    ev = cached_evaluator(m)
    reg = mp._ScholtesEvaluator(ev, np.array([0, 1, 2]), 7.0, None)
    rng = np.random.default_rng(3)
    x = rng.uniform(0.1, 0.9, ev.n_variables)
    r, c = reg.jacobian_structure()
    jac = np.zeros((reg.n_constraints, ev.n_variables))
    np.add.at(jac, (r, c), reg.evaluate_jacobian_values(x))
    np.testing.assert_allclose(jac, reg.evaluate_jacobian(x), atol=1e-12)
    h = 1e-6
    fd = np.zeros_like(jac)
    for j in range(ev.n_variables):
        e = np.zeros_like(x)
        e[j] = h
        fd[:, j] = (reg.evaluate_constraints(x + e) - reg.evaluate_constraints(x - e)) / (2 * h)
    np.testing.assert_allclose(jac, fd, atol=1e-6)
    lam = rng.normal(size=reg.n_constraints)

    def lag_grad(z):
        return 0.5 * ev.evaluate_gradient(z) + reg.evaluate_jacobian(z).T @ lam

    hfd = np.zeros((ev.n_variables, ev.n_variables))
    for j in range(ev.n_variables):
        e = np.zeros_like(x)
        e[j] = h
        hfd[:, j] = (lag_grad(x + e) - lag_grad(x - e)) / (2 * h)
    full = reg.evaluate_lagrangian_hessian(x, 0.5, lam)
    np.testing.assert_allclose(full, hfd, atol=1e-5)
    hr, hc = reg.hessian_structure()
    lower = np.zeros_like(full)
    np.add.at(lower, (hr, hc), reg.evaluate_hessian_values(x, 0.5, lam))
    np.testing.assert_allclose(np.tril(lower), np.tril(full), atol=1e-12)


def test_cutoff_is_scips():
    # (1 - minimprove) UB + minimprove LB, capped by UB - sumepsilon.
    assert mp._cutoff(100.0, 0.0) == pytest.approx(99.0)
    assert mp._cutoff(100.0, None) == pytest.approx(99.0)
    assert mp._cutoff(-100.0, None) == pytest.approx(-101.0)
    assert mp._cutoff(1e-7, 0.0) == pytest.approx(1e-7 - 1e-6)
    assert mp._cutoff(None, 0.0) is None


def test_cost_estimate_counts_linear_columns_and_nonlinear_nodes():
    m = dm.Model("cost")
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    z = m.binary("z")
    m.subject_to(x + 2 * y + z <= 3)  # linear: 3 columns
    m.subject_to(x + x * y <= 1)  # x linear (1) + x*y: 3 nodes -> 9
    m.minimize(x + y)  # linear objective: not a row
    assert mp.nlp_cost_per_iteration(m) == pytest.approx(3 + 1 + 9)
    # SCIP's canonical form: pow(sum(c, -x/sum(c, c z)), 2) is 6 nodes -- constants
    # are not nodes and the coefficient 0.5 is folded into the inner sum.
    m.subject_to((2 - x / (0.5 + 0.5 * z)) ** 2 <= 1)
    assert mp.nlp_cost_per_iteration(m) == pytest.approx(3 + 1 + 9 + 3 * 6)


# ------------------------------------------------------------- SCIP's state machine


class _Scripted:
    """A backend returning scripted results for the regularized NLPs (and failing
    every sub-NLP), recording each start point and box."""

    def __init__(self, script):
        self.script = list(script)
        self.starts = []
        self.boxes = []

    def __call__(self, ev, x0, constraint_bounds=None, options=None):
        if not isinstance(ev, mp._ScholtesEvaluator):  # a sub-NLP
            return NLPResult(status=SolveStatus.ERROR, x=None)
        self.starts.append(np.asarray(x0, dtype=float).copy())
        lb, ub = (np.asarray(v, dtype=float).copy() for v in ev.variable_bounds)
        self.boxes.append((lb, ub))
        if not self.script:  # past the script: an NLP error ends the loop
            return NLPResult(status=SolveStatus.ERROR, x=None)
        status, raw, x = self.script.pop(0)
        return NLPResult(status=status, x=np.asarray(x, float), iterations=3, raw_status=raw)


def _two_binaries():
    m = dm.Model("sm")
    a = m.binary("a")
    b = m.binary("b")
    c = m.continuous("c", lb=0, ub=1)
    m.subject_to(a + b + c >= 0.5)
    m.minimize(c + a + b)
    return m


_OPT = (SolveStatus.OPTIMAL, 0)
_INF = (SolveStatus.ERROR, 2)  # Ipopt Infeasible_Problem_Detected


def test_state_machine_reinit_fix_stop():
    """Infeasible with a violated regularization row: re-start every binary at the
    opposite of its rounding; again: fix the violating ones there; again: stop."""
    m = _two_binaries()
    pt = [0.7, 0.02, 0.3]  # a violates z - z^2 <= 0.125 (0.21), b does not
    be = _Scripted([(*_INF, pt), (*_INF, pt), (*_INF, pt)])
    pts, st = _run(m, backend=be, x_start=np.array([0.5, 0.5, 0.5]))
    assert [e[4] for e in st.trace] == ["reinit", "fix", "stop"]
    assert st.stop == "fixing did not resolve the infeasibility"
    np.testing.assert_allclose(be.starts[1][:2], [0.0, 1.0])  # both flipped
    lb, ub = be.boxes[2]
    assert lb[0] == ub[0] == 0.0  # a fixed at the far end
    assert (lb[1], ub[1]) == (0.0, 1.0)  # b free
    assert st.fixed == [[(0, 0.0)]]
    assert pts == []


def test_state_machine_feasible_after_fix_releases_and_shrinks():
    m = _two_binaries()
    pt = [0.7, 0.02, 0.3]
    feas = [0.9, 0.05, 0.0]
    be = _Scripted([(*_INF, pt), (*_INF, pt), (*_OPT, feas), (*_INF, pt)])
    _, st = _run(m, backend=be, x_start=np.array([0.5, 0.5, 0.5]))
    assert [e[4] for e in st.trace][:3] == ["reinit", "fix", "shrink"]
    assert st.unfixings == 1
    lb, ub = be.boxes[3]
    assert (lb[0], ub[0]) == (0.0, 1.0)  # released
    np.testing.assert_allclose(be.starts[3], feas)  # restarted from the feasible point
    assert st.trace[3][0] == pytest.approx(mp.INIT_THETA * mp.SIGMA)
    # Re-init is available again after a feasible solve: the fourth is a reinit.
    assert st.trace[3][4] == "reinit"


def test_state_machine_infeasible_with_regularization_satisfied_stops():
    m = _two_binaries()
    be = _Scripted([(*_INF, [0.01, 0.99, 0.2])])
    _, st = _run(m, backend=be)
    assert st.stop == "NLP infeasible with the regularization satisfied"
    assert st.nlp_solves == 1


def test_state_machine_unknown_status_stops():
    m = _two_binaries()
    be = _Scripted([(SolveStatus.ITERATION_LIMIT, -1, [0.5, 0.5, -3.0])])
    _, st = _run(m, backend=be)
    assert st.stop == "NLP neither solved nor feasible"


def test_state_machine_cost_budget_triggers_the_subnlp_and_stops():
    m = _two_binaries()
    be = _Scripted([(*_OPT, [0.6, 0.4, 0.0])])
    _, st = _run(m, backend=be, max_nlp_cost=1.0)
    assert st.cost_left <= 0.0 and st.subnlp_calls == 1
    assert st.stop == "NLP cost budget spent"


def test_state_machine_integral_point_is_offered():
    m = _two_binaries()
    be = _Scripted([(*_OPT, [1.0, 1e-8, 0.0])])
    pts, st = _run(m, backend=be)
    assert st.stop == "binaries integral" and len(pts) == 1
    assert verify_point(m, pts[0]).ok


# --------------------------------------------------------------------------- layer 3


def test_general_integers_are_declined():
    m = dm.Model("gen")
    n = m.integer("n", lb=0, ub=5)
    x = m.continuous("x", lb=0, ub=5)
    m.subject_to(x * x >= n)
    m.minimize(x + n)
    r = heuristics.mpec(m, time_limit=10)
    assert r.status == "declined" and "general integer" in r.reason


def test_a_model_without_binaries_is_declined():
    m = dm.Model("cont")
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    assert heuristics.mpec(m, time_limit=10).status == "declined"


def test_fixed_binaries_are_not_regularized():
    m = _facility()
    m._variables[0].lb = np.asarray(1.0)
    _, st = _run(m)
    assert st.n_binaries == 2


def test_unbounded_continuous_box():
    m = dm.Model("mp_unbounded")
    y = m.binary("y")
    x = m.continuous("x", lb=-1e20, ub=1e20)
    m.subject_to(x * x >= 2.3 * y)
    m.subject_to(x >= 0.5 - 10 * y)
    m.minimize(x * x + y)
    r = heuristics.mpec(m, time_limit=30)
    if r.status == "found":
        assert verify_point(m, r.x_flat).ok


def test_the_deadline_is_honoured():
    m = _corpus("heatexch_gen1")
    t0 = time.perf_counter()
    _, st = _run(m, deadline=time.perf_counter() + 0.3)
    # One NLP may run to its own wall cap (the time left) past the check.
    assert time.perf_counter() - t0 < 5.0
    assert st.stop in ("deadline", "NLP neither solved nor feasible", "NLP error") or st.iterations


def test_iteration_cap():
    _, st = _run(_corpus("syn05hfsg"), max_iter=2)
    assert st.nlp_solves == 2 and st.stop == "iteration limit"


def test_unknown_option_raises():
    with pytest.raises(TypeError, match="unknown options"):
        heuristics.mpec(_facility(), time_limit=5, bogus=1)
    with pytest.raises(ValueError, match="init_theta"):
        _run(_facility(), init_theta=0.3)
    with pytest.raises(ValueError, match="sigma"):
        _run(_facility(), sigma=1.0)


def test_incumbent_sets_the_cutoff():
    m = _corpus("syn05hfsg")
    first = heuristics.mpec(m, time_limit=60)
    assert first.status == "found"
    r = heuristics.mpec(m, incumbent=first, time_limit=60)
    # syn05hfsg is a maximisation: the cutoff is 1% better, in minimisation sense.
    assert r.stats["cutoff"] == pytest.approx(mp._cutoff(-first.objective, None))
    if r.status == "found":
        assert r.objective > first.objective


# --------------------------------------------------------------------------- solve


def test_default_on():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, SolverTuning

    assert "mpec" not in DEFAULT_OFF_HEURISTICS
    assert SolverTuning().heuristic_runs("mpec")


def test_off_opts_out():
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"mpec": False})
    assert "mpec" not in (r.solver_stats or {}).get("heuristics", {})


def test_on_runs_inside_the_solve_and_is_attributed():
    # tspn05 solves on the native spatial kernel, whose seed hosts the heuristic.
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"mpec": True})
    h = (r.solver_stats or {}).get("heuristics", {}).get("mpec")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
    assert r.status == "optimal"


def test_registered():
    assert "mpec" in heuristics.available()
    assert "mpec" in heuristics.SOLVE_KEYS


def test_the_subnlp_refutation_stays_inside_the_time_left(monkeypatch):
    """Regression: the sub-NLP's node-FBBT refutation ran to the solve's deadline,
    not the heuristic's (waterno2_18, #2431 set: 125.9 s standalone at a 30 s
    limit; 34.6 s after). Every sub-NLP call now passes ``bound_refutation``."""
    from discopt._relax import primal_heuristics as ph

    seen = []
    real = ph.subnlp

    def spy(*args, **kw):
        seen.append(kw.get("bound_refutation"))
        return real(*args, **kw)

    monkeypatch.setattr(ph, "subnlp", spy)
    _run(_corpus("syn05hfsg"))
    assert seen and all(seen)
