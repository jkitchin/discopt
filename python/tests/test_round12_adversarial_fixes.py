"""Regression tests for the twelfth adversarial round.

1. Complex arrays lost their imaginary part and the solve certified the wrong model.
2. Dates and time differences were read as plain numbers.
3. ``verify_point`` accepted masked and complex points.
4. Heuristics ignored misspelled variable names and accepted NaN options.
5. A local NLP circled an infeasible kink to its iteration limit, and the continuous
   multistart ran ahead of the nodes that proved infeasibility.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import heuristics as H
from discopt import solver, solver_tuning
from discopt.solvers import SolveStatus
from discopt.solvers import _nlp_stall_stop as stall
from discopt.solvers.nlp_pounce import solve_nlp
from discopt.validation.feasibility import verify_point

CPLX = np.array([1 + 2j, 1])
DATES = np.array(["2020-01-01", "2020-01-02"], dtype="M8[D]")
DELTAS = np.array([1, 2], dtype="m8[h]")


def _x2(m):
    return m.continuous("x", shape=(2,), lb=0, ub=4)


def _set_parameter(m, x, v):
    m.parameter("p", np.ones(2)).value = v


ENTRY_POINTS = {
    "matmul": lambda m, x, v: m.subject_to(v @ x <= 3),
    "multiply": lambda m, x, v: m.subject_to(v * x <= 3),
    "rhs": lambda m, x, v: m.subject_to(x <= v),
    "scalar": lambda m, x, v: m.subject_to(v[0] * x[0] <= 3),
    "parameter": lambda m, x, v: m.parameter("p", v),
    "parameter_value": _set_parameter,
    "fix": lambda m, x, v: x.fix(v),
    "bound": lambda m, x, v: m.continuous("w", shape=(2,), lb=-9, ub=v),
    "linear_A": lambda m, x, v: m.add_linear_constraints(v.reshape(1, 2), x, "<=", np.ones(1)),
    "linear_b": lambda m, x, v: m.add_linear_constraints(np.eye(2), x, "<=", v),
    "linear_c": lambda m, x, v: m.add_linear_objective(v, x),
    "quadratic_c": lambda m, x, v: m.add_quadratic_objective(np.eye(2), v, x),
    "initial": lambda m, x, v: (m.minimize(x[0]), m.solve(initial_solution={x: v})),
}


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize("data", [CPLX, DATES, DELTAS], ids=["complex", "date", "timedelta"])
def test_data_that_is_not_real_is_refused(entry, data):
    m = dm.Model("m")
    with pytest.raises(TypeError, match="complex|dates or time differences"):
        ENTRY_POINTS[entry](m, _x2(m), data)


def test_a_sparse_complex_matrix_and_a_list_are_refused():
    m = dm.Model("m")
    x = _x2(m)
    with pytest.raises(TypeError, match="complex"):
        m.add_linear_constraints(sp.csr_matrix(CPLX.reshape(1, 2)), x, "<=", np.ones(1))
    with pytest.raises(TypeError, match="complex"):
        m.parameter("p", [np.complex128(1 + 2j), 1.0])


@pytest.mark.filterwarnings("ignore::numpy.exceptions.ComplexWarning")
def test_a_complex_array_with_no_imaginary_part_is_still_data():
    m = dm.Model("m")
    x = _x2(m)
    m.subject_to(np.array([1 + 0j, 1]) @ x <= 3)
    m.maximize(x[0] + x[1])
    r = m.solve(time_limit=20)
    assert r.status == "optimal" and r.objective == pytest.approx(3.0, abs=1e-6)


@pytest.mark.parametrize(
    "point", [np.array([2 + 7j]), np.ma.masked_array([2.0], mask=[True]), DELTAS[:1]]
)
def test_verify_point_does_not_accept_a_point_it_cannot_read(point):
    m = dm.Model("v")
    m.minimize(m.integer("b", lb=0, ub=5))
    assert verify_point(m, np.array([2.0])).ok
    res = verify_point(m, point)
    assert not res.ok and res.reason


def _small():
    m = dm.Model("h")
    x = m.integer("x", shape=(2,), lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=3)
    m.subject_to(x[0] + x[1] >= 3)
    m.minimize((x[0] - 2.3) ** 2 + (x[1] - 3) ** 2 + y)
    return m


def test_a_start_that_names_an_unknown_variable_is_refused():
    with pytest.raises(ValueError, match=r"does not have: \['typo'\]"):
        H.subnlp(_small(), start={"x": [0, 3], "y": 0, "typo": 7})
    # A solve's own result stays a valid start.
    m = _small()
    assert H.subnlp(m, start=m.solve(time_limit=20)).status == "found"


@pytest.mark.parametrize(
    "name, option",
    [
        ("dins", {"minimprove": float("nan")}),
        ("dins", {"minimprove": -1}),
        ("dins", {"minimprove": "0.1"}),
        ("dins", {"lower_bound": float("nan")}),
        ("dins", {"lower_bound": "3"}),
        ("gins", {"min_fixing_rate": float("nan")}),
        ("alns", {"calls": 2.7}),
        ("linear_shift_repair", {"feastol": True}),
        ("nlp_diving", {"fix_quot": float("nan")}),
        ("mpec", {"sigma": float("nan")}),
        ("consensus_multistart", {"max_rel_dist": float("nan")}),
    ],
)
def test_heuristic_options_that_are_not_numbers_are_refused(name, option):
    assert not solver_tuning.current().deterministic
    with pytest.raises(ValueError, match=next(iter(option))):
        getattr(H, name)(
            _small(), incumbent=np.array([3.0, 3.0, 2.0]), deterministic=True, **option
        )
    assert not solver_tuning.current().deterministic  # not left on by the refusal


def _kink(rhs=-3.96):
    """``min`` of the row's left side is -3.9265, so ``rhs=-3.96`` is infeasible."""
    m = dm.Model("kink")
    x = [
        m.continuous(f"x{j}", lb=lo, ub=hi)
        for j, (lo, hi) in enumerate([(-1, 2), (-3, 1), (-1, 1)])
    ]
    m.subject_to(
        2.7 * dm.sqrt((-1.8 * x[0] - 1.3 * x[1] - 1.2 * x[2]) ** 2 + 0.01)
        + 1.8 * abs(0.1 * x[0] - 0.2 * x[1] + 1.8 * x[2]) * x[0]
        + 0.7 * x[0]
        + 0.9 * x[1]
        - x[2]
        <= rhs
    )
    m.minimize(-2 * x[0] + x[1] - x[2])
    return m


class _Rows:
    """Callbacks whose row values follow a script."""

    def __init__(self, values):
        self.values = iter(values)

    def constraints(self, x):
        return np.array([next(self.values)])


def _iterations(values):
    cb = stall.StallStopCallbacks(_Rows(values), np.array([-1e20]), np.array([0.0]))
    for k in range(len(values)):
        cb.constraints(None)
        if not cb.intermediate():
            return k, cb.stalled
    return None, cb.stalled


def test_stall_rule_on_scripted_violations():
    n = 4 * stall.WINDOW
    # No progress: stopped after one window. Progress of 1% now and then: never.
    assert _iterations([1.0] * n) == (stall.WINDOW, True)
    assert _iterations([0.98 ** (k // 200) for k in range(n)]) == (None, False)
    # One feasible point ends the watch for good.
    assert _iterations([1.0, -1.0] + [1.0] * n) == (None, False)


def test_a_stalled_nlp_ends_early_and_proves_nothing(monkeypatch):
    monkeypatch.delenv("DISCOPT_NLP_STALL_STOP", raising=False)
    from discopt._tape_nlp_evaluator import make_evaluator

    ev = make_evaluator(_kink())
    lb, ub = (np.asarray(b, dtype=float) for b in ev.variable_bounds)
    stopped = 0
    for frac in (0.5, 0.382, 0.25, 0.75, 0.1):
        x0 = lb + frac * (ub - lb)
        with stall.stop_when_stalled():
            r = solve_nlp(ev, x0, options={"max_iter": 500})
        if r.raw_status != 5:
            continue
        stopped += 1
        assert r.status == SolveStatus.ERROR and r.iterations < 500
        # Not armed, the same solve runs on.
        assert solve_nlp(ev, x0, options={"max_iter": 500}).iterations > r.iterations
        monkeypatch.setenv("DISCOPT_NLP_STALL_STOP", "0")
        with stall.stop_when_stalled():
            assert not stall.armed()
        break
    assert stopped >= 1


@pytest.mark.parametrize(
    "kwargs, armed",
    [({}, True), ({"convex": True}, False), ({"stall_stop": False}, False)],
)
def test_only_nonconvex_node_nlps_are_watched(monkeypatch, kwargs, armed):
    import discopt.solvers.nlp_pounce as backend
    from discopt._tape_nlp_evaluator import make_evaluator

    seen = []
    real = backend.solve_nlp

    def spy(*a, **k):
        seen.append(stall.armed())
        return real(*a, **k)

    monkeypatch.setattr(backend, "solve_nlp", spy)
    ev = make_evaluator(_small())
    lb, ub = ev.variable_bounds
    solver._solve_node_nlp_pounce(ev, np.ones(3), lb, ub, [(-1e20, 0.0)], {}, **kwargs)
    assert seen and set(seen) == {armed}
    assert not stall.armed()


def test_the_multistart_waits_for_the_tree_only_without_a_point(monkeypatch):
    monkeypatch.delenv("DISCOPT_MULTISTART_DEFER", raising=False)
    assert solver._multistart_iteration(True) == 0
    assert solver._multistart_iteration(False) == solver._MULTISTART_DEFER_ROUNDS > 0
    monkeypatch.setenv("DISCOPT_MULTISTART_DEFER", "0")
    assert solver._multistart_iteration(False) == 0


@pytest.mark.slow
@pytest.mark.correctness
def test_the_infeasible_kink_is_proved_without_the_multistart(monkeypatch):
    from discopt._relax import primal_heuristics as ph

    calls = []
    real = ph.continuous_multistart
    monkeypatch.setattr(
        ph, "continuous_multistart", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    r = _kink().solve(time_limit=120)
    assert r.status == "infeasible" and not calls
    # Relaxed by enough to be feasible, it has a point.
    r = _kink(rhs=-3.5).solve(time_limit=60)
    assert r.objective is not None and r.status in ("optimal", "feasible")
