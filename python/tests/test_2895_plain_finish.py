"""#2895 -- plain MILP rounds finish an LP/NLP-BB master that needs a real tree.

The in-house lazy master runs the engine's batched search, because the HiGHS-design
search has no lazy hooks. On masters that need thousands of nodes the batched search is
far behind the plain one (``m7_ar4_1``: open after 9,731 lazy nodes, certified by one
plain solve). Past ``_PLAIN_FINISH_TRIGGER_NODES`` nodes the route stops the lazy tree
and alternates plain solves of the master with its own separator.

Every solver-level test asserts from the trace that the rounds ran.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.solvers.oa as oa
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model
from discopt.solvers import SolveStatus, milp_simplex

FLAG = "DISCOPT_LP_NLP_BB_PLAIN_FINISH"


class _Route:
    """``min -x0 - x1`` over ``{0..3}^2`` with ``x0^2 + x1^2 <= 5`` (optimum -3), cut by
    tangents, standing in for the route around :func:`oa._run_plain_finish`."""

    def __init__(self):
        self.rows: list[tuple[list[float], float]] = []
        self.value = math.inf
        self.bounds: list[float] = []

    def master(self):
        a = sp.csr_matrix(np.array([r for r, _ in self.rows])) if self.rows else None
        return oa._MasterMILPData(
            c=np.array([-1.0, -1.0]),
            A_ub=a,
            b_ub=np.array([b for _, b in self.rows]) if self.rows else None,
            A_eq=None,
            b_eq=None,
            bounds=[(0.0, 3.0), (0.0, 3.0)],
            integrality=np.ones(2),
            use_objective_epigraph=False,
            slack_index=None,
        )

    def linearize(self, x):
        if x @ x <= 5.0 + 1e-9:
            return False
        self.rows.append((list(2.0 * x), 5.0 + float(x @ x)))
        return True

    def separate(self, x):
        if x @ x <= 5.0 + 1e-9:
            self.value = min(self.value, -float(x.sum()))
        return self.linearize(x)

    def checkin(self, bound, nodes):
        self.bounds.append(bound)
        return self.value - bound <= 1e-6

    def run(self, **kw):
        opts = dict(
            incumbent_value=lambda: self.value,
            cutoff=lambda: None,
            checkin=self.checkin,
            deadline=1e18,
            gap_tolerance=1e-6,
        )
        opts.update(kw)
        return oa._run_plain_finish(self.master, self.separate, self.linearize, **opts)


@pytest.mark.smoke
def test_rounds_close_the_gap_with_valid_bounds():
    route = _Route()
    res, stats = route.run()
    assert stats["exit"] == "checkin" and stats["rounds"] >= 2
    assert route.value == pytest.approx(-3.0)
    assert res.bound == pytest.approx(-3.0, abs=1e-5)
    assert all(b <= -3.0 + 1e-6 for b in route.bounds), route.bounds
    assert route.bounds == sorted(route.bounds)


@pytest.mark.smoke
def test_infeasible_master_is_reported_as_such():
    route = _Route()
    route.rows = [([1.0, 1.0], -1.0)]
    res, stats = route.run()
    assert res.status == SolveStatus.INFEASIBLE and stats["exit"] == "infeasible"
    assert res.bound is None


@pytest.mark.smoke
def test_a_round_that_adds_no_row_ends_the_rounds():
    route = _Route()
    res, stats = route.run(checkin=lambda b, n: False)
    assert str(stats["exit"]).startswith("no_new_row")
    assert res.status == SolveStatus.ITERATION_LIMIT


@pytest.mark.smoke
def test_spent_deadline_runs_no_round():
    res, stats = _Route().run(deadline=0.0)
    assert stats["rounds"] == 0 and stats["exit"] == "deadline" and res.bound is None


class _Milp:
    def __init__(self, results):
        self.results = list(results)
        self.calls: list[tuple[int, int]] = []

    def __call__(self, **kw):
        self.calls.append((int(kw["max_nodes"]), int(kw["max_improving_sols"])))
        r = {"x": None, "bound": -10.0, "node_count": 5, "solution_pool": None}
        r.update(self.results.pop(0))
        return SimpleNamespace(**r)


@pytest.mark.smoke
def test_pointless_round_is_followed_by_a_first_point_round(monkeypatch):
    budget = oa._PLAIN_FINISH_FIRST_POINT_NODES
    limit = {"status": SolveStatus.ITERATION_LIMIT}
    fake = _Milp(
        [limit, {**limit, "x": np.array([1.0, 2.0])}, {**limit, "x": np.array([1.0, 2.0])}]
    )
    monkeypatch.setattr(milp_simplex, "solve_milp", fake)
    _res, stats = _Route().run(checkin=lambda b, n: len(fake.calls) >= 3)
    assert fake.calls == [(budget, 0), (1_000_000, 1), (1_000_000, 0)]
    assert stats["rounds"] == 3


@pytest.mark.smoke
def test_the_rounds_use_the_engines_thread_setting(monkeypatch):
    got = []
    fake = _Milp([{"status": SolveStatus.OPTIMAL}] * 2)
    monkeypatch.setattr(
        milp_simplex, "solve_milp", lambda **kw: (got.append(kw["tree_threads"]), fake(**kw))[1]
    )
    for threads in ("1", "3"):
        monkeypatch.setenv("DISCOPT_MILP_THREADS", threads)
        _Route().run(checkin=lambda b, n: True)
    assert got == [1, 3]


@pytest.mark.smoke
@pytest.mark.parametrize("change, stops", [(None, True), ("bound", False), ("point", False)])
def test_rounds_that_repeat_one_assignment_stop(monkeypatch, change, stops):
    """Every round offers a new row (``separate`` says so) and yet nothing moves."""
    route = _Route()
    route.separate = lambda x: True
    n = oa._PLAIN_FINISH_REPEATS + 3
    fake = _Milp(
        {
            "status": SolveStatus.OPTIMAL,
            "x": np.array([3.0, 3.0 - (k % 2 if change == "point" else 0)]),
            "bound": -10.0 + (0.1 * k if change == "bound" else 0.0),
        }
        for k in range(n)
    )
    monkeypatch.setattr(milp_simplex, "solve_milp", fake)
    _res, stats = route.run(checkin=lambda b, nodes: len(fake.calls) >= n)
    assert (stats["exit"] == "repeated_assignment") is stops
    assert stats["rounds"] == (1 + oa._PLAIN_FINISH_REPEATS if stops else n)


@pytest.mark.smoke
def test_pool_points_are_tried_until_one_improves_then_only_linearized(monkeypatch):
    route = _Route()
    seen: list[tuple[str, tuple]] = []
    sep, lin = route.separate, route.linearize
    route.separate = lambda x: (seen.append(("nlp", tuple(x))), sep(x))[1]
    route.linearize = lambda x: (seen.append(("cut", tuple(x))), lin(x))[1]
    pool = [np.array(p, dtype=float) for p in ([0, 3], [1, 2], [3, 3])]
    fake = _Milp([{"status": SolveStatus.OPTIMAL, "x": pool[-1], "solution_pool": pool}])
    monkeypatch.setattr(milp_simplex, "solve_milp", fake)
    route.run(checkin=lambda b, n: True)
    # Best first: (3,3) fails, (1,2) becomes the incumbent, (0,3) is only cut.
    assert [s for s in seen if s[0] == "nlp"] == [("nlp", (3.0, 3.0)), ("nlp", (1.0, 2.0))]
    assert seen[-1] == ("cut", (0.0, 3.0))
    assert route.value == pytest.approx(-3.0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "state, why",
    [
        (dict(bound=4.0, incumbent=None, point_rows=30), None),
        (dict(bound=12.0, incumbent=100.0, point_rows=30), None),
        (dict(bound=40.0, incumbent=100.0, point_rows=30), "closing"),
        (dict(bound=99.5, incumbent=100.0, point_rows=30), "tail"),
        (dict(bound=4.0, incumbent=None, point_rows=1000), "tangents"),
        (dict(bound=-math.inf, incumbent=100.0, point_rows=30), None),
    ],
)
def test_only_a_tree_that_branching_holds_back_is_handed_over(state, why):
    assert oa._plain_finish_declined(first_bound=0.0, nodes=1000, **state) == why


# ── Through the route ─────────────────────────────────────────


def _model(seed: int) -> tuple[Model, float]:
    """A convex MINLP over 6 binaries and its optimum by enumeration.

    ``min sum f_i y_i + t`` with ``t >= (sum a_i y_i - r)^2`` and a cardinality row.
    """
    rng = np.random.default_rng(seed)
    n = 6
    a, f = rng.uniform(1, 4, n), rng.uniform(-1, 2, n)
    r = 0.45 * a.sum()
    m = Model(f"pf{seed}")
    y = [m.binary(f"y{i}") for i in range(n)]
    t = m.continuous("t", lb=0.0, ub=1e3)
    m.subject_to((dm.sum([a[i] * y[i] for i in range(n)]) - r) ** 2 <= t)
    m.subject_to(dm.sum(y) <= 4)
    m.minimize(dm.sum([f[i] * y[i] for i in range(n)]) + t)
    best = min(
        float(f @ np.array(p) + (a @ np.array(p) - r) ** 2)
        for p in itertools.product((0, 1), repeat=n)
        if sum(p) <= 4
    )
    return m, best


def _solve(model):
    r = model.solve(
        solver="mip-nlp", mip_nlp_method="lp_nlp_bb", milp_solver="simplex", time_limit=60
    )
    return r, dict(r.mip_nlp_trace["summary"]["callback_stats"]["plain_finish"])


@pytest.fixture
def fire_at_once(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("DISCOPT_MILP_LAZY_HEUR", "0")
    monkeypatch.setattr(oa, "_PLAIN_FINISH_TRIGGER_NODES", 0)
    monkeypatch.setattr(oa, "_plain_finish_declined", lambda **_: None)


@pytest.mark.smoke
@pytest.mark.parametrize("seed", range(4))
def test_handed_over_master_certifies_the_enumerated_optimum(seed, fire_at_once):
    model, best = _model(seed)
    r, st = _solve(model)
    assert st["ran"] is True and st["rounds"] >= 1
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best, abs=1e-4)
    assert r.bound <= best + 1e-5 * max(1.0, abs(best))


@pytest.mark.smoke
def test_below_the_trigger_the_search_is_the_flag_off_search(monkeypatch):
    # The per-term block starts the rounds at once on this model.
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(FLAG, flag)
        out[flag] = _solve(_model(0)[0])
    assert out["0"][1] == {"enabled": False, "ran": False}
    assert out["1"][1] == {"enabled": True, "ran": False}
    assert out["0"][0].node_count == out["1"][0].node_count
    assert out["0"][0].objective == out["1"][0].objective


@pytest.mark.smoke
def test_a_dead_end_resumes_the_lazy_tree(monkeypatch, fire_at_once):
    from discopt.solvers import MILPResult

    def dead_end(*_a, **_k):
        return (
            MILPResult(status=SolveStatus.ITERATION_LIMIT, bound=None, node_count=0),
            {"rounds": 1, "exit": "no_new_row:optimal"},
        )

    monkeypatch.setattr(oa, "_run_plain_finish", dead_end)
    model, best = _model(1)
    r, st = _solve(model)
    assert st["resumed_tree"] is True
    assert r.status == "optimal" and r.objective == pytest.approx(best, abs=1e-4)


@pytest.mark.smoke
def test_rounding_size_entry_costs_an_unmarked_row_the_bound_and_a_marked_one_nothing():
    """``ex4``'s rounds each found the optimum and returned no bound: 1e-9 entries in the
    tangent rows withdrew it."""
    kw = dict(
        c=np.array([-1.0, -1e-3]),
        A_ub=np.array([[1.0, 1e-11], [0.0, 1.0], [0.0, 1.0]]),
        b_ub=np.array([1.0, 5e4, 3e4]),
        bounds=[(0.0, 1.0), (0.0, None)],
        integrality=np.array([1.0, 0.0]),
    )
    plain = milp_simplex.solve_milp(**kw)
    assert plain.bound is None and plain.x is not None
    marked = milp_simplex.solve_milp(**kw, relaxable_ub_rows=np.array([True, False, False]))
    assert marked.status == SolveStatus.OPTIMAL
    assert marked.bound == pytest.approx(-31.0) and marked.bound <= -31.0 + 1e-9
    with pytest.raises(ValueError, match="relaxable_ub_rows"):
        milp_simplex.solve_milp(**kw, relaxable_ub_rows=np.array([True]))


def _block_model() -> Model:
    """Separable and convex, so the route starts with plain rounds."""
    m = Model("block")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=6.0)
    y = m.binary("y", shape=(3,))
    for i in range(3):
        m.subject_to(x[i] <= 6.0 * y[i])
    m.subject_to(x[0] + x[1] + x[2] >= 5.0)
    m.minimize(
        sum((x[i] - 0.7 * (i + 1)) ** 2 for i in range(3)) + 0.3 * sum(y[i] for i in range(3))
    )
    return m


def _eps_model() -> Model:
    """``v = (4, 4)`` breaks the row by 8e-6, more than the feasibility tolerance and less
    than a tangent there can enforce through the MILP's."""
    m = Model("eps")
    v = m.integer("v", shape=(2,), lb=0, ub=4)
    s = m.continuous("s", lb=0.0, ub=1e6)
    m.subject_to(v[0] + v[1] >= 2)
    m.subject_to(v[0] ** 2 + v[1] ** 2 + s <= 32.0 - 8e-6)
    m.minimize(-(v[0] + v[1]) - s / 30000.0)
    return m


def test_direct_rounds_obey_a_termination_hook():
    """No lazy tree runs first here, so the check-in between rounds is the only place the
    caller's hook is asked."""
    seen: list[dict] = []
    res = oa.solve_lp_nlp_bb(
        _eps_model(),
        time_limit=60.0,
        gap_tolerance=1e-4,
        milp_solver="simplex",
        termination_hook=lambda ctx: not seen.append(dict(ctx)),
    )
    finish = res.mip_nlp_trace["summary"]["callback_stats"]["plain_finish"]
    assert len(seen) == 1 and seen[0]["event"] == "termination"
    assert finish["first_tree_nodes"] == 0 and finish["rounds"] == 1
    assert not res.gap_certified


def test_direct_rounds_claim_nothing_from_a_withdrawn_bound(monkeypatch):
    """A round whose engine withdrew its bound, and a tree after it that does the same."""
    real_plain, real_lazy = milp_simplex.solve_milp, milp_simplex.solve_milp_with_lazy_cuts
    calls = {"plain": 0, "lazy": 0}

    def plain(*args, **kwargs):
        calls["plain"] += 1
        res = real_plain(*args, **kwargs)
        res.bound = None
        return res

    def lazy(*args, **kwargs):
        calls["lazy"] += 1
        res = real_lazy(*args, **kwargs)
        stats = dict(res.callback_stats or {})
        stats["final_tree_bound"] = -math.inf
        res.callback_stats, res.bound = stats, -math.inf
        return res

    monkeypatch.setattr(milp_simplex, "solve_milp", plain)
    monkeypatch.setattr(milp_simplex, "solve_milp_with_lazy_cuts", lazy)
    res = oa.solve_lp_nlp_bb(
        _block_model(), time_limit=60.0, gap_tolerance=1e-4, milp_solver="simplex"
    )
    assert calls["plain"] > 0
    assert not res.gap_certified
    assert res.bound is None or res.bound == -math.inf


def test_rounds_leave_an_assignment_their_tangents_cannot_exclude():
    """Every round found ``v = (4, 4)`` again, with a new tangent the MILP's tolerance
    swallowed, until the clock ran out with no point."""
    res, finish = _solve(_eps_model())
    # Which of the two dead ends it meets depends on how the engine rounds that row.
    assert finish["exit"].startswith(("repeated_assignment", "no_new_row"))
    assert finish["resumed_tree"]
    assert finish["rounds"] <= 1 + oa._PLAIN_FINISH_REPEATS
    assert res.gap_certified
    assert res.objective == pytest.approx(-7.0 - (7.0 - 8e-6) / 30000.0, abs=1e-5)
