"""#2471: cheap root primal heuristics before the setup phases.

On the 233 MINLPLib instances where discopt found no point in 30 s and SCIP did,
SCIP's first point came from a cheap root heuristic (trivial, clique,
shift-and-propagate, feasibility pump) at a median 1.7 s, while discopt's own finders
ran only after setup phases that often used the whole limit (#2469).
``discopt._early_primal`` runs trivial/lock points, Feasibility Jump and two Rust
fix-and-propagate dives over the linear rows, with a sub-NLP polish, before
``solve_model``. Its verified point seeds the native kernel, is injected at the end of
the Python tree's root, and is adopted when the route returns no incumbent.

The regression tests below fail on ``main`` (no ``_early_primal`` module, no
``fix_and_propagate_rows`` binding, and a route that returns no incumbent leaves the
result empty).
"""

from __future__ import annotations

import logging
import time

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt import _early_primal as ep
from discopt import _rust
from discopt.modeling.core import SolveResult
from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS
from discopt.validation.feasibility import verify_point

ON = {"early_primal": True}
OFF = {"early_primal": False}


def _csr(rows):
    ptr, idx, val = [0], [], []
    for r in rows:
        for j, a in r:
            idx.append(j)
            val.append(a)
        ptr.append(len(idx))
    return np.array(ptr, dtype=np.int64), np.array(idx, dtype=np.int64), np.array(val)


def _row_feasible(rows, lo, up, x):
    return all(
        lo[i] - 1e-9 <= sum(a * x[j] for j, a in r) <= up[i] + 1e-9 for i, r in enumerate(rows)
    )


# ------------------------------------------------------------- Rust dives
@pytest.mark.parametrize("mode", ["clique", "shift"])
def test_dives_return_points_that_satisfy_the_linear_rows(mode):
    # Three assignment rows (exactly one of each pair) and a cover row forbidding
    # all three "first" columns, which the objective prefers.
    rows = [
        [(0, 1.0), (1, 1.0)],
        [(2, 1.0), (3, 1.0)],
        [(4, 1.0), (5, 1.0)],
        [(0, 1.0), (2, 1.0), (4, 1.0)],
    ]
    lo = np.array([1.0, 1.0, 1.0, -np.inf])
    up = np.array([1.0, 1.0, 1.0, 2.0])
    p, i, v = _csr(rows)
    c = np.array([-1.0, 0.0, -1.0, 0.0, -1.0, 0.0])
    x, stats = _rust.fix_and_propagate_rows(
        p, i, v, lo, up, np.zeros(6), np.ones(6), c, np.ones(6, dtype=bool), mode
    )
    assert x is not None, stats
    assert _row_feasible(rows, lo, up, x)
    assert set(np.unique(x)) <= {0.0, 1.0}
    if mode == "clique":
        assert stats["cliques"] == 3  # the cover row has rhs 2: not a clique


def test_dive_reports_no_point_when_the_rows_are_infeasible():
    p, i, v = _csr([[(0, 1.0), (1, 1.0)]])
    x, stats = _rust.fix_and_propagate_rows(
        p,
        i,
        v,
        np.array([3.0]),
        np.array([np.inf]),
        np.zeros(2),
        np.ones(2),
        np.zeros(2),
        np.ones(2, dtype=bool),
        "shift",
    )
    assert x is None
    assert stats["stopped"]


def test_dive_rejects_an_unknown_mode():
    p, i, v = _csr([[(0, 1.0)]])
    with pytest.raises(ValueError, match="mode"):
        _rust.fix_and_propagate_rows(
            p,
            i,
            v,
            np.array([0.0]),
            np.array([1.0]),
            np.zeros(1),
            np.ones(1),
            np.zeros(1),
            np.ones(1, dtype=bool),
            "pump",
        )


# ---------------------------------------------------------- Python pieces
def test_budget_is_a_clamped_fraction_of_the_limit():
    assert ep.budget_seconds(30.0) == pytest.approx(3.0)
    assert ep.budget_seconds(1.0) == pytest.approx(ep._BUDGET_MIN_S)
    assert ep.budget_seconds(3600.0) == pytest.approx(ep._BUDGET_MAX_S)
    assert ep.budget_seconds(float("inf")) == pytest.approx(ep._BUDGET_MAX_S)


def test_a_constant_objective_gets_the_whole_budget():
    # The first point ends the solve, so there is nothing to save the time for.
    for limit in (1.0, 10.0, 30.0, 3600.0):
        assert ep.budget_seconds(limit, True) == pytest.approx(ep._BUDGET_MAX_S)


@pytest.mark.parametrize("constant", [True, False])
def test_more_equations_than_columns(constant):
    """POUNCE up to 0.25.0 refuses 3 equations on 2 columns, consistent or not. With a
    constant objective the point is the answer, and the pass asks again with a width of 1e-6
    around each (MINLPLib ``gancns``: 193 equations on 191 columns once it is presolved).
    A POUNCE with jkitchin/pounce#1497 solves the consistent ones, so there is a point."""
    m = dm.Model("overdetermined")
    x = m.continuous("x", lb=0.0, ub=5.0)
    y = m.continuous("y", lb=0.0, ub=5.0)
    m.subject_to(x * y == 2.0)
    m.subject_to(x * x + y * y == 5.0)
    m.subject_to(x + y == 3.0)
    m.minimize(7.0 if constant else x * x)
    m.set_initial_point({x: 0.7, y: 2.4})
    seed = ep.run(m, deadline=time.perf_counter() + 5.0)
    if not constant and seed is None:
        return  # refused, and left to the search, which has a bound to prove as well
    assert seed is not None and seed.source.endswith("+subnlp")
    assert verify_point(m, seed.x).ok
    assert sorted(seed.x) == pytest.approx([1.0, 2.0], abs=1e-5)


def test_lock_point_goes_to_the_less_locked_bound():
    import scipy.sparse as sp

    # x0 + x1 >= 1: moving either down can violate it (down-lock), so both go up.
    # x2 only in x2 <= 3: an up-lock, so it goes down. x3 is free of rows: ties go
    # by the objective (c >= 0 -> lower bound).
    A = sp.csr_matrix(np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]))
    r = ep.LinearRows(
        A,
        np.array([1.0, -np.inf]),
        np.array([np.inf, 3.0]),
        np.array([0.0, 0.0, -1.0, 2.0]),
        np.array([5.0, 5.0, 7.0, 9.0]),
        np.array([True, True, True, False]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        4,
        2,
    )
    np.testing.assert_array_equal(ep.lock_point(r), [5.0, 5.0, -1.0, 2.0])


def _seed_model():
    """Every trivial / lock point is infeasible (the partition row needs exactly one
    binary at 1, and the nonlinear row needs x away from 0), so a seed takes a dive
    and the sub-NLP polish."""
    m = dm.Model("early_primal_2471")
    y = m.binary("y", shape=(4,))
    x = m.continuous("x", lb=0.0, ub=3.0)
    m.subject_to(y[0] + y[1] + y[2] + y[3] == 1)
    m.subject_to(x * x + x * y[0] >= 1.0)
    m.minimize(x * x * x - x + 2.0 * y[0] + 3.0 * y[1] + y[2] + 4.0 * y[3])
    return m


def test_run_finds_a_verified_point_through_a_dive_and_the_polish():
    m = _seed_model()
    seed = ep.run(m, deadline=time.perf_counter() + 5.0)
    assert seed is not None
    assert seed.source.endswith("+subnlp"), seed.source
    vr = verify_point(m, seed.x, with_objective=True)
    assert vr.ok
    assert vr.objective == pytest.approx(seed.objective, rel=1e-9, abs=1e-9)
    assert seed.names == ("y", "x")
    x = ep.seed_as_result_x(seed, m)
    assert set(x) == {"y", "x"} and x["y"].shape == (4,) and x["x"].shape == ()


def test_run_declines_on_a_milp_before_building_an_evaluator():
    m = dm.Model("milp")
    y = m.binary("y", shape=(3,))
    m.subject_to(y[0] + y[1] + y[2] == 1)
    m.minimize(y[0] + 2.0 * y[1])
    assert ep.run(m, deadline=time.perf_counter() + 5.0) is None


def test_run_declines_on_a_variable_free_model():
    m = dm.Model("constant")
    m.minimize(3.0)
    assert ep.run(m, deadline=time.perf_counter() + 5.0) is None


def test_run_declines_when_the_model_has_no_rust_repr(monkeypatch):
    # An opaque CustomCall or an ndarray subscript has no Rust repr; ``model_to_repr``
    # refuses with a TypeError or ValueError. The pass declines; the solve goes on.
    import discopt._repr_cache as rc

    def refuse(model):
        raise TypeError("Unknown expression type: CustomCall")

    monkeypatch.setattr(rc, "readonly_model_repr", refuse)
    assert ep.run(_seed_model(), deadline=time.perf_counter() + 5.0) is None


def test_polish_is_skipped_without_an_nlp_backend(monkeypatch):
    # A minimal install with neither POUNCE nor cyipopt: ``subnlp`` would raise
    # ``ImportError`` and crash the solve. The pass skips its polish instead.
    import discopt._relax.primal_heuristics as ph
    import discopt.solvers.nlp_backend as nb

    monkeypatch.setattr(nb, "available_backends", lambda: [])
    calls: list = []
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: calls.append(1))
    model = _seed_model()
    from discopt._tape_nlp_evaluator import make_evaluator

    def never(x):
        return False, None

    out = ep.run(
        model,
        evaluator=make_evaluator(model),
        verify=never,
        deadline=time.perf_counter() + 5.0,
    )
    assert out is None and calls == []


def test_run_declines_on_a_milp_with_a_vectorized_row(monkeypatch):
    # An array-valued linear row (``A @ x <= b``, as the NN big-M formulation
    # writes its affine layers) is not read by the row scan, so the scan alone took
    # this MILP for an MINLP and polished it with sub-NLPs (0.75 s per solve on the
    # ``test_nn_lp_bigm`` oracles, which the MILP route solves in 0.4 s). The
    # decline now follows ``classify_problem``, as the solve's routing does.
    import discopt._relax.primal_heuristics as ph

    m = dm.Model("vmilp")
    x = m.continuous("x", shape=(3,), lb=0, ub=4)
    y = m.binary("y", shape=(3,))
    m.subject_to(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]]) @ x <= np.array([4.0, 5.0]))
    m.subject_to(x[0] <= 4 * y[0])
    m.subject_to(y[0] + y[1] + y[2] >= 1)
    m.minimize(x[0] - x[1] + y[2])
    r = ep.linear_rows(m)
    assert r.A.shape[0] < r.m_all  # the scan misses the vectorized row
    calls: list = []
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: calls.append(1))
    assert ep.run(m, deadline=time.perf_counter() + 5.0) is None
    assert calls == []


def test_key_is_registered_and_default_on():
    # Graduated on its §5 panel (docs/dev/minlp-primal-heuristics-plan.md, #2471);
    # ``heuristics={"early_primal": False}`` / ``DISCOPT_HEUR_EARLY_PRIMAL=off`` opt out.
    assert "early_primal" in HEURISTIC_KEYS
    assert "early_primal" not in DEFAULT_OFF_HEURISTICS


# ------------------------------------------------------------ in the solve
def _no_incumbent_route(captured):
    """A ``solve_model`` that spends its budget in setup and returns no incumbent (the
    #2469 class), recording the seed it was given."""

    def fake(model, **kwargs):
        captured.append(ep.current_seed())
        return SolveResult(
            status="time_limit", wall_time=0.0, node_count=0, python_time=0.0, bound_valid=False
        )

    return fake


def test_seed_is_adopted_when_the_route_returns_no_incumbent(monkeypatch):
    m = _seed_model()
    seen: list = []
    monkeypatch.setattr(S, "solve_model", _no_incumbent_route(seen))
    # #2469's own pre-setup finders would hand the OFF arm a point; pin them off.
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")
    off = m.solve(time_limit=20, heuristics=OFF)
    assert off.x is None and seen == [None]

    before = ep.STATS["result_adopted"]
    r = m.solve(time_limit=20, heuristics=ON)
    assert seen[-1] is not None  # published to the route
    assert r.status == "time_limit"  # never upgraded
    assert not r.gap_certified
    assert r.x is not None and r.objective is not None
    flat = np.concatenate([np.atleast_1d(r.x["y"]), np.atleast_1d(r.x["x"])])
    vr = verify_point(_seed_model(), flat, with_objective=True)
    assert vr.ok and vr.objective == pytest.approx(r.objective)
    assert ep.STATS["result_adopted"] == before + 1
    h = r.solver_stats["heuristics"]
    assert h["early_primal"]["calls"] == 1 and h["early_primal"]["found"] == 1
    assert h["incumbent_source"] == "early_primal"
    # The time the point was found, not the time the route returned.
    assert h["time_to_first_feasible"] is not None and h["time_to_first_feasible"] < 10.0


def _worse_incumbent_route(certified=False):
    """A ``solve_model`` that returns a feasible but poor incumbent: ``y[3] = 1``,
    ``x = 3`` (objective 28), as a route does that declined the seed. The native
    kernel does this when the seed misses its own model's row tolerance while
    verifying on the declared model (kan_peaks_h1_n2_g24: seed -5.1022, published
    2.2991)."""

    def fake(model, **kwargs):
        return SolveResult(
            status="optimal" if certified else "time_limit",
            objective=28.0,
            bound=28.0 if certified else None,
            x={"y": np.array([0.0, 0.0, 0.0, 1.0]), "x": np.array(3.0)},
            wall_time=0.0,
            node_count=1,
            python_time=0.0,
            bound_valid=certified,
            gap_certified=certified,
        )

    return fake


def test_seed_replaces_a_worse_route_incumbent(monkeypatch):
    m = _seed_model()
    monkeypatch.setattr(S, "solve_model", _worse_incumbent_route())
    before = ep.STATS["result_adopted"]
    r = m.solve(time_limit=20, heuristics=ON)
    assert ep.STATS["result_adopted"] == before + 1
    assert r.status == "time_limit" and not r.gap_certified  # never upgraded
    assert r.objective is not None and r.objective < 28.0 - 1e-6
    flat = np.concatenate([np.atleast_1d(r.x["y"]), np.atleast_1d(r.x["x"])])
    vr = verify_point(_seed_model(), flat, with_objective=True)
    assert vr.ok and vr.objective == pytest.approx(r.objective)
    assert r.solver_stats["heuristics"]["incumbent_source"] == "early_primal"


def test_seed_past_a_certified_bound_withdraws_the_certificate(monkeypatch, caplog):
    """A certified 28 with bound 28 and a verified seed below it cannot both be
    right: the seed is feasible to rounding, so the certificate is withdrawn, loudly,
    and the seed reported."""
    m = _seed_model()
    monkeypatch.setattr(S, "solve_model", _worse_incumbent_route(certified=True))
    before = ep.STATS["result_adopted"]
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        r = m.solve(time_limit=20, heuristics=ON)
    assert ep.STATS["result_adopted"] == before + 1
    assert r.objective < 28.0 - 1e-6 and r.status == "feasible"
    assert not r.gap_certified and r.bound is None and not r.bound_valid
    assert r.solver_stats["certificate/refuted_by_point"] == 1.0
    assert "crosses the dual bound" in caplog.text


def test_seed_within_a_certified_gap_is_adopted(monkeypatch, caplog):
    """A certificate is ``gap <= tol``, not zero gap: a verified seed between the
    certified incumbent and its proved bound is installed, and the certificate kept
    (#2490). The bound (1.0) is below the seed's objective (about 1.618)."""
    m = _seed_model()

    def fake(model, **kwargs):
        return SolveResult(
            status="optimal",
            objective=1.7,
            bound=1.0,
            x={"y": np.array([0.0, 0.0, 1.0, 0.0]), "x": np.array(1.0)},
            wall_time=0.0,
            node_count=1,
            python_time=0.0,
            bound_valid=True,
            gap_certified=True,
        )

    monkeypatch.setattr(S, "solve_model", fake)
    before = ep.STATS["result_adopted"]
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        r = m.solve(time_limit=20, heuristics=ON, gap_tolerance=1.0)
    assert ep.STATS["result_adopted"] == before + 1
    assert "DISCARDING" not in caplog.text
    assert r.objective < 1.7 - 1e-6 and r.status == "optimal" and r.gap_certified


def test_seed_refutes_a_wrong_infeasibility_claim(monkeypatch, caplog):
    m = _seed_model()

    def fake(model, **kwargs):
        return SolveResult(
            status="infeasible", wall_time=0.0, node_count=0, python_time=0.0, bound_valid=False
        )

    monkeypatch.setattr(S, "solve_model", fake)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        r = m.solve(time_limit=20, heuristics=ON)
    assert r.x is not None and r.status == "feasible" and not r.gap_certified
    assert "status='infeasible'" in caplog.text


@pytest.mark.parametrize(
    "extra",
    [
        {"initial_solution": "seed"},
        {"incumbent_callback": lambda *a, **k: None},
        {"heuristics": {"early_primal": False}},
        # #912: the pass's work is wall-budgeted and it runs before ``deterministic``
        # is published, so it stays out rather than making the tree machine-dependent.
        {"deterministic": True},
        {"env:DISCOPT_DETERMINISTIC": "1"},
    ],
    ids=["initial_solution", "callback", "switched_off", "deterministic", "deterministic_env"],
)
def test_pass_does_not_run_off_its_scope(monkeypatch, extra):
    m = _seed_model()
    seen: list = []
    monkeypatch.setattr(S, "solve_model", _no_incumbent_route(seen))
    kwargs = dict(extra)
    for k in [k for k in kwargs if k.startswith("env:")]:
        monkeypatch.setenv(k[4:], kwargs.pop(k))
    if kwargs.get("initial_solution") == "seed":
        y = m._variables[0]
        x = m._variables[1]
        kwargs["initial_solution"] = {y: np.array([0.0, 0.0, 1.0, 0.0]), x: 1.0}
        kwargs["heuristics"] = ON
    if "incumbent_callback" in kwargs:
        kwargs["heuristics"] = ON
    runs = ep.STATS["runs"]
    m.solve(time_limit=20, **kwargs)
    assert ep.STATS["runs"] == runs
    assert seen == [None]


def test_default_solve_runs_the_pass(monkeypatch):
    m = _seed_model()
    seen: list = []
    monkeypatch.setattr(S, "solve_model", _no_incumbent_route(seen))
    monkeypatch.delenv("DISCOPT_HEUR_EARLY_PRIMAL", raising=False)
    runs = ep.STATS["runs"]
    r = m.solve(time_limit=20)
    assert ep.STATS["runs"] == runs + 1
    assert seen[-1] is not None and r.x is not None


def test_real_solve_reaches_the_same_certified_optimum_with_the_pass_on():
    off = _seed_model().solve(time_limit=60, heuristics=OFF)
    on = _seed_model().solve(time_limit=60, heuristics=ON)
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)
    assert on.solver_stats["heuristics"]["early_primal"]["found"] == 1


# ------------------------------------------- found while fixing: deep '+' chains
def _recursive_square_sum(rule, expr, scale, metadata, sq, cab):
    """The pre-#2471 recursive ``_collect_square_sum``, kept as the reference."""
    from discopt._relax import nonlinear_bound_tightening as nbt
    from discopt.modeling.core import BinaryOp, UnaryOp

    cv = nbt._constant_value(expr)
    if cv is not None:
        cab[0] += abs(scale * cv)
        return scale * cv
    match = nbt._match_scaled_square_var(expr, scale, metadata)
    if match is not None:
        sq[match[0]] = sq.get(match[0], 0.0) + match[1]
        return 0.0
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        return _recursive_square_sum(rule, expr.operand, -scale, metadata, sq, cab)
    if isinstance(expr, BinaryOp):
        if expr.op in ("+", "-"):
            left = _recursive_square_sum(rule, expr.left, scale, metadata, sq, cab)
            rs = scale if expr.op == "+" else -scale
            right = _recursive_square_sum(rule, expr.right, rs, metadata, sq, cab)
            return None if left is None or right is None else left + right
        if expr.op == "*":
            lc = nbt._constant_value(expr.left)
            if lc is not None:
                return _recursive_square_sum(rule, expr.right, scale * lc, metadata, sq, cab)
            rc = nbt._constant_value(expr.right)
            if rc is not None:
                return _recursive_square_sum(rule, expr.left, scale * rc, metadata, sq, cab)
        if expr.op == "/":
            rc = nbt._constant_value(expr.right)
            if rc is not None:
                return _recursive_square_sum(rule, expr.left, scale / rc, metadata, sq, cab)
    return None


def test_square_sum_walk_matches_the_recursive_form_and_survives_deep_chains():
    from discopt._relax import nonlinear_bound_tightening as nbt

    m = dm.Model("sq")
    x = m.continuous("x", shape=(4,), lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    md = nbt.build_flat_variable_metadata(m)
    rule = nbt.SquareDifferenceLowerBoundRule()
    exprs = [
        (0.1 + 3.0 * x[0] ** 2) + (-(x[1] ** 2) / 7.0 - 1e12) + (1e12 + 0.3),
        2.0 * (x[0] ** 2 + x[1] ** 2) - (x[2] ** 2 - 0.7) * 3.0,
        x[0] ** 2 + x[1] * y,  # a non-square leaf: None
        -(x[3] ** 2 + 1.0) / 4.0,
    ]
    executed = 0
    for e in exprs:
        sq_a, cab_a = {}, [0.0]
        sq_b, cab_b = {}, [0.0]
        a = rule._collect_square_sum(e, 1.5, md, sq_a, cab_a)
        b = _recursive_square_sum(rule, e, 1.5, md, sq_b, cab_b)
        assert a == b and sq_a == sq_b and cab_a == cab_b  # bit-identical
        executed += 1
    assert executed == len(exprs)
    # pedigree_ex1058's shape: a left-deep sum far past the recursion limit.
    deep = x[0] ** 2
    for k in range(5000):
        deep = deep + (x[k % 4] ** 2 if k % 3 else float(k))
    sq, cab = {}, [0.0]
    assert rule._collect_square_sum(deep, 1.0, md, sq, cab) is not None
    assert set(sq) == {0, 1, 2, 3}


# -------------------------------------------------- deep models and the budget
def test_pass_gets_the_solves_recursion_headroom_on_a_deep_model(monkeypatch):
    # The pass runs before ``solve_model``'s ``_scoped_deep_recursion``, and its
    # sub-NLP reaches the same recursive walkers. pedigree_ex1058 (one 289k-node
    # row) raised ``RecursionError`` in ``_poly_expand`` with the pass ON only.
    import sys

    from discopt._relax.factorable_reform import _max_expr_node_count

    m = _seed_model()
    x = m._variables[1]
    e = x * x
    for _ in range(S._DEEP_SOLVE_DEPTH_GATE + 50):
        e = e + x * x
    m.subject_to(e <= 1e9)
    depth = _max_expr_node_count(m)
    assert depth > S._DEEP_SOLVE_DEPTH_GATE

    limits: list = []

    def fake_run(model, **kw):
        limits.append(sys.getrecursionlimit())
        return None

    monkeypatch.setattr(ep, "run", fake_run)
    monkeypatch.setattr(S, "solve_model", _no_incumbent_route([]))
    m.solve(time_limit=20, heuristics=ON)
    assert limits and limits[0] >= min(4000 + 8 * depth, 1_000_000)


def test_classification_and_depth_are_not_charged_to_the_pass_budget(monkeypatch):
    # The pass declines on an LP / QP / MILP by ``classify_problem`` and picks its
    # recursion headroom by ``_max_expr_node_count``. Both are memoised and slow on
    # their first call on a large model (pb351535: 2.0 s and 0.9 s of the pass's 3 s
    # budget, and the point it found was lost). The solve computes both before it
    # sets the deadline, so the pass starts its work with its whole budget.
    import discopt._relax.factorable_reform as fr
    import discopt._relax.problem_classifier as pc

    slow = 0.4
    first: list = []

    def slow_first(real, tag):
        def wrapped(model):
            if tag not in first:
                first.append(tag)
                time.sleep(slow)
            return real(model)

        return wrapped

    left: list = []

    def rows(model, *, deadline):
        left.append(deadline - time.perf_counter())
        return None

    monkeypatch.setattr(pc, "classify_problem", slow_first(pc.classify_problem, "class"))
    monkeypatch.setattr(fr, "_max_expr_node_count", slow_first(fr._max_expr_node_count, "depth"))
    monkeypatch.setattr(ep, "linear_rows", rows)
    monkeypatch.setattr(S, "solve_model", _no_incumbent_route([]))
    _seed_model().solve(time_limit=20, heuristics=ON)
    assert sorted(first) == ["class", "depth"] and len(left) == 1
    assert left[0] > ep.budget_seconds(20) - slow / 2


def test_polish_bounds_the_refutation_and_splits_its_budget(monkeypatch):
    # subnlp's node-FBBT refutation ran 78 s of nonlinear tightening inside a 3 s
    # pass on ``waste`` until ``bound_refutation`` bounded it, and the refutation and
    # the NLP each run up to ``time_budget``, so one call gets half of what is left.
    from discopt._relax import primal_heuristics as ph

    calls: list = []

    def fake_subnlp(model, x0, *, evaluator=None, time_budget=None, bound_refutation=False):
        calls.append((time_budget, bound_refutation))
        return None

    monkeypatch.setattr(ph, "subnlp", fake_subnlp)
    m = _seed_model()
    t0 = time.perf_counter()
    assert ep.run(m, deadline=t0 + 3.0) is None  # no raw candidate verifies
    assert calls, "the polish never ran"
    for budget, refute in calls:
        assert refute is True
        assert budget <= 0.5 * ep._SUBNLP_CAP_S + 1e-9
    assert time.perf_counter() - t0 < 3.0 + 0.5


# ------------------------------------------------------------- public wrapper
def test_public_wrapper_returns_a_verified_point_and_declines_on_a_milp():
    from discopt import heuristics

    assert "early_primal" in heuristics.available()
    h = heuristics.early_primal(_seed_model(), time_limit=5.0)
    assert h.status == "found" and h.verified
    assert h.stats["source"].endswith("+subnlp")
    assert verify_point(_seed_model(), h.x_flat, with_objective=True).ok

    m = dm.Model("milp")
    y = m.binary("y", shape=(3,))
    m.subject_to(y[0] + y[1] + y[2] >= 1)
    m.minimize(y[0] + 2 * y[1] + 3 * y[2])
    assert heuristics.early_primal(m, time_limit=1.0).status == "not_found"


# ---------------------------------------------- held back by the Rust solver's route
def _late_model():
    """Products to maximize over two rows and one binary: not convex, and not a pure
    continuous model, whose local solve the crate would try first."""
    m = dm.Model("late")
    x = m.continuous("x", 2, lb=0, ub=4)
    z = m.continuous("z", 2, lb=0, ub=4)
    b = m.binary("b")
    m.subject_to(x[0] + x[1] <= 3)
    m.subject_to(z[0] + z[1] <= 4 + b)
    m.maximize(x[0] * x[1] + x[0] + z[0] * z[1] + z[0])
    return m


def _asked(monkeypatch, answer):
    """The pass and the spatial search, in the order they are asked; ``answer`` is the
    search's."""
    order = []
    seed, ask = S._early_seed, S._ask_crate

    def find(*args):
        order.append("point")
        return seed(*args)

    def search(model, which, *args, **kwargs):
        if which != "spatial":
            return ask(model, which, *args, **kwargs)
        order.append("search")
        return answer()

    monkeypatch.setattr(S, "_early_seed", find)
    monkeypatch.setattr(S, "_ask_crate", search)
    return order


def _open_answer(objective=None, x=None):
    return SolveResult(
        status="time_limit",
        objective=objective,
        x=x,
        wall_time=0.0,
        node_count=0,
        bound_valid=False,
        algorithm_route="rust-spatial: test",
    )


def _is_a_point(r):
    flat = np.concatenate([np.atleast_1d(r.x[k]) for k in ("x", "z", "b")])
    verdict = verify_point(_late_model(), flat, with_objective=True)
    return verdict.ok and verdict.objective == pytest.approx(r.objective)


def test_a_search_with_the_time_before_it_is_not_preceded_by_the_pass(monkeypatch):
    order = _asked(monkeypatch, _open_answer)
    _late_model().solve(time_limit=100)
    assert order[0] == "search"


def test_a_late_search_leaves_the_early_point(monkeypatch):
    """Where the set-up took a good part of the limit, the pass goes first and the search,
    which does not hear of it, ends without a point: MINLPLib telecomsp_pacbell, at 30 s."""
    monkeypatch.setattr(S, "_EARLY_POINT_AFTER", 0.0)
    order = _asked(monkeypatch, _open_answer)
    r = _late_model().solve(time_limit=100)
    assert order == ["point", "search"]
    assert r.status == "time_limit" and not r.gap_certified
    assert _is_a_point(r) and r.objective > 0.0


def test_the_early_point_replaces_only_a_worse_one(monkeypatch):
    monkeypatch.setattr(S, "_EARLY_POINT_AFTER", 0.0)
    zero = {"x": np.zeros(2), "z": np.zeros(2), "b": np.array(0.0)}
    best = {"x": np.array([2.0, 1.0]), "z": np.array([3.0, 2.0]), "b": np.array(1.0)}
    for value, x in ((0.0, zero), (13.0, best)):
        order = _asked(monkeypatch, lambda value=value, x=x: _open_answer(value, x))
        r = _late_model().solve(time_limit=100)
        assert order[:2] == ["point", "search"] and _is_a_point(r)
        assert r.objective >= value and (value == 13.0 or r.objective > value)
        monkeypatch.undo()
        monkeypatch.setattr(S, "_EARLY_POINT_AFTER", 0.0)


def test_the_limit_in_the_set_up_after_the_pass_keeps_its_point(monkeypatch):
    """No engine ran: the answer is a limit, and the point that was found before it."""
    monkeypatch.setattr(S, "_EARLY_POINT_AFTER", 0.0)

    def slow(*args, **kwargs):
        time.sleep(3.5)
        return False

    monkeypatch.setattr(S, "_plainly_nonconvex", slow)
    monkeypatch.setattr(S, "_proved_convex_here", lambda *args: False)
    order = _asked(monkeypatch, lambda: None)  # what a crate without time says
    t = time.perf_counter()
    r = _late_model().solve(time_limit=3)
    assert time.perf_counter() - t < 8.0
    assert order[0] == "point"
    assert r.status == "time_limit" and not r.gap_certified and r.bound is None
    assert "no engine ran" in r.algorithm_route and _is_a_point(r)


def test_the_pass_is_off_where_its_key_is(monkeypatch):
    monkeypatch.setattr(S, "_EARLY_POINT_AFTER", 0.0)
    for value, first in (("off", "search"), ("auto", "point")):
        monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", value)
        order = _asked(monkeypatch, _open_answer)
        _late_model().solve(time_limit=100)
        assert order[0] == first and order.count("point") == (value == "auto")


def test_the_set_up_of_the_pass_moves_its_deadline_up_to_the_latest(monkeypatch):
    """Reading the rows took longer than the budget on MINLPLib pooling_sppc1pq."""
    rows = ep.linear_rows

    def slow(model, deadline):
        time.sleep(0.3)
        return rows(model, deadline=deadline)

    monkeypatch.setattr(ep, "linear_rows", slow)

    def run(latest):
        now = time.perf_counter()
        end = None if latest is None else now + latest
        return ep.run(_seed_model(), deadline=now + 0.25, latest=end)

    assert run(None) is None and run(0.2) is None
    assert run(20.0) is not None
