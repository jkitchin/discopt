"""The Shor relaxation as the source of the Lagrangian certificate's multipliers.

``DISCOPT_SHOR_CERTIFICATE`` (default on), on models that are quadratic throughout. The
relaxation is solved in floating point and nothing it returns is trusted, so what must hold:

* the bound is valid whatever the relaxation returns, and a bad one is refused;
* a model is called infeasible only on a proof that survives the feasibility tolerance;
* the recovered start is good where the relaxation is exact, also when its solution has
  rank two;
* a model the step does not settle is solved as without it.

Every randomized test counts the comparisons it made and fails when it made none.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _lagrangian_certificate as lc
from discopt import solver as _solver
from discopt._relax.convexity import lagrangian as lag
from discopt._relax.convexity import shor
from discopt.modeling.core import ObjectiveSense

FLAG = "DISCOPT_SHOR_CERTIFICATE"


def _parts(model):
    ev = _solver._make_evaluator(model)
    cl, cu = (np.asarray(b, float) for b in _solver._infer_constraint_bounds(model, ev))
    lb, ub = (np.asarray(b, float) for b in ev.variable_bounds)
    structure = lag.analyze_quadratic(model, [int(k) for k in ev._constraint_flat_sizes])
    return ev, structure, lb, ub, cl, cu


def _step(model, time_limit=60.0):
    """The step alone."""
    return lc.solve_by_relaxation(
        model,
        time_limit,
        None,
        time.perf_counter(),
        "pounce",
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
    )


def _hyperbola(radius=None, unit=1.0):
    """``min x^2 + y^2`` with ``x y = 1``, optimum 2; ``x^2 + y^2 <= radius`` cuts it off.

    ``x`` is measured in ``unit``."""
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=-4.0 / unit, ub=4.0 / unit)
    y = m.continuous("y", lb=-4.0, ub=4.0)
    m.minimize((unit * x) ** 2 + y**2)
    m.subject_to(unit * x * y == 1.0)
    if radius is not None:
        m.subject_to((unit * x) ** 2 + y**2 <= radius)
    return m


def _circle(maximize=False):
    """A linear objective on ``x^2 + y^2 = 2``."""
    m = dm.Model("circle")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    y = m.continuous("y", lb=-3.0, ub=3.0)
    m.maximize(x + y) if maximize else m.minimize(x + y)
    m.subject_to(x**2 + y**2 == 2.0)
    return m


def _triangle():
    """Maximum cut of a triangle: the optimum is -1 and the relaxation's value is -3/2."""
    m = dm.Model("triangle")
    x = [m.continuous(f"x{i}", lb=-2.0, ub=2.0) for i in range(3)]
    m.minimize(x[0] * x[1] + x[1] * x[2] + x[0] * x[2])
    for v in x:
        m.subject_to(v**2 == 1.0)
    return m


def _network(buses=5):
    """Power flow on a chain: the voltages ``e + i f`` can all be rotated together.

    Bus 0 generates ``p`` at a cost of ``p + p^2 / 10``; every other bus draws 0.1."""
    m = dm.Model("network")
    e = [m.continuous(f"e{k}", lb=-2.0, ub=2.0) for k in range(buses)]
    f = [m.continuous(f"f{k}", lb=-2.0, ub=2.0) for k in range(buses)]
    p = m.continuous("p", lb=0.0, ub=5.0)
    m.minimize(p + 0.1 * p**2)
    for k in range(buses):
        flow = 0.0
        for j in (k - 1, k + 1):
            if 0 <= j < buses:
                same, cross = e[k] * e[j] + f[k] * f[j], f[k] * e[j] - e[k] * f[j]
                flow = flow + 2.0 * (e[k] ** 2 + f[k] ** 2 - same) + 5.0 * cross
        m.subject_to(flow == (p if k == 0 else -0.1))
        m.subject_to(e[k] ** 2 + f[k] ** 2 <= 1.1)
        m.subject_to(e[k] ** 2 + f[k] ** 2 >= 0.9)
    return m


def test_cliques_cover_the_graph_and_form_a_tree():
    """Every edge is in a clique, no clique contains another, and what a clique shares with
    the later ones lies in one of them: the last is what makes the split exact."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(40):
        n = int(rng.integers(2, 14))
        edges = {(i, j) for i in range(n) for j in range(i) if rng.random() < 0.3}
        graph = {k: set() for k in range(n)}
        for i, j in edges:
            graph[i].add(j)
            graph[j].add(i)
        graph[shor._ONE] = {k for k in range(n) if rng.random() < 0.5}
        for k in graph[shor._ONE]:
            graph[k].add(shor._ONE)
            edges.add((k, shor._ONE))
        order = shor._eliminate(graph)
        assert order is not None and order[-1][0] == shor._ONE
        cliques = [set(c) for c in shor._maximal_cliques(order)]
        assert set().union(*cliques) == {shor._ONE, *range(n)}
        for edge in edges:
            assert any(set(edge) <= c for c in cliques)
            checked += 1
        for a, c in enumerate(cliques):
            assert not any(c <= d for b, d in enumerate(cliques) if b != a)
            later = cliques[a + 1 :]
            shared = c & set().union(*later) if later else set()
            assert not shared or any(shared <= d for d in later)
            checked += 1
    assert checked > 200


@pytest.mark.parametrize(
    "build, optimum",
    [
        (_hyperbola, 2.0),
        (lambda: _hyperbola(unit=1e3), 2.0),
        (lambda: _hyperbola(unit=1e-3), 2.0),
        (_circle, -2.0),
        (lambda: _circle(maximize=True), 2.0),
        (_network, None),
    ],
    ids=["hyperbola", "large-unit", "small-unit", "circle", "circle-max", "network"],
)
def test_settles_an_exact_relaxation(build, optimum):
    model = build()
    result = _step(model)
    assert result is not None and result.status == "optimal" and result.gap_certified
    assert result.bound_source == "lagrangian_dual"
    assert "Shor relaxation" in result.algorithm_route
    if optimum is not None:
        assert result.objective == pytest.approx(optimum, abs=1e-5)
        assert result.bound == pytest.approx(optimum, abs=1e-3)


def test_start_is_recovered_from_a_solution_of_rank_two():
    """The first moments of the voltages are zero; the start must still be a solution."""
    ev, structure, lb, ub, cl, cu = _parts(_network())
    got = shor.shor_solution(structure, ev, lb, ub, cl, cu)
    assert got is not None and not got.infeasible
    assert np.allclose(got.support[:10], 0.0)
    rows = np.asarray(ev.evaluate_constraints(got.start))
    assert np.max(np.maximum(cl - rows, rows - cu)) < 1e-3
    bound = lc.lagrangian_bound(structure, ev, got.support, got.multipliers, lb, ub, cl, cu)
    assert ev.evaluate_objective(got.start) == pytest.approx(bound, abs=1e-3)


def test_bound_is_valid_on_random_models():
    """At the relaxation's multipliers, and at random distortions of them."""
    rng = np.random.default_rng(3)
    checked = tight = 0
    for _ in range(25):
        n = int(rng.integers(2, 6))
        m = dm.Model("random")
        x = [m.continuous(f"x{j}", lb=-2.0, ub=2.0) for j in range(n)]
        inside = rng.uniform(-1.5, 1.5, n)

        def quadratic(at=None, m_x=x, size=n):
            q = rng.normal(size=(size, size)) * (rng.random((size, size)) < 0.6)
            b = rng.normal(size=size)
            expr = sum(q[i, j] * m_x[i] * m_x[j] for i in range(size) for j in range(size))
            expr = expr + sum(b[i] * m_x[i] for i in range(size))
            return expr, float(at @ q @ at + b @ at)

        m.minimize(quadratic(inside)[0] + 2.0 * sum(v**2 for v in x))
        for kind in rng.integers(0, 3, int(rng.integers(1, 4))):
            expr, value = quadratic(inside)
            expr = expr + x[0] ** 2
            value += inside[0] ** 2
            slack = float(rng.uniform(0.0, 0.5))
            if kind == 0:
                m.subject_to(expr <= value + slack)
            elif kind == 1:
                m.subject_to(expr >= value - slack)
            else:
                m.subject_to(expr == value)
        ev, structure, lb, ub, cl, cu = _parts(m)
        if structure is None:
            continue
        got = shor.shor_solution(structure, ev, lb, ub, cl, cu)
        if got is None:
            continue
        assert not got.infeasible
        points = [inside]
        for _ in range(3000):
            y = rng.uniform(-2.0, 2.0, n)
            rows = np.asarray(ev.evaluate_constraints(y))
            if np.all(rows <= cu) and np.all(rows >= cl):
                points.append(y)
        best = min(float(ev.evaluate_objective(y)) for y in points)
        for noise in (0.0, 0.1, 1.0):
            lam = got.multipliers * (1.0 + noise * rng.normal(size=cl.size))
            anchor = np.clip(got.support + noise * rng.normal(size=n), lb, ub)
            bound = lc.lagrangian_bound(structure, ev, anchor, lam, lb, ub, cl, cu)
            assert bound <= best + 1e-6 * (1.0 + abs(best))
            checked += 1
            tight += noise == 0.0 and bound > -1e3
    assert checked >= 30 and tight >= 5


def test_proves_infeasibility():
    """``|x y| <= (x^2 + y^2) / 2``, so ``x y = 1`` needs ``x^2 + y^2 >= 2``."""
    result = _step(_hyperbola(radius=1.9))
    assert result is not None and result.status == "infeasible" and result.gap_certified
    assert result.x is None and result.objective is None
    assert "Shor relaxation" in result.algorithm_route


@pytest.mark.parametrize("short_by", [0.0, 1e-9, 1e-7, 1e-6])
def test_a_model_that_misses_feasibility_by_rounding_is_not_infeasible(short_by):
    result = _step(_hyperbola(radius=2.0 - short_by))
    assert result is None or result.status == "optimal"


def test_no_multipliers_prove_a_feasible_model_infeasible():
    rng = np.random.default_rng(5)
    checked = 0
    for build in (_hyperbola, _circle, _triangle, _network, lambda: _hyperbola(radius=2.0)):
        model = build()
        ev, structure, lb, ub, cl, cu = _parts(model)
        got = shor.shor_solution(structure, ev, lb, ub, cl, cu)
        assert got is not None
        for scale in (0.0, 1.0, 1e3):
            for _ in range(8):
                lam = scale * got.multipliers + rng.normal(size=cl.size)
                ray = shor.ShorSolution(lam, rng.uniform(lb, ub), got.start, True, np.inf)
                assert not lc.proves_infeasible(structure, model, ev, ray, lb, ub, cl, cu, None)
                checked += 1
    assert checked == 120


def test_a_bound_above_the_objective_is_refused(monkeypatch):
    """A wrong bound must not become a certificate: the step declines."""
    monkeypatch.setattr(lc, "lagrangian_bound", lambda *a, **k: 2.5)
    assert _step(_hyperbola()) is None


def test_a_gap_is_left_to_the_search(monkeypatch):
    """The step bounds the triangle by -3/2, once, and declines; the search finds the
    optimum."""
    model = _triangle()
    ev, structure, lb, ub, cl, cu = _parts(model)
    got = shor.shor_solution(structure, ev, lb, ub, cl, cu)
    assert got.value == pytest.approx(-1.5, abs=1e-3)
    bounds = []
    whole = lc.lagrangian_bound

    def spy(*args, **kwargs):
        bounds.append(whole(*args, **kwargs))
        return bounds[-1]

    monkeypatch.setattr(lc, "lagrangian_bound", spy)
    # No multipliers beat the relaxation's, so those of the local solution are not tried.
    assert _step(model) is None
    assert bounds == [pytest.approx(-1.5, abs=1e-3)]
    monkeypatch.setenv(FLAG, "1")
    result = model.solve(time_limit=60)
    assert result.status == "optimal" and result.objective == pytest.approx(-1.0, abs=1e-4)
    assert "Shor relaxation" not in (result.algorithm_route or "")


def _above_the_triangle(offset):
    """``min z >= offset + (the triangle's sum)`` with ``z >= 0``, optimum ``offset - 1``.

    The relaxation puts ``z`` at ``offset - 3/2`` or, when that is negative, at 0."""
    m = _triangle()
    x = m._variables[:3]
    z = m.continuous("z", lb=0.0, ub=9.0)
    m.subject_to(z >= offset + x[0] * x[1] + x[1] * x[2] + x[0] * x[2])
    m.minimize(z)
    return m


@pytest.mark.parametrize("offset, worth", [(1.2, False), (2.0, True)])
def test_a_value_no_better_than_the_box_ends_the_step(offset, worth, monkeypatch):
    """The objective's own bound is 0. A relaxation that says no more gets neither the
    bound nor the local solve, which took most of the step on ``emfl050_3_3`` (#2921)."""
    model = _above_the_triangle(offset)
    ev, structure, lb, ub, cl, cu = _parts(model)
    got = shor.shor_solution(structure, ev, lb, ub, cl, cu)
    assert got.value == pytest.approx(max(offset - 1.5, 0.0), abs=1e-3)
    calls = []
    for owner, name in ((lc, "lagrangian_bound"), (_solver, "_solve_continuous")):
        whole = getattr(owner, name)

        def spy(*args, _whole=whole, _name=name, **kwargs):
            calls.append(_name)
            return _whole(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)
    assert _step(model) is None
    assert calls == (["lagrangian_bound", "_solve_continuous"] if worth else [])


def test_no_bound_no_local_solve(monkeypatch):
    monkeypatch.setattr(lc, "lagrangian_bound", lambda *a, **k: -np.inf)
    monkeypatch.setattr(_solver, "_solve_continuous", lambda *a, **k: pytest.fail("solved"))
    assert _step(_hyperbola()) is None


def test_the_value_is_the_bound_of_an_exact_relaxation():
    """In the units of the minimized objective, constant term included."""
    checked = 0
    for build, optimum in ((_hyperbola, 2.0), (_circle, -2.0), (lambda: _circle(True), -2.0)):
        for shift in (0.0, 7.0):
            m = build()
            expr = m._objective.expression + shift
            maximize = m._objective.sense == ObjectiveSense.MAXIMIZE
            m.maximize(expr) if maximize else m.minimize(expr)
            ev, structure, lb, ub, cl, cu = _parts(m)
            got = shor.shor_solution(structure, ev, lb, ub, cl, cu)
            want = optimum + (-shift if maximize else shift)
            assert got.value == pytest.approx(want, abs=1e-3)
            checked += 1
    assert checked == 6


def _with(build, change):
    model = build()
    change(model)
    return model


@pytest.mark.parametrize(
    "build",
    [
        lambda: _with(_hyperbola, lambda m: m.binary("b")),
        lambda: _with(_hyperbola, lambda m: m.subject_to(dm.exp(m._variables[0]) <= 60.0)),
        lambda: _with(_hyperbola, lambda m: m.subject_to(m._variables[0] ** 3 <= 60.0)),
        lambda: _with(lambda: dm.Model("convex"), _convex),
        lambda: _with(lambda: dm.Model("bilinear"), _bilinear),
        lambda: _with(lambda: dm.Model("linear-rows"), _curved_objective_only),
    ],
    ids=["integer", "exp", "cubic", "convex", "no-squares", "no-quadratic-row"],
)
def test_models_outside_its_class_never_reach_the_relaxation(build, monkeypatch):
    def reached(*args, **kwargs):
        raise AssertionError("the relaxation was built")

    monkeypatch.setattr(shor, "shor_solution", reached)
    assert _step(build()) is None


@pytest.mark.smoke
@pytest.mark.parametrize("kind", ["linear", "convex", "concave-max", "linear-rows"])
def test_a_model_it_cannot_help_is_turned_away_before_anything_is_compiled(kind, monkeypatch):
    """The step is on by default, so a model it cannot help must not pay for it."""
    m = dm.Model(kind)
    if kind == "linear":
        z = m.continuous("z", lb=-1.0, ub=1.0, shape=(3,))
        m.minimize(z[0] + z[1])
        m.subject_to(z[0] - z[2] == 0.5)
    elif kind == "convex":
        _convex(m)
    elif kind == "linear-rows":
        _curved_objective_only(m)
    else:
        x = m.continuous("x", lb=-1.0, ub=1.0)
        m.maximize(x - x**2)
    monkeypatch.setattr(_solver, "_make_evaluator", lambda *a: pytest.fail("compiled"))
    assert _step(m) is None


def _convex(m):
    x, y = m.continuous("x", lb=-3.0, ub=3.0), m.continuous("y", lb=-3.0, ub=3.0)
    m.minimize((x - 2.0) ** 2 + y**2)
    m.subject_to(x**2 + y**2 <= 1.0)
    m.subject_to(-(x**2) >= -4.0)


def _bilinear(m):
    x, y = m.continuous("x", lb=0.5, ub=3.0), m.continuous("y", lb=0.5, ub=3.0)
    m.minimize(x + y)
    m.subject_to(x * y == 1.0)


def _curved_objective_only(m):
    x = m.continuous("x", lb=-1.0, ub=1.0, shape=(2,))
    m.minimize(x[0] ** 2 - x[1] ** 2 + x[0] * x[1])
    m.subject_to(x[0] + x[1] <= 1.0)


def test_limits(monkeypatch):
    ev, structure, lb, ub, cl, cu = _parts(_network())
    assert shor.shor_solution(structure, ev, lb, ub, cl, cu) is not None
    late = time.perf_counter() - 1.0
    assert shor.shor_solution(structure, ev, lb, ub, cl, cu, deadline=late) is None
    for name, value in (("MAX_CLIQUE", 2), ("MAX_CONE_ENTRIES", 50), ("FOLD_MAX_BLOCK", 3)):
        with monkeypatch.context() as patch:
            patch.setattr(shor, name, value)
            assert shor.shor_solution(structure, ev, lb, ub, cl, cu) is None
    assert _step(_network(), time_limit=0.0) is None


def test_no_wall_clock_slice_under_deterministic(monkeypatch):
    """Only the caller's limit applies then: the work must not depend on machine speed."""
    monkeypatch.setenv(FLAG, "1")
    left = []
    relax = shor.shor_solution

    def spy(*args, deadline=None, **kwargs):
        left.append(deadline - time.perf_counter())
        return relax(*args, deadline=deadline, **kwargs)

    monkeypatch.setattr(shor, "shor_solution", spy)
    for deterministic in (False, True):
        assert _circle().solve(time_limit=100, deterministic=deterministic).status == "optimal"
    assert left[0] <= 100 * lc.LAGRANGIAN_SLICE and left[1] > 80.0


@pytest.mark.smoke
@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_a_solve_uses_the_step_unless_opted_out(flag, monkeypatch):
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    calls = []
    step = lc.solve_by_relaxation
    monkeypatch.setattr(lc, "solve_by_relaxation", lambda *a, **k: calls.append(1) or step(*a, **k))
    result = _circle(maximize=True).solve(time_limit=60)
    assert result.status == "optimal" and result.objective == pytest.approx(2.0, abs=1e-4)
    assert result.bound >= 2.0 - 1e-6
    empty = _hyperbola(radius=1.9).solve(time_limit=60)
    assert empty.status == "infeasible" and empty.gap_certified
    assert len(calls) == (0 if flag == "0" else 2)
    assert ("Shor relaxation" in (result.algorithm_route or "")) is (flag != "0")
    assert ("Shor relaxation" in (empty.algorithm_route or "")) is (flag != "0")


@pytest.mark.smoke
def test_the_flag_refuses_a_value_it_does_not_know(monkeypatch):
    monkeypatch.setenv(FLAG, "O")
    with pytest.raises(ValueError, match=FLAG):
        lc.shor_certificate_enabled()


@pytest.mark.smoke
@pytest.mark.parametrize(
    "options, runs",
    [
        ({}, True),
        ({"max_nodes": 10}, True),
        ({"pounce_options": {"max_iter": 50}}, True),
        ({"nlp_solver": "pounce", "mccormick_bounds": "auto"}, True),
        ({"nlp_solver": "ipopt"}, False),
        ({"root_cut_rounds": 3}, False),
        ({"structure_cuts": np.ones(2)}, False),
        ({"no_such_option": None}, False),
    ],
)
def test_an_option_the_step_would_drop_leaves_the_solve_to_the_search(options, runs):
    assert lc.honours_options(options) is runs


@pytest.mark.smoke
@pytest.mark.parametrize(
    "option", [{"structure_cuts": True}, {"nlp_solver": "nope"}, {"mccormick_bounds": "midpoint"}]
)
def test_a_refused_option_is_refused_on_a_model_the_step_settles(option, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert "Shor relaxation" in _circle().solve(time_limit=30).algorithm_route
    with pytest.raises(ValueError, match=next(iter(option))):
        _circle().solve(time_limit=30, **option)


@pytest.mark.smoke
@pytest.mark.parametrize("kind, optimum", [("compl", -0.5 + 1.75**0.5), ("sos1", 2.0**0.5)])
def test_conditions_that_are_not_rows_are_respected(kind, optimum, monkeypatch):
    """``max x + y`` on the circle is 2 without the extra condition."""
    monkeypatch.setenv(FLAG, "1")
    m = _circle(maximize=True)
    x, y = m._variables
    if kind == "compl":
        m.complementarity(x + 0.5, y + 0.5)
    else:
        z = m.continuous("z", lb=-3.0, ub=3.0, shape=(2,))
        m.subject_to(z[0] == x)
        m.subject_to(z[1] == y)
        m.sos1(z)
    result = m.solve(time_limit=30)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(optimum, abs=1e-4)


@pytest.mark.smoke
@pytest.mark.parametrize("bulk", [False, True], ids=["one by one", "in bulk"])
def test_linear_rows_count_however_they_were_added(bulk, monkeypatch):
    """``x + y <= 1`` cuts off half the circle's edge; dropped, the optimum would be 2."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("rows")
    x = m.continuous("x", lb=-3.0, ub=3.0, shape=(2,))
    m.maximize(x[0] + x[1])
    m.subject_to(x[0] ** 2 + x[1] ** 2 == 2.0)
    if bulk:
        m.add_linear_constraints(np.ones((1, 2)), x, "<=", np.array([1.0]))
    else:
        m.subject_to(x[0] + x[1] <= 1.0)
    assert m.num_constraints == 2
    step = _step(m)
    assert step is not None and step.objective == pytest.approx(1.0, abs=1e-5)
    assert m.num_constraints == 2
    assert m.solve(time_limit=30).objective == pytest.approx(1.0, abs=1e-4)


def test_a_callback_or_a_named_solver_skips_the_step(monkeypatch):
    monkeypatch.setenv(FLAG, "1")

    def reached(*args, **kwargs):
        raise AssertionError("the step ran")

    monkeypatch.setattr(lc, "solve_by_relaxation", reached)
    _circle().solve(time_limit=10, solver="pounce")
    _circle().solve(time_limit=10, skip_convex_check=True)
