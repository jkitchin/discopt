"""A row's tolerance rests on its slopes, and a slope speaks of a small move only.

``verify_point`` lets a row miss by ``1e-6 |J_ij x_j|``: the column can make up for it with a
move of ``1e-6`` of itself. Next to the zero of a root the slope is 1e9 and that is not so.
The random models of ``discopt_benchmarks/scripts/oximo_fuzz`` found it in the Rust solver,
whose check (``point_check.rs``) has the same tolerance.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import Constraint
from discopt.validation import feasibility as F
from discopt.validation.examiner import examine
from discopt.validation.feasibility import moves_repair, verify_point


def _root_model(row="<="):
    """The best is 1.0599 at (-1.619, 1.519); a grid of 3.3 million points has none above."""
    m = dm.Model("root")
    x = m.continuous("x", lb=-2, ub=0)
    y = m.continuous("y", lb=-2, ub=3)
    m.maximize(-3 * x - 2.5 * y)
    m.subject_to(-3 * x - 2 * y <= 1.8193727070786263)
    root = x + y - 0.39 * x * y + 6 * dm.sin(dm.sqrt((2.95 * y) ** 2 - 6))
    m.subject_to(root <= -2.58)
    if row != "<=":  # as ``from_nl`` has them; ``subject_to`` turns every row to ``<=``
        body = -root if row == ">=" else root
        m._constraints[1] = Constraint(body=body, sense=row, rhs=2.58 if row == ">=" else -2.58)
    m.subject_to(-(x**2) + 4.21 * x * y <= 11.21)
    return m


#: Next to the zero of the root, where the second row misses by 2.6.
MISSED = np.array([-1.1592378640789696, 0.8303355060281961])


@pytest.mark.parametrize("row", ["<=", ">=", "=="])
def test_a_slope_that_holds_nowhere_allows_nothing(row):
    m = _root_model(row)
    ev = make_evaluator(m)
    scale = F.jacobian_row_scales(F.screen_jacobian(ev, MISSED), MISSED)[1]
    miss = ev.evaluate_constraints(MISSED)[1] - float(m._constraints[1].rhs)
    miss = -miss if row == ">=" else miss
    assert miss > 2.5 and scale > 1e6 * miss  # what the slope alone would allow
    verdict = verify_point(m, MISSED)
    assert not verdict.ok
    assert "no small move repairs it" in verdict.reason
    if row != "==":
        assert verify_point(m, [-1.61905504, 1.5188962]).ok


def test_the_examiner_does_not_pass_it_either():
    m = _root_model()
    result = m.solve(time_limit=30)
    result.x = {"x": np.asarray(MISSED[0]), "y": np.asarray(MISSED[1])}
    report = examine(result, m)
    scaled = [c for c in report.checks if c.name == "primal_con_feas (scaled)"]
    assert len(scaled) == 1 and not scaled[0].passed


@pytest.mark.parametrize("route", ["rust", "python"])
def test_no_optimum_is_claimed_at_such_a_point(route, monkeypatch):
    """The Python routes certified 2.2345 at (-0.053, -0.830)."""
    if route == "python":
        for crate in ("LINEAR", "CONVEX", "SPATIAL"):
            monkeypatch.setenv(f"DISCOPT_{crate}_CRATE", "0")
    result = _root_model().solve(time_limit=5)
    assert result.objective is None or result.objective <= 1.0599247
    assert result.bound is None or result.bound >= 1.0599246


@pytest.mark.parametrize("where", ["row <=", "row >=", "objective"])
def test_a_function_with_a_value_outside_the_bounds_only(where):
    """``(1 - 3 x) y`` is 0 at best, and above it only for the ``y`` that the bound's own
    tolerance lets through."""
    m = dm.Model("log")
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=0, ub=3)
    f = dm.log((1 - 3 * x) * y)
    if where == "objective":
        m.minimize(f)
    else:
        m.minimize(x)
        m.subject_to(f <= 0 if where == "row <=" else f >= -40)
    verdict = verify_point(m, [1.0, -2.4e-12])
    assert not verdict.ok
    assert "at the point in its bounds" in verdict.reason


def test_a_point_a_hair_outside_its_bounds_is_still_one():
    m = dm.Model("hair")
    x = m.continuous("x", lb=1, ub=3)
    m.minimize(dm.log(x))
    m.subject_to(dm.sqrt(x) >= 1)
    assert verify_point(m, [1 - 1e-9]).ok


def test_rows_that_their_scale_allows_are_as_before():
    """Rows of every size, off by a part of what the scale allows: none is refused, linear
    or smooth."""
    rng = np.random.default_rng(7)
    tried = 0
    for _ in range(60):
        n = int(rng.integers(1, 5))
        point = rng.uniform(1, 9, n) * 10.0 ** rng.integers(-1, 5, n)
        m = dm.Model("scaled")
        x = [m.continuous(f"x{j}", lb=0, ub=1e6) for j in range(n)]
        terms = [
            lambda v, c: c * v,
            lambda v, c: c * v**2,
            lambda v, c: c * dm.sqrt(v),
            lambda v, c: c * dm.log(v),
            lambda v, c: c / v,
        ]
        for _row in range(4):
            coef = rng.uniform(-5, 5, n) * 10.0 ** rng.integers(0, 4)
            body = sum(terms[int(rng.integers(len(terms)))](v, float(c)) for v, c in zip(x, coef))
            m.subject_to(body <= 0)
        m.minimize(x[0])
        ev = make_evaluator(m)
        J = F.screen_jacobian(ev, point)
        allowed = F.ABS_TOL * F.jacobian_row_scales(J, point)
        # Every right-hand side such that the row misses by 90 % of what is allowed.
        g = ev.evaluate_constraints(point)
        for i, con in enumerate(m._constraints):
            con.rhs = float(g[i] - 0.9 * allowed[i])
        ev = make_evaluator(m)
        small = F.ABS_TOL * np.maximum(1, [abs(c.rhs) for c in m._constraints])
        tried += int(np.sum(0.9 * allowed > small))
        verdict = verify_point(m, point, evaluator=ev)
        assert "no small move" not in verdict.reason, verdict
    assert tried >= 30


def test_rows_are_judged_one_by_one_whatever_they_share():
    """Each row alone and all together, for rows that pull at one column in both ways."""

    class Rows:
        """``a_i sqrt(x_i) + b_i x_n`` with a slope of its own making for some."""

        def __init__(self, n, rng):
            self.a, self.b = rng.uniform(-4, 4, n), rng.uniform(-4, 4, n)
            self.calls = 0

        def evaluate_constraints(self, x):
            self.calls += 1
            return self.a * np.sqrt(x[:-1]) + self.b * x[-1]

        def jacobian(self, x):
            J = np.diag(self.a / (2 * np.sqrt(x[:-1])))
            return np.column_stack([J, self.b])

    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(40):
        n = 12
        ev = Rows(n, rng)
        x = np.append(10.0 ** rng.uniform(-6, 3, n), rng.uniform(1, 1e4))
        J, g = ev.jacobian(x), ev.evaluate_constraints(x)
        way = rng.choice([-1.0, 1.0], n)
        # From well within the move to well beyond it.
        reach = 1e-6 * np.abs(J * x).sum(axis=1)
        viol = reach * 10.0 ** rng.uniform(-1, 1, n)
        rhs = g - way * viol
        rows, within = np.arange(n), np.zeros(n)
        together = moves_repair(ev, x, J, rows, rhs, way, viol, within)
        apart = [
            bool(moves_repair(ev, x, J[[i]], rows[[i]], rhs[[i]], way[[i]], viol[[i]], within[[i]]))
            for i in rows
        ]
        np.testing.assert_array_equal(together, apart)
        np.testing.assert_array_equal(together, viol <= reach * 1.01)
        seen |= set(together.tolist())
    assert seen == {False, True}


def test_rows_that_move_alike_share_an_evaluation():
    class Linear:
        calls = 0

        def evaluate_constraints(self, x):
            self.calls += 1
            return A @ x

    A = np.ones((500, 3)) * np.arange(1, 501)[:, None]
    ev, x = Linear(), np.array([1e3, 2e3, 3e3])
    viol = 1e-6 * (A @ x) / 2
    rows = np.arange(500)
    done = moves_repair(ev, x, A, rows, A @ x - viol, np.ones(500), viol, np.zeros(500))
    assert done.all() and ev.calls == 1
