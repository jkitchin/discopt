"""Complementarity whose sides have no finite bound.

A big-M turns a side off with a bound on it, so ``Model.complementarity``, ``Model.mcp`` and
``from_nl`` used to refuse these models at ``solve``: 127 of 127 MacMPEC instances. The GDP
pass now writes such a disjunction as ``min(f, g) == 0``, which the Rust solver branches on.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.gdp_reformulate import reformulate_gdp as gdp_pass
from discopt.mpec_report import _flat_from_result, source_residual_report

pytestmark = [pytest.mark.smoke, pytest.mark.requires_rust_solver]


@pytest.fixture(autouse=True)
def _the_crate(monkeypatch):
    # A lane of CI names a route of its own.
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_LP_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _solve(m, **kw):
    r = m.solve(time_limit=60.0, **kw)
    assert r.status == "optimal" and r.gap_certified, r.status
    report = source_residual_report(m, x_flat=_flat_from_result(m, r))
    assert float(report.complementarity.value) <= 1e-6
    return r


def _bard1(**kw) -> dm.Model:
    """MacMPEC ``bard1``: a bilevel QP by its KKT conditions, every column without an upper
    bound. The optimum is 17, at (1, 0)."""
    m = dm.Model("bard1")
    x, y = m.continuous("x", lb=0, **kw), m.continuous("y", lb=0, **kw)
    mult = m.continuous("mult", shape=(3,), lb=0, **kw)
    m.minimize((x - 5) ** 2 + (2 * y + 1) ** 2)
    m.subject_to(2 * (y - 1) - 1.5 * x + mult[0] - 0.5 * mult[1] + mult[2] == 0)
    for k, side in enumerate((3 * x - y - 3, 4 - x + 0.5 * y, 7 - x - y)):
        m.complementarity(side, mult[k], name=f"c{k}")
    return m


def test_a_bilevel_model_needs_no_bounds():
    r = _solve(_bard1())
    assert r.objective == pytest.approx(17.0, abs=1e-4)
    assert "rust" in r.algorithm_route


def test_the_row_replaces_only_a_side_without_a_big_m():
    def rows(m):
        out = gdp_pass(m, method="big-m")
        pairs = [c for c in out._constraints if (c.name or "").endswith("_min")]
        return len(pairs), sum(v.var_type.value == "binary" for v in out._variables)

    assert rows(_bard1()) == (3, 0)
    assert rows(_bard1(ub=10.0)) == (0, 6)  # two selectors a pair, as before


@pytest.mark.parametrize("method", ["big-m", "hull", "mbigm"])
def test_every_lowering_of_the_disjunction_takes_it(method):
    out = gdp_pass(_bard1(), method=method)
    assert sum((c.name or "").endswith("_min") for c in out._constraints) == 3


def test_the_tree_in_python_reads_the_row():
    """An option the Rust solver does not take keeps the solve in Python, which has no split
    for the row: slower, and still never the value of a point off it."""
    r = _solve(_scholtes4(), solver="bb")
    assert "Python" in r.algorithm_route
    assert r.objective == pytest.approx(0.0, abs=5e-6)


def test_a_callback_and_a_gdp_method_keep_the_split():
    """Both go to the Rust solver (#2610). The callback sees points of the pair alone, and what
    it refuses, here the best one (3, 0), leaves the next best."""
    r = _solve(_scholtes4(), gdp_method="hull")
    assert "rust" in r.algorithm_route and r.objective == pytest.approx(0.0, abs=5e-6)

    m = dm.Model("refused")
    x, y = m.integer("x", lb=0), m.integer("y", lb=0)
    m.minimize((x - 3) ** 2 + (y - 2) ** 2)
    m.complementarity(x, y)
    seen = []

    def keep(_ctx, _model, solution):
        seen.append((round(float(solution["x"])), round(float(solution["y"]))))
        return seen[-1] != (3, 0)

    r = _solve(m, incumbent_callback=keep)
    assert "rust" in r.algorithm_route and r.objective == pytest.approx(5.0, abs=1e-4)
    assert (3, 0) in seen and all(a * b == 0 for a, b in seen), seen


def test_other_disjunctions_without_a_big_m_are_still_refused():
    m = dm.Model("either")
    x, y = m.continuous("x", lb=0), m.continuous("y", lb=0)
    m.minimize((x - 1) ** 2 + (y - 1) ** 2)
    m.either_or([[x == 0], [y == 0]])
    with pytest.raises(ValueError, match="no valid finite big-M"):
        gdp_pass(m, method="big-m")


def _scholtes4() -> dm.Model:
    m = dm.Model("scholtes4")
    a, b, c = m.continuous("a", lb=0), m.continuous("b", lb=0), m.continuous("c")
    m.minimize(a + b - c)
    m.subject_to(c <= 4 * a)
    m.subject_to(c <= 4 * b)
    m.complementarity(a, b)
    return m


def test_a_small_product_is_no_complementarity():
    """MacMPEC ``scholtes4``: ``a * b <= 1e-6`` holds at ``a = b = 1e-3`` with an objective
    of -2e-3, below the optimum of 0. A certified value there is a false one."""
    r = _solve(_scholtes4())
    assert r.objective == pytest.approx(0.0, abs=5e-6) and r.bound <= 1e-6


def test_a_box_relation_with_a_free_residual():
    """``y ⊥ z in [-1, 1]`` with ``y`` free: each end of the box, and the inside."""
    for y_to, z_to, want in ((3.0, -1.0, 0.0), (-3.0, 1.0, 0.0), (2.0, 0.0, 1.0), (0.1, 0.0, 0.01)):
        m = dm.Model("box")
        z, y = m.continuous("z", lb=-1, ub=1), m.continuous("y")
        m.minimize((y - y_to) ** 2 + (z - z_to) ** 2)
        m.mcp(y, z, name="c")
        assert _solve(m).objective == pytest.approx(want, abs=1e-5)


def test_curved_sides_without_a_bound():
    """``x**2 - 4 >= 0`` against ``y - 1 >= 0``, both free: the nearest point to (0, 3) is
    (2, 3) or (-2, 3), at a squared distance of 4."""
    m = dm.Model("curved")
    x, y = m.continuous("x"), m.continuous("y")
    m.minimize(x**2 + (y - 3) ** 2)
    m.complementarity(x**2 - 4, y - 1)
    assert _solve(m).objective == pytest.approx(4.0, abs=1e-4)


def test_an_infeasible_pair_is_infeasible():
    m = dm.Model("none")
    x, y = m.continuous("x", lb=0), m.continuous("y", lb=0)
    m.minimize(x + y)
    m.subject_to(x >= 1)
    m.subject_to(y >= 1)
    m.complementarity(x, y)
    assert m.solve(time_limit=30.0).status == "infeasible"


def test_random_pairs_agree_with_an_enumeration():
    """Convex QPs over columns with no upper bound and three pairs, against the best of the
    eight models in which one side of each pair is fixed."""
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(6):
        q, a = rng.integers(-3, 6, size=6), rng.integers(-2, 4, size=6)

        def build(fixed=None, q=q, a=a):
            m = dm.Model("random")
            x = m.continuous("x", shape=(6,), lb=0)
            m.minimize(sum((x[k] - int(q[k])) ** 2 for k in range(6)))
            m.subject_to(sum(int(a[k]) * x[k] for k in range(6)) >= 2)
            for k in range(3):
                if fixed is None:
                    m.complementarity(x[k], x[k + 3], name=f"c{k}")
                else:
                    m.subject_to(x[k + 3 * fixed[k]] == 0)
            return m

        cases = [build(f).solve(time_limit=30.0) for f in itertools.product((0, 1), repeat=3)]
        values = [r.objective for r in cases if r.status == "optimal"]
        assert all(r.status in ("optimal", "infeasible") for r in cases)
        if not values:
            assert build().solve(time_limit=30.0).status == "infeasible"
        else:
            assert _solve(build()).objective == pytest.approx(min(values), abs=1e-4)
        checked += 1
    assert checked == 6


def test_a_saved_model_solves_the_same_way():
    from discopt.serialize import dumps, loads

    assert _solve(loads(dumps(_bard1()))).objective == pytest.approx(17.0, abs=1e-4)
    assert _solve(_bard1().clone()).objective == pytest.approx(17.0, abs=1e-4)


def test_a_model_that_cannot_be_recentred_is_still_the_callers_own():
    """Recentring declines a model with declared logic, which is then solved by a nested call
    as it is. That call went to the earlier routes, and ``hakonsen`` ended without a bound."""
    m = dm.Model("shifted")
    x, y = m.continuous("x", lb=1000, ub=1010), m.continuous("y", lb=0, ub=10)
    m.either_or([[x <= 1002, y >= 3], [x >= 1006, y <= 2]])
    m.minimize((x - 1004) ** 2 * y - y**2 + x * y)
    r = m.solve(time_limit=30.0)
    assert "_DisjunctiveConstraint" in r.solver_stats["recentre/skipped"]
    assert r.solver_stats["rust/class"] == "logic"
    assert r.status == "optimal" and r.objective == pytest.approx(0.0, abs=1e-4)
