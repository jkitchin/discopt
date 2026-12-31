"""The hull of a convex disjunct is solved as a convex model (#3014).

``gdp_method="hull"`` writes ``g(x) <= 0`` as ``s g(x / s) <= 0`` with ``s = z + 1e-8``. The
Rust solver has a rule for that. But the ranges of ``x`` and ``s`` allow ``x / s = 1e10``, a
factor such as 0.1 is rounded by 5.6e-8 of it, and for that the sum within ``g`` got a column of
its own, with which no rule proved the row. The rows ``x <= 100 z`` keep the quotient at 100."""

import discopt.modeling as dm
import numpy as np
import pytest

pytestmark = pytest.mark.requires_rust_solver

# Yields ``y(u)`` of the feed, concave, all with a factor that is no floating-point number.
CONCAVE = {
    "log": lambda f: 22 * dm.log(1 + f / 10),
    "root": lambda f: 9 * dm.sqrt(0.3 + f / 3),
    "square": lambda f: 3 * f - 14 * (f / 30 - 0.1) ** 2,
    "exp": lambda f: 40 * (1 - dm.exp(-f / 30)),
}
NUMPY = {
    "log": lambda f: 22 * np.log(1 + f / 10),
    "root": lambda f: 9 * np.sqrt(0.3 + f / 3),
    "square": lambda f: 3 * f - 14 * (f / 30 - 0.1) ** 2,
    "exp": lambda f: 40 * (1 - np.exp(-f / 30)),
}
FEED, PRICE, FIXED = 100.0, 30.0, 120.0
COST = {"log": 9.0, "root": 9.0, "square": 60.0, "exp": 9.0}


def _units(kinds, below=True):
    """Units that are installed or not and share a feed. The product is at most the yield, or
    with ``below=False`` at least that, which is not convex."""
    m = dm.Model("units")
    goal, feeds = 0, []
    for k, kind in enumerate(kinds):
        f, p = m.continuous(f"f{k}", lb=0, ub=FEED), m.continuous(f"p{k}", lb=0, ub=400)
        c = m.continuous(f"c{k}", lb=0, ub=20_000)
        y = CONCAVE[kind](f)
        cost = COST[kind] * f + FIXED
        if below:
            on, off = [p - y <= 0, cost - c <= 0], [f == 0, p == 0, c == 0]
            goal = goal + PRICE * p - c
        else:  # the product costs, and has to be at least the yield
            on, off = [y - p <= 0, cost - c <= 0], [f == 0, p == 0, c == 0]
            goal = goal + 2 * COST[kind] * PRICE * f / 20 - p - c
        m.either_or([on, off], name=f"u{k}")
        feeds.append(f)
    m.subject_to(dm.sum(feeds) <= FEED)
    m.maximize(goal)
    return m


def _best(kind, below):
    """The best profit of one unit on a fine grid of its feed."""
    f = np.linspace(0, FEED, 200_001)
    y, cost = NUMPY[kind](f), COST[kind] * f + FIXED
    if below:
        return max(0.0, (PRICE * np.clip(y, 0, 400) - cost).max())
    worth = 2 * COST[kind] * PRICE * f / 20 - np.maximum(y, 0) - cost
    return max(0.0, worth[y <= 400].max())


@pytest.mark.parametrize("kind", CONCAVE)
def test_the_hull_is_proven_convex_as_the_big_m_is(kind):
    best = _best(kind, True)
    assert best > 10, "the unit is not worth installing: nothing is tested"
    for method in ("hull", "big-m"):
        r = _units([kind]).solve(gdp_method=method, time_limit=30)
        assert r.status == "optimal", method
        assert r.objective == pytest.approx(best, rel=2e-4)
        assert r.bound >= best * (1 - 1e-6)
        assert r.solver_stats["rust/method"] == "convex", method


def test_several_units_have_the_optimum_of_the_big_m():
    hull, big = (
        _units(["log", "root", "exp", "log"]).solve(gdp_method=g, time_limit=30)
        for g in ("hull", "big-m")
    )
    assert hull.status == big.status == "optimal"
    assert hull.objective == pytest.approx(big.objective, rel=2e-4)
    assert hull.solver_stats["rust/method"] == "convex"
    # It was a spatial search of many nodes.
    assert hull.node_count <= big.node_count + 5


@pytest.mark.parametrize("kind", CONCAVE)
def test_the_hull_of_a_row_that_is_not_convex_is_not_taken_for_one(kind):
    best = _best(kind, False)
    r = _units([kind], below=False).solve(gdp_method="hull", time_limit=30)
    assert r.solver_stats["rust/method"] != "convex"
    assert r.bound >= best - 1e-4 * max(1.0, best)
    assert r.status == "optimal" and r.objective == pytest.approx(best, rel=2e-4, abs=2e-3)
