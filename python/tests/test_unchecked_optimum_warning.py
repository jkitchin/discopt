"""An ``optimal`` that the Rust solver could not check to the last digit comes with a warning.

Where the costs of a linear model tie with its rows but for rounding, the last digit decides
whether the objective has an end. That is decided in exact arithmetic, and with thousands of ties
it is too much work. The answer then holds up to rounding only, and the caller is told.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_rust_solver


@pytest.fixture(autouse=True)
def _the_crate(monkeypatch):
    # A lane of CI names a route of its own.
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_LP_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _solved(n: int, cost: float, ub: float = float("inf"), **options):
    """``n`` times ``cost z - 0.1 x`` over ``x <= 3 z``, and what was warned of.

    It ties but for rounding at 0.3, and has an end at ``0.1 + 0.2``."""
    m = dm.Model("ties")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=ub)
    z = m.continuous("z", shape=(n,), lb=0.0, ub=ub)
    k = m.integer("k", lb=0, ub=5)
    m.minimize(cost * dm.sum(z) - 0.1 * dm.sum(x) + k)
    m.subject_to(x - 3.0 * z <= 0.0)
    m.subject_to(z[0] + k >= 1.5)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        result = m.solve(time_limit=60, **options)
    return result, [str(w.message) for w in heard if "up to rounding" in str(w.message)]


@pytest.mark.parametrize("options", [{}, {"solver": "rust"}])
def test_an_unchecked_optimum_warns(options):
    result, heard = _solved(2300, 0.1 + 0.2, **options)
    assert result.status == "optimal"
    assert len(heard) == 1 and "Bounds on both sides" in heard[0]
    assert result.solver_stats["rust/warning"] == heard[0]


@pytest.mark.parametrize(
    "n, cost, ub",
    [(2300, 0.35, float("inf")), (2300, 0.1 + 0.2, 1e3), (30, 0.1 + 0.2, float("inf"))],
)
def test_a_checked_one_does_not(n, cost, ub):
    """No tie, no open side, or few enough ties to decide."""
    result, heard = _solved(n, cost, ub)
    assert result.status == "optimal"
    assert not heard and "rust/warning" not in result.solver_stats
