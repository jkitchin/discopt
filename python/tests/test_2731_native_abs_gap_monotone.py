"""#2731: loosening ``abs_gap_tolerance`` must not switch off the relative stop.

The native spatial kernel lifted its conjoined absolute ceiling (#1871/#2000) only
for requests at or below 1e-6. A request of 2e-6 kept the #1243 ``min`` mapping,
whose ceiling ``min(gap_tolerance, a) = 2e-6`` is far tighter than the relative
arm at objective ~1e4: certified in 5 nodes at 1e-6, node limit at 2e-6.
"""

import math

import pytest
from discopt.modeling import Model

TOLS = [0.0, 1e-7, 1e-6, 2e-6, 1e-5, 1e-4, 1e-3]


def _model(offset):
    m = Model()
    x = [m.continuous(f"x{i}", lb=0, ub=5) for i in range(4)]
    m.subject_to(x[0] * x[1] + x[2] * x[3] >= 6)
    m.minimize(offset + sum(x))
    return m


def _solve(offset, a, cap=10):
    return _model(offset).solve(
        threads=1, time_limit=15, max_nodes=cap, gap_tolerance=1e-4, abs_gap_tolerance=a
    )


@pytest.mark.smoke
@pytest.mark.parametrize("a", [1e-6, 2e-6])
@pytest.mark.usefixtures("python_routes")
def test_issue_model_certifies_at_both_tolerances(a):
    r = _solve(10000.0, a)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified, (r.status, r.node_count)
    assert r.bound <= 10000.0 + 2 * math.sqrt(6) + 1e-9


@pytest.mark.parametrize("offset", [10000.0, -2 * math.sqrt(6)])
def test_loosening_the_absolute_tolerance_preserves_a_stop(offset):
    """For a fixed relative tolerance, a stop at ``a`` is a stop at every ``a' > a``."""
    truth = offset + 2 * math.sqrt(6)
    certified = []
    for a in TOLS:
        r = _solve(offset, a)
        assert r.bound is None or r.bound <= truth + 1e-9, (a, r.bound)
        certified.append(bool(r.gap_certified))
    first = certified.index(True) if True in certified else len(certified)
    assert all(certified[first:]), dict(zip(TOLS, certified))
    if offset > 0:
        # Far from zero the relative arm alone closes this model's gap.
        assert all(certified), dict(zip(TOLS, certified))
