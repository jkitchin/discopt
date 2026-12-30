"""An explicit ``max_nodes`` keeps a convex MINLP off the #1059 auto-route.

Found while measuring #2588: the MIP-NLP route reads ``max_nodes`` as
``max_iterations``, which on ``lp_nlp_bb`` caps only the feasibility-pump
initializer, so the caller's node cap was silently dropped. Measured on
``rsyn0805m`` with ``max_nodes=5``: routed to ``lp_nlp_bb``, 238 nodes. The route
now declines, as it does for every other option it cannot honour, and the
branch-and-bound path that honours the cap solves the model.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import pytest

# These look inside the convex route that the Rust crate stands in for (#2914).
pytestmark = pytest.mark.usefixtures("python_routes")


def _convex_minlp():
    m = dm.Model("convex_minlp")
    x = m.continuous("x", shape=(4,), lb=-2.0, ub=2.0)
    y = m.binary("y", shape=(4,))
    for i in range(4):
        m.subject_to(x[i] <= 2.0 * y[i])
        m.subject_to(-x[i] <= 2.0 * y[i])
    m.subject_to(y[0] + y[1] + y[2] + y[3] <= 2)
    target = (1.3, -0.7, 0.9, -1.6)
    m.minimize(sum((x[i] - target[i]) ** 2 for i in range(4)) + 0.1 * sum(y[i] for i in range(4)))
    return m


def test_default_solve_takes_the_route_and_explicit_max_nodes_does_not():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        routed = _convex_minlp().solve(time_limit=30)
        capped = _convex_minlp().solve(time_limit=30, max_nodes=3)
    assert (routed.algorithm_route or "").startswith("mip-nlp"), routed.algorithm_route
    assert not (capped.algorithm_route or "").startswith("mip-nlp"), capped.algorithm_route
    assert capped.node_count is not None and capped.node_count <= 10
