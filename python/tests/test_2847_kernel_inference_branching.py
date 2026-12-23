"""#2847: inference branching in the native spatial kernel.

Pseudocosts carry no information while the LP bound does not move, and the pick then
fell to the lowest column index: a facility location tree depended on how the
customers were numbered. ``DISCOPT_KERNEL_INFERENCE_BRANCHING`` adds what bound
propagation closed after each branch to the score, and
``DISCOPT_KERNEL_STRONG_BRANCH_WARM`` starts the strong-branching LPs from the node's
basis. Both change only the search order, so every arm certifies the same optimum.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

pytestmark = pytest.mark.smoke

FLAGS = ("DISCOPT_KERNEL_INFERENCE_BRANCHING", "DISCOPT_KERNEL_STRONG_BRANCH_WARM")


def _facility_model():
    """Two free facilities, seven customers, weighted max-norm distances."""
    n, p = 7, 2
    rng = np.random.default_rng(0)
    at = rng.uniform(0, 10, (n, 2))[::-1]
    w = rng.integers(1, 20, n).astype(float)[::-1]
    m = dm.Model("facility")
    b = m.binary("b", shape=(n, p))
    xy = m.continuous("xy", shape=(p, 2), lb=0, ub=10)
    d = m.continuous("d", shape=(n, p), lb=0, ub=20)
    for i in range(n):
        m.subject_to(sum(b[i, j] for j in range(p)) == 1)
        for j in range(p):
            for c in range(2):
                m.subject_to(d[i, j] >= xy[j, c] - at[i, c])
                m.subject_to(d[i, j] >= at[i, c] - xy[j, c])
    for j in range(p):
        m.subject_to(sum(w[i] * b[i, j] for i in range(n)) <= 0.6 * w.sum())
    m.minimize(sum(w[i] * b[i, j] * d[i, j] for i in range(n) for j in range(p)))
    return m


def _solve(monkeypatch, inference: bool, warm: bool):
    for flag, on in zip(FLAGS, (inference, warm)):
        monkeypatch.setenv(flag, "1" if on else "0")
    r = _facility_model().solve(time_limit=60, deterministic=True)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.solver_stats["tree/pseudocost_picks"] > 0, "the integer rule never ran"
    return r


def test_every_arm_certifies_the_same_optimum_and_inference_shrinks_the_tree(monkeypatch):
    off = _solve(monkeypatch, inference=False, warm=False)
    arms = {k: _solve(monkeypatch, *k) for k in ((True, False), (False, True), (True, True))}
    for r in arms.values():
        assert r.objective == pytest.approx(off.objective, rel=1e-6)
        assert r.bound <= r.objective + 1e-6
    # Measured: 95 nodes without the inference score, 27 with it.
    assert arms[True, False].node_count < off.node_count / 2
    # The warm start alone may move the tree, never the answer (asserted above).
