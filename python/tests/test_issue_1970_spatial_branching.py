"""#1970: the native kernel's spatial branching rule.

The kernel split the widest operand of the single term with the largest McCormick
gap, at the LP value. ``DISCOPT_KERNEL_SPATIAL_BRANCHING`` scores every operand of
every violated term (its share of the gaps plus a spatial pseudocost) and pulls the
split point toward the midpoint, after SCIP's nonlinear-handler rule (default ON
since #1970; ``=0`` is the legacy rule). Only the branching order changes, so both
arms must certify the same optimum; the probe counter ``tree/spatial_score_picks``
says whether the rule ran.
"""

from __future__ import annotations

from pathlib import Path

import discopt.modeling as dm
import pytest

NOUS1 = Path(__file__).parent / "data" / "issue_1871" / "nous1.nl"
NOUS1_OPT = 1.567071935677213  # SCIP 10, and MINLPLib's =opt=


def _chain_model() -> dm.Model:
    m = dm.Model("chain")
    x, y, z, w, v = (m.continuous(n, lb=0, ub=2) for n in "xyzwv")
    m.subject_to(x + y + z + w + v <= 4)
    m.minimize(-x * y - y * z - z * w - w * v + 0.3 * x * v)
    return m


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.requires_rust_solver
def test_nous1_certifies():
    """The issue's probe: OFF ends at the time limit (bound ~1.21 after ~64k nodes
    at 120 s); ON (the default) certifies in ~12k nodes, ~33 s on a dev machine.

    The default is the Rust solver since #2610, which answers it. Measured 2026-12-28,
    one core: 3,080 nodes in 8.8 s."""
    r = dm.from_nl(str(NOUS1)).solve(time_limit=150, gap_tolerance=1e-4)
    assert "rust-spatial" in r.algorithm_route, r.algorithm_route
    assert r.bound <= NOUS1_OPT + 1e-6
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(NOUS1_OPT, rel=1e-4)
