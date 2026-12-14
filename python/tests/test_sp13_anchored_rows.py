"""SP-13: anchored envelope rows in the native spatial kernel.

``DISCOPT_KERNEL_ANCHORED_ROWS`` (``SpatialTreeConfig::anchored_rows``, default OFF).
A node LP rebuilt per box moves every envelope row's coefficients, so the warm dual
simplex starts far from the child's optimum. With the flag on, a node's envelope rows
are built on an ancestor's box and only the terms reading the branched column are
refreshed on the node's own box; every row still holds on the node's box. The row
validity and the basis splice are pinned in Rust
(``anchored_rows_are_valid_and_bracket_the_per_box_bound_sp13``,
``anchored_basis_splice_round_trips_sp13``,
``anchored_rows_tree_certifies_the_per_box_optimum_sp13``); these tests pin the
solver-level wiring and that both arms certify the same optimum.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt import _rust

FLAG = "DISCOPT_KERNEL_ANCHORED_ROWS"


@pytest.mark.smoke
def test_the_flag_is_off_by_default(monkeypatch):
    from discopt.solver import _kernel_anchored_rows_enabled

    monkeypatch.delenv(FLAG, raising=False)
    assert not _kernel_anchored_rows_enabled()
    for on in ("1", "true", "on"):
        monkeypatch.setenv(FLAG, on)
        assert _kernel_anchored_rows_enabled()
    monkeypatch.setenv(FLAG, "0")
    assert not _kernel_anchored_rows_enabled()


@pytest.mark.smoke
def test_the_kernel_default_is_off():
    sig = _rust.solve_spatial_tree_py.__text_signature__ or ""
    assert "anchored_rows=False" in sig, sig


def _three_products():
    """min x0*x1 - 2 x1*x2 + x0^2 - x2  s.t.  x0 + x1 + x2 <= 2.5, x in [-1, 2]^3.

    Nonconvex with three lifted terms; its tree branches (the Rust test of the same
    model explores more than 3 nodes). Optimum -8.625 at (-1, 2, 1.5)."""
    m = dm.Model("sp13_three_products")
    x = [m.continuous(f"x{i}", lb=-1.0, ub=2.0) for i in range(3)]
    m.subject_to(x[0] + x[1] + x[2] <= 2.5)
    m.minimize(x[0] * x[1] - 2.0 * x[1] * x[2] + x[0] ** 2 - x[2])
    return m


@pytest.mark.smoke
def test_both_arms_certify_the_same_optimum_and_the_probe_fires(monkeypatch):
    results = {}
    for arm in ("0", "1"):
        monkeypatch.setenv(FLAG, arm)
        r = _three_products().solve(time_limit=60)
        results[arm] = r
        assert str(r.status).endswith("optimal"), (arm, r.status)
        assert abs(r.objective - (-8.625)) <= 1e-5, (arm, r.objective)
    st_off = results["0"].solver_stats or {}
    st_on = results["1"].solver_stats or {}
    assert "tree/anchor_local_rows" in st_on, sorted(st_on)
    assert st_off.get("tree/anchor_local_rows", 0) == 0
    # The tree branches (7 nodes when written), so the branched column's terms
    # were refreshed and the children started warm from the spliced basis.
    assert st_on.get("tree/nodes", 0) > 1, st_on
    assert st_on["tree/anchor_local_rows"] > 0, st_on
    assert st_on.get("tree/warm_starts", 0) > 0, st_on
