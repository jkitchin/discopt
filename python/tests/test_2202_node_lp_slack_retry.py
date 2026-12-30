"""#2202: an undecided native-kernel node LP is re-solved once from the slack basis.

``DISCOPT_NODE_LP_SLACK_RETRY`` (``SpatialTreeConfig::node_lp_slack_retry``, default
ON, ``=0`` opts out). A child's node LP starts from its ancestor's basis (#1935); on
MINLPLib ``nous1`` that start sends the warm dual into a breakdown and the cold
primal fallback ends ``Numerical`` too, so the node is undecided and branches with
its parent's bound. Under fixed-row permutations the cascade stalled nous1 at the
time limit with ~1,400 undecided nodes, with ``DISCOPT_DUAL_PROOF_PROPAGATION`` on
or off: the macOS/arm64 stall #2202 reported. The captured LPs themselves are pinned
in Rust (``bnb::spatial_kernel::tests::
inherited_basis_numerical_node_lp_is_decided_by_slack_retry_2202``), but since #2212 the
engine decides them itself and that test asserts the retry does NOT fire.

The probe that makes the retry fire and decide a node LP is the Rust unit test
``bnb::spatial_kernel::tests::an_undecided_node_lp_is_decided_by_the_slack_retry_2202``:
a start that is not optimal, no pivots allowed and the dual routes declining leave the first
solve undecided; the retry from the slack basis decides it optimal with a finite safe bound
(2 solves, outcome ``Some(true)``). With the retry disabled in the source it fails with
``(1, None)``, measured 2026-12-30.

The solver-level test (``test_permuted_nous1_has_no_undecided_nodes``) captured the
kernel's arguments from ``Model.solve``; #2968 removed that entry, and the Rust solver
turns the retry on itself (``bnb/spatial_solve.rs``, ``node_lp_slack_retry: true``).
"""

from __future__ import annotations

import pytest
from discopt import _rust


@pytest.mark.smoke
def test_the_kernel_default_is_off():
    """The Rust default is the tree before the retry; only the solver turns it on."""
    sig = _rust.solve_spatial_tree_py.__text_signature__ or ""
    assert "node_lp_slack_retry=False" in sig, sig
