"""Regression tests for #933: anytime dual bound — root seeding + one report.

#933 diagnosed that 27% of a 200-instance MINLPLib sweep reported NO dual bound
at ``time_limit=8`` because (a) the root relaxation bound proved during setup was
never installed into the tree (``global_lower_bound`` stayed ``-inf`` until the
first fully-processed batch), and (b) the reported bound was re-derived
independently in five exit paths, four of which had no recovery when the tree
bound was unusable — including silently discarding a perfectly VALID finite tree
bound on every no-incumbent limit exit, by conflating "the exit is not
certified" with "the tree bound is invalid".

Covered here:

* ``_finalize_reported_bound`` — the shared exit chokepoint (taint rule,
  independent-bound fallback, ``1e20`` sentinel refusal, sense mapping,
  ``bound <= incumbent`` cap).
* ``PyTreeManager.seed_root_bound`` — the #933 part (a) seeding entry point
  (the Rust-side unit tests live in ``tree_manager.rs``).
* The MILP-BB exit: an uncertified (budget-limited) exit must report the tree's
  live frontier bound, not the stale root-LP fallback. Fails before #933: both
  runs below reported the identical root LP value and ``gap=None``.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._rust import PyTreeManager
from discopt.solver import _finalize_reported_bound

# ---------------------------------------------------------------------------
# _finalize_reported_bound (part (b) chokepoint)
# ---------------------------------------------------------------------------


def test_the_reported_bound_always_carries_its_provenance():
    """#1244 widened this chokepoint's return to ``(bound, gap, source)``.

    Pinned here rather than left as an ignored third element: every call site
    in this file unpacks it, so without an assertion the widening would be
    invisible to the suite that owns this function's contract (CLAUDE.md §6).

    The contract is a pairing -- a source exactly when there is a bound -- plus
    a closed vocabulary, and WHICH machinery won: the untainted tree bound, or
    an independently proved one that replaced a tainted tree bound.
    """
    from discopt.modeling.core import BOUND_SOURCES

    checked = 0

    # 1. The tree bound survives -> the tree is the provenance.
    bound, _, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=10.0,
    )
    assert bound == 5.0 and source == "bnb_tree"
    checked += 1

    # 2. Tainted tree, an independent bound stands in -> it is the provenance.
    bound, _, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=False,
        is_maximize=False,
        obj_val=10.0,
        independent_bounds_internal=(3.0,),
    )
    assert bound == 3.0 and source == "root_relaxation"
    checked += 1

    # 3. An independent bound that BEATS a valid tree bound also wins the label.
    bound, _, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=10.0,
        independent_bounds_internal=(7.0,),
    )
    assert bound == 7.0 and source == "root_relaxation"
    checked += 1

    # 4. Nothing to report -> no bound and no claim about where it came from.
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=None,
        tree_bound_valid=False,
        is_maximize=False,
        obj_val=10.0,
    )
    assert bound is None and gap is None and source is None
    checked += 1

    assert checked == 4
    for s_ in ("bnb_tree", "root_relaxation"):
        assert s_ in BOUND_SOURCES


def test_valid_tree_bound_is_reported_with_gap():
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=10.0,
        independent_bounds_internal=(),
    )
    assert bound == 5.0
    assert gap == pytest.approx(0.5)


def test_valid_tree_bound_survives_missing_incumbent():
    # The #933 headline defect: a valid finite tree bound with NO incumbent
    # (a time/node-limited exit) must be reported, with gap None.
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=None,
    )
    assert bound == 5.0
    assert gap is None


def test_tainted_tree_bound_is_discarded_wholesale():
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=False,
        is_maximize=False,
        obj_val=10.0,
    )
    assert bound is None and gap is None


def test_tainted_tree_bound_falls_back_to_independent_bound():
    # A tainted tree discards its own bound but the independently-proved root
    # bound (untainted snapshot / root LP) still surfaces — the tightest wins.
    bound, _, source = _finalize_reported_bound(
        tree_bound_internal=5.0,
        tree_bound_valid=False,
        is_maximize=False,
        obj_val=None,
        independent_bounds_internal=(1.0, None, 2.5, float("-inf")),
    )
    assert bound == 2.5


def test_valid_tree_bound_composes_with_tighter_independent_bound():
    bound, _, source = _finalize_reported_bound(
        tree_bound_internal=2.0,
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=None,
        independent_bounds_internal=(3.0,),
    )
    assert bound == 3.0  # larger internal lower bound = tighter


def test_sentinel_magnitude_bounds_are_refused():
    # np.isfinite(1e20) is True — the #930 hole. Neither the tree bound nor a
    # candidate may surface at/beyond the effective-infinity sentinel.
    bound, _, source = _finalize_reported_bound(
        tree_bound_internal=1e20,
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=None,
        independent_bounds_internal=(-1e20,),
    )
    assert bound is None


def test_maximize_sense_mapping():
    # Internal min space tracks -obj: an internal lower bound of -7 is the user
    # upper bound 7, and must sit ABOVE the incumbent objective.
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=-7.0,
        tree_bound_valid=True,
        is_maximize=True,
        obj_val=6.0,
        independent_bounds_internal=(),
    )
    assert bound == 7.0
    assert bound >= 6.0
    # #1585: |o-b| / max(|o|, |b|, 1e-10) = 1/7 (was the floored 1/max(1, 6)).
    assert gap == pytest.approx(1.0 / 7.0)


def test_bound_never_crosses_the_incumbent():
    # Certificate invariant: bound <= incumbent (min sense). A candidate that
    # numerically exceeds the incumbent is capped at it, mirroring the Rust
    # tree's own cap; the gap then closes to exactly 0.
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=None,
        tree_bound_valid=False,
        is_maximize=False,
        obj_val=10.0,
        independent_bounds_internal=(10.0 + 1e-9,),
    )
    assert bound == 10.0
    assert gap == 0.0


def test_nothing_to_report_returns_none_pair():
    bound, gap, source = _finalize_reported_bound(
        tree_bound_internal=float("-inf"),
        tree_bound_valid=True,
        is_maximize=False,
        obj_val=None,
    )
    assert bound is None and gap is None


# ---------------------------------------------------------------------------
# PyTreeManager.seed_root_bound (part (a) entry point)
# ---------------------------------------------------------------------------


def _fresh_tree() -> PyTreeManager:
    t = PyTreeManager(2, [0.0, 0.0], [1.0, 1.0], [0], [2], "best_first")
    t.initialize()
    return t


def test_seed_root_bound_makes_glb_finite_before_any_batch():
    t = _fresh_tree()
    assert t.stats()["global_lower_bound"] == float("-inf")
    t.seed_root_bound(-3.25)
    assert t.stats()["global_lower_bound"] == -3.25
    # Non-finite seeds are ignored; a looser seed never replaces a tighter one.
    t.seed_root_bound(float("-inf"))
    t.seed_root_bound(float("nan"))
    t.seed_root_bound(-9.0)
    assert t.stats()["global_lower_bound"] == -3.25


def test_seed_root_bound_floor_survives_a_failed_root_relaxation():
    # The root LP fails (raw -inf import). Unseeded, the tree bound would be
    # pinned at -inf; seeded, the children inherit the floored root bound and
    # the frontier minimum stays at the seed.
    t = _fresh_tree()
    t.seed_root_bound(1.0)
    _lb, _ub, ids, _psols = t.export_batch(1)
    t.import_results(
        np.asarray(ids, dtype=np.int64),
        np.array([-np.inf]),
        np.array([[0.5, 0.7]]),
        np.array([False]),
    )
    t.process_evaluated()
    stats = t.stats()
    assert stats["open_nodes"] >= 2, "root must have branched"
    assert stats["global_lower_bound"] == 1.0


# ---------------------------------------------------------------------------
# MILP-BB exit: uncertified exits keep the live tree bound (part (b) wiring)
# ---------------------------------------------------------------------------


def _knapsack() -> dm.Model:
    """A strongly correlated 2-row knapsack with fractional data (n=20, seed 2): 447
    nodes to optimal on the defaults, so max_nodes=3/9 exit budget-limited (measured
    2026-11-15). The 14-item knapsack this test used closes at the root since the
    root rounds' NS bounds floor the root node (``DISCOPT_MILP_ROOT_ROUND_BOUND``)."""
    rng = np.random.default_rng(2)
    n = 20
    m = dm.Model("kp933")
    xs = [m.binary(f"x{i}") for i in range(n)]
    W = rng.uniform(20, 100, (2, n))  # noqa: N806
    m.maximize(sum(float(W[0, i] + 10) * xs[i] for i in range(n)))
    for r in range(2):
        m.subject_to(sum(float(W[r, i]) * xs[i] for i in range(n)) <= float(W[r].sum()) * 0.5)
    return m


def test_milp_budget_limited_exit_reports_live_tree_bound(monkeypatch, python_routes):
    """Before #933 the MILP path dropped its (valid) tree bound on every
    uncertified exit and re-reported the STALE root LP value, so the reported
    bound never moved past the root no matter how far the search got — and the
    gap was reported as None next to a finite bound. After: the frontier bound
    is reported (strictly tighter once the tree has processed batches beyond
    the root), with the gap computed against it."""
    # The tree under test is discopt's own. A pure MILP goes to the #1229 HiGHS
    # route by default, which closes this knapsack inside max_nodes=3, so pin the
    # legacy route that the opt-out keeps reachable.
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "rust")
    shallow = _knapsack().solve(time_limit=60, max_nodes=3)
    deep = _knapsack().solve(time_limit=60, max_nodes=9)

    for r in (shallow, deep):
        assert r.status == "feasible"
        assert r.objective is not None
        assert r.bound is not None and np.isfinite(r.bound)
        # MAXIMIZE: the dual bound is an upper bound, at/above the incumbent.
        assert r.bound >= r.objective - 1e-9
        assert r.gap is not None
        # #1585: the one documented formula, on budgeted exits too.
        assert r.gap == pytest.approx(
            abs(r.objective - r.bound) / max(abs(r.objective), abs(r.bound), 1e-10), abs=1e-12
        )

    # The reported bound must be the tree's live frontier bound, not the stale root
    # LP value (pre-#933 every budgeted exit re-reported the root LP bound). This
    # used to compare a 3-node against a 9-node exit; since the root rounds' NS
    # bounds floor the root node the frontier is already lifted at node 2 and does not
    # move again before ~9 nodes here (672.798 at 2..199 nodes, root LP 682.24,
    # optimum 672.747), so it is compared with the root LP bound directly.
    for r in (shallow, deep):
        assert r.root_bound is not None
        assert r.bound < r.root_bound - 1e-6, (
            f"reported bound pinned at the root LP value: bound={r.bound} "
            f"root_bound={r.root_bound} — the live tree bound is being discarded again"
        )
    assert deep.bound <= shallow.bound + 1e-9  # a deeper search never loosens it
