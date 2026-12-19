"""Soundness lock (C-1): a non-rigorous NLP fathom must never yield 'infeasible'.

Declaring a model INFEASIBLE is a *certificate claim*: it asserts the feasible set
is empty. That claim is only sound when every node that emptied the search tree was
fathomed on a RIGOROUS proof — an empty McCormick/LP relaxation over a finite box,
or a genuine ``SolveStatus.INFEASIBLE``. A node whose *local* NLP merely failed
(diverged, hit an iteration limit, or returned a constraint-violating iterate) is
sentinelled and pruned, but that is NOT a proof its subtree is empty: an
interior-point method can stall at an infeasible point on a perfectly feasible
nonconvex node.

Before the C-1 fix, ``solve_model``'s finalize else-branch declared
``status="infeasible"`` whenever the tree exhausted with no incumbent, checking only
``max_nodes`` / ``time_limit`` — it never consulted whether the fathoms were
rigorous. So a FEASIBLE model whose node NLPs all fail non-rigorously (and which has
no rigorous relaxation bound) was reported INFEASIBLE — the worst-class error
(a feasible problem told it has no solution).

The fix tracks a ``_nonrigorous_fathom`` flag (mirroring ``_solve_nlp_bb``'s
``_unconverged_fathom``) set whenever a node enters the tree with the failure
sentinel but WITHOUT a rigorous infeasibility certificate, and downgrades the
verdict to ``"unknown"`` (feasibility undetermined) instead of ``"infeasible"``.

These tests are @pytest.mark.smoke: they run sub-second and lock the class in CI on
every PR. ``test_nonrigorous_fathom_is_not_reported_infeasible`` reproduces the bug
(it returned ``"infeasible"`` on the pre-fix code); the rigorous negative test
confirms genuine infeasibility is preserved.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import discopt.solver as S
import numpy as np
import pytest
from discopt import Model
from discopt.solvers import NLPResult, SolveStatus


def _failing_node_nlp(
    evaluator, x0, node_lb, node_ub, constraint_bounds, options, nlp_solver="ipopt", convex=False
):
    """A NON-rigorous NLP failure: return an 'optimal'-status point at the lower
    corner, which violates the model constraints. This is NOT a proof of
    infeasibility — the local solver simply failed to find a feasible point."""
    xbad = np.clip(np.asarray(node_lb, dtype=float), -1e6, 1e6)
    return NLPResult(
        status=SolveStatus.OPTIMAL, x=xbad, objective=float(np.sum(xbad)), iterations=1
    )


def _failing_multistart(*a, **k):
    node_lb = a[1] if len(a) > 1 else k["node_lb"]
    xbad = np.clip(np.asarray(node_lb, dtype=float), -1e6, 1e6)
    return NLPResult(
        status=SolveStatus.OPTIMAL, x=xbad, objective=float(np.sum(xbad)), iterations=1
    )


def _build_feasible_nonconvex_minlp():
    """A genuinely FEASIBLE nonconvex MINLP (integer var keeps it on the spatial
    B&B batch path). Feasible point: x=y=1 (x*y=1>=1), z=1 -> objective 3."""
    m = Model("c1_feasible")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    z = m.integer("z", lb=1, ub=3)
    m.subject_to(x * y >= 1.0)
    m.minimize(x + y + z)
    return m


class _ExhaustNoIncumbentTree:
    """Wraps the real B&B tree but reports the search finished with NO incumbent
    after the first batch of results is imported. This is exactly the tree state
    the Rust fathom-at-tight-box path produces when every leaf carries a
    non-rigorous failure sentinel: ``open_count()==0`` and no feasible incumbent."""

    def __init__(self, real_cls, *a, **k):
        self._t = real_cls(*a, **k)
        self._imported = 0

    def inject_incumbent(self, *a, **k):
        # No primal heuristic may smuggle in a feasible incumbent: we are
        # exercising the case where the ONLY thing removing nodes is non-rigorous
        # fathoming.
        return None

    def import_results(
        self, ids, lbs, sols, feas, certified_infeasible=None, sentinel_is_exclusion=None
    ):
        # #956 T3': the real tree now also takes a per-node RIGOROUS emptiness
        # certificate. C-47 adds a second meaning-carrying mask: whether each
        # `1e30` is a justified EXCLUSION of the region or a failure to bound it.
        # Both are forwarded verbatim — this double must not silently drop either,
        # or these tests would stop exercising the path they guard. (Dropping
        # `sentinel_is_exclusion` in particular would make the double *more*
        # conservative than the real tree and hide a regression.)
        self._imported += 1
        return self._t.import_results(
            ids, lbs, sols, feas, certified_infeasible, sentinel_is_exclusion
        )

    def incumbent(self):
        return None

    def is_finished(self):
        return self._imported >= 1

    def __getattr__(self, name):
        return getattr(self._t, name)


@pytest.mark.smoke
def test_nonrigorous_fathom_is_not_reported_infeasible(monkeypatch):
    """A feasible model whose nodes are all fathomed non-rigorously must NOT be
    reported infeasible. Pre-fix this returned ``status="infeasible"``."""
    m = _build_feasible_nonconvex_minlp()
    real_cls = S.PyTreeManager

    trees = []

    def _make_tree(*a, **k):
        trees.append(_ExhaustNoIncumbentTree(real_cls, *a, **k))
        return trees[-1]

    monkeypatch.setattr(S, "PyTreeManager", _make_tree)
    # The Python tree, not the native kernel: these doubles wrap ``PyTreeManager``.
    # (This used to pass ``nlp_solver="ipopt"`` for that, which an install without
    # cyipopt now refuses; Ipopt was never exercised, the node NLP is stubbed.)
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    monkeypatch.setattr(S, "_solve_node_nlp", _failing_node_nlp)
    monkeypatch.setattr(S, "_solve_root_node_multistart", _failing_multistart)
    # No rigorous relaxation bound available (mccormick 'none' + no interval save):
    # the only thing that removes a node from the tree is the non-rigorous sentinel.
    monkeypatch.setattr(S, "_compute_interval_bound", lambda *a, **k: -np.inf)

    res = S.solve_model(
        m,
        time_limit=20.0,
        max_nodes=5000,
        mccormick_bounds="none",
        subnlp_enabled=False,
        rens=False,
        presolve=False,
        skip_convex_check=True,
    )

    # Probe fired (CLAUDE.md section 6): the wrapped Python tree imported a batch.
    assert trees and trees[0]._imported >= 1, "the Python tree path was not exercised"

    # Headline: the false certificate must be gone. A feasible model must never be
    # declared infeasible off non-rigorous fathoms.
    assert res.status != "infeasible", (
        f"feasible model falsely reported infeasible via non-rigorous fathoms (status={res.status})"
    )
    # It should report the sound 'undetermined' verdict, with no certified gap.
    assert res.status == "unknown", f"expected 'unknown', got {res.status!r}"
    assert not getattr(res, "gap_certified", False)


@pytest.mark.smoke
def test_rigorous_infeasibility_is_preserved():
    """A RIGOROUSLY infeasible model (empty box: x>=5 with x<=1) must still report
    'infeasible' — the fix must not downgrade a genuine infeasibility certificate."""
    m = Model("c1_rigorous_infeasible")
    x = m.continuous("x", lb=0.0, ub=1.0)
    z = m.integer("z", lb=0, ub=2)
    m.subject_to(x >= 5.0)  # contradicts x <= 1 -> empty feasible set
    m.subject_to(x * x + z >= 0.0)  # nonconvex term to reach the spatial path
    m.minimize(x + z)

    res = m.solve(time_limit=20.0, max_nodes=500)
    assert res.status == "infeasible", (
        f"rigorously infeasible model must stay infeasible, got {res.status!r}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.smoke
def test_certified_empty_relaxation_terminates_without_an_incumbent():
    """A model whose node relaxations are PROVEN empty must terminate as
    ``infeasible``, even though it never finds an incumbent (#956 T3').

    Regression for a defect that made every infeasible bilinear model run to the
    time limit. The tree pruned only via ``lower_bound >= incumbent_value``, with
    ``incumbent_value`` starting at ``+inf``; the orchestrator encodes an
    infeasible node as a large FINITE sentinel bound, and ``1e30 >= inf`` is
    false, so a rigorously empty node was branched instead of pruned — on exactly
    the models that never produce an incumbent. Measured before the fix on this
    very model: 3603/3603 node LPs certified infeasible (Farkas-verified), tree
    still ran 4000+ nodes and returned ``time_limit``. After: 1 node.

    ``x*y >= 0.5`` with ``x + y <= 1`` on ``[0,1]^2`` is infeasible because the
    product cannot exceed 0.25 under the cap, and its McCormick relaxation over
    the root box is itself empty — so this is a rigorous proof, not a tolerance
    artefact.
    """
    m = Model("c1_certified_empty")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(x * y >= 0.5)
    m.subject_to(x + y <= 1.0)
    m.minimize(x + y)

    res = m.solve(time_limit=20.0)

    assert res.status == "infeasible", (
        f"a certifiably empty model must be reported infeasible, got {res.status!r} "
        f"(pre-fix this ran to the time limit)"
    )
    assert res.objective is None, "an infeasible model must carry no incumbent"
    # The proof is available at the root; it must not need thousands of nodes.
    nodes = getattr(res, "node_count", None)
    assert nodes is None or nodes <= 50, f"expected a near-immediate proof, took {nodes} nodes"
