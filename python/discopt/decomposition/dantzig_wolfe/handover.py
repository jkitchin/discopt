"""Finishing a small model on the MILP engine, with what the root has learned.

Where the blocks are easy and the coupling rows are tight, what is left after the root is in
rows that pricing never sees, and a MILP engine has cuts for those. So a small lot-sizing model
goes to discopt's ordinary solve after its root, with the binaries fixed by :mod:`probing` and
the incumbent. That was several times faster than this route's tree. On large models the engine
does not get past its root while the tree makes progress, so ``"auto"`` has a size limit. A
search that stops early still leaves a valid bound for the tree to go on from.

Adding one row per block that carries the root bound over to the original variables was tried as
well: it slowed the engine down and the bounds were worse (docs/dev/performance-plan.md §211).
"""

from __future__ import annotations

import logging
import math
import warnings
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from discopt.decomposition.dantzig_wolfe.solver import BranchPriceAndCut, Node

logger = logging.getLogger(__name__)

#: ``"auto"`` hands over models with at most this many columns (docs/dev/performance-plan.md §211).
MOST_COLUMNS = 1_500
#: Nodes the MILP engine may use before the tree takes over again.
MOST_NODES = 100_000


def applies(bpc: "BranchPriceAndCut") -> bool:
    """Whether this run hands its root over."""
    how, calls = bpc.cfg.handover, bpc.pricer.calls
    if not how or bpc.nonlinear or not bpc.ref.rows.linear:
        return False
    lots = set(calls) == {"lot_sizing"}
    return how is True or (lots and bpc.ref.rows.n <= MOST_COLUMNS)


def at_root(bpc: "BranchPriceAndCut", node: "Node") -> None:
    """Raises the root's bound by a solve of the original model, and tries its solution."""
    if not applies(bpc) or bpc.remaining() <= 0:
        return
    rows = bpc.ref.rows
    m = rows.model.clone()
    lb, ub = rows.lb.copy(), rows.ub.copy()
    for g, cls in enumerate(bpc.ref.classes):
        if cls.multiplicity == 1:  # the copies of a class need not agree with its box
            lb[cls.block.cols], ub[cls.block.cols] = bpc._box(node, g)
    static = bpc.ref.static_cols
    lb[static], ub[static] = node.static_lb, node.static_ub
    start, pos = {}, 0
    for v in m._variables:
        s = slice(pos, pos + int(v.size))
        pos = s.stop
        v.lb, v.ub = lb[s].reshape(v.shape), ub[s].reshape(v.shape)
        if bpc.incumbent is not None:
            start[v] = bpc.incumbent[s].reshape(v.shape)
    with warnings.catch_warnings():
        # The caller's model has been checked; do not repeat its warnings.
        warnings.simplefilter("ignore")
        got = m.solve(
            time_limit=max(0.05, bpc.remaining()),
            # A little tighter, so that the root closes at the caller's tolerance.
            gap_tolerance=0.9 * bpc.cfg.gap_tolerance,
            max_nodes=MOST_NODES,
            initial_solution=start or None,
        )
    bpc.stats.handovers += 1
    logger.debug("handover: %s, %s, bound %s", got.status, got.objective, got.bound)
    if got.x is not None:
        x = np.concatenate([np.asarray(got.x[v.name], float).ravel() for v in m._variables])
        bpc.try_point(x, "handover")
    if got.status == "infeasible" and got.gap_certified:
        node.bound = math.inf  # what fixing left out is in ``bpc.closed``
    elif got.bound is not None and math.isfinite(got.bound):
        bound = float(got.bound) if rows.minimize else -float(got.bound)
        node.bound = max(node.bound, bpc._round(bound))


__all__ = ["applies", "at_root"]
