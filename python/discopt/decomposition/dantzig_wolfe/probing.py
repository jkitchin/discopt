"""Fixing binaries of a block by Lagrangian probing.

At dual prices ``y`` a node's bound is ``L(y)``, in which a block contributes the minimum
``z`` of its pricing problem. With one of its binaries fixed the minimum is some ``z' >= z``,
so ``L(y) - z + z'`` bounds every solution of the node with that value. Where that is no
better than the incumbent, the binary takes the other value in the whole subtree.

It needs an oracle that knows ``z'`` for both values of many binaries at little cost
(``probe``; the lot-sizing recursion gets all of them from one more pass).

Branching on the variable whose two values raise this bound most was tried as well and was
worse than strong branching on the restricted master (``docs/dev/performance-plan.md`` §211).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from discopt.decomposition.dantzig_wolfe.solver import BranchPriceAndCut, Node


def fix_binaries(bpc: "BranchPriceAndCut", node: "Node", master, sol) -> int:
    """Excludes values that cannot improve on the incumbent from ``node``; how many. When
    neither value of a binary is left, the node's bound is one it can be closed at."""
    if bpc.nonlinear or not math.isfinite(bpc.upper) or bpc.remaining() <= 0:
        return 0
    single = [g for g, c in enumerate(bpc.ref.classes) if c.multiplicity == 1]
    # Only worth a round of pricing when such an oracle prices this model.
    able = any(hasattr(o, "probe") and o.name in bpc.pricer.calls for o in bpc.pricer.oracles)
    if not able or not single:
        return 0
    y = bpc.best_prices(node, master, sol)
    reqs, res, losses = bpc._price(node, master, y, sol.mu, farkas=False, exact=True)
    probes = [(g, getattr(bpc.pricer.oracle_for(reqs[g]), "probe", None)) for g in single]
    if not any(p is not None for _, p in probes):
        return 0
    low = bpc._bound(node, master, y, reqs, res, losses, farkas=False, farley=False)
    if not math.isfinite(low):
        return 0
    count = 0
    for g, probe in probes:
        z = res[g].bound
        if probe is None or z is None:
            continue
        lb, ub = reqs[g].lb.copy(), reqs[g].ub.copy()
        for j, (zero, one) in probe(reqs[g]).items():
            if lb[j] != 0.0 or ub[j] != 1.0:
                continue
            ends = [math.inf if v == math.inf else low + max(0.0, v - z) for v in (zero, one)]
            ends = [bpc._round(v - 1e-9 * max(1.0, abs(v))) for v in ends]
            out = [v == math.inf or bpc._prunable(v) for v in ends]
            if not any(out):
                continue
            if all(out):
                node.bound = max(node.bound, min(ends))
                return count
            count += 1
            bpc.closed = min(bpc.closed, max(ends))
            lb[j] = ub[j] = 1.0 if out[0] else 0.0
        if np.any(lb != reqs[g].lb) or np.any(ub != reqs[g].ub):
            node.box[g] = lb, ub
    return count


__all__ = ["fix_binaries"]
