"""When is Dantzig-Wolfe expected to beat the default solve?

A rule read off a measurement, not a formula. On 158 models with a candidate border (126
from MINLPLib, MIPLIB and QPLIB, 32 from the classical families; 10 s) and 18 larger held-out
ones (15 s), by what prices the blocks:

=========================== =========== ====== ======
blocks                      both solve  gained  lost
=========================== =========== ====== ======
nonlinear (global solves)   17 of 109        0     35
linear, priced by a MILP    0 of 16          0      2
lot sizing                  3 of 8           0      5
knapsacks, all different    14 of 14         0      0
knapsacks in copies         19 of 29        10      0
=========================== =========== ====== ======

So the gain is the symmetry of interchangeable blocks, which branch and bound explores copy
by copy and the master never sees, and it needs pricing that costs next to nothing. The
different knapsacks were solved either way, usually faster by the default.

The copies may be of several kinds, such as two bin sizes at different costs. An earlier version
lost two certificates there, because branching started with which item goes into which kind.
Branching on how many blocks of each kind are used comes first now, and 36 fresh models with
several kinds, assignment and larger packing models gained 3 certificates and lost none. The
counts and the commands are in ``docs/dev/performance-plan.md`` §204 and §211.
"""

from __future__ import annotations

import numpy as np

from discopt.decomposition.dantzig_wolfe.detect import DWStructure
from discopt.decomposition.dantzig_wolfe.pricing import KnapsackOracle, PricingRequest
from discopt.decomposition.dantzig_wolfe.problem import Block, RowModel, build_reformulation


def expected_to_pay(rows: RowModel, structure: DWStructure) -> bool:
    """Whether every block is a proper knapsack that occurs in identical copies."""
    # One row per block; counting first saves building the blocks of a large model.
    if len(rows.rows) - len(structure.coupling_rows) != structure.num_blocks:
        return False
    if not rows.linear or not all(rows.rows[i].linear for i in structure.coupling_rows):
        return False
    ref = build_reformulation(rows, list(structure.coupling_rows))
    if not ref.classes or ref.static_cols.size:
        return False
    oracle = KnapsackOracle()
    return all(cls.multiplicity >= 2 and _proper(oracle, rows, cls.block) for cls in ref.classes)


def _proper(oracle: KnapsackOracle, rows: RowModel, blk: Block) -> bool:
    """A knapsack the oracle prices, with unequal weights: with equal ones the block has
    integral corners already."""
    if not oracle.supports(PricingRequest(0, blk, rows, np.zeros(blk.n), blk.lb, blk.ub, 0.0)):
        return False
    form = oracle._form(blk)
    assert form is not None
    used = form.weights[form.weights > 0]
    return bool(used.size >= 2 and np.any(used != used[0]))


__all__ = ["expected_to_pay"]
