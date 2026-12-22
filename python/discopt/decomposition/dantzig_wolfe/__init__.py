"""Dantzig-Wolfe reformulation and branch-price-and-cut.

``solve_dantzig_wolfe`` (``model.solve(decomposition="dantzig_wolfe")``) convexifies the
independent blocks that remain when the coupling rows are taken out, and solves the
resulting master by column generation inside branch and bound. See
``docs/design/dantzig-wolfe.md`` for the design and ``docs/notebooks/dantzig_wolfe.ipynb``
for examples.
"""

from discopt.decomposition.dantzig_wolfe.config import DantzigWolfeConfig
from discopt.decomposition.dantzig_wolfe.detect import DWStructure, detect_dw_structures
from discopt.decomposition.dantzig_wolfe.pricing import (
    PricingContradiction,
    PricingOracle,
    PricingRequest,
    PricingResult,
)
from discopt.decomposition.dantzig_wolfe.problem import (
    Block,
    Reformulation,
    build_reformulation,
    read_rows,
)
from discopt.decomposition.dantzig_wolfe.solver import solve_dantzig_wolfe

__all__ = [
    "Block",
    "DWStructure",
    "DantzigWolfeConfig",
    "PricingContradiction",
    "PricingOracle",
    "PricingRequest",
    "PricingResult",
    "Reformulation",
    "build_reformulation",
    "detect_dw_structures",
    "read_rows",
    "solve_dantzig_wolfe",
]
