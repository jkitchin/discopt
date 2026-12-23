"""Options of the Dantzig-Wolfe / branch-price-and-cut route."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Sequence, cast

STABILIZATIONS = ("none", "wentges", "in_out", "box_step", "bundle")
BRANCHINGS = ("auto", "original", "ryan_foster", "vanderbeck")
NODE_SELECTIONS = ("best_bound", "depth_first", "hybrid")
MASTER_ENGINES = ("auto", "rust", "highs")
PRICING_ENGINES = ("auto", "rust", "highs")
DIVES = ("none", "pure", "limited_discrepancy", "strong")


def _one_of(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"DantzigWolfeConfig.{name}={value!r}; expected one of {allowed}")


@dataclass
class DantzigWolfeConfig:
    """Configuration of ``solve(decomposition="dantzig_wolfe")``.

    Every option either changes how fast the search converges or which primal points
    it finds. None of them changes what a reported bound means: a bound is always the
    safe Lagrangian bound of :mod:`~discopt.decomposition.dantzig_wolfe.bounds`.

    Attributes
    ----------
    time_limit, gap_tolerance, abs_gap_tolerance, max_nodes
        Stopping criteria. ``max_nodes=1`` solves the root only.
    max_rounds
        Pricing rounds per node (a backstop; a node that runs into it keeps the bound
        it has).
    dec_file
        A GCG ``.dec`` file whose ``MASTERCONSS`` are the coupling rows. Overrides
        detection and annotations.
    aggregate_identical
        Price identical blocks once, with one convexity row of multiplicity ``K``.
    master_engine
        ``"rust"``: the in-house simplex with in-place column addition; ``"highs"``:
        ``Highs.addCols``; ``"auto"``: Rust, re-solved on HiGHS when it breaks down.
    pricing_engine
        MILP engine that searches for columns. ``"auto"`` follows the decomposition master
        selector (the Rust engine unless ``DISCOPT_DECOMP_MASTER=highs``) and asks HiGHS,
        when it is installed, for columns where the Rust engine fails. Exact pricing, whose
        bound is certified, always runs on the Rust engine: HiGHS's bound has no proof.
    oracles
        Custom pricing oracles, tried in order before the built-in ones
        (:class:`~discopt.decomposition.dantzig_wolfe.pricing.PricingOracle`).
    knapsack_oracle
        Price blocks that are integer knapsacks by dynamic programming.
    lot_sizing_oracle
        Price single-item lot-sizing blocks (inventory balance, setup binaries, any
        capacities and bounds, integral data) by dynamic programming.
    heuristic_pricing, heuristic_gap, heuristic_time_limit
        Price with a loose gap and a time limit first; exact pricing runs only when
        that finds no improving column.
    columns_per_block
        Columns one block may return per round.
    backend
        ``"sequential"``, ``"threads"`` or a ``CommunicationLayer`` for pricing blocks
        in parallel.
    stabilization
        ``"wentges"`` (smoothing with the self-adjusting parameter of Pessoa et al.
        2018, the default), ``"in_out"`` (Ben-Ameur & Neto 2007), ``"box_step"`` (du
        Merle et al. 1999), ``"bundle"`` (the level bundle of the Lagrangian route
        picks the prices) or ``"none"``.
    initial_artificials
        Start the root with penalized slack on every row instead of Farkas pricing. The
        prices then carry the objective from the first round. Slack still in use when
        nothing prices out is made dearer, and Farkas pricing takes over in the end, so
        infeasibility is still proven the same way.
    smoothing_alpha, box_width, box_penalty
        Largest (and initial) smoothing weight; box half-width relative to ``max(1, |pi|)`` and the
        penalty ``eps`` of the box step.
    max_master_columns, column_age_limit
        Restricted-master size cap, and the number of consecutive rounds a column may
        price out before it is dropped back to the pool.
    branching
        ``"auto"`` uses, in this order, the rules that apply to the fractional point:
        original variables, the total of an original variable over identical blocks,
        Ryan-Foster, Vanderbeck component bounds. The other values force one family,
        falling back to ``"auto"`` where it cannot branch.
    node_selection, strong_branching
        Tree order, and how many candidates to evaluate by re-solving the restricted
        master LP while their pseudocosts are unreliable (0: off).
    early_branching_rounds
        Stop column generation at a non-root node whose bound has not moved for this
        many rounds and branch on what is there (0: off). The bound stays valid.
    restricted_master_heuristic, neighborhood, diving, rounding, heuristic_frequency
        Primal heuristics and how often (in nodes) they run after the root. The interval
        doubles after every run that improves nothing, and starts over after one that
        does.
    cuts, max_cut_rounds, max_rank1_rounds, max_cuts_per_round
        Robust cuts on the original variables (c-MIR, cover, clique). A node has up to
        ``max_cut_rounds`` rounds of them, and as many again of rank-1 cuts; the root has
        ``max_rank1_rounds`` of those.
    rank1_cuts, rank1_memory
        Non-robust subset-row cuts (Jepsen et al. 2008) and rank-1 cuts (Pecin et al.
        2017). They change the pricing problem of every block, so ``"auto"`` adds them
        only where an oracle prices them with limited memory (routing), and ``True``
        everywhere. With ``rank1_memory`` and such an oracle, their memory is limited to
        the visits that make the cut violated.
    enumeration
        Where an oracle can list a block's points (routing): once the gap of a node is small
        enough, list every column that could still be in a better solution and settle the
        node with one MILP (Baldacci et al. 2008).
    probing
        Where an oracle knows the pricing minimum for both values of its binaries (lot
        sizing), fix those of which only one value can still improve on the incumbent.
    handover
        After the root, solve the original model on the MILP engine with the binaries fixed
        so far and the incumbent. ``"auto"``: small
        lot-sizing models, where it is faster than the tree; ``True``: every linear model.
    integral_objective_rounding
        Round a bound up when the objective can only take integer values.
    """

    time_limit: float = 3600.0
    gap_tolerance: float = 1e-4
    abs_gap_tolerance: float = 1e-6
    max_nodes: int = 100_000
    max_rounds: int = 5_000

    dec_file: str | None = None
    aggregate_identical: bool = True

    master_engine: str = "auto"
    pricing_engine: str = "auto"
    oracles: Sequence[Any] = ()
    knapsack_oracle: bool = True
    lot_sizing_oracle: bool = True
    heuristic_pricing: bool = True
    heuristic_gap: float = 0.05
    heuristic_time_limit: float = 2.0
    columns_per_block: int = 5
    backend: Any = "sequential"

    stabilization: str = "wentges"
    initial_artificials: bool = True
    smoothing_alpha: float = 0.5
    box_width: float = 0.1
    box_penalty: float = 1.0

    max_master_columns: int = 20_000
    column_age_limit: int = 20

    branching: str = "auto"
    node_selection: str = "hybrid"
    strong_branching: int = 5
    probing: bool = True
    early_branching_rounds: int = 0

    restricted_master_heuristic: bool = True
    neighborhood: bool = True
    diving: str = "limited_discrepancy"
    rounding: bool = True
    heuristic_frequency: int = 10

    cuts: bool = True
    max_cut_rounds: int = 5
    max_rank1_rounds: int = 20
    max_cuts_per_round: int = 20
    rank1_cuts: bool | str = "auto"
    rank1_memory: bool = True
    enumeration: bool = True
    handover: bool | str = "auto"

    integral_objective_rounding: bool = True

    def __post_init__(self) -> None:
        _one_of("stabilization", self.stabilization, STABILIZATIONS)
        _one_of("branching", self.branching, BRANCHINGS)
        _one_of("node_selection", self.node_selection, NODE_SELECTIONS)
        _one_of("master_engine", self.master_engine, MASTER_ENGINES)
        _one_of("pricing_engine", self.pricing_engine, PRICING_ENGINES)
        _one_of("diving", self.diving, DIVES)
        if self.rank1_cuts not in (True, False, "auto"):
            raise ValueError("DantzigWolfeConfig.rank1_cuts must be True, False or 'auto'")
        if self.handover not in (True, False, "auto"):
            raise ValueError("DantzigWolfeConfig.handover must be True, False or 'auto'")
        if not 0.0 <= self.smoothing_alpha < 1.0:
            raise ValueError("DantzigWolfeConfig.smoothing_alpha must be in [0, 1)")
        for name in ("max_nodes", "max_rounds", "columns_per_block", "max_master_columns"):
            if getattr(self, name) < 1:
                raise ValueError(f"DantzigWolfeConfig.{name} must be >= 1")
        for name in ("time_limit", "gap_tolerance", "abs_gap_tolerance", "heuristic_gap"):
            v = getattr(self, name)
            if not (v >= 0.0) or math.isnan(v):
                raise ValueError(f"DantzigWolfeConfig.{name} must be >= 0")

    @classmethod
    def from_options(cls, options: "DantzigWolfeConfig | dict | None", **defaults):
        """``options`` over ``defaults``; an unknown option name raises."""
        if isinstance(options, cls):
            return options
        merged = {**defaults, **cast(dict, options or {})}
        known = {f.name for f in fields(cls)}
        bad = sorted(set(merged) - known)
        if bad:
            raise ValueError(f"unknown Dantzig-Wolfe option(s) {bad}; known: {sorted(known)}")
        return cls(**merged)


__all__ = ["DantzigWolfeConfig"]
