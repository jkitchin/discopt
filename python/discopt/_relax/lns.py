"""Large-neighbourhood search: DINS, GINS, crossover and an ALNS bandit (#2441 item 7).

Derived from SCIP 10.0.2 ``src/scip/heur_dins.c``, ``heur_gins.c``,
``heur_crossover.c``, ``heur_alns.c``, ``bandit_exp3ix.c``, ``bandit_exp3.c``,
``bandit_ucb.c`` and ``bandit_epsgreedy.c`` (Copyright 2002-2026 Zuse Institute
Berlin, Apache License 2.0; see ``THIRD_PARTY_NOTICES.md``). This is an independent
Python port of their neighbourhood rules, budgets and bandit updates, not a
translation of SCIP's data structures: SCIP's sub-SCIP copy is the model itself with
its box restricted and rows appended (restored on exit), and SCIP's sub-MIP solve is
a nested :func:`discopt.solver.solve_model` of that sub-MINLP.

Every heuristic here improves a feasible point. It fixes (or restricts) some integer
columns around a *reference* point and solves the sub-MINLP left, with an objective
cutoff that asks for SCIP's ``minimprove`` share of the gap:

* **DINS** (Ghosh 2007; SCIP's ``heur_dins.c``): a binary is fixed when the
  incumbent, the node's relaxation point and the root relaxation point agree on it
  (and the last ``solnum`` pool solutions do too, the ``delta`` flags); a general
  integer is re-bounded to ``[mipsol, 2 lpsol - mipsol]`` (or fixed when that range
  is empty). When more than ``neighborhoodsize`` binaries stay free, a local
  branching row (Hamming radius 18 around the incumbent) is added.
* **GINS** (Maher, Gamrath, Hendel et al.; SCIP's ``heur_gins.c``): a neighbourhood
  in the variable-constraint graph. A few randomly drawn centre columns are compared
  by their *potential* (the objective's change from the root relaxation point to the
  incumbent over the neighbourhood); every integer column further than
  ``maxdistance = 3`` from the chosen centre is fixed to the incumbent. A *rolling
  horizon* moves the centre outward after each improving sub-solve.
* **Crossover** (Rothberg 2007; SCIP's ``heur_crossover.c``): the integer columns on
  which ``nusedsols = 3`` pool solutions agree are fixed. The best three are used
  first; a tuple already tried is replaced by a random one, biased to better ones.
* **ALNS** (Hendel 2022, "Adaptive large neighborhood search for mixed integer
  programming", Math. Prog. Comp. 14; SCIP's ``heur_alns.c``): a multi-armed bandit
  (Exp.3-IX by default; Exp.3, UCB and epsilon-greedy are ported too) chooses one
  neighbourhood per call, the neighbourhood's fixings are completed or trimmed to an
  adaptive *target fixing rate*, and the reward (new incumbent, closed gap, effort)
  updates the bandit. The arms are discopt's LNS neighbourhoods: RENS, RINS, local
  branching, crossover, DINS and GINS.

Where this differs from SCIP, and why:

* **Sub-problem.** SCIP solves a sub-MIP of its copied problem with presolving,
  separation and sub-SCIP heuristics reduced, a node limit, a stall-node limit and a
  best-solution limit (3). discopt's sub-MINLP is a nested ``solve_model`` of the
  same model with the box restricted: node limit (``max_nodes``), a wall slice, its
  gap tolerance (SCIP's GINS uses 1 %, the others 0; here every arm uses 1 %, as
  only a better incumbent is wanted), the cutoff row, and the LNS layer switched off
  inside it (the recursion guard; SCIP's ``SCIPsetSubscipsOff``). There is no
  stall-node or best-solution limit to set on that solve.
* **Nodes.** SCIP's budgets count nodes of its own tree. Here they count the nodes
  of whichever discopt tree runs the solve (the native kernel's or the Python
  tree's), handed in by the caller; the sub-solve's node count comes back on the
  :class:`SubSolve`.
* **The objective cutoff** is a row (``f(x) <= cutoff``), not an objective limit,
  because the objective may be nonlinear (SCIP's ALNS does the same when the
  objective changed).
* **GINS potential.** SCIP sums ``c_j (x_j - root_j)`` over the neighbourhood, for
  its (linear) objective ``c``. discopt's objective may be nonlinear, so ``c`` is
  its gradient at the incumbent: the same sum for a linear objective, its
  first-order model otherwise.
* **Decompositions.** GINS's user-decomposition horizon is not ported: discopt has
  no user decompositions, so SCIP's random selection (its fallback) is the rule.
* **ALNS arms.** SCIP's mutation, proximity, zero-objective and trust-region
  neighbourhoods are not arms here; the arms are the LNS neighbourhoods discopt has
  (RENS, RINS, local branching) and this module's three. GINS is not an arm in
  SCIP's ALNS; it is one here.
* **ALNS DINS arm.** SCIP's ``varFixingsDins`` loops ``for v = nbinvars; v <
  nintvars``, which skips every general integer whenever there are binaries; the
  intended ``nbinvars + nintvars`` bound is used here.
* **Random numbers** are numpy's, seeded with SCIP's seeds; draws do not replay
  SCIP's generator.

Soundness: nothing here is trusted. The model's box and rows are restored on exit
(``Model.saved_bounds`` and a ``finally`` that pops the appended rows). Every point
leaves as a candidate the caller verifies against the original model; the bandit,
the fixing rules and the cutoff only steer.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from discopt.modeling.core import Model

# --------------------------------------------------------------------------- SCIP defaults
#: ``heur_dins.c``.
DINS_NODESOFS = 5000
DINS_MAXNODES = 5000
DINS_MINNODES = 50
DINS_MINIMPROVE = 0.01
DINS_NODESQUOT = 0.05
DINS_MINFIXINGRATE = 0.3
DINS_NWAITINGNODES = 200
DINS_NEIGHBORHOODSIZE = 18
DINS_SOLNUM = 5
#: ``heur_gins.c``.
GINS_NODESOFS = 500
GINS_MAXNODES = 5000
GINS_MINIMPROVE = 0.01
GINS_MINNODES = 50
GINS_MINFIXINGRATE = 0.66
GINS_NODESQUOT = 0.15
GINS_NWAITINGNODES = 100
GINS_MAXDISTANCE = 3
GINS_RANDSEED = 71
GINS_ROLLHORIZONLIMFAC = 0.4
#: ``heur_crossover.c``.
CROSSOVER_MAXNODES = 5000
CROSSOVER_MINIMPROVE = 0.01
CROSSOVER_MINNODES = 50
CROSSOVER_MINFIXINGRATE = 0.666
CROSSOVER_NODESOFS = 500
CROSSOVER_NODESQUOT = 0.1
CROSSOVER_NUSEDSOLS = 3
CROSSOVER_NWAITINGNODES = 200
CROSSOVER_RANDSEED = 7
#: ``heur_alns.c``.
ALNS_NODESQUOT = 0.1
ALNS_NODESQUOTMIN = 0.0
ALNS_NODESOFFSET = 500
ALNS_MINNODES = 50
ALNS_MAXNODES = 5000
ALNS_WAITINGNODES = 25
ALNS_TARGETNODEFACTOR = 1.05
ALNS_MINIMPROVE = 0.01
ALNS_REWARDCONTROL = 0.8
ALNS_REWARDBASELINE = 0.5
ALNS_FIXTOL = 0.1
ALNS_UNFIXTOL = 0.1
ALNS_MINFIXINGRATE = 0.3
ALNS_MAXFIXINGRATE = 0.9
ALNS_FIXINGRATE_DECAY = 0.75
ALNS_FIXINGRATE_STARTINC = 0.2
ALNS_LRATEMIN = 0.01
ALNS_SEED = 113
ALNS_CROSSOVER_NSOLS = 2
ALNS_DINS_NPOOLSOLS = 5
#: Bandit parameters tuned in Hendel (2022).
ALNS_EPS = 0.4685844
ALNS_ALPHA = 0.0016
ALNS_GAMMA = 0.07041455
ALNS_BETA = 0.0
#: Sub-solve gap (``heur_gins.c`` ``setLimits``: "limits/gap" 0.01).
SUB_GAP = 0.01
#: Setup cost of one sub-solve, in nodes (SCIP's ``100 * ncalls``).
SETUP_NODES = 100
#: SCIP's feasibility tolerance for comparing solution values.
_FEASTOL = 1e-6

# --------------------------------------------------------------------------- recursion guard
_IN_SUB: contextvars.ContextVar[bool] = contextvars.ContextVar("discopt_lns_sub", default=False)


def in_sub_solve() -> bool:
    """Whether the caller runs inside an LNS sub-solve (where no LNS may start)."""
    return _IN_SUB.get()


@contextlib.contextmanager
def _sub_scope() -> Iterator[None]:
    token = _IN_SUB.set(True)
    try:
        yield
    finally:
        _IN_SUB.reset(token)


def _feas_eq(a: float, b: float) -> bool:
    """SCIP's ``SCIPisFeasEQ``: relative difference within the feasibility tolerance."""
    return abs(a - b) <= _FEASTOL * max(1.0, abs(a), abs(b))


# --------------------------------------------------------------------------- columns
@dataclass
class Columns:
    """The integer structure of a model, in SCIP's order (binaries, then integers)."""

    lb: np.ndarray
    ub: np.ndarray
    is_int: np.ndarray
    is_bin: np.ndarray
    #: Binary columns, then general-integer columns (SCIP's variable order).
    order: np.ndarray

    @property
    def n(self) -> int:
        return int(self.lb.shape[0])

    @property
    def n_int(self) -> int:
        return int(self.order.shape[0])

    @property
    def bins(self) -> np.ndarray:
        out: np.ndarray = self.order[self.is_bin[self.order]]
        return out

    @property
    def gen_ints(self) -> np.ndarray:
        out: np.ndarray = self.order[~self.is_bin[self.order]]
        return out

    @classmethod
    def of(cls, model: Model, lb: Optional[np.ndarray] = None, ub=None) -> "Columns":
        from discopt._relax.primal_heuristics import _get_variable_bounds
        from discopt.validation.feasibility import model_integer_mask

        if lb is None or ub is None:
            lb0, ub0 = _get_variable_bounds(model)
            lb = np.asarray(lb0, dtype=np.float64) if lb is None else lb
            ub = np.asarray(ub0, dtype=np.float64) if ub is None else ub
        lb = np.asarray(lb, dtype=np.float64).copy()
        ub = np.asarray(ub, dtype=np.float64).copy()
        is_int = np.asarray(model_integer_mask(model), dtype=bool)
        is_bin = is_int & (lb >= -1e-9) & (ub <= 1.0 + 1e-9)
        ints = np.flatnonzero(is_int)
        order = np.concatenate([ints[is_bin[ints]], ints[~is_bin[ints]]]).astype(np.int64)
        return cls(lb, ub, is_int, is_bin, order)


@dataclass
class Neighborhood:
    """A sub-MINLP: a restricted box plus an optional local branching row."""

    name: str
    lo: np.ndarray
    hi: np.ndarray
    #: Integer columns fixed (``lo == hi``) by the neighbourhood rule.
    n_fixed: int
    n_int: int
    #: ``(columns, reference values, rhs)``: ``sum |x_j - ref_j| <= rhs`` over binaries.
    hamming: Optional[tuple[np.ndarray, np.ndarray, float]] = None
    #: Columns the rule re-bounded without fixing (DINS integers, RENS).
    n_rebounded: int = 0

    @property
    def fixing_rate(self) -> float:
        return self.n_fixed / max(self.n_int, 1)


def _box_with_fixings(cols: Columns, fixed: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    lo = cols.lb.copy()
    hi = cols.ub.copy()
    for j, v in fixed.items():
        lo[j] = hi[j] = v
    return lo, hi


def _try_fix(cols: Columns, fixed: dict[int, float], j: int, val: float) -> bool:
    """SCIP's ``tryAdd2variableBuffer``: round, and fix only inside the global box."""
    v = float(math.floor(val + 0.5))
    if cols.lb[j] <= v <= cols.ub[j]:
        fixed[int(j)] = v
        return True
    return False


# --------------------------------------------------------------------------- DINS
def dins_integer_bounds(lp: float, mip: float, lbg: float, ubg: float) -> tuple[float, float]:
    """SCIP's ``computeIntegerVariableBounds`` for one general integer.

    When the relaxation and the incumbent differ by at least 0.5 the column gets the
    range ``[mip, 2 lp - mip]`` (ordered), clipped to the global box; otherwise it is
    fixed to the incumbent's value.
    """
    if abs(lp - mip) >= 0.5:
        lo, hi = lbg, ubg
        rng = 2.0 * lp - mip
        if mip >= lp:
            rng = float(math.ceil(rng - _FEASTOL))
            lo = max(lo, rng)
            hi = lo if _feas_eq(mip, lo) else mip
        else:
            rng = float(math.floor(rng + _FEASTOL))
            hi = min(hi, rng)
            lo = hi if _feas_eq(mip, hi) else mip
        return max(lo, lbg), min(hi, ubg)
    return max(mip, lbg), min(mip, ubg)


@dataclass
class DinsState:
    """What DINS keeps between calls (``heurdata->delta``, ``lastnsolsfound``)."""

    delta: Optional[np.ndarray] = None
    last_nsols_found: int = 0


def dins_neighborhood(
    cols: Columns,
    x_inc: np.ndarray,
    x_lp: np.ndarray,
    x_root: np.ndarray,
    *,
    pool: Sequence[np.ndarray] = (),
    pool_from_dins: Sequence[bool] = (),
    nsols_found: int = 0,
    state: Optional[DinsState] = None,
    neighborhood_size: int = DINS_NEIGHBORHOODSIZE,
    solnum: int = DINS_SOLNUM,
    min_fixing_rate: float = DINS_MINFIXINGRATE,
) -> tuple[Optional[Neighborhood], str]:
    """DINS's sub-problem (``determineVariableFixings`` + ``wrapperDins``), or a reason.

    ``pool`` is the solution pool best first (``pool[0]`` is the incumbent);
    ``pool_from_dins[j]`` says DINS found ``pool[j]`` (SCIP stops the ``delta``
    update at such a solution); ``nsols_found`` is the solve's count of solutions
    found so far (``SCIPgetNSolsFound``).
    """
    st = state if state is not None else DinsState()
    if st.delta is None or st.delta.shape[0] != cols.n:
        st.delta = np.ones(cols.n, dtype=bool)
    delta = st.delta
    nsols = len(pool)
    checklength = min(nsols, solnum)
    fixed: dict[int, float] = {}
    bins = cols.bins
    for i in bins:
        lpv, mipv, rootv = float(x_lp[i]), float(x_inc[i]), float(x_root[i])
        if _feas_eq(lpv, mipv) and _feas_eq(mipv, rootv):
            if nsols > 1 and st.last_nsols_found != nsols_found and delta[i]:
                for j in range(1, checklength):
                    if not delta[i] or (j < len(pool_from_dins) and pool_from_dins[j]):
                        break
                    delta[i] = _feas_eq(mipv, float(pool[j][i]))
            if delta[i]:
                fixed[int(i)] = mipv
    bin_fix = len(fixed)
    st.last_nsols_found = nsols_found
    rebound: dict[int, tuple[float, float]] = {}
    for i in cols.gen_ints:
        r_lo, r_hi = dins_integer_bounds(float(x_lp[i]), float(x_inc[i]), cols.lb[i], cols.ub[i])
        if r_hi - r_lo < 0.5:
            fixed[int(i)] = r_lo
        else:
            rebound[int(i)] = (r_lo, r_hi)
    n_fixed = len(fixed)
    if n_fixed == cols.n_int:
        return None, "every integer column would be fixed"
    if n_fixed / max(cols.n_int, 1) < min_fixing_rate:
        return None, f"fixing rate {n_fixed / max(cols.n_int, 1):.2f} < {min_fixing_rate}"
    lo, hi = _box_with_fixings(cols, fixed)
    for j, (a, b) in rebound.items():
        lo[j], hi[j] = a, b
    ham = None
    if len(bins) - bin_fix > neighborhood_size:
        free = np.array([j for j in bins if hi[j] - lo[j] >= 0.5], dtype=np.int64)
        ham = (free, np.round(x_inc[free]), float(neighborhood_size))
    nb = Neighborhood("dins", lo, hi, n_fixed, cols.n_int, ham, n_rebounded=len(rebound))
    return nb, ""


# --------------------------------------------------------------------------- variable graph
class VariableGraph:
    """The variable-constraint graph (SCIP's ``SCIP_VGRAPH``), from the Jacobian pattern.

    Two columns are adjacent (distance 1) when some row holds both.
    """

    def __init__(self, n: int, rows: np.ndarray, cols: np.ndarray, n_rows: int) -> None:
        import scipy.sparse as sp

        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        data = np.ones(rows.shape[0], dtype=np.int8)
        a = sp.csr_matrix((data, (rows, cols)), shape=(max(n_rows, 1), n))
        a.sum_duplicates()
        self.n = int(n)
        self.row_cols = a  # row -> columns
        self.col_rows = a.tocsc()  # column -> rows

    @classmethod
    def of(cls, model: Model, evaluator: Any = None) -> "VariableGraph":
        if evaluator is None:
            from discopt._tape_nlp_evaluator import make_evaluator

            evaluator = make_evaluator(model)
        n = int(evaluator.n_variables)
        m = int(evaluator.n_constraints)
        if m == 0:
            return cls(n, np.zeros(0), np.zeros(0), 0)
        r, c = evaluator.jacobian_structure()
        return cls(n, np.asarray(r), np.asarray(c), m)

    def bfs(self, sources: Sequence[int], max_distance: int = 2**31 - 1) -> np.ndarray:
        """Breadth-first distances from ``sources`` (``-1``: not reached within the cap)."""
        dist = np.full(self.n, -1, dtype=np.int64)
        frontier = np.unique(np.asarray(list(sources), dtype=np.int64))
        if frontier.size == 0:
            return dist
        dist[frontier] = 0
        seen_rows = np.zeros(self.row_cols.shape[0], dtype=bool)
        d = 0
        indptr_c, indices_c = self.col_rows.indptr, self.col_rows.indices
        indptr_r, indices_r = self.row_cols.indptr, self.row_cols.indices
        while frontier.size and d < max_distance:
            rows = np.concatenate([indices_c[indptr_c[j] : indptr_c[j + 1]] for j in frontier])
            rows = np.unique(rows)
            rows = rows[~seen_rows[rows]]
            seen_rows[rows] = True
            if rows.size == 0:
                break
            nxt = np.unique(
                np.concatenate([indices_r[indptr_r[r] : indptr_r[r + 1]] for r in rows])
            )
            nxt = nxt[dist[nxt] < 0]
            d += 1
            dist[nxt] = d
            frontier = nxt
        return dist


# --------------------------------------------------------------------------- GINS
@dataclass
class RollingHorizon:
    """``struct RollingHorizon`` of ``heur_gins.c``."""

    distances: np.ndarray
    used: np.ndarray
    lastmaxdistance: int = 0
    lastdistance: int = 0
    niterations: int = 0
    nused: int = 0
    nnonreachable: int = 0

    def run_again(self, n_int: int, limfac: float = GINS_ROLLHORIZONLIMFAC) -> bool:
        return self.nused < int(limfac * (n_int - self.nnonreachable))


@dataclass
class GinsState:
    """What GINS keeps between calls."""

    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(GINS_RANDSEED))
    sumdiscneighborhoodvars: int = 0
    sumneighborhoodvars: int = 0
    nneighborhoods: int = 0
    maxseendistance: int = 0

    def avg_disc_neighborhood_size(self) -> float:
        return self.sumdiscneighborhoodvars / max(1.0, float(self.nneighborhoods))


def gins_potential(
    cols_in: np.ndarray, x_inc: np.ndarray, x_ref: np.ndarray, obj_coef: np.ndarray
) -> float:
    """SCIP's ``getPotential`` (reference ``'r'``: the root relaxation point)."""
    pot = 0.0
    for j in cols_in:
        c = float(obj_coef[j])
        if abs(c) <= 1e-9:
            continue
        r = float(x_ref[j])
        if not math.isfinite(r) or abs(r) >= 1e20:
            continue
        pot += (float(x_inc[j]) - r) * c
    return pot


def _gins_select_random(
    graph: VariableGraph,
    cols: Columns,
    x_inc: np.ndarray,
    x_root: np.ndarray,
    obj_coef: np.ndarray,
    st: GinsState,
    max_distance: int,
    min_fixing_rate: float,
) -> tuple[Optional[int], int]:
    """``selectInitialVariableRandomly``: the centre with the largest potential."""
    ints = list(int(j) for j in cols.order)
    nleft = len(ints)
    bound = int((1.0 - min_fixing_rate) * cols.n_int)
    if st.nneighborhoods < 10:
        searchlimit = 5
    else:
        searchlimit = int(nleft / max(st.avg_disc_neighborhood_size(), 1e-9))
    searchlimit = min(searchlimit, 10)
    best: Optional[int] = None
    best_d = 0
    maxpot = -math.inf
    nsearched = 0
    while nsearched < searchlimit and nleft > 0:
        nsearched += 1
        idx = int(st.rng.integers(0, nleft))
        choose = ints[idx]
        dist = graph.bfs([choose], max_distance)
        d = max_distance
        in_nb = (dist != -1) & (dist <= d)
        nb_cols = np.flatnonzero(in_nb)
        ndisc = int(np.count_nonzero(cols.is_int[nb_cols]))
        if not (ndisc >= bound or ndisc <= 1):
            pot = gins_potential(nb_cols, x_inc, x_root, obj_coef)
            if pot > maxpot:
                maxpot = pot
                best = choose
                best_d = d
        # Remove this neighbourhood's columns from the sample (SCIP sorts them to the
        # end of its copy so later samples draw disjoint neighbourhoods).
        keep = [j for j in ints[:nleft] if not in_nb[j]]
        ints = keep + ints[nleft:]
        nleft = len(keep)
        st.sumdiscneighborhoodvars += ndisc
        st.sumneighborhoodvars += int(nb_cols.size)
        st.nneighborhoods += 1
    if best is None or not maxpot > 1e-9:
        return None, 0
    return best, best_d


def _gins_determine_max_distance(
    dist: np.ndarray, cols: Columns, st: GinsState, min_fixing_rate: float
) -> int:
    """``determineMaxDistance``: the largest distance keeping the free share small."""
    d = np.sort(dist[cols.order])
    nrel = d.shape[0]
    zeropos = int(np.searchsorted(d, 0, side="left"))
    crit = zeropos + int((1.0 - min_fixing_rate) * nrel)
    crit = min(crit, nrel - 1)
    choose = int(d[crit])
    if crit != nrel - 1 and int(d[crit + 1]) == choose:
        choose -= 1
    st.maxseendistance = max(st.maxseendistance, int(d[-1]))
    return choose


def _gins_select_next(
    graph: VariableGraph,
    cols: Columns,
    rh: RollingHorizon,
    st: GinsState,
    min_fixing_rate: float,
) -> tuple[Optional[int], int, np.ndarray]:
    """``selectNextVariable``: the unused column closest to the original centre."""
    dist = np.full(cols.n, -1, dtype=np.int64)
    while True:
        minunused = 2**62
        selmax = rh.lastmaxdistance
        sel: Optional[int] = None
        for j in cols.order:
            if minunused <= rh.lastdistance:
                break
            dj = int(rh.distances[j])
            if dj >= rh.lastdistance and dj < minunused and not rh.used[j]:
                minunused = dj
                sel = int(j)
        if sel is None:
            return None, 0, dist
        dist = graph.bfs([sel], selmax)
        selmax = _gins_determine_max_distance(dist, cols, st, min_fixing_rate)
        if selmax == 0:
            rh.used[sel] = True
            rh.nused += 1
            sel = None
        if not (rh.run_again(cols.n_int) and (sel is None or selmax == 0)):
            break
    if sel is None:
        return None, 0, dist
    selmax = min(selmax, rh.lastmaxdistance)
    rh.lastdistance = minunused
    rh.lastmaxdistance = selmax
    return sel, selmax, dist


def gins_neighborhood(
    graph: VariableGraph,
    cols: Columns,
    x_inc: np.ndarray,
    x_root: np.ndarray,
    obj_coef: np.ndarray,
    *,
    state: Optional[GinsState] = None,
    rolling: Optional[RollingHorizon] = None,
    max_distance: int = GINS_MAXDISTANCE,
    min_fixing_rate: float = GINS_MINFIXINGRATE,
) -> tuple[Optional[Neighborhood], str, Optional[RollingHorizon]]:
    """GINS's sub-problem (``determineVariableFixings``), or a reason.

    ``rolling`` is the rolling horizon of the current call (``None`` on its first
    sub-problem, when a new one is created and returned).
    """
    st = state if state is not None else GinsState()
    if rolling is None or rolling.niterations == 0:
        centre, d = _gins_select_random(
            graph, cols, x_inc, x_root, obj_coef, st, max_distance, min_fixing_rate
        )
        if centre is None:
            return None, "no neighbourhood with positive potential", rolling
        full = graph.bfs([centre])
        rolling = RollingHorizon(
            distances=full,
            used=np.zeros(cols.n, dtype=bool),
            lastmaxdistance=d,
            nnonreachable=int(np.count_nonzero(full == -1)),
        )
        dist = graph.bfs([centre], d)
    else:
        centre, d, dist = _gins_select_next(graph, cols, rolling, st, min_fixing_rate)
        if centre is None or d <= 0:
            return None, "rolling horizon exhausted", rolling
    fixed: dict[int, float] = {}
    for j in cols.order:
        if dist[j] == -1 or dist[j] > d:
            v = min(max(float(x_inc[j]), cols.lb[j]), cols.ub[j])
            if math.isfinite(v):
                fixed[int(j)] = v
        elif not rolling.used[j]:
            rolling.used[j] = True
            rolling.nused += 1
    rolling.lastmaxdistance = d
    rolling.niterations += 1
    if len(fixed) < int(min_fixing_rate * cols.n_int):
        return None, f"fixed {len(fixed)} < {int(min_fixing_rate * cols.n_int)}", rolling
    lo, hi = _box_with_fixings(cols, fixed)
    return Neighborhood("gins", lo, hi, len(fixed), cols.n_int), "", rolling


# --------------------------------------------------------------------------- crossover
@dataclass
class PoolSolution:
    """One verified feasible point of the solve, with where it came from."""

    x: np.ndarray
    #: Internal (minimisation) objective.
    obj: float
    source: str = ""
    node: int = 0


@dataclass
class CrossoverState:
    """What crossover keeps between calls (``heurdata`` of ``heur_crossover.c``)."""

    rng: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(CROSSOVER_RANDSEED)
    )
    tried: set = field(default_factory=set)
    prevlastsol: Optional[int] = None
    prevbestsol: Optional[int] = None
    nfailures: int = 0
    nextnodenumber: int = 0


def _sol_key(p: PoolSolution) -> int:
    return id(p)


def _crossover_select_random(
    pool: Sequence[PoolSolution], st: CrossoverState, nusedsols: int
) -> Optional[list[int]]:
    """``selectSolsRandomized``."""
    for _ in range(10):
        lastsol = len(pool)
        sel: list[int] = []
        valid = True
        for j in range(nusedsols):
            k = int(st.rng.integers(nusedsols - j - 1, lastsol))
            while k >= nusedsols - j - 1 and not all(
                not (pool[s].source == pool[k].source and pool[s].node == pool[k].node) for s in sel
            ):
                k -= 1
            valid = k >= nusedsols - j - 1
            sel.append(k)
            lastsol = k
            if not valid:
                break
        if valid:
            key = tuple(sorted(_sol_key(pool[s]) for s in sel))
            if key not in st.tried:
                st.tried.add(key)
                return sel
    return None


def crossover_neighborhood(
    cols: Columns,
    pool: Sequence[PoolSolution],
    *,
    state: Optional[CrossoverState] = None,
    nusedsols: int = CROSSOVER_NUSEDSOLS,
    randomization: bool = True,
    min_fixing_rate: float = CROSSOVER_MINFIXINGRATE,
) -> tuple[Optional[Neighborhood], str, Optional[list[int]]]:
    """Crossover's sub-problem (``determineVariableFixings`` + ``fixVariables``).

    ``pool`` is best first. Returns the neighbourhood, a reason when there is none,
    and the selected pool positions.
    """
    st = state if state is not None else CrossoverState()
    nsols = len(pool)
    if nsols < nusedsols:
        return None, f"{nsols} pool solutions < {nusedsols}", None
    sel: Optional[list[int]]
    if not randomization or nsols == nusedsols or st.prevlastsol != _sol_key(pool[nusedsols - 1]):
        sel = list(range(nusedsols))
        key = tuple(sorted(_sol_key(pool[s]) for s in sel))
        allsame = all(
            pool[i].source == pool[0].source and pool[i].node == pool[0].node
            for i in range(1, nusedsols)
        )
        ok = not allsame and key not in st.tried
        st.tried.add(key)
        if not ok:
            sel = (
                _crossover_select_random(pool, st, nusedsols)
                if randomization and nsols > nusedsols
                else None
            )
    else:
        sel = _crossover_select_random(pool, st, nusedsols)
    if sel is None:
        return None, "no new solution tuple", None
    fixed: dict[int, float] = {}
    first = pool[sel[0]].x
    for j in cols.order:
        v = float(first[j])
        if all(abs(v - float(pool[s].x[j])) <= 0.5 for s in sel[1:]) and (
            cols.lb[j] <= v <= cols.ub[j]
        ):
            fixed[int(j)] = v
    rate = len(fixed) / max(cols.n_int, 1)
    if not (len(fixed) < cols.n_int and rate >= min_fixing_rate):
        return None, f"fixing rate {rate:.2f} (need >= {min_fixing_rate}, < 1)", sel
    lo, hi = _box_with_fixings(cols, fixed)
    return Neighborhood("crossover", lo, hi, len(fixed), cols.n_int), "", sel


# --------------------------------------------------------------------------- RINS / RENS / LB
def rins_fixings(cols: Columns, x_inc: np.ndarray, x_lp: np.ndarray) -> dict[int, float]:
    """RINS: the integer columns on which the incumbent and the relaxation agree."""
    fixed: dict[int, float] = {}
    for j in cols.order:
        if _feas_eq(float(x_inc[j]), float(x_lp[j])):
            _try_fix(cols, fixed, int(j), float(x_inc[j]))
    return fixed


def rens_fixings(cols: Columns, x_lp: np.ndarray) -> tuple[dict[int, float], dict[int, tuple]]:
    """RENS: fix the integral columns of the relaxation, restrict the fractional ones."""
    fixed: dict[int, float] = {}
    restrict: dict[int, tuple[float, float]] = {}
    for j in cols.order:
        v = float(x_lp[j])
        if abs(v - round(v)) <= _FEASTOL:
            _try_fix(cols, fixed, int(j), v)
        else:
            lo = float(math.floor(v))
            restrict[int(j)] = (max(lo, cols.lb[j]), min(lo + 1.0, cols.ub[j]))
    return fixed, restrict


def local_branching_row(
    cols: Columns, x_ref: np.ndarray, distance: int, lo: np.ndarray, hi: np.ndarray
) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    """ALNS's ``addLocalBranchingConstraint``: radius ``max(distance, 2)`` over binaries."""
    bins = cols.bins
    if bins.shape[0] <= 3:
        return None
    free = np.array([j for j in bins if hi[j] - lo[j] >= 0.5], dtype=np.int64)
    if free.size == 0:
        return None
    return free, np.round(np.asarray(x_ref, dtype=np.float64)[free]), float(max(distance, 2))


# --------------------------------------------------------------------------- the sub-solve
@dataclass
class SubSolve:
    """What one sub-MINLP solve returned."""

    status: str
    x: Optional[np.ndarray] = None
    #: The point's objective in internal (minimisation) units, as the sub-solve reported.
    obj: Optional[float] = None
    nodes: int = 0
    wall: float = 0.0


def cutoff_value(incumbent: float, lower_bound: Optional[float], minimprove: float) -> float:
    """SCIP's sub-problem cutoff (internal, minimisation units)."""
    ub = float(incumbent)
    upper = ub - 1e-6 * max(1.0, abs(ub))  # SCIPsumepsilon
    if lower_bound is not None and math.isfinite(lower_bound):
        cut = (1.0 - minimprove) * ub + minimprove * float(lower_bound)
    elif ub >= 0:
        cut = (1.0 - minimprove) * ub
    else:
        cut = (1.0 + minimprove) * ub
    return min(upper, cut)


def _hamming_constraint(model: Model, ham: tuple[np.ndarray, np.ndarray, float]):
    import discopt.modeling as dm
    from discopt._relax.primal_heuristics import _binary_slot_term

    idx, ref, rhs = ham
    terms = []
    for j, r in zip(idx, ref):
        t = _binary_slot_term(model, int(j))
        terms.append(1 - t if r >= 0.5 else t)
    return dm.sum(terms) <= float(rhs)


def _cutoff_constraint(model: Model, internal_cutoff: float):
    from discopt.modeling.core import objective_sense_sign

    sign = objective_sense_sign(model)
    expr = model._objective.expression  # type: ignore[union-attr]
    if sign > 0:
        return expr <= float(internal_cutoff)
    return expr >= -float(internal_cutoff)


def solve_neighborhood(
    model: Model,
    nb: Neighborhood,
    *,
    cutoff: Optional[float],
    time_limit: float,
    max_nodes: int,
    gap_tolerance: float = SUB_GAP,
    nlp_solver: Optional[str] = None,
) -> SubSolve:
    """Solve ``nb``'s sub-MINLP with a nested ``solve_model`` (the recursion-guarded
    sub-SCIP). The model's box and rows are restored on exit.

    An exception raised by the sub-solve propagates and fails the caller's solve. That
    is deliberate (CLAUDE.md §7: a broken path must not read as "nothing found"), and it
    differs on purpose from the older ``solver._local_branching_submip`` (#267), which
    catches and returns ``None``. Do not make the two agree by adding a catch here."""
    from discopt import _heuristic_ledger
    from discopt._relax.nlp_diving import _write_box
    from discopt.modeling.core import objective_sense_sign
    from discopt.solver import solve_model

    t0 = time.perf_counter()
    if time_limit <= 0.0:
        return SubSolve("time_limit", wall=0.0)
    if model._objective is None:
        cutoff = None
    sign = objective_sense_sign(model)
    n_rows = len(model._constraints)
    extra = []
    if cutoff is not None and math.isfinite(cutoff):
        extra.append(_cutoff_constraint(model, cutoff))
    if nb.hamming is not None:
        extra.append(_hamming_constraint(model, nb.hamming))
    kwargs: dict[str, Any] = {}
    if nlp_solver is not None:
        kwargs["nlp_solver"] = nlp_solver
    with model.saved_bounds():
        _write_box(model, nb.lo, nb.hi)
        model._constraints.extend(extra)
        try:
            with _sub_scope(), _heuristic_ledger.scope():
                res = solve_model(
                    model,
                    # an unbounded slice (``deterministic``) keeps solve_model's default
                    time_limit=float(time_limit) if math.isfinite(time_limit) else 3600.0,
                    max_nodes=int(max(1, max_nodes)),
                    gap_tolerance=float(gap_tolerance),
                    _lns_enabled=False,
                    rens=False,
                    **kwargs,
                )
        finally:
            del model._constraints[n_rows:]
    wall = time.perf_counter() - t0
    nodes = int(getattr(res, "node_count", 0) or 0)
    status = str(getattr(res, "status", "") or "")
    x_dict = getattr(res, "x", None)
    if res.objective is None or not isinstance(x_dict, dict):
        return SubSolve(status, nodes=nodes, wall=wall)
    parts = []
    for v in model._variables:
        if v.name not in x_dict:
            return SubSolve(status, nodes=nodes, wall=wall)
        parts.append(np.asarray(x_dict[v.name], dtype=np.float64).reshape(-1))
    x = np.concatenate(parts) if parts else np.zeros(0)
    return SubSolve(status, x=x, obj=sign * float(res.objective), nodes=nodes, wall=wall)


# --------------------------------------------------------------------------- bandits
class Bandit:
    """SCIP's ``SCIP_BANDIT`` interface: ``select() -> arm``, ``update(arm, score)``.

    Scores are in ``[0, 1]``.
    """

    def __init__(self, n_arms: int, seed: int, priorities: Optional[Sequence[float]] = None):
        if n_arms < 1:
            raise ValueError("a bandit needs at least one arm")
        self.n = int(n_arms)
        self.rng = np.random.default_rng(seed)
        self.priorities = (
            np.ones(self.n) if priorities is None else np.asarray(priorities, dtype=np.float64)
        )

    def select(self) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def update(self, arm: int, score: float) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def probabilities(self) -> np.ndarray:
        """The selection distribution (for diagnostics; greedy bandits return one-hot)."""
        raise NotImplementedError


def _draw_cumulative(probs: Sequence[float] | np.ndarray, u: float) -> int:
    """SCIP's selection loop: the first arm whose cumulative probability reaches ``u``."""
    psum = 0.0
    for i in range(len(probs) - 1):
        psum += float(probs[i])
        if u <= psum:
            return i
    return len(probs) - 1


class Exp3IX(Bandit):
    """``bandit_exp3ix.c`` (Kocák et al. 2014): implicit exploration, ALNS's default."""

    def __init__(self, n_arms: int, seed: int, priorities=None):
        super().__init__(n_arms, seed, priorities)
        self.weights = np.ones(self.n)
        self.iter = 1

    def probabilities(self) -> np.ndarray:
        return self.weights / self.weights.sum()

    def select(self) -> int:
        return _draw_cumulative(self.probabilities(), float(self.rng.uniform(0.0, 1.0)))

    def update(self, arm: int, score: float) -> None:
        gamma = math.sqrt(math.log(self.n) / (4.0 * self.iter * self.n))
        eta = 2.0 * gamma
        prob = self.weights[arm] / self.weights.sum()
        loss = (1.0 - float(score)) / (prob + gamma)
        self.weights[arm] *= math.exp(-eta * loss)
        self.iter += 1


class Exp3(Bandit):
    """``bandit_exp3.c`` (Auer et al. 2002): a ``gamma`` share of uniform exploration."""

    def __init__(
        self,
        n_arms: int,
        seed: int,
        gamma: float = ALNS_GAMMA,
        beta: float = ALNS_BETA,
        priorities=None,
    ):
        super().__init__(n_arms, seed, priorities)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.weights = np.ones(self.n)

    def probabilities(self) -> np.ndarray:
        return (1.0 - self.gamma) * self.weights / self.weights.sum() + self.gamma / self.n

    def select(self) -> int:
        return _draw_cumulative(self.probabilities(), float(self.rng.uniform(0.0, 1.0)))

    def update(self, arm: int, score: float) -> None:
        eta = 1.0 / self.n
        probs = self.probabilities()
        if abs(self.beta) <= 1e-9:
            self.weights[arm] *= math.exp(eta * float(score) / probs[arm])
        else:
            gains = self.beta / probs
            gains[arm] = (float(score) + self.beta) / probs[arm]
            self.weights *= np.exp(eta * gains)


class Ucb(Bandit):
    """``bandit_ucb.c`` (Auer et al. 2002): try every arm once, then the upper bound."""

    def __init__(self, n_arms: int, seed: int, alpha: float = ALNS_ALPHA, priorities=None):
        super().__init__(n_arms, seed, priorities)
        self.alpha = float(alpha)
        self.counter = np.zeros(self.n, dtype=np.int64)
        self.mean = np.zeros(self.n)
        self.nselections = 0
        # SCIP: a random permutation, then sorted by priority (stable, descending).
        perm = self.rng.permutation(self.n)
        self.startperm = sorted(perm.tolist(), key=lambda i: -self.priorities[i])

    def probabilities(self) -> np.ndarray:
        p = np.zeros(self.n)
        p[self._argmax(draw=False)] = 1.0
        return p

    def _argmax(self, draw: bool = True) -> int:
        if self.nselections < self.n:
            return int(self.startperm[self.nselections])
        width = math.sqrt(self.alpha * math.log1p(self.nselections))
        best, maxucb = 0, -1.0
        for i in range(self.n):
            ucb = self.mean[i] + width / math.sqrt(self.counter[i])
            tie = abs(ucb - maxucb) <= 1e-9
            if (ucb > maxucb + 1e-9) or (tie and draw and self.rng.uniform(0.0, 1.0) >= 0.5):
                best, maxucb = i, ucb
        return best

    def select(self) -> int:
        return self._argmax()

    def update(self, arm: int, score: float) -> None:
        self.counter[arm] += 1
        self.mean[arm] += (float(score) - self.mean[arm]) / self.counter[arm]
        self.nselections += 1


class EpsGreedy(Bandit):
    """``bandit_epsgreedy.c``: explore with probability ``eps * sqrt(K / n)``."""

    def __init__(self, n_arms: int, seed: int, eps: float = ALNS_EPS, priorities=None):
        super().__init__(n_arms, seed, priorities)
        self.eps = float(eps)
        self.weights = np.zeros(self.n)
        self.sels = np.zeros(self.n, dtype=np.int64)
        self.nselections = 0

    def _greedy(self) -> int:
        sel = 0
        maxw = self.weights[0]
        for j in range(1, self.n):
            w = self.weights[j]
            if maxw < w or (w >= maxw - 1e-6 and self.priorities[j] > self.priorities[sel]):
                sel, maxw = j, w
        return sel

    def probabilities(self) -> np.ndarray:
        n = max(self.nselections, 1)
        e = min(1.0, self.eps * math.sqrt(self.n / n))
        p = np.full(self.n, e / self.n)
        p[self._greedy()] += 1.0 - e
        return p

    def select(self) -> int:
        u = float(self.rng.uniform(0.0, 1.0))
        self.nselections += 1
        curreps = self.eps * math.sqrt(self.n / self.nselections)
        if u >= curreps:
            return self._greedy()
        return int(self.rng.integers(0, self.n))

    def update(self, arm: int, score: float) -> None:
        self.sels[arm] += 1
        if self.sels[arm] == 1:
            self.weights[arm] = float(score)
        else:
            self.weights[arm] += (float(score) - self.weights[arm]) / self.sels[arm]


BANDITS: dict[str, type[Bandit]] = {"i": Exp3IX, "e": Exp3, "u": Ucb, "g": EpsGreedy}


def make_bandit(kind: str, n_arms: int, seed: int = ALNS_SEED) -> Bandit:
    """SCIP's ``createBandit``: ``'i'`` Exp.3-IX, ``'e'`` Exp.3, ``'u'`` UCB, ``'g'`` eps-greedy."""
    if kind not in BANDITS:
        raise ValueError(f"unknown bandit {kind!r}; expected one of {sorted(BANDITS)}")
    return BANDITS[kind](n_arms, seed)


# --------------------------------------------------------------------------- ALNS
#: The ALNS arms, in SCIP's neighbourhood order (GINS last: it is not a SCIP arm).
ALNS_ARMS = ("rens", "rins", "localbranching", "crossover", "dins", "gins")


@dataclass
class FixingRate:
    """``NH_FIXINGRATE``: the adaptive target share of fixed integer columns."""

    minfixingrate: float = ALNS_MINFIXINGRATE
    maxfixingrate: float = ALNS_MAXFIXINGRATE
    target: float = ALNS_MAXFIXINGRATE
    increment: float = ALNS_FIXINGRATE_STARTINC

    def update(self, status: str, nbestsols: int) -> None:
        """``updateFixingRate`` on SCIP's status classes (see :func:`scip_status`)."""
        if status in ("optimal", "infeasible", "sollimit"):
            self.target = max(self.target - self.increment, self.minfixingrate)
        elif status == "nodelimit" and nbestsols <= 0:
            self.target = min(self.target + self.increment, self.maxfixingrate)
        self.increment = max(self.increment * ALNS_FIXINGRATE_DECAY, ALNS_LRATEMIN)


def scip_status(sub: SubSolve, max_nodes: int) -> str:
    """Map a discopt sub-solve status onto the SCIP status classes ALNS reacts to."""
    s = sub.status
    if s == "infeasible":
        return "infeasible"
    if s == "optimal":
        return "optimal"
    if s == "node_limit" or (sub.nodes >= max_nodes and s in ("feasible", "unknown")):
        return "nodelimit"
    if s == "time_limit":
        return "timelimit"
    return "unknown"


@dataclass
class LnsContext:
    """What the caller knows when it starts an LNS heuristic.

    ``pool`` is best first and ``pool[0]`` is the incumbent; objectives are internal
    (minimisation) values. ``x_lp`` is the current node's relaxation point (SCIP's LP
    solution) and ``x_root`` the root relaxation point.
    """

    model: Model
    cols: Columns
    pool: list[PoolSolution]
    x_lp: np.ndarray
    x_root: np.ndarray
    lower_bound: Optional[float]
    nodes: int
    obj_grad: Optional[np.ndarray] = None
    graph: Optional[VariableGraph] = None
    nsols_found: int = 0

    @property
    def x_inc(self) -> np.ndarray:
        return self.pool[0].x

    @property
    def incumbent(self) -> float:
        return self.pool[0].obj


def _match_fixings(
    cols: Columns, points: Sequence[np.ndarray], columns: Optional[np.ndarray] = None
) -> dict[int, float]:
    """``fixMatchingSolutionValues``: the columns on which every point agrees (abs. 1e-6)."""
    fixed: dict[int, float] = {}
    idx = cols.order if columns is None else columns
    first = points[0]
    for j in idx:
        v = float(first[j])
        if all(abs(v - float(p[j])) <= _FEASTOL for p in points[1:]):
            _try_fix(cols, fixed, int(j), v)
    return fixed


@dataclass
class AlnsStep:
    """One ALNS call: the arm, its sub-problem, the sub-solve and the reward."""

    arm: str
    reason: str = ""
    nb: Optional[Neighborhood] = None
    sub: Optional[SubSolve] = None
    reward: float = 0.0
    improved: bool = False
    status: str = ""


class Alns:
    """SCIP's ALNS (``heur_alns.c``), with its default parameters.

    ``step`` runs one call: select an arm with the bandit, build its fixings, complete
    or trim them to the arm's target fixing rate, solve the sub-MINLP, and feed the
    reward back. The caller verifies any point it returns.
    """

    def __init__(
        self,
        arms: Sequence[str] = ALNS_ARMS,
        *,
        bandit: str = "i",
        seed: int = ALNS_SEED,
    ) -> None:
        unknown = set(arms) - set(ALNS_ARMS)
        if unknown:
            raise ValueError(f"unknown ALNS arm(s) {sorted(unknown)}; expected {ALNS_ARMS}")
        if not arms:
            raise ValueError("ALNS needs at least one arm")
        self.arms = list(arms)
        self.bandit = make_bandit(bandit, len(self.arms), seed)
        self.rng = np.random.default_rng(seed)
        self.rates = {a: FixingRate() for a in self.arms}
        self.nruns = {a: 0 for a in self.arms}
        self.ninit = len(self.arms)
        self.usednodes = 0
        self.ncalls = 0
        self.nbest = 0
        self.targetnodes = ALNS_MINNODES
        self.minimprove = ALNS_MINIMPROVE
        self.gins_state = GinsState()
        self.history: list[AlnsStep] = []
        #: Seconds per node of the host tree (see :func:`node_equivalents`); 0 counts
        #: sub-tree nodes as they are.
        self.node_wall = 0.0

    # -- determineLimits
    def stall_nodes(self, nodes: int) -> int:
        quot = max(ALNS_NODESQUOT * (self.nbest + 1.0) / (self.ncalls + 1.0), ALNS_NODESQUOTMIN)
        stall = int(quot * nodes)
        stall += ALNS_NODESOFFSET - self.usednodes - SETUP_NODES * self.ncalls
        stall = min(ALNS_MAXNODES, stall)
        init = (len(self.arms) - self.ninit + 1.0) / (len(self.arms) + 1.0)
        return int(stall * init)

    def may_run(self, nodes: int) -> bool:
        """``determineLimits``'s ``runagain``: the stall-node budget covers the target."""
        return self.stall_nodes(nodes) >= self.targetnodes

    # -- arm fixings (varFixings*/changeSubscip*), then neighborhoodFixVariables
    def _arm_fixings(
        self, arm: str, ctx: LnsContext
    ) -> tuple[
        Optional[dict[int, float]],
        dict[int, tuple[float, float]],
        Optional[np.ndarray],
        Optional[float],
        str,
    ]:
        """``(fixings or None, re-bounds, reference point, local-branching radius, why)``."""
        cols = ctx.cols
        nbin = int(cols.bins.size)
        target = self.rates[arm].target
        if arm == "rens":
            fixed: dict[int, float] = {}
            fracs = []
            for j in cols.order:
                v = float(ctx.x_lp[j])
                if abs(v - round(v)) <= _FEASTOL:
                    _try_fix(cols, fixed, int(j), v)
                else:
                    f = v - math.floor(v)
                    fracs.append((min(f, 1.0 - f), int(j)))
            fracs.sort(key=lambda t: -t[0])
            for _, j in fracs:
                if len(fixed) >= target * cols.n_int:
                    break
                _try_fix(cols, fixed, j, float(ctx.x_lp[j]))
            rebound = {}
            for _, j in fracs:
                if j not in fixed:
                    v = float(ctx.x_lp[j])
                    rebound[j] = (max(math.floor(v), cols.lb[j]), min(math.ceil(v), cols.ub[j]))
            return fixed, rebound, None, None, ""
        if arm == "rins":
            return _match_fixings(cols, [ctx.x_inc, ctx.x_lp]), {}, ctx.x_inc, None, ""
        if arm == "localbranching":
            if nbin == 0:
                return None, {}, None, None, "no binary columns"
            return {}, {}, ctx.x_inc, 0.2 * nbin, ""
        if arm == "crossover":
            nsols = ALNS_CROSSOVER_NSOLS
            if nsols > len(ctx.pool):
                return None, {}, None, None, f"{len(ctx.pool)} pool solutions < {nsols}"
            sols: list[Optional[np.ndarray]] = [None] * nsols
            lastdraw = len(ctx.pool)
            k = nsols
            while k > 0:
                if lastdraw == k:
                    for s in range(k):
                        sols[s] = ctx.pool[s].x
                    k = 0
                else:
                    nxt = int(self.rng.integers(k - 1, lastdraw))
                    sols[k - 1] = ctx.pool[nxt].x
                    k -= 1
                    lastdraw = nxt
            pts = [s for s in sols if s is not None]
            return _match_fixings(cols, pts), {}, pts[0], None, ""
        if arm == "dins":
            pts = [p.x for p in ctx.pool[:ALNS_DINS_NPOOLSOLS]] + [ctx.x_lp, ctx.x_root]
            fixed = _match_fixings(cols, pts, cols.bins) if nbin else {}
            rebound = {}
            # SCIP loops ``v = nbinvars; v < nintvars``; the intended bound is used here.
            for j in cols.gen_ints:
                lo, hi = dins_integer_bounds(
                    float(ctx.x_lp[j]), float(ctx.x_inc[j]), cols.lb[j], cols.ub[j]
                )
                if hi - lo < 0.5:
                    _try_fix(cols, fixed, int(j), lo)
                else:
                    rebound[int(j)] = (lo, hi)
            return fixed, rebound, ctx.x_inc, (0.1 * nbin if nbin else None), ""
        if arm == "gins":
            if ctx.graph is None or ctx.obj_grad is None:
                return None, {}, None, None, "no variable graph"
            nb, why, _ = lns_gins(ctx, self.gins_state)
            if nb is None:
                return None, {}, None, None, why
            fixed = {int(j): float(nb.lo[j]) for j in cols.order if nb.hi[j] - nb.lo[j] < 0.5}
            return fixed, {}, ctx.x_inc, None, ""
        raise ValueError(arm)

    def _complete(
        self, arm: str, ctx: LnsContext, fixed: dict[int, float], ref: Optional[np.ndarray]
    ) -> Optional[dict[int, float]]:
        """``neighborhoodFixVariables``'s generic fix-more / unfix step.

        Priority is SCIP's ``sortIndCompAlns`` without its reduced-cost and
        pseudo-cost keys (discopt's trees expose neither here): graph distance to the
        fixed set first, then a random score.
        """
        cols = ctx.cols
        nint = cols.n_int
        rate = self.rates[arm].target
        ntarget = int(rate * nint)
        nmin = max(int((rate - ALNS_FIXTOL) * nint), 0)
        nmax = min(int((rate + ALNS_UNFIXTOL) * nint), nint)
        if len(fixed) < nmin:
            if ref is None or ntarget >= nint:
                return None
            graph = ctx.graph
            if graph is not None and fixed:
                dist = graph.bfs(list(fixed))
            else:
                dist = np.zeros(cols.n, dtype=np.int64)
            cand = []
            for j in cols.order:
                j = int(j)
                if j in fixed:
                    continue
                v = float(ref[j])
                if v < cols.lb[j] - 0.5 or v > cols.ub[j] + 0.5:
                    continue
                if abs(v - round(v)) > _FEASTOL:
                    continue
                d = int(dist[j]) if dist[j] >= 0 else 2**62
                cand.append((d, float(self.rng.uniform(0.0, 1.0)), j, v))
            cand.sort()
            out = dict(fixed)
            for _, _, j, v in cand[: max(ntarget - len(fixed), 0)]:
                _try_fix(cols, out, j, v)
            return out
        if len(fixed) > nmax:
            free = [int(j) for j in cols.order if int(j) not in fixed]
            graph = ctx.graph
            if graph is not None and free:
                dist = graph.bfs(free)
            else:
                dist = np.zeros(cols.n, dtype=np.int64)
            items = []
            for j, v in fixed.items():
                d = int(dist[j]) if dist[j] >= 0 else 2**62
                items.append((d, float(self.rng.uniform(0.0, 1.0)), j, v))
            # SCIPselectDownInd: keep the ``ntarget`` largest priorities (furthest from free).
            items.sort(reverse=True)
            return {j: v for _, _, j, v in items[:ntarget]}
        return fixed

    def neighborhood(self, arm: str, ctx: LnsContext) -> tuple[Optional[Neighborhood], str]:
        """The arm's sub-problem at its current target fixing rate, or a reason."""
        cols = ctx.cols
        if cols.n_int == 0:
            return None, "no integer columns"
        fixed, rebound, ref, radius, why = self._arm_fixings(arm, ctx)
        if fixed is None:
            return None, why
        done = self._complete(arm, ctx, fixed, ref)
        if done is None:
            return None, "too few fixings and no reference point to complete them"
        lo, hi = _box_with_fixings(cols, done)
        for j, (a, b) in rebound.items():
            if j not in done:
                lo[j], hi[j] = a, b
        ham = None
        if radius is not None:
            if cols.bins.size <= 3:
                return None, "local branching needs more than 3 binaries"
            ham = local_branching_row(cols, ctx.x_inc, int(radius), lo, hi)
        n_fixed = int(np.count_nonzero(hi[cols.order] - lo[cols.order] < 0.5))
        if n_fixed >= cols.n_int:
            return None, "every integer column fixed"
        nb = Neighborhood(arm, lo, hi, n_fixed, cols.n_int, ham, n_rebounded=len(rebound))
        return nb, ""

    def reward(
        self,
        sub: SubSolve,
        nb: Neighborhood,
        ctx: LnsContext,
        improved: bool,
        new_obj: Optional[float],
    ) -> float:
        """``getReward`` with SCIP's defaults (scale by effort, reward control 0.8)."""
        nint = max(ctx.cols.n_int, 1)
        unfixed = 1.0 - nb.n_fixed / nint
        effort = unfixed * sub.nodes / 100.0
        if improved and new_obj is not None:
            ub, old, lb = new_obj, ctx.incumbent, ctx.lower_bound
            if lb is None or not math.isfinite(lb) or abs(ub - lb) <= 1e-9 * max(1.0, abs(lb)):
                closed = 1.0
            else:
                closed = (old - ub) / max(old - lb, 1e-12)
            r = ALNS_REWARDCONTROL * 1.0 + (1.0 - ALNS_REWARDCONTROL) * closed
            r /= effort + 1.0
            return ALNS_REWARDBASELINE + (1.0 - ALNS_REWARDBASELINE) * r
        pen = max(0.0, 1.0 - unfixed * sub.nodes / max(self.targetnodes, 1))
        return ALNS_REWARDBASELINE * pen

    def step(
        self,
        ctx: LnsContext,
        *,
        time_limit: float,
        is_better: Any = None,
        solve: Any = None,
    ) -> AlnsStep:
        """One ALNS call (``heurExecAlns`` without SCIP's delayed-call bookkeeping).

        ``is_better(x) -> internal objective or None`` verifies a returned point on
        the original model; the reward only counts verified improvements.
        """
        solve = solve_neighborhood if solve is None else solve
        self.ncalls += 1
        idx = self.bandit.select()
        ntries = 1
        while True:
            arm = self.arms[idx]
            nb, why = self.neighborhood(arm, ctx)
            if nb is not None:
                break
            if ntries >= len(self.arms):
                step = AlnsStep(arm, reason=why)
                self.history.append(step)
                return step
            self.bandit.update(idx, 0.0)
            idx = self.bandit.select()
            ntries += 1
        cutoff = cutoff_value(ctx.incumbent, ctx.lower_bound, self.minimprove)
        sub = solve(ctx.model, nb, cutoff=cutoff, time_limit=time_limit, max_nodes=ALNS_MAXNODES)
        new_obj = None
        if sub.x is not None:
            new_obj = is_better(sub.x) if is_better is not None else sub.obj
        improved = new_obj is not None and new_obj < ctx.incumbent - 1e-9 * max(
            1.0, abs(ctx.incumbent)
        )
        status = scip_status(sub, ALNS_MAXNODES)
        if self.nruns[arm] == 0:
            self.ninit -= 1
        self.nruns[arm] += 1
        self.usednodes += node_equivalents(sub, self.node_wall)
        nbest = 1 if improved else 0
        self.nbest += nbest
        self.rates[arm].update(status, nbest)
        if self.ncalls >= len(self.arms) and status == "nodelimit" and not improved:
            self.targetnodes = min(int(self.targetnodes * ALNS_TARGETNODEFACTOR) + 1, ALNS_MAXNODES)
        r = self.reward(sub, nb, ctx, improved, new_obj)
        self.bandit.update(idx, r)
        step = AlnsStep(arm, nb=nb, sub=sub, reward=r, improved=improved, status=status)
        self.history.append(step)
        return step


def lns_gins(
    ctx: LnsContext, state: GinsState, rolling: Optional[RollingHorizon] = None
) -> tuple[Optional[Neighborhood], str, Optional[RollingHorizon]]:
    """GINS's neighbourhood from an :class:`LnsContext`."""
    assert ctx.graph is not None and ctx.obj_grad is not None
    return gins_neighborhood(
        ctx.graph, ctx.cols, ctx.x_inc, ctx.x_root, ctx.obj_grad, state=state, rolling=rolling
    )


# --------------------------------------------------------------------------- in-tree schedule
#: ``(HEUR_FREQ, HEUR_FREQOFS)`` of each heuristic in SCIP. DINS is ``-1`` (off) in
#: SCIP; switched on here it takes RINS's frequency (15), its closest relative.
#: Crossover (SCIP: 15, 0) is not scheduled in the tree: it failed its entry
#: experiment (``docs/dev/minlp-primal-heuristics-plan.md``, item 7), so it ships as
#: the standalone :func:`discopt.heuristics.crossover` and as an ALNS arm only.
#: ``integer_neighborhood`` is not a SCIP heuristic (:mod:`discopt._relax.integer_neighborhood`): it
#: resumes where it stopped, so it is offered often and its budget does the rationing.
TREE_FREQ = {
    "gins": (10, 8),
    "alns": (20, 0),
    "dins": (15, 0),
    "integer_neighborhood": (2, 0),
}
#: The in-tree heuristics, in the order a checkpoint runs them.
TREE_KEYS = ("dins", "gins", "alns", "integer_neighborhood")


@dataclass
class _Budget:
    """A heuristic's call statistics (``SCIPheurGetNCalls`` etc.) and node budget."""

    ncalls: int = 0
    nbest: int = 0
    usednodes: int = 0
    nsubmips: int = 0
    nfailures: int = 0
    nextnode: int = 0
    targetnodes: int = GINS_MINNODES


def node_equivalents(sub: SubSolve, node_wall: float) -> int:
    """A sub-solve's effort in host-tree nodes, for SCIP's node budgets.

    SCIP charges a sub-MIP its node count against a budget of ``nodesquot`` times
    the main tree's nodes, because one sub-SCIP node costs about one main-tree node.
    A discopt sub-MINLP node costs more (its setup, its NLPs), so the charge is
    ``max(nodes, wall / node_wall)``: the sub-solve's wall in units of the host
    tree's average node wall. That keeps SCIP's intent (heuristic effort a fixed
    share of the search effort) where its unit (one node) does not carry over.
    """
    if node_wall > 0.0 and math.isfinite(sub.wall):
        return max(int(sub.nodes), int(math.ceil(sub.wall / node_wall)))
    return int(sub.nodes)


def dins_node_limit(b: _Budget, nodes: int) -> int:
    """``heurExecDins``'s sub-node limit (``nodesquot`` 0.05, offset 5000)."""
    n = int(DINS_NODESQUOT * nodes)
    n = int(n * (1.0 + 2.0 * (b.nbest + 1.0) / (b.ncalls + 1.0)))
    n += DINS_NODESOFS - SETUP_NODES * b.ncalls - b.usednodes
    return min(n, DINS_MAXNODES)


def gins_node_limit(b: _Budget, nodes: int) -> int:
    """GINS's ``determineLimits`` (confidence ``ncalls / (ncalls + 5)``)."""
    r = GINS_NODESQUOT * nodes
    conf = b.ncalls / (b.ncalls + 5.0)
    r *= 1.0 + conf * 2.0 * (b.nbest + 1.0) / (b.nsubmips + 1.0)
    n = int(r - SETUP_NODES * b.nsubmips) + GINS_NODESOFS - b.usednodes
    return min(n, GINS_MAXNODES)


#: The integer neighbourhood search's share of the solve's effort: SCIP's ``nodesquot``
#: rule. It starts at three times this, falls to it with every call that finds nothing
#: and stays up while calls succeed.
INT_NBH_NODESQUOT = 0.1
#: Shortest time slice worth a call. With the starting share, a solve under about 1.7 s
#: never runs the search.
INT_NBH_MIN_SLICE_S = 0.5
#: Most of the time left before the deadline that one call may take.
INT_NBH_MAX_LEFT_FRAC = 0.3
#: The dual bound's speed is measured over at least this many seconds.
INT_NBH_SPEED_WINDOW_S = 1.0
#: "About to finish": at that speed the bound meets the incumbent before the deadline and
#: within this many times what the solve has taken so far.
INT_NBH_FINISH_FACTOR = 3.0


class BoundSpeed:
    """Whether a tree's dual bound is on its way to closing the gap soon.

    The integer neighbourhood search can only slow a solve that is about to finish. In a
    replay of the 99 models its panels ran it on, this test would have started it on 3 of
    the 16 that certify (it had run on all 16) and on 34 of the 35 it consistently helps.
    """

    def __init__(self) -> None:
        self.hist: list[tuple[float, float]] = []

    def add(self, t: float, bound: Optional[float]) -> None:
        if bound is None or not math.isfinite(bound):
            return
        if not self.hist or t - self.hist[-1][0] >= 0.25 * INT_NBH_SPEED_WINDOW_S:
            self.hist.append((t, float(bound)))

    def finishing(
        self, t: float, bound: Optional[float], inc: float, left: float
    ) -> Optional[bool]:
        """``True`` / ``False``, or ``None`` when there is no speed to judge by yet."""
        if bound is None or not math.isfinite(bound):
            return None
        ref = next((h for h in reversed(self.hist) if t - h[0] >= INT_NBH_SPEED_WINDOW_S), None)
        if ref is None:
            return None
        gap = inc - bound
        if gap <= 1e-4 * max(1.0, abs(inc)):
            return True
        speed = (bound - ref[1]) / (t - ref[0])
        return speed > 0.0 and gap / speed < min(left, INT_NBH_FINISH_FACTOR * t)


def int_nbh_share(b: _Budget) -> float:
    """The share of the effort spent so far the search may have used by now."""
    return INT_NBH_NODESQUOT * (1.0 + 2.0 * min(1.0, (b.nbest + 1.0) / (b.ncalls + 1.0)))


def _failure(b: _Budget, nodes: int) -> None:
    """``updateFailureStatistic`` (GINS): back off ``100 * 2^(f+1)`` nodes."""
    b.nfailures += 1
    b.nextnode = nodes + 100 * (2 << b.nfailures) if b.nfailures <= 25 else 2**62


@dataclass
class TreeCandidate:
    """A point an in-tree LNS call proposes (the host verifies and injects it)."""

    key: str
    x: np.ndarray
    obj: float


class InTreeLns:
    """The per-solve schedule of DINS, GINS, ALNS and the integer neighbourhood search.

    The host calls :meth:`run` at its node checkpoints with the tree's node count,
    the current node's relaxation point, the root relaxation point, the incumbent
    pool (best first, internal objectives, each point already verified), the node
    of the incumbent and the global dual bound. Each switched-on heuristic runs when
    a multiple of its SCIP frequency was crossed since the last checkpoint and its
    own SCIP gates pass (waiting nodes since the incumbent, the node budget, the
    failure back-off). ``verify(x) -> internal objective or None`` is the host's
    verification on the original model; only verified, strictly improving points are
    returned, best first.
    """

    def __init__(self, model: Model, keys: Sequence[str], *, evaluator: Any = None) -> None:
        unknown = set(keys) - set(TREE_FREQ)
        if unknown:
            raise ValueError(f"unknown in-tree LNS key(s) {sorted(unknown)}")
        self.model = model
        self.keys = [k for k in TREE_KEYS if k in keys]
        self.cols = Columns.of(model)
        self.evaluator = evaluator
        self._graph: Optional[VariableGraph] = None
        self.budget = {k: _Budget() for k in self.keys}
        self.dins_state = DinsState()
        self.gins_state = GinsState()
        self.alns = Alns() if "alns" in self.keys else None
        self.int_search: Any = None
        self.int_wall = 0.0
        self.int_speed = BoundSpeed()
        #: Set by a host whose nodes are cheap (the native kernel): the integer
        #: neighbourhood search waits until the bound's speed is known. In the Python
        #: tree the next checkpoint can be a whole root batch away, so there it starts
        #: unless the bound is known to be closing.
        self.wait_for_bound = False
        self.last_nodes = -1
        self.log: list[dict] = []
        #: Seconds per node of the host tree, set by the host before each
        #: :meth:`run` (see :func:`node_equivalents`).
        self.node_wall = 0.0

    # -- helpers
    def graph(self) -> VariableGraph:
        if self._graph is None:
            self._graph = VariableGraph.of(self.model, self.evaluator)
        return self._graph

    def _ev(self) -> Any:
        if self.evaluator is None:
            from discopt._tape_nlp_evaluator import make_evaluator

            self.evaluator = make_evaluator(self.model)
        return self.evaluator

    def _grad(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._ev().evaluate_gradient(x), dtype=np.float64)

    def _crossed(self, key: str, nodes: int) -> bool:
        freq, ofs = TREE_FREQ[key]
        lo = max(self.last_nodes, ofs - 1)
        if nodes < ofs or nodes <= lo:
            return False
        # a node k in (lo, nodes] with (k - ofs) % freq == 0
        first = ofs + ((lo - ofs) // freq + 1) * freq if lo >= ofs else ofs
        return first <= nodes

    def run(
        self,
        nodes: int,
        x_lp: np.ndarray,
        x_root: np.ndarray,
        pool: Sequence[PoolSolution],
        incumbent_node: int,
        lower_bound: Optional[float],
        *,
        time_limit_per_call: float,
        verify: Any,
        solve: Any = None,
        is_running: Any = None,
    ) -> list[TreeCandidate]:
        """Run the heuristics that are due at ``nodes``; return their verified points."""
        solve = solve_neighborhood if solve is None else solve
        if self.alns is not None:
            self.alns.node_wall = self.node_wall
        due = [k for k in self.keys if self._crossed(k, nodes)]
        self.last_nodes = max(self.last_nodes, nodes)
        out: list[TreeCandidate] = []
        if not pool or self.cols.n_int == 0:
            return out
        if not (np.isfinite(x_lp).all() and np.isfinite(x_root).all()):
            return out  # every neighborhood rounds the relaxation points
        for key in due:
            if is_running is not None and not is_running():
                break
            best = pool[0] if not out else PoolSolution(out[0].x, out[0].obj, out[0].key)
            cur_pool = ([best] + list(pool)) if out else list(pool)
            fn = getattr(self, f"_run_{key}")
            cands = fn(
                nodes,
                x_lp,
                x_root,
                cur_pool,
                incumbent_node,
                lower_bound,
                time_limit_per_call,
                verify,
                solve,
            )
            for c in cands:
                if c.obj < cur_pool[0].obj - 1e-9 * max(1.0, abs(cur_pool[0].obj)):
                    out.append(c)
                    out.sort(key=lambda t: t.obj)
        return out

    def _sub(self, key, nb, inc_obj, lower_bound, max_nodes, tl, verify, solve, minimprove):
        cutoff = cutoff_value(inc_obj, lower_bound, minimprove)
        t0 = time.perf_counter()
        sub = solve(self.model, nb, cutoff=cutoff, time_limit=tl, max_nodes=int(max_nodes))
        obj = verify(sub.x) if sub.x is not None else None
        improved = obj is not None and obj < inc_obj - 1e-9 * max(1.0, abs(inc_obj))
        self.log.append(
            {
                "key": key,
                "rate": round(nb.fixing_rate, 3),
                "status": sub.status,
                "nodes": sub.nodes,
                "wall": round(time.perf_counter() - t0, 3),
                "improved": bool(improved),
            }
        )
        return sub, (obj if improved else None)

    # -- DINS (heurExecDins)
    def _run_dins(self, nodes, x_lp, x_root, pool, inc_node, lb, tl, verify, solve):
        b = self.budget["dins"]
        if nodes - inc_node < DINS_NWAITINGNODES:
            return []
        limit = dins_node_limit(b, nodes)
        if limit < DINS_MINNODES:
            return []
        nb, why = dins_neighborhood(
            self.cols,
            pool[0].x,
            x_lp,
            x_root,
            pool=[p.x for p in pool],
            pool_from_dins=[p.source == "dins" for p in pool],
            nsols_found=len(pool),
            state=self.dins_state,
        )
        b.ncalls += 1
        if nb is None:
            self.log.append({"key": "dins", "declined": why})
            return []
        sub, obj = self._sub("dins", nb, pool[0].obj, lb, limit, tl, verify, solve, DINS_MINIMPROVE)
        b.usednodes += node_equivalents(sub, self.node_wall)
        if obj is None:
            return []
        b.nbest += 1
        return [TreeCandidate("dins", sub.x, obj)]  # type: ignore[arg-type]

    # -- GINS (heurExecGins)
    def _run_gins(self, nodes, x_lp, x_root, pool, inc_node, lb, tl, verify, solve):
        b = self.budget["gins"]
        if nodes < b.nextnode or nodes - inc_node < GINS_NWAITINGNODES:
            return []
        limit = gins_node_limit(b, nodes)
        if limit < b.targetnodes:
            return []
        b.ncalls += 1
        x_inc, inc = pool[0].x, pool[0].obj
        rh: Optional[RollingHorizon] = None
        found: list[TreeCandidate] = []
        t_end = time.perf_counter() + tl
        while True:
            nb, why, rh = gins_neighborhood(
                self.graph(),
                self.cols,
                x_inc,
                x_root,
                self._grad(x_inc),
                state=self.gins_state,
                rolling=rh,
            )
            if nb is None:
                self.log.append({"key": "gins", "declined": why})
                _failure(b, nodes)
                return found
            b.nsubmips += 1
            left = t_end - time.perf_counter()
            if left <= 0.0:
                break
            sub, obj = self._sub("gins", nb, inc, lb, limit, left, verify, solve, GINS_MINIMPROVE)
            if scip_status(sub, int(limit)) == "nodelimit":
                b.targetnodes = min(int(1.05 * b.targetnodes) + 5, GINS_MAXNODES // 2)
            b.usednodes += node_equivalents(sub, self.node_wall)
            if obj is None:
                break
            b.nbest += 1
            found.append(TreeCandidate("gins", sub.x, obj))  # type: ignore[arg-type]
            x_inc, inc = sub.x, obj  # type: ignore[assignment]
            limit = gins_node_limit(b, nodes)
            if limit < b.targetnodes or not rh.run_again(self.cols.n_int):
                break
        if not found:
            _failure(b, nodes)
        return found

    # -- ALNS (heurExecAlns)
    def _run_alns(self, nodes, x_lp, x_root, pool, inc_node, lb, tl, verify, solve):
        al = self.alns
        assert al is not None
        if nodes > 0 and nodes - inc_node < ALNS_WAITINGNODES:
            return []
        if not al.may_run(nodes):
            return []
        ctx = LnsContext(
            model=self.model,
            cols=self.cols,
            pool=list(pool),
            x_lp=x_lp,
            x_root=x_root,
            lower_bound=lb,
            nodes=nodes,
            nsols_found=len(pool),
        )
        ctx.graph = self.graph()
        ctx.obj_grad = self._grad(ctx.x_inc)
        step = al.step(ctx, time_limit=tl, is_better=verify, solve=solve)
        rec = {
            "key": "alns",
            "arm": step.arm,
            "status": step.status,
            "reward": round(step.reward, 3),
            "improved": step.improved,
        }
        if step.reason:
            rec["declined"] = step.reason
        if step.sub is not None:
            rec["nodes"] = step.sub.nodes
            rec["wall"] = round(step.sub.wall, 3)
        self.log.append(rec)
        if not step.improved or step.sub is None or step.sub.x is None:
            return []
        obj = verify(step.sub.x)
        if obj is None:
            return []
        return [TreeCandidate("alns", step.sub.x, obj)]

    # -- the resumable integer neighbourhood search (discopt's own, not SCIP's)
    def _run_integer_neighborhood(self, nodes, x_lp, x_root, pool, inc_node, lb, tl, verify, solve):
        from discopt._relax.integer_neighborhood import IntegerNeighborhoodSearch
        from discopt.solver_tuning import ROLE1_DEADLINE, SOLVE_START
        from discopt.solver_tuning import current as _tuning

        b = self.budget["integer_neighborhood"]
        now = time.perf_counter()
        end = ROLE1_DEADLINE.get()
        deadline = math.inf if end is None else float(end)
        start = SOLVE_START.get()
        det = _tuning().deterministic
        # Two clocks. Under ``deterministic`` the budget is work against tree nodes. A
        # timed solve is charged in seconds against everything it has done so far, the
        # root included: the models this is for finish a handful of nodes, so a budget
        # in nodes gave the search almost nothing (1 call of 0.04 s in a 30 s solve of
        # MINLPLib gasnet, 8 nodes). The host's per-call cap does not apply, since the
        # share already bounds the total and one call may be all a slow tree offers.
        slice_s = work = math.inf
        if det:
            work = int(int_nbh_share(b) * nodes) - b.usednodes
            if work < 1:
                return []
        else:
            own = self.int_wall
            spent = (now - start if start is not None else nodes * self.node_wall) - own
            # The search's own seconds are not the tree's: they would slow its bound.
            self.int_speed.add(spent, lb)
            finishing = self.int_speed.finishing(spent, lb, pool[0].obj, deadline - now)
            if finishing or (finishing is None and self.wait_for_bound):
                return []
            slice_s = min(int_nbh_share(b) * spent - own, INT_NBH_MAX_LEFT_FRAC * (deadline - now))
            if slice_s < INT_NBH_MIN_SLICE_S:
                return []
        if self.int_search is None:
            self.int_search = IntegerNeighborhoodSearch(self.model, self._ev(), deterministic=det)
        search = self.int_search
        if search.done and not pool[0].obj < search.obj - 1e-6 * max(1.0, abs(search.obj)):
            return []
        got, used = search.run(
            pool[0].x,
            pool[0].obj,
            verify=verify,
            work=work,
            deadline=deadline,
            slice_s=slice_s,
            unit_s=slice_s,
        )
        wall = time.perf_counter() - now
        self.int_wall += wall
        b.ncalls += 1
        b.usednodes += used
        self.log.append(
            {
                "key": "integer_neighborhood",
                "nodes": used,
                "wall": round(wall, 3),
                "improved": got is not None,
            }
        )
        if got is None:
            return []
        b.nbest += 1
        return [TreeCandidate("integer_neighborhood", got[0], got[1])]
