"""Finding a Dantzig-Wolfe structure: which rows should couple the blocks.

Every detector proposes a set of coupling rows; :func:`evaluate` counts the blocks that
are left and scores the partition by its *white area* (Bergner et al. 2015): the share of
the constraint matrix covered by neither the border nor a block. Blocks with the
*integrality property* (Geoffrion 1974) come after every border that leaves
harder ones, whatever the white
area: when a block's LP already has integral vertices, convexifying it gains nothing over
the LP. On the generalized assignment problem the plain white area prefers exactly that
border (dualize the capacities, keep the assignment rows): 0.94 against 0.04 on 5 agents
and 100 jobs. Detectors:

- ``annotated`` / ``dec``: ``model.mark_coupling`` or a GCG ``.dec`` file. Used as given.
- ``set-partitioning``: rows ``sum x (=, >=, <=) 1`` with unit coefficients, the classical
  master (assignment, covering, packing).
- ``row-class``: rows grouped by constraint name or by coefficient pattern; each group,
  and each pair of groups, as the border.
- ``dense-rows``: the rows with the most nonzeros.
- ``staircase``: columns in reverse Cuthill-McKee order, cut where few rows cross; the
  crossing rows couple consecutive stages.
- ``hypergraph``: a k-way partition of the columns (rows are nets) that cuts few rows,
  by KaHyPar when it is installed, else by Fiduccia-Mattheyses bisection. KaHyPar is an
  optional external tool (GPL); nothing of it is included or required here.

A detector only proposes. Whatever rows are chosen, the reformulation is exact, so a poor
proposal costs time, never correctness.
"""

from __future__ import annotations

import heapq
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp

from discopt._work_budget import WorkBudget
from discopt.decomposition._linear import bulk_row_id
from discopt.decomposition.dantzig_wolfe.problem import RowModel, _components, read_rows

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DWStructure:
    """A proposed border: ``coupling_rows`` index ``RowModel.rows``."""

    coupling_rows: tuple[int, ...]
    num_blocks: int
    coupling_fraction: float
    score: float
    detector: str
    block_sizes: tuple[int, ...] = ()
    #: Proposed by a detector, not given by the user.
    detected: bool = False

    def summary(self) -> str:
        """One-line summary."""
        return (
            f"{self.detector}: {self.num_blocks} blocks, {len(self.coupling_rows)} coupling "
            f"rows ({self.coupling_fraction:.1%}), score {self.score:.2f}"
        )


def evaluate(rows: RowModel, coupling: Iterable[int], detector: str) -> DWStructure:
    """Count blocks and score the partition ``coupling`` induces.

    A block counts when it holds a row and at least two columns: a column with a lone
    bound row is not a subproblem.
    """
    coup = sorted(set(int(i) for i in coupling))
    is_c = np.zeros(len(rows.rows), dtype=bool)
    is_c[coup] = True
    inner = [r.cols for i, r in enumerate(rows.rows) if not is_c[i] and r.cols.size]
    inner += [cols for _, _, cols in rows.nl_terms if cols.size]
    lab = _components(rows.n, inner)
    k = int(lab.max()) + 1 if lab.size else 0
    hard = _hard_blocks(rows, is_c, lab, k)
    ncols = np.bincount(lab, minlength=k)
    nrows = np.bincount([lab[c[0]] for c in inner], minlength=k) if inner else np.zeros(k, int)
    keep = (nrows > 0) & (ncols >= 2)
    m = max(1, len(rows.rows))
    frac = len(coup) / m
    area = float(np.sum(ncols[nrows > 0] * nrows[nrows > 0])) / (m * max(1, rows.n))
    sizes = tuple(sorted(ncols[keep].tolist(), reverse=True))
    gain = float(np.mean(hard[keep])) if sizes else 0.0
    white = max(0.0, 1.0 - frac - area)
    score = gain * (0.3 + 0.7 * white) + (1.0 - gain) * 0.2 * white
    return DWStructure(tuple(coup), len(sizes), frac, score, detector, sizes)


def _hard_blocks(rows: RowModel, is_coupling: np.ndarray, lab: np.ndarray, k: int) -> np.ndarray:
    """Per block, ``False`` when its rows are recognizably an integral LP: no integers,
    or +-1 rows with an integer rhs where each column has one entry, or two of opposite
    sign (a network matrix)."""
    hard = np.zeros(k, dtype=bool)
    has_int = np.zeros(k, dtype=bool)
    np.logical_or.at(has_int, lab, rows.integer)
    entries, balance = np.zeros(rows.n), np.zeros(rows.n)
    for i, r in enumerate(rows.rows):
        if is_coupling[i] or not r.cols.size:
            continue
        if r.vals is None:  # convexifying a nonlinear block always can gain
            continue
        if np.any(np.abs(r.vals) != 1.0) or r.rhs != np.round(r.rhs):
            hard[lab[r.cols[0]]] |= r.cols.size > 1
        else:
            entries[r.cols] += 1
            balance[r.cols] += r.vals
    bad = (entries > 2) | ((entries == 2) & (balance != 0))
    np.logical_or.at(hard, lab[bad], True)
    hard &= has_int
    for _, _, cols in rows.nl_terms:
        if cols.size:
            hard[lab[cols[0]]] = True
    for i, r in enumerate(rows.rows):
        if r.vals is None and r.cols.size and not is_coupling[i]:
            hard[lab[r.cols[0]]] = True
    return hard


# ── row classes ───────────────────────────────────────────────


def _unit_rows(rows: RowModel) -> dict[str, list[int]]:
    """Set partitioning / covering / packing rows by sense (unit coefficients, rhs 1)."""
    out: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows.rows):
        if r.vals is None or r.cols.size < 2:
            continue
        s = 1.0 if r.vals[0] > 0 else -1.0
        if np.all(r.vals * s == 1.0) and r.rhs * s == 1.0 and np.all(rows.integer[r.cols]):
            sense = r.sense
            if s < 0 and sense != "==":
                sense = ">=" if sense == "<=" else "<="
            out[sense].append(i)
    return out


def _pattern(rows: RowModel, i: int) -> tuple:
    r = rows.rows[i]
    if r.vals is None:
        return ("nonlinear",)
    ints = int(np.sum(rows.integer[r.cols]))
    kind = "int" if ints == r.cols.size else ("cont" if ints == 0 else "mixed")
    vals = np.unique(np.abs(r.vals))
    coef = "unit" if vals.size == 1 and vals[0] == 1.0 else ("one" if vals.size == 1 else "many")
    signs = (bool(np.any(r.vals > 0)), bool(np.any(r.vals < 0)))
    size = "2" if r.cols.size == 2 else "n"
    return (r.sense, kind, coef, signs, size, r.rhs == 0.0)


def _groups(rows: RowModel) -> list[dict]:
    """Row groupings: by constraint name stem, and by coefficient pattern."""
    by_name: dict = defaultdict(list)
    by_pattern: dict = defaultdict(list)
    named = 0
    for i, r in enumerate(rows.rows):
        if r.source < 0:  # "eq"/"le"/"ge" of a file: the sense, already in the pattern
            name = None
        else:
            name = getattr(rows.model._constraints[r.source], "name", None)
        if name:
            named += 1
            by_name[re.sub(r"[\d_\[\](),.\-]+", "#", str(name))].append(i)
        else:
            by_name[""].append(i)
        by_pattern[_pattern(rows, i)].append(i)
    out = [by_pattern]
    if named and len(by_name) > 1:
        out.insert(0, by_name)
    return out


# ── ordering and partitioning ─────────────────────────────────


def _incidence(rows: RowModel, skip: set[int]) -> tuple[list[int], sp.csr_matrix]:
    idx = [i for i, r in enumerate(rows.rows) if r.cols.size >= 2 and i not in skip]
    r = np.repeat(np.arange(len(idx)), [rows.rows[i].cols.size for i in idx])
    c = np.concatenate([rows.rows[i].cols for i in idx]) if idx else np.zeros(0, int)
    return idx, sp.csr_matrix((np.ones(r.size), (r, c)), shape=(len(idx), rows.n))


def _staircase(rows: RowModel, stages: int) -> list[int]:
    idx, B = _incidence(rows, set())
    if not idx:
        return []
    m, n = B.shape
    G = sp.bmat([[None, B.T], [B, None]], format="csr")
    order = sp.csgraph.reverse_cuthill_mckee(G, symmetric_mode=True)
    pos = np.empty(n + m, dtype=np.int64)
    pos[order] = np.arange(n + m)
    lo = np.minimum.reduceat(pos[B.indices], B.indptr[:-1])
    hi = np.maximum.reduceat(pos[B.indices], B.indptr[:-1])
    cross = np.zeros(n + m + 1)
    np.add.at(cross, lo, 1)
    np.add.at(cross, hi, -1)
    cross = np.cumsum(cross)[:-1]  # rows spanning the gap after position p
    cuts = []
    width = (n + m) / stages
    for s in range(1, stages):
        a = int((s - 0.4) * width)
        z = max(a + 1, int((s + 0.4) * width))
        cuts.append(a + int(np.argmin(cross[a:z])))
    hit = np.zeros(m, dtype=bool)
    for p in cuts:
        hit |= (lo <= p) & (hi > p)
    return [idx[k] for k in np.flatnonzero(hit)]


def _fm_bisect(nets: list[np.ndarray], verts: np.ndarray, budget: WorkBudget) -> np.ndarray:
    """Side (bool per position in ``verts``) of a balanced bisection with few cut nets.

    Fiduccia-Mattheyses passes from a breadth-first start, balance 0.4-0.6.
    """
    n = verts.size
    loc = {int(v): t for t, v in enumerate(verts)}
    budget.charge(PIN, sum(net.size for net in nets))
    pins = [np.array([loc[int(v)] for v in net if int(v) in loc]) for net in nets]
    pins = [p for p in pins if p.size >= 2]
    of: list[list[int]] = [[] for _ in range(n)]
    for e, p in enumerate(pins):
        for v in p:
            of[v].append(e)
    side = np.ones(n, dtype=bool)
    queue: list[int] = []
    seen, taken = np.zeros(n, bool), 0
    scanned = np.zeros(len(pins), bool)
    start = 0
    while taken < n // 2:
        if not queue:
            while seen[start]:
                start += 1
            queue, seen[start] = [start], True
        nxt = []
        for v in queue:
            if taken >= n // 2:
                break
            side[v] = False
            taken += 1
            for e in of[v]:
                if scanned[e]:
                    continue
                scanned[e] = True
                for w in pins[e]:
                    if not seen[w]:
                        seen[w] = True
                        nxt.append(int(w))
        queue = nxt
    lo, hi = int(np.floor(0.4 * n)), int(np.ceil(0.6 * n))
    npins = sum(p.size for p in pins)
    for _ in range(8):
        budget.charge(PIN, npins + n)
        count = np.array([[np.sum(~side[p]), np.sum(side[p])] for p in pins]).reshape(-1, 2)

        def gain(v: int) -> int:
            s = int(side[v])
            return sum(int(count[e, s] == 1) - int(count[e, 1 - s] == 0) for e in of[v])

        g = [gain(v) for v in range(n)]
        heap = [(-g[v], v) for v in range(n)]
        heapq.heapify(heap)
        locked = np.zeros(n, bool)
        size = [int(np.sum(~side)), int(np.sum(side))]
        moves, total, best, best_at = [], 0, 0, 0
        while heap and not budget.exhausted():
            neg, v = heapq.heappop(heap)
            if locked[v] or -neg != g[v]:
                continue
            s = int(side[v])
            if size[s] - 1 < lo or size[1 - s] + 1 > hi:
                continue
            locked[v] = True
            side[v] = not side[v]
            size[s] -= 1
            size[1 - s] += 1
            total += g[v]
            moves.append(v)
            touched: set[int] = set()
            work = 1
            for e in of[v]:
                before = tuple(count[e])
                count[e, s] -= 1
                count[e, 1 - s] += 1
                if min(before) <= 2:  # only then can a pin's gain change
                    touched.update(int(w) for w in pins[e])
                    work += pins[e].size
            budget.charge(PIN, work + sum(len(of[w]) for w in touched))
            for w in touched:
                if not locked[w]:
                    ng = gain(w)
                    if ng != g[w]:
                        g[w] = ng
                        heapq.heappush(heap, (-ng, w))
            if total > best:
                best, best_at = total, len(moves)
        for v in moves[best_at:]:
            side[v] = not side[v]
        if best <= 0 or budget.exhausted():
            break
    return side


#: Direct k-way partitioning on the hyperedge cut. KaHyPar terminates the process on an
#: option it does not know, so this text is exercised by a test wherever it is installed.
_KAHYPAR_INI = """mode=direct
objective=cut
seed=1
cmaxnet=1000
vcycles=0
p-use-sparsifier=false
p-detect-communities=false
c-type=ml_style
c-s=1
c-t=160
c-rating-score=heavy_edge
c-rating-use-communities=false
c-rating-heavy_node_penalty=no_penalty
c-rating-acceptance-criterion=best_prefer_unmatched
c-fixed-vertex-acceptance-criterion=fixed_vertex_allowed
i-mode=recursive
i-bp-algorithm=worst_fit
i-bp-heuristic-prepacking=false
i-bp-early-restart=true
i-bp-late-restart=true
i-technique=multi
i-c-type=ml_style
i-c-s=1
i-c-t=150
i-c-rating-score=heavy_edge
i-c-rating-use-communities=false
i-c-rating-heavy_node_penalty=no_penalty
i-c-rating-acceptance-criterion=best_prefer_unmatched
i-c-fixed-vertex-acceptance-criterion=fixed_vertex_allowed
i-algo=pool
i-runs=20
i-r-type=twoway_fm
i-r-runs=-1
i-r-fm-stop=simple
i-r-fm-stop-i=50
r-type=kway_fm
r-runs=-1
r-fm-stop=adaptive_opt
r-fm-stop-alpha=1
r-fm-stop-i=350
"""


def _kahypar_cut(nets: list[np.ndarray], n: int, k: int) -> np.ndarray | None:
    """Part per column by KaHyPar, or ``None`` when it is not installed."""
    try:
        import kahypar
    except ImportError:
        return None
    import tempfile

    ptr = np.concatenate([[0], np.cumsum([p.size for p in nets])]).tolist()
    pins = np.concatenate(nets).tolist()
    ones_e, ones_v = [1] * len(nets), [1] * n
    h = kahypar.Hypergraph(n, len(nets), ptr, pins, k, ones_e, ones_v)
    ctx = kahypar.Context()
    with tempfile.NamedTemporaryFile("w", suffix=".ini") as fh:
        fh.write(_KAHYPAR_INI)
        fh.flush()
        ctx.loadINIconfiguration(fh.name)
    ctx.setK(k)
    ctx.setEpsilon(0.2)
    ctx.suppressOutput(True)
    kahypar.partition(h, ctx)
    return np.array([h.blockID(v) for v in range(n)])


def partition_columns(
    rows: RowModel, k: int, budget: WorkBudget, *, use_kahypar: bool | None = None
) -> list[int]:
    """Coupling rows of a ``k``-way column partition: the rows it cuts."""
    # A row over most columns is cut by any partition; leaving it out of the hypergraph
    # keeps it from steering the balance. It ends up coupling either way.
    big = {i for i, r in enumerate(rows.rows) if r.cols.size > max(10, rows.n // 2)}
    idx, B = _incidence(rows, big)
    if not idx:
        return []
    nets = [B.indices[B.indptr[e] : B.indptr[e + 1]] for e in range(len(idx))]
    part = None if use_kahypar is False else _kahypar_cut(nets, rows.n, k)
    if part is None:
        if use_kahypar:
            raise ImportError("kahypar is not installed")
        part = np.zeros(rows.n, dtype=np.int64)
        groups = [np.arange(rows.n)]
        while len(groups) < k and not budget.exhausted():
            groups.sort(key=lambda g: g.size)
            g = groups.pop()
            if g.size < 4:
                groups.append(g)
                break
            inside = np.zeros(rows.n, bool)
            inside[g] = True
            side = _fm_bisect([p for p in nets if inside[p].sum() >= 2], g, budget)
            groups += [g[~side], g[side]]
        for t, g in enumerate(groups):
            part[g] = t
    cut = [i for i in range(len(rows.rows)) if np.unique(part[rows.rows[i].cols]).size > 1]
    return cut


#: One row looked at while scoring a structure.
ROW = "row"
#: One matrix entry touched by a partitioning pass.
PIN = "pin"
#: What one detection may spend (#912: a count, not a clock).
#: Measured on MIPLIB where a detection takes over a second: 4.5-18 us per row (41
#: instances), 0.35-1.04 us per entry (12 instances); about 10 s of each kind.
DETECT_WORK = {ROW: 1_500_000, PIN: 15_000_000}


# ── driver ────────────────────────────────────────────────────


def detect_dw_structures(
    model_or_rows,
    *,
    max_candidates: int = 10,
    partitioning: bool = True,
    effort: float = 1.0,
    deadline: float | None = None,
) -> list[DWStructure]:
    """Structures with at least two blocks, best first.

    ``partitioning=False`` skips the ordering and hypergraph detectors, whose cost grows
    with the model; they otherwise run only when the row-class detectors found nothing
    whose border is at most a fifth of the rows.

    The search stops on a count of operations, so the result does not depend on the
    machine's speed; ``effort`` scales that count. ``deadline`` (``time.monotonic()``) is
    the caller's own time limit.
    """
    rows = model_or_rows if isinstance(model_or_rows, RowModel) else read_rows(model_or_rows)
    budget = WorkBudget(
        {k: max(1, int(effort * v)) for k, v in DETECT_WORK.items()},
        deadline=deadline,
        clock=time.monotonic,
    )
    found: dict[tuple[int, ...], DWStructure] = {}
    nonlinear = {i for i, r in enumerate(rows.rows) if not r.linear}

    def propose(coup: Sequence[int], name: str) -> None:
        key = tuple(sorted(set(int(i) for i in coup)))
        if not key or key in found or len(key) == len(rows.rows) or nonlinear.intersection(key):
            return
        budget.charge(ROW, len(rows.rows))
        s = evaluate(rows, key, name)
        if s.num_blocks >= 2:
            found[key] = s

    base = evaluate(rows, (), "independent")
    if base.num_blocks >= 2:
        return [base]
    unit = _unit_rows(rows)
    for sense in ("==", ">=", "<="):
        propose(unit.get(sense, []), "set-partitioning")
    propose([i for v in unit.values() for i in v], "set-partitioning")
    for groups in _groups(rows):
        keys = sorted(groups, key=lambda q: len(groups[q]))[:24]
        for q in keys:
            propose(groups[q], "row-class")
        for p, q in combinations(keys, 2):
            if budget.exhausted():
                break
            propose(groups[p] + groups[q], "row-class")
    sizes = np.array([r.cols.size for r in rows.rows])
    for t in sorted(set(sizes.tolist()), reverse=True)[:8]:
        propose(np.flatnonzero(sizes >= t).tolist(), "dense-rows")
    cheap = [s for s in found.values() if s.coupling_fraction <= 0.2]
    if partitioning and not cheap and rows.n >= 4:
        for stages in (2, 4, 8):
            propose(_staircase(rows, stages), "staircase")
        for k in (2, 4, 8, 16):
            if k > rows.n // 4 or budget.exhausted():
                break
            propose(partition_columns(rows, k, budget), "hypergraph")
    # The set-partitioning border is the one branch-and-price is built for; it breaks a
    # near tie.
    out = sorted(
        found.values(),
        key=lambda s: (-(s.score + 0.05 * (s.detector == "set-partitioning")), s.coupling_rows),
    )
    return out[:max_candidates]


def rows_of_constraints(rows: RowModel, constraints: Iterable[int]) -> tuple[int, ...]:
    """Row indices of the given constraints: ``model._constraints`` indices, and
    :func:`~discopt.decomposition._linear.bulk_row_id` numbers for bulk rows."""
    want = set(int(i) for i in constraints)
    out, bulk = [], 0
    for i, r in enumerate(rows.rows):
        key = r.source
        if key < 0:  # numbered per block there, per row here
            key = bulk_row_id(bulk)
            bulk += 1
        if key in want:
            out.append(i)
    return tuple(out)


def resolve_coupling(
    rows: RowModel, *, structure=None, dec_file: str | None = None, deadline: float | None = None
) -> DWStructure:
    """The coupling rows to use: ``dec_file``, else ``structure``, else annotations, else
    the best detected one. ``NotImplementedError`` when there is none."""
    from discopt.decomposition.structure import _annotated_coupling, detect_decomposition

    model = rows.model
    if dec_file is not None:
        structure = detect_decomposition(model, dec_file=dec_file)
        return evaluate(rows, rows_of_constraints(rows, structure.coupling_constraints), "dec")
    if isinstance(structure, DWStructure):
        return structure
    if structure is not None:
        return evaluate(
            rows, rows_of_constraints(rows, structure.coupling_constraints), structure.source
        )
    marked = _annotated_coupling(model)
    if marked:
        return evaluate(rows, rows_of_constraints(rows, marked), "annotated")
    found = detect_dw_structures(rows, deadline=deadline)
    if not found:
        raise NotImplementedError(
            "Dantzig-Wolfe found no coupling rows whose removal leaves two or more blocks. "
            "Mark them with model.mark_coupling(...), pass a .dec file, or use Model.solve()."
        )
    logger.info("Dantzig-Wolfe structure: %s", found[0].summary())
    return replace(found[0], detected=True)


__all__ = [
    "DWStructure",
    "detect_dw_structures",
    "evaluate",
    "partition_columns",
    "resolve_coupling",
    "rows_of_constraints",
]
