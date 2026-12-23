"""Interchangeable blocks of an assignment model, and their breaking.

Assigning items to clusters that are all alike (``sum_k x_ik = 1``, every cluster with the
same rows and costs) gives each solution one copy per relabelling of the clusters, and a
tree search proves all of them. The MILP engine detects this for a pure MILP, but it turns
symmetry off for a search with callbacks, which the LP/NLP outer-approximation master
always is (:func:`discopt.solvers.oa.solve_lp_nlp_bb`), and it does not see the nonlinear
part. This pass works on the model's own rows, before the master is built.

**What is claimed.** The model is ``min f(x)`` over rows ``g_i(x) (<=,>=,==) 0``, a box and
integrality. Each ``f``/``g_i`` that expands to a polynomial is held exactly (rational
coefficients of its evaluator source); the columns of any other row are *pinned*. A column
permutation is an **automorphism** when it moves no pinned column, maps each column to one
with the same box and integrality, fixes ``f`` and maps the multiset of polynomial rows onto
itself. Then it maps feasible points to feasible points of equal objective (a row that is
not expanded reads only pinned columns). Colour refinement only *proposes* permutations;
every one used is checked against that definition (:func:`_is_automorphism`).

**Breaking.** Take a packing row: at most one of its binaries is 1. Let ``s_0..s_{k-1}`` be
binaries of it such that for each ``b >= 1`` a verified automorphism ``p_b`` swaps ``s_0``
and ``s_b`` and leaves the other ``s`` alone. Take further packing rows ``r_1, r_2, ...``
with entries ``t_0..t_{k-1}`` on which every ``p_b`` acts in the same way, and let
``r_0`` be the first row. The ``p_b`` generate a group that realises every permutation of
``0..k-1`` on all these rows at once. Given a feasible point, order the labels by the first
row in which their entry is 1 (labels with none last). A row has at most one 1, so at most
``i`` labels appear before row ``i``, and a label that is 1 in row ``i`` gets a new number
``<= i``. So some image of the point has ``r_i[c] = 0`` for all ``c > i``, and those entries
can be fixed at 0 (the partitioning orbitope's upper triangle, :cite:`kaibel2008packing`):
the optimal value, and whether the model is feasible, do not change.
A second group is used only if its automorphisms move no column that an earlier one moves.

**Dominated bounds.** A symmetry can be hidden by bounds that do not matter: netmod_kar1
declares some of its edge columns free and their siblings ``>= 0``, though nothing gains from
an edge column below 0. For a continuous column that occurs only linearly, if raising it
never worsens the objective and every row that limits it from above holds, for every value of
the other columns in the box, up to a level ``L``, then any feasible point with
``x_j < L`` can be raised to ``L``. So ``x_j >= L`` keeps the optimal value
(:func:`_dominated_bounds`, both directions). An equality that defines a free column used
nowhere else but linearly in the objective is substituted out first. The tightened box is
used only if a symmetry is found with it.

The result removes feasible points by design, whole copies of others. A point from outside
the reduced box is still a point of the model, and its value a valid cutoff.
"""

from __future__ import annotations

import collections
import math
import os
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional, Sequence

import numpy as np

from discopt._work_budget import WorkBudget

#: Probe counters (CLAUDE.md section 6).
BLOCK_SYMMETRY_STATS: "collections.Counter[str]" = collections.Counter()

#: Bounds at or beyond this are infinite.
_INF = 1e19
#: Largest model the pass looks at (columns plus monomials over all rows).
_MAX_SIZE = 200_000
#: Work kind: one term of a row or of the objective read by colour refinement.
TERM = "term"
#: Terms the search for automorphisms may read, 2 to 3 s. The most any of 29 MINLPLib models
#: with packing rows took is 370,020 (``netmod_dol1``, 0.9 s).
_MAX_TERMS = 1_000_000

_Terms = dict[tuple[int, ...], Fraction]


def block_symmetry_enabled() -> bool:
    """``DISCOPT_OA_BLOCK_SYMMETRY``: whether the LP/NLP outer-approximation route breaks
    verified block symmetry. Graduated (default ON, 2026-12-23): cert-clean on the section 5
    panel, and ``netmod_kar1``/``netmod_kar2`` certify within 30 s, which they missed
    (``docs/dev/performance-plan.md`` section 217). ``=0`` opts out. Garbage is refused."""
    raw = os.environ.get("DISCOPT_OA_BLOCK_SYMMETRY", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw not in ("", "1", "true", "yes", "on"):
        raise ValueError(
            f"DISCOPT_OA_BLOCK_SYMMETRY={raw!r} is not recognized (expected "
            "1/true/yes/on or 0/false/no/off)"
        )
    return True


@dataclass
class PolyModel:
    """A minimization model with its polynomial rows, ``terms sense 0``."""

    n: int
    objective: Optional[_Terms]  # to minimize; ``None``: not polynomial, columns pinned
    rows: list[tuple[str, _Terms]]
    lb: np.ndarray
    ub: np.ndarray
    integer: np.ndarray
    pinned: np.ndarray


@dataclass
class BlockSymmetry:
    """The reduced box, and what it rests on."""

    lb: np.ndarray
    ub: np.ndarray
    #: Per group: the packing rows' entries, ``rows[i][c]`` being block ``c``'s in row ``i``.
    groups: list[list[list[int]]] = field(default_factory=list)
    #: The verified automorphisms used, as column maps.
    automorphisms: list[list[int]] = field(default_factory=list)
    n_fixed: int = 0
    n_dominated: int = 0


class _OutOfBudget(Exception):
    pass


def _array_row_sources(evaluator: Any) -> Optional[tuple[Any, Any, bool, list]]:
    """:func:`~discopt.solvers.convex_node_bound._row_sources` for a model with a body
    whose shape the modeling layer does not record (``dm.sum(x, axis=1)``, ``W @ x``)."""
    from discopt._relax.scalarize import static_shape
    from discopt.modeling.core import IndexExpression, builder_row_of

    model = getattr(evaluator, "_model", None)
    constraints = getattr(evaluator, "_source_constraints", None)
    negate = getattr(evaluator, "_negate", None)
    if model is None or constraints is None or negate is None or model._objective is None:
        return None
    if getattr(evaluator, "_holes", None):
        return None
    rows: list = []
    for c in constraints:
        shape = static_shape(c.body)
        if shape is None:
            return None
        if builder_row_of(c) is not None:
            rows.extend([None] * int(np.prod(shape)))
        elif shape == ():
            rows.append(c.body)
        else:  # the evaluator's rows, in C order
            rows.extend(IndexExpression(c.body, idx) for idx in np.ndindex(*shape))
    if len(rows) != int(evaluator.n_constraints):
        return None
    return model, model._objective_expression(), bool(negate), rows


def poly_model(
    evaluator: Any, lb: np.ndarray, ub: np.ndarray, integer: Sequence[int], senses: Sequence[str]
) -> Optional[PolyModel]:
    """The model behind ``evaluator``, or ``None`` when its rows have no readable source."""
    from discopt._relax.tangent_rounding import (
        _base_evaluator,
        _Monomials,
        _row_errors,
        _RunningError,
    )

    base = _base_evaluator(evaluator)
    state = _row_errors(base)
    n = int(np.size(lb))
    if len(senses) != int(base.n_constraints):
        return None
    sources = state.sources or _array_row_sources(base)
    if sources is None:
        return None
    model, objective_expr, negate, row_exprs = sources
    pinned = np.zeros(n, dtype=bool)
    array_nodes = [_MAX_SIZE]

    def terms_of(row: Optional[int]) -> Optional[_Terms]:
        run = state.running(row)
        expr = objective_expr if row is None else row_exprs[row]
        if run is None and expr is not None:  # an array form, or not a sum of terms
            run = _RunningError.compile(expr, model, array_nodes)
        return None if run is None else _Monomials.expand(run)

    rows = []
    unread = []
    size = n
    for i, sense in enumerate(senses):
        terms = terms_of(i)
        if terms is None or sense not in ("<=", ">=", "=="):
            unread.append(i)
            continue
        size += len(terms)
        if size > _MAX_SIZE:
            return None
        rows.append((sense, terms))
    if unread:
        struct_rows, struct_cols = base.jacobian_structure()
        pinned[np.asarray(struct_cols)[np.isin(struct_rows, unread)]] = True
    objective = terms_of(None)
    if objective is None:
        # The evaluator has no structure for the gradient alone, so nothing may move.
        return None
    if negate:
        objective = {key: -c for key, c in objective.items()}
    is_int = np.zeros(n, dtype=bool)
    is_int[np.asarray(list(integer), dtype=np.intp)] = True
    return PolyModel(
        n=n,
        objective=objective,
        rows=rows,
        lb=np.array(lb, dtype=np.float64).ravel(),
        ub=np.array(ub, dtype=np.float64).ravel(),
        integer=is_int,
        pinned=pinned,
    )


def _is_automorphism(m: PolyModel, p: Sequence[int]) -> bool:
    """Whether the column map ``p`` is an automorphism (module docstring), exactly."""
    if sorted(p) != list(range(m.n)) or m.objective is None:
        return False
    moved = [j for j in range(m.n) if p[j] != j]
    if any(
        m.pinned[j]
        or m.lb[j] != m.lb[p[j]]
        or m.ub[j] != m.ub[p[j]]
        or m.integer[j] != m.integer[p[j]]
        for j in moved
    ):
        return False

    def image(terms: _Terms) -> frozenset:
        return frozenset((tuple(sorted(p[j] for j in key)), c) for key, c in terms.items())

    if image(m.objective) != frozenset(m.objective.items()):
        return False
    touched = set(moved)
    rows = [r for r in m.rows if any(j in touched for key in r[1] for j in key)]
    # ``p`` permutes the moved columns, so it maps a row that touches none to itself and
    # one that touches some to another that does.
    return collections.Counter((s, image(t)) for s, t in rows) == collections.Counter(
        (s, frozenset(t.items())) for s, t in rows
    )


class _Refiner:
    """Colour refinement of the columns and rows of a :class:`PolyModel`.

    A colour is the index of its signature in one shared table, so equal colours mean equal
    signatures, across calls too.
    """

    def __init__(self, m: PolyModel, budget: WorkBudget):
        self._m = m
        self._budget = budget
        self._ids: dict[Any, int] = {}
        assert m.objective is not None
        self._rows = [("min", m.objective), *m.rows]
        self._occurs: list[list[tuple[int, int, tuple[int, ...]]]] = [[] for _ in range(m.n)]
        for i, (_, terms) in enumerate(self._rows):
            for key, c in terms.items():
                cid = self._id(c)
                for f in range(len(key)):
                    self._occurs[key[f]].append((i, cid, key[:f] + key[f + 1 :]))
        #: Terms one sweep of :meth:`refine` reads.
        self._sweep = m.n + sum(len(o) for o in self._occurs)
        self.base = self.refine(
            [
                self._id(("pin", j) if m.pinned[j] else (m.lb[j], m.ub[j], bool(m.integer[j])))
                for j in range(m.n)
            ]
        )

    def _id(self, signature: Any) -> int:
        return self._ids.setdefault(signature, len(self._ids))

    def refine(self, col: list[int]) -> list[int]:
        cells = len(set(col))
        while True:
            if self._budget.exhausted():
                raise _OutOfBudget
            self._budget.charge(TERM, self._sweep)
            row = [
                self._id(
                    (
                        sense,
                        tuple(
                            sorted(
                                (self._id(c), tuple(sorted(col[j] for j in key)))
                                for key, c in terms.items()
                            )
                        ),
                    )
                )
                for sense, terms in self._rows
            ]
            col = [
                self._id(
                    (
                        col[j],
                        tuple(
                            sorted(
                                (cid, row[i], tuple(sorted(col[q] for q in rest)))
                                for i, cid, rest in self._occurs[j]
                            )
                        ),
                    )
                )
                for j in range(self._m.n)
            ]
            now = len(set(col))
            if now == cells:
                return col
            cells = now

    def swap(self, a: int, b: int) -> Optional[list[int]]:
        """A verified automorphism that swaps ``a`` and ``b``, if refinement proposes one."""
        if self.base[a] != self.base[b]:
            return None
        one, two = self._id("first"), self._id("second")
        here, there = list(self.base), list(self.base)
        here[a], here[b] = one, two
        there[a], there[b] = two, one
        here, there = self.refine(here), self.refine(there)
        cells: dict[int, tuple[list[int], list[int]]] = {}
        for j in range(self._m.n):
            cells.setdefault(here[j], ([], []))[0].append(j)
            cells.setdefault(there[j], ([], []))[1].append(j)
        p = list(range(self._m.n))
        for src, dst in cells.values():
            if len(src) != len(dst):
                return None
            # A cell the refinement did not split: move as little as possible.
            stay = set(src) & set(dst)
            for j, q in zip(
                [j for j in src if j not in stay], [q for q in dst if q not in stay], strict=True
            ):
                p[j] = q
        BLOCK_SYMMETRY_STATS["proposed"] += 1
        if p[a] != b or p[b] != a or not _is_automorphism(self._m, p):
            return None
        BLOCK_SYMMETRY_STATS["verified"] += 1
        return p


def _packing_rows(m: PolyModel) -> list[list[int]]:
    """Per row that lets at most one of its binaries be 1: those binaries."""
    binary = m.integer & (m.lb == 0.0) & (m.ub == 1.0) & ~m.pinned
    out = []
    for sense, terms in m.rows:
        const = terms.get((), Fraction(0))
        cols = [key for key in terms if key]
        if len(cols) < 2 or const == 0:
            continue
        c = terms[cols[0]]
        if not all(len(key) == 1 and binary[key[0]] and terms[key] == c for key in cols):
            continue
        # ``c * sum x + const (sense) 0`` with ``-const/c == 1``.
        if -const != c or not (sense == "==" or sense == ("<=" if c > 0 else ">=")):
            continue
        out.append(sorted(key[0] for key in cols))
    return out


def _find_groups(m: PolyModel, budget: WorkBudget) -> tuple[list[list[list[int]]], list[list[int]]]:
    """Groups of interchangeable blocks (:attr:`BlockSymmetry.groups`) and the
    automorphisms that show it."""
    packing = _packing_rows(m)
    if not packing:
        return [], []
    BLOCK_SYMMETRY_STATS["with_packing_rows"] += 1
    groups: list[list[list[int]]] = []
    used: list[list[int]] = []
    try:
        refiner = _Refiner(m, budget)
    except _OutOfBudget:
        BLOCK_SYMMETRY_STATS["out_of_budget"] += 1
        return groups, used
    weight = [len(o) for o in refiner._occurs]
    # The fixings bind most on the items that take part in most rows.
    packing.sort(key=lambda r: -max(weight[j] for j in r))
    seen: set[int] = set()
    taken: set[int] = set()
    try:
        for first in packing:
            if any(j in seen for j in first):
                continue
            seen.update(first)
            by_colour = collections.defaultdict(list)
            for j in first:
                by_colour[refiner.base[j]].append(j)
            seeds = max(by_colour.values(), key=len)
            swaps: list[list[int]] = []
            entries = [seeds[0]]
            for b in seeds[1:]:
                p = refiner.swap(seeds[0], b)
                if (
                    p is not None
                    and all(p[s] == s for s in entries[1:])
                    and all(q[b] == b for q in swaps)
                    and not any(p[j] != j and j in taken for j in range(m.n))
                ):
                    swaps.append(p)
                    entries.append(b)
            if not swaps:
                continue
            k = len(entries)
            rows = [entries]
            for other in packing:
                if len(rows) >= k - 1:
                    break
                if other is first or set(other) & {j for r in rows for j in r}:
                    continue
                aligned = _aligned(other, swaps)
                if aligned is not None:
                    rows.append(aligned)
            groups.append(rows)
            used.extend(swaps)
            for p in swaps:
                moved = {j for j in range(m.n) if p[j] != j}
                taken |= moved
                seen |= moved
    except _OutOfBudget:
        # Every group already in the list is complete.
        BLOCK_SYMMETRY_STATS["out_of_budget"] += 1
    return groups, used


def _aligned(row: list[int], swaps: list[list[int]]) -> Optional[list[int]]:
    """Entries ``t_0..`` of ``row`` on which ``swaps[b-1]`` acts as the exchange of ``t_0``
    and ``t_b`` and nothing else, or ``None``."""
    members = set(row)
    for t0 in row:
        entries = [t0] + [p[t0] for p in swaps]
        if len(set(entries)) != len(entries) or not members.issuperset(entries):
            continue
        if all(
            p[entries[b]] == t0 and all(p[t] == t for c, t in enumerate(entries) if c not in (0, b))
            for b, p in enumerate(swaps, start=1)
        ):
            return entries
    return None


def _dominated_bounds(m: PolyModel) -> tuple[np.ndarray, np.ndarray, int]:
    """``(lb, ub)`` after the dominated-bound argument of the module docstring, and the
    number of bounds it moved."""
    assert m.objective is not None
    lb, ub = m.lb.copy(), m.ub.copy()
    where: list[list[int]] = [[] for _ in range(m.n)]
    nonlinear = m.pinned.copy()
    for i, (_, terms) in enumerate(m.rows):
        for key in terms:
            for j in set(key):
                where[j].append(i)
                nonlinear[j] |= len(key) > 1
    for key in m.objective:
        if len(key) > 1:
            nonlinear[list(key)] = True
    cost = {key[0]: c for key, c in m.objective.items() if len(key) == 1}
    # Substitute out free columns defined by one equality and used in the objective only.
    defines: dict[int, int] = {}
    for y in cost:
        if (
            not nonlinear[y]
            and not m.integer[y]
            and lb[y] <= -_INF
            and ub[y] >= _INF
            and len(where[y]) == 1
            and m.rows[where[y][0]][0] == "=="
        ):
            defines.setdefault(where[y][0], y)
    total = dict(cost)
    for i, y in defines.items():
        terms = m.rows[i][1]
        for key, a in terms.items():
            if len(key) == 1 and key[0] != y:
                total[key[0]] = total.get(key[0], Fraction(0)) - cost[y] * a / terms[(y,)]
    substituted = set(defines.values())

    def level(j: int, up: int) -> Optional[Fraction]:
        """How far ``up * x_j`` may be raised with no row failing; ``None``: no finite level."""
        best: Optional[Fraction] = None
        for i in where[j]:
            if i in defines:
                continue
            sense, terms = m.rows[i]
            if sense == "==":
                return None
            s = 1 if sense == "<=" else -1  # the row as ``s * terms <= 0``
            a = s * up * terms[(j,)]
            if a < 0:
                continue
            worst = Fraction(0)
            for key, c in terms.items():
                if key == (j,):
                    continue
                if not key:
                    worst += s * c
                    continue
                if len(key) > 1:
                    return None
                end = ub[key[0]] if s * c > 0 else lb[key[0]]
                if not abs(end) < _INF:
                    return None
                worst += s * c * Fraction(float(end))
            room = -worst / a
            best = room if best is None else min(best, room)
        return best

    moved = 0
    for j in range(m.n):
        if m.integer[j] or nonlinear[j] or j in substituted or not where[j]:
            continue
        slope = total.get(j, Fraction(0))
        for up in (1, -1):
            if up * slope > 0:  # going that way costs
                continue
            room = level(j, up)
            if room is None:
                continue
            to = float(room)
            if Fraction(to) > room:
                to = math.nextafter(to, -math.inf)
            # A level outside the box says nothing: the far bound still holds.
            if up == 1 and lb[j] < to <= ub[j]:
                lb[j] = to
                moved += 1
            elif up == -1 and lb[j] <= -to < ub[j]:
                ub[j] = -to
                moved += 1
    # ``-0.0`` and ``0.0`` are one bound.
    return lb + 0.0, ub + 0.0, moved


def break_block_symmetry(m: PolyModel, deadline: Optional[float] = None) -> Optional[BlockSymmetry]:
    """The box of ``m`` with its block symmetries broken, or ``None``: nothing found.

    The search stops on a count of terms read, so what it finds does not depend on the speed
    of the machine (#912). ``deadline`` (``time.perf_counter``) is the caller's own limit.
    """
    if m.objective is None:
        return None
    BLOCK_SYMMETRY_STATS["calls"] += 1
    if not _packing_rows(m):
        return None
    lb, ub, moved = _dominated_bounds(m)
    tight = PolyModel(m.n, m.objective, m.rows, lb, ub, m.integer, m.pinned)
    groups, used = _find_groups(tight, WorkBudget({TERM: _MAX_TERMS}, deadline=deadline))
    if not groups:
        return None
    out = BlockSymmetry(lb=lb, ub=ub.copy(), groups=groups, automorphisms=used, n_dominated=moved)
    for rows in groups:
        for i, entries in enumerate(rows):
            for j in entries[i + 1 :]:
                out.ub[j] = 0.0
                out.n_fixed += 1
    BLOCK_SYMMETRY_STATS["applied"] += 1
    BLOCK_SYMMETRY_STATS["fixed"] += out.n_fixed
    return out
