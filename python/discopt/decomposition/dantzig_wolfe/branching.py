"""From a master solution back to the original variables, and what to branch on.

:func:`recover` maps ``lambda`` to a point of the original model and says whether it is
integral. For a class of ``K`` identical blocks the columns are grouped by the values of
their integer components; when every group carries an integral total weight, the group
means are ``K`` points of the (convex given its integers) block and can be handed to the
members. That is the same question Vanderbeck (2011) answers by lexicographic order.

:func:`candidates` lists branching decisions, strongest structure first:

1. a fractional integer column that stayed in the master: its bounds;
2. a fractional integer variable of a block that is not aggregated: the block's bounds,
   enforced in pricing (no master row); for a nonlinear block whose point is integral and
   infeasible, a continuous variable (spatial branching);
3. the total ``sum_k x_kj`` over identical blocks of a variable with a cost, such as the
   number of blocks used: a master row on original variables (robust);
4. Ryan & Foster (1981): two partitioning rows covered by the same column, or not;
5. the total of a variable without a cost, which moves the bound least;
6. Vanderbeck (2011): the number of columns that satisfy a set of component bounds. One
   such set with a fractional count always exists when 1-5 found nothing, so the tree is
   finite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from discopt.decomposition.dantzig_wolfe.columns import (
    Column,
    ComponentBounds,
    FeatureRow,
    LinearRow,
)
from discopt.decomposition.dantzig_wolfe.problem import INF, Reformulation

INT_TOL = 1e-6
WEIGHT_TOL = 1e-6


@dataclass
class ClassPoint:
    """What the master solution says about one block class."""

    mean: np.ndarray
    #: ``(weight, mean point, columns)`` per distinct integer part.
    groups: list[tuple[float, np.ndarray, list[tuple[float, Column]]]]
    #: ``K`` block points, when integral.
    members: list[np.ndarray] | None


@dataclass
class Recovered:
    """A master solution in the original variables."""

    x: np.ndarray
    static: np.ndarray
    classes: list[ClassPoint]
    integral: bool


def recover(
    ref: Reformulation, columns: list[Column], lam: np.ndarray, static: np.ndarray
) -> Recovered:
    """See the module docstring."""
    x = np.zeros(ref.rows.n)
    x[ref.static_cols] = static
    s_int = ref.rows.integer[ref.static_cols]
    integral = bool(np.all(np.abs(static[s_int] - np.round(static[s_int])) <= INT_TOL))
    if integral:
        x[ref.static_cols[s_int]] = np.round(static[s_int])
    by_cls: list[list[tuple[float, Column]]] = [[] for _ in ref.classes]
    for w, p in zip(lam.tolist(), columns):
        if w > 1e-9:
            by_cls[p.cls].append((w, p))
    points = []
    for g, cls in enumerate(ref.classes):
        blk, K = cls.block, cls.multiplicity
        pts = [(w, p) for w, p in by_cls[g] if not p.ray]
        total = sum(w for w, _ in pts) or 1.0
        shift = sum((w * p.x for w, p in by_cls[g] if p.ray), np.zeros(blk.n))
        # Weights sum to K up to the LP tolerance; normalizing keeps the mean in the hull.
        mean = sum((w / total * p.x for w, p in pts), np.zeros(blk.n)) + shift / K
        buckets: dict[bytes, list[tuple[float, Column]]] = {}
        for w, p in pts:
            buckets.setdefault(p.x[blk.integer].tobytes(), []).append((w, p))
        groups: list[Any] = []
        for items in buckets.values():
            tw = sum(w for w, _ in items)
            groups.append((tw * K / total, sum(w / tw * p.x for w, p in items), items))
        members: list[Any] | None = None
        if K == 1:
            frac = np.abs(mean - np.round(mean))[blk.integer]
            if pts and (frac.size == 0 or frac.max() <= INT_TOL):
                members = [np.where(blk.integer, np.round(mean), mean)]
        elif pts and all(abs(w - round(w)) <= WEIGHT_TOL for w, _, _ in groups):
            members = [m for w, m, _ in groups for _ in range(int(round(w)))]
            if len(members) != K:
                members = None
        integral &= members is not None
        for k, cols in enumerate(cls.members):
            x[cols] = mean if members is None else members[k]
        points.append(ClassPoint(mean, groups, members))
    return Recovered(x, np.asarray(static), points, integral)


@dataclass
class Restriction:
    """What one child adds to its parent."""

    box: tuple[int, int, float, float] | None = None  # class, local column, lb, ub
    static: tuple[int, float, float] | None = None
    pair: tuple[int, int, bool] | None = None
    row: LinearRow | FeatureRow | None = None
    text: str = ""


@dataclass
class Candidate:
    """A two-way branch. ``key`` identifies it for pseudocosts; ``frac`` is the distance
    of the fractional quantity above its floor."""

    kind: str
    key: tuple
    frac: float
    down: Restriction
    up: Restriction
    priority: float = 0.0
    data: Any = field(default=None, repr=False)


def _split(v: float) -> tuple[float, float]:
    lo = math.floor(v + INT_TOL)
    return lo, lo + 1.0


def partition_rows(ref: Reformulation) -> list[int]:
    """Coupling rows ``sum x == 1`` over integer block columns with unit coefficients."""
    out = []
    stat = ref.A_static.tocsr()
    ok_col = ref.rows.integer & (ref.rows.lb >= 0)
    for i, s in enumerate(ref.sense):
        lo, hi = ref.A.indptr[i], ref.A.indptr[i + 1]
        if (
            s == "=="
            and ref.b[i] == 1.0
            and hi > lo
            and np.all(ref.A.data[lo:hi] == 1.0)
            and stat.indptr[i] == stat.indptr[i + 1]
            and np.all(ok_col[ref.A.indices[lo:hi]])
        ):
            out.append(i)
    return out


def _original(ref: Reformulation, rec: Recovered) -> list[Candidate]:
    """Variables of blocks that are not aggregated, and totals the objective depends on."""
    return _bounds(ref, rec, lambda blk, one: np.ones(blk.n, dtype=bool) if one else blk.c != 0.0)


def _totals(ref: Reformulation, rec: Recovered) -> list[Candidate]:
    """Totals of cost-free variables: which kind of block serves an item, for instance."""
    return _bounds(ref, rec, lambda blk, one: np.zeros(blk.n, bool) if one else blk.c == 0.0)


def _bounds(ref: Reformulation, rec: Recovered, which) -> list[Candidate]:
    out = []
    for g, (cls, pt) in enumerate(zip(ref.classes, rec.classes)):
        blk = cls.block
        use = np.flatnonzero(blk.integer & which(blk, cls.multiplicity == 1)).tolist()
        if cls.multiplicity == 1:
            for j in use:
                v = float(pt.mean[j])
                if abs(v - round(v)) <= INT_TOL:
                    continue
                lo, hi = _split(v)
                out.append(
                    Candidate(
                        "original",
                        ("x", g, j),
                        v - lo,
                        Restriction(box=(g, j, -INF, lo), text=f"x{blk.cols[j]}<={lo:g}"),
                        Restriction(box=(g, j, hi, INF), text=f"x{blk.cols[j]}>={hi:g}"),
                    )
                )
        else:
            for j in use:
                v = float(pt.mean[j]) * cls.multiplicity
                if abs(v - round(v)) <= INT_TOL:
                    continue
                lo, hi = _split(v)
                e = np.zeros(blk.n)
                e[j] = 1.0
                zero = np.zeros(ref.static_cols.size)
                out.append(
                    Candidate(
                        "aggregate",
                        ("sum", g, j),
                        v - lo,
                        Restriction(
                            row=LinearRow({g: e}, zero, "<=", lo), text=f"S{g},{j}<={lo:g}"
                        ),
                        Restriction(
                            row=LinearRow({g: e}, zero, ">=", hi), text=f"S{g},{j}>={hi:g}"
                        ),
                    )
                )
    return out


def _static(ref: Reformulation, rec: Recovered) -> list[Candidate]:
    out = []
    for j in np.flatnonzero(ref.rows.integer[ref.static_cols]).tolist():
        v = float(rec.static[j])
        if abs(v - round(v)) <= INT_TOL:
            continue
        lo, hi = _split(v)
        out.append(
            Candidate(
                "static",
                ("s", j),
                v - lo,
                Restriction(static=(j, -INF, lo), text=f"s{j}<={lo:g}"),
                Restriction(static=(j, hi, INF), text=f"s{j}>={hi:g}"),
            )
        )
    return out


def _ryan_foster(rec: Recovered, rows: list[int]) -> list[Candidate]:
    if len(rows) < 2:
        return []
    ws, covers = [], []
    for pt in rec.classes:
        for _, _, items in pt.groups:
            for w, p in items:
                ws.append(w)
                covers.append(np.round(p.a[rows]) == 1.0)
    if not ws:
        return []
    C = np.array(covers, dtype=np.float64)
    T = C.T @ (np.array(ws)[:, None] * C)
    out = []
    for a, b in zip(*np.triu_indices(len(rows), 1)):
        v = float(T[a, b])
        if INT_TOL < v < 1.0 - INT_TOL:
            i, j = rows[a], rows[b]
            out.append(
                Candidate(
                    "ryan_foster",
                    ("rf", i, j),
                    v,
                    Restriction(pair=(i, j, False), text=f"apart({i},{j})"),
                    Restriction(pair=(i, j, True), text=f"together({i},{j})"),
                )
            )
    return out


def _vanderbeck(ref: Reformulation, rec: Recovered, limit: int = 20) -> list[Candidate]:
    out: list[Candidate] = []
    for g, (cls, pt) in enumerate(zip(ref.classes, rec.classes)):
        if pt.members is not None:
            continue
        blk = cls.block
        ints = np.flatnonzero(blk.integer)
        # Breadth first over component-bound sets, so the shortest ones come out first.
        queue: list[tuple[tuple[tuple[int, int, float], ...], list]] = [((), pt.groups)]
        found = 0
        while queue and found < limit:
            S, groups = queue.pop(0)
            if not any(abs(w - round(w)) > WEIGHT_TOL for w, _, _ in groups):
                continue
            X = np.array([m[ints] for _, m, _ in groups])
            W = np.array([w for w, _, _ in groups])
            hit = False
            splits = []
            for t in np.flatnonzero(X.max(axis=0) > X.min(axis=0)).tolist():
                vals = np.unique(np.round(X[:, t]))
                v = float(vals[(vals.size + 1) // 2]) if vals.size > 1 else float(vals[0])
                up = X[:, t] >= v - 0.5
                if up.all() or not up.any():
                    continue
                total = float(W[up].sum())
                splits.append((abs(total - round(total)), t, v, up, total))
            splits.sort(key=lambda q: (-q[0], q[1]))
            for dist, t, v, up, total in splits:
                if dist <= WEIGHT_TOL:
                    break
                bounds = S + ((int(ints[t]), 1, v),)
                lo, hi = _split(total)
                f = ComponentBounds(g, bounds)
                txt = "&".join(f"x{j}{'>=' if d > 0 else '<='}{q:g}" for j, d, q in bounds)
                out.append(
                    Candidate(
                        "vanderbeck",
                        ("vb", g, bounds),
                        total - lo,
                        Restriction(row=FeatureRow(f, "<=", lo), text=f"#({txt})<={lo:g}"),
                        Restriction(row=FeatureRow(f, ">=", hi), text=f"#({txt})>={hi:g}"),
                        priority=-len(bounds),
                    )
                )
                found += 1
                hit = True
                if found >= limit:
                    break
            if hit or not splits:
                continue
            # Every single split has an integral count: descend into both halves.
            _, t, v, up, _ = splits[0]
            j = int(ints[t])
            queue.append((S + ((j, 1, v),), [q for q, u in zip(groups, up) if u]))
            queue.append((S + ((j, -1, v - 1),), [q for q, u in zip(groups, up) if not u]))
    return out


def _spatial(ref: Reformulation, rec: Recovered, box, feasible) -> list[Candidate]:
    """Continuous branching for nonlinear blocks whose averaged point is not in the block."""
    out = []
    for g, (cls, pt) in enumerate(zip(ref.classes, rec.classes)):
        blk = cls.block
        if blk.linear or feasible(g, pt):
            continue
        X = np.array([p.x for _, _, items in pt.groups for _, p in items])
        if X.shape[0] < 2:
            continue
        lb, ub = box(g)
        spread = X.max(axis=0) - X.min(axis=0)
        for j in np.argsort(-spread / np.maximum(1.0, np.abs(X).max(axis=0)))[:5].tolist():
            if spread[j] <= 1e-7 * max(1.0, float(np.abs(X[:, j]).max())):
                continue
            v = float(pt.mean[j])
            if blk.integer[j]:
                lo, hi = _split(min(v, X[:, j].max() - 1.0))
            else:
                # Keep the split away from the ends of the values that were mixed.
                a, z = float(X[:, j].min()), float(X[:, j].max())
                lo = hi = min(max(v, a + 0.1 * (z - a)), z - 0.1 * (z - a))
            if lo < lb[j] or hi > ub[j]:
                continue
            out.append(
                Candidate(
                    "spatial",
                    ("x", g, j),
                    0.5,
                    Restriction(box=(g, j, -INF, lo), text=f"x{blk.cols[j]}<={lo:.6g}"),
                    Restriction(box=(g, j, hi, INF), text=f"x{blk.cols[j]}>={hi:.6g}"),
                    priority=float(spread[j]),
                )
            )
    return out


def candidates(
    ref: Reformulation, rec: Recovered, rule: str, rf_rows: list[int], box, feasible
) -> list[Candidate]:
    """Branching candidates of the first rule that has any, ``rule`` first."""
    tiers = {
        "static": lambda: _static(ref, rec),
        "original": lambda: _original(ref, rec),
        "totals": lambda: _totals(ref, rec),
        "spatial": lambda: _spatial(ref, rec, box, feasible),
        "ryan_foster": lambda: _ryan_foster(rec, rf_rows),
        "vanderbeck": lambda: _vanderbeck(ref, rec),
    }
    order = ["static", "original", "ryan_foster", "totals", "vanderbeck", "spatial"]
    if rule in ("ryan_foster", "vanderbeck"):
        order.remove(rule)
        order.insert(1, rule)
    for name in order:
        got = tiers[name]()
        if got:
            return got
    return []


__all__ = [
    "Candidate",
    "ClassPoint",
    "Recovered",
    "Restriction",
    "candidates",
    "partition_rows",
    "recover",
]
