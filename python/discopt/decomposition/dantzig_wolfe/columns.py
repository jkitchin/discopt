"""Columns of the master, the pool they live in, and rows that depend on a whole column.

A column is a point of one block. Its master coefficients are recomputed here from the
point, never taken from the pricing solver, so a pricing oracle cannot put a column in
the master that says something else than its point does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np

from discopt.decomposition.dantzig_wolfe.problem import INF, BlockClass


@dataclass(eq=False)
class Column:
    """A point ``x`` (or, with ``ray``, a direction) of block class ``cls``."""

    cls: int
    x: np.ndarray
    cost: float
    #: Coefficients in the coupling rows of the reformulation (dense).
    a: np.ndarray
    ray: bool = False
    #: Consecutive rounds it priced out while nonbasic.
    age: int = 0
    key: bytes = b""


class Feature(Protocol):
    """A master row whose coefficient is a function ``phi`` of the whole column."""

    cls: int | None

    def value(self, col: Column) -> float:
        """``phi(col)``."""
        ...


@dataclass(frozen=True, eq=False)
class ComponentBounds:
    """``phi = 1`` when the column satisfies every bound ``(j, +1, v)``: ``x_j >= v`` or
    ``(j, -1, v)``: ``x_j <= v`` (Vanderbeck 2011). ``v`` is an integer."""

    cls: int
    bounds: tuple[tuple[int, int, float], ...]

    def value(self, col: Column) -> float:
        """1 when every bound holds, else 0."""
        if col.cls != self.cls or col.ray:
            return 0.0
        ok = all(
            col.x[j] >= v - 0.5 if s > 0 else col.x[j] <= v + 0.5 for j, s, v in self.bounds
        )
        return 1.0 if ok else 0.0


@dataclass(frozen=True, eq=False)
class RankOneCut:
    """``sum_p floor(sum_i num_i a_ip / den) lambda_p <= rhs`` (Chvatal-Gomory rank 1).

    ``rows`` are partitioning or packing rows of the master with integral coefficients;
    ``num = (1, 1, 1), den = 2`` is the subset-row cut of Jepsen et al. (2008).
    ``memory`` limits the cut to a set of *visits* (Pecin et al. 2017); ``path_value``
    then computes the coefficient of a column from its route, which is never larger than
    the full one, so the cut is weaker and still valid.
    """

    rows: tuple[int, ...]
    num: tuple[int, ...]
    den: int
    rhs: float
    memory: frozenset[int] | None = None
    path_value: Callable[["RankOneCut", Column], float] | None = None
    cls: int | None = None

    def value(self, col: Column) -> float:
        """The column's coefficient."""
        if self.path_value is not None:
            got = self.path_value(self, col)
            if got is not None:
                return got
        s = sum(n * round(float(col.a[i])) for i, n in zip(self.rows, self.num))
        return float(s // self.den)


@dataclass(eq=False)
class LinearRow:
    """A row on the original variables added to the master (robust cut or branch).

    ``coef[g]`` holds block-local coefficients of class ``g``; for identical blocks they
    are the same for every member, so the row reads ``sum_g coef_g . sum_k x_gk + static``.
    """

    coef: dict[int, np.ndarray]
    static: np.ndarray
    sense: str
    rhs: float
    name: str = ""

    def value(self, col: Column) -> float:
        """The column's coefficient."""
        v = self.coef.get(col.cls)
        return 0.0 if v is None else float(v @ col.x)


@dataclass(eq=False)
class FeatureRow:
    """``sum_p phi(p) lambda_p <sense> rhs``."""

    feature: ComponentBounds | RankOneCut
    sense: str
    rhs: float
    name: str = ""

    def value(self, col: Column) -> float:
        """The column's coefficient."""
        return self.feature.value(col)


@dataclass
class ColumnPool:
    """Every column generated so far, without duplicates."""

    classes: Sequence[BlockClass]
    cost_of: Callable[[int, np.ndarray], float]
    columns: list[Column] = field(default_factory=list)
    duplicates: int = 0
    _seen: dict[tuple, Column] = field(default_factory=dict)

    def add(self, g: int, x: np.ndarray, *, ray: bool = False) -> tuple[Column, bool]:
        """The column for ``x`` and whether it is new."""
        blk = self.classes[g].block
        x = np.array(x, dtype=np.float64)
        if ray:
            top = float(np.max(np.abs(x), initial=0.0))
            x = x / top if top > 0 else x
        else:
            xi = np.round(x)
            x = np.where(blk.integer, xi, np.clip(x, blk.lb, blk.ub))
        x[x == 0.0] = 0.0  # no negative zeros in the key
        key = (g, ray, np.round(x, 9).tobytes())
        hit = self._seen.get(key)
        if hit is not None:
            self.duplicates += 1
            return hit, False
        a = np.asarray(blk.coupling @ x, dtype=np.float64).ravel()
        cost = float(blk.c @ x) if ray else self.cost_of(g, x)
        col = Column(g, x, cost, a, ray, key=key[2])
        self._seen[key] = col
        self.columns.append(col)
        return col, True


def respects(col: Column, lb: np.ndarray, ub: np.ndarray, tol: float = 1e-9) -> bool:
    """Whether a column satisfies the block bounds of a node (a ray: those that bind it)."""
    if col.ray:
        up = (col.x > tol) & (ub < INF)
        dn = (col.x < -tol) & (lb > -INF)
        return not bool(np.any(up | dn))
    return bool(np.all(col.x >= lb - tol) and np.all(col.x <= ub + tol))


__all__ = [
    "Column",
    "ColumnPool",
    "ComponentBounds",
    "Feature",
    "FeatureRow",
    "LinearRow",
    "RankOneCut",
    "respects",
]
