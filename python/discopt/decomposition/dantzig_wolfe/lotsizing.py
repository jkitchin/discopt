"""Pricing of single-item lot-sizing blocks by dynamic programming over the inventory.

The block is a chain of periods: ``s[t-1] + q[t] - s[t] = demand[t]``, with production
``q[t]`` allowed only when the binary setup ``y[t]`` is one (``q[t] <= M[t] y[t]``). Costs
may have any sign, and production and inventory any bounds, so capacities, safety stocks,
opening stock and setups fixed by branching are all covered.

For fixed setups the block is a network flow, whose vertices are integral when the data
are. A state per integral inventory level is therefore exact (Florian, Lenstra & Rinnooy
Kan 1980 give the pseudo-polynomial recursion). Production is a sliding-window minimum
over the previous levels, so one call costs ``O(periods * levels)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from discopt.decomposition.dantzig_wolfe.pricing import PricingRequest, PricingResult
from discopt.decomposition.dantzig_wolfe.problem import INF, Block

_EPS = 2.0**-53


@dataclass
class _Period:
    demand: float
    stock: int  # local column of the inventory left at the end, or -1
    make: int = -1  # local column of the production, or -1
    setup: int = -1  # its setup binary, or -1
    most: float = math.inf  # production per setup


def _scale(vals: np.ndarray) -> int | None:
    """The smallest power of ten that makes ``vals`` integers up to their own rounding."""
    v = vals[np.isfinite(vals)]
    for s in (1, 10, 100, 1000, 10_000):
        w = v * s
        off = np.abs(w - np.round(w))
        if np.all(off == 0.0 if s == 1 else off <= 4.0 * _EPS * np.abs(w)):
            return s
    return None


def lot_sizing_form(blk: Block) -> list[_Period] | None:
    """The periods of ``blk`` in order, or ``None`` when it is anything else.

    Every row and every column must be accounted for: the oracle proves bounds, so a row
    it does not understand means it must not price the block.
    """
    if not blk.linear or blk.b.size < 2:
        return None
    A = blk.A
    flow: list[tuple[np.ndarray, np.ndarray, float]] = []
    setup: dict[int, tuple[int, float]] = {}
    for i in range(blk.b.size):
        a, e = A.indptr[i], A.indptr[i + 1]
        cols, vals, rhs = A.indices[a:e], A.data[a:e], float(blk.b[i])
        if blk.sense[i] == "==":
            if cols.size == 0 or np.any(np.abs(vals) != abs(vals[0])):
                return None
            flow.append((cols, np.sign(vals), rhs / abs(float(vals[0]))))
            continue
        if blk.sense[i] == ">=":
            vals, rhs = -vals, -rhs
        if cols.size != 2 or rhs != 0.0 or vals[0] * vals[1] >= 0.0:
            return None
        q, y = (0, 1) if vals[0] > 0 else (1, 0)
        make, on = int(cols[q]), int(cols[y])
        if make in setup or not (blk.integer[on] and blk.lb[on] >= 0 and blk.ub[on] <= 1):
            return None
        setup[make] = (on, -float(vals[y]) / float(vals[q]))
    T = len(flow)
    if T < 2 or len({y for y, _ in setup.values()}) != len(setup):
        return None

    # The rows a column links. Inventory links two, everything else appears once.
    where: dict[int, list[int]] = {}
    for i, (cols, _, _) in enumerate(flow):
        for j in cols.tolist():
            where.setdefault(j, []).append(i)
    near: list[list[tuple[int, int]]] = [[] for _ in range(T)]
    for j, rows in where.items():
        if len(rows) > 2:
            return None
        if len(rows) == 2:
            near[rows[0]].append((rows[1], j))
            near[rows[1]].append((rows[0], j))
    ends = [i for i in range(T) if len(near[i]) == 1]
    if len(ends) != 2 or any(len(v) > 2 for v in near):
        return None
    for start in ends:
        got = _chain(flow, near, where, setup, start)
        if got is not None:
            used = {c for p in got for c in (p.stock, p.make, p.setup) if c >= 0}
            return got if len(used) == blk.n else None
    return None


def _chain(flow, near, where, setup, start: int) -> list[_Period] | None:
    """The periods read from row ``start`` on, or ``None`` when stock runs the other way."""
    out: list[_Period] = []
    at, came = start, -1
    while True:
        cols, sign, rhs = flow[at]
        sg = dict(zip(cols.tolist(), sign.tolist()))
        onward = [(r, j) for r, j in near[at] if j != came]
        if came >= 0:
            turn = sg[came]  # stock that comes in counts +1
        else:
            turn = -sg[onward[0][1]]
        p = _Period(rhs * turn, -1)
        if onward:
            p.stock = onward[0][1]
            if sg[p.stock] * turn != -1.0:
                return None
        for j, v in sg.items():
            if len(where[j]) == 2:
                continue
            if v * turn > 0.0:
                if p.make >= 0:
                    return None
                p.make = j
                if j in setup:
                    p.setup, p.most = setup[j]
            elif onward or p.stock >= 0 or j in setup:
                return None
            else:
                p.stock = j
        out.append(p)
        if not onward:
            break
        at, came = onward[0]
    # Setup rows must belong to production, not to stock.
    if len(out) != len(flow) or len(setup) != sum(p.setup >= 0 for p in out):
        return None
    return out


@dataclass
class _Grid:
    """Integral data of one request."""

    scale: int
    demand: list[int]
    lo: list[int]  # inventory levels at the end of each period
    hi: list[int]
    least: list[int]  # production limits when the setup is on
    most: list[int]


class LotSizingOracle:
    """Exact pricing of single-item lot sizing, up to ``max_work`` period-level pairs."""

    name = "lot_sizing"

    def __init__(self, max_work: float = 2e7) -> None:
        self.max_work = max_work
        self._forms: dict[int, tuple[Block, list[_Period] | None]] = {}
        # ``supports`` and ``solve`` come in pairs and need the same data.
        self._last: tuple[PricingRequest, _Grid | None] | None = None

    def _form(self, blk: Block) -> list[_Period] | None:
        hit = self._forms.get(id(blk))
        if hit is None or hit[0] is not blk:
            hit = (blk, lot_sizing_form(blk))
            self._forms[id(blk)] = hit
        return hit[1]

    def supports(self, request: PricingRequest) -> bool:
        """Lot-sizing blocks with integral data and no pair or column restrictions."""
        if request.pairs or request.features:
            return False
        ps = self._form(request.block)
        if ps is None:
            return False
        g = self._grid(ps, request)
        self._last = request, g
        return g is not None and sum(max(0, b - a + 1) for a, b in zip(g.lo, g.hi)) <= self.max_work

    @staticmethod
    def _grid(ps: list[_Period], req: PricingRequest) -> _Grid | None:
        def bound(v: np.ndarray, j: int, none: float) -> float:
            if j < 0:
                return none
            return math.copysign(math.inf, v[j]) if abs(v[j]) >= INF else float(v[j])

        demand = [p.demand for p in ps]
        lo = [bound(req.lb, p.stock, 0.0) for p in ps]
        hi = [bound(req.ub, p.stock, 0.0) for p in ps]
        least = [bound(req.lb, p.make, 0.0) for p in ps]
        most = [min(p.most, bound(req.ub, p.make, 0.0)) for p in ps]
        scale = _scale(np.array([*demand, *lo, *hi, *least, *most]))
        whole = [j for p in ps for j in (p.stock, p.make) if j >= 0]
        if scale is None or (scale != 1 and np.any(req.block.integer[whole])):
            return None

        def grid(vals):
            return [v if math.isinf(v) else round(v * scale) for v in vals]

        D, L, H, A, B = grid(demand), grid(lo), grid(hi), grid(least), grid(most)
        if any(a < 0 for a in A):
            return None  # negative production, which no setup row forbids
        # What the chain itself implies, forwards and then backwards.
        for t in range(len(ps)):
            before = (L[t - 1], H[t - 1]) if t else (0, 0)
            free = 0 if ps[t].setup >= 0 else A[t]
            L[t] = max(L[t], before[0] + free - D[t])
            H[t] = min(H[t], before[1] + B[t] - D[t])
        for t in range(len(ps) - 1, 0, -1):
            free = 0 if ps[t].setup >= 0 else A[t]
            H[t - 1] = min(H[t - 1], H[t] + D[t] - free)
            L[t - 1] = max(L[t - 1], L[t] + D[t] - B[t])
        if any(math.isinf(v) for v in (*L, *H)):
            return None
        B = [int(min(b, max(0, h - low + d))) for b, h, low, d in zip(B, H, [0, *L[:-1]], D)]
        return _Grid(scale, D, [int(v) for v in L], [int(v) for v in H], [int(a) for a in A], B)

    def solve(self, request: PricingRequest) -> PricingResult:
        """The recursion, then one plan read back from it."""
        ps = self._form(request.block)
        assert ps is not None
        hit = self._last  # one read: blocks may be priced in several threads
        g = hit[1] if hit is not None and hit[0] is request else self._grid(ps, request)
        assert g is not None
        d, unit = request.d, 1.0 / g.scale

        def price(j: int) -> float:
            return float(d[j]) if j >= 0 else 0.0

        empty = PricingResult([], math.inf, oracle=self.name)
        value: list[np.ndarray] = []
        prev, base = np.zeros(1), 0  # nothing in stock before the first period
        for t, p in enumerate(ps):
            if g.hi[t] < g.lo[t]:
                return empty
            size = g.hi[t] - g.lo[t] + 1
            cur = np.full(size, np.inf)
            off, on = self._choices(p, request, g.least[t])
            # Stock before = stock after + demand - production.
            shift = g.lo[t] + g.demand[t] - base
            if off:
                cur = np.minimum(cur, _slice(prev, shift, size))
            if on and g.most[t] >= g.least[t]:
                c = price(p.make) * unit
                w = prev - c * np.arange(prev.size)
                win = _window_min(w, shift - g.most[t], g.most[t] - g.least[t] + 1, size)
                made = win + c * np.arange(shift, shift + size) + price(p.setup)
                cur = np.minimum(cur, made)
            cur += price(p.stock) * unit * np.arange(g.lo[t], g.hi[t] + 1)
            value.append(cur)
            prev, base = cur, g.lo[t]
        best = float(prev.min(initial=np.inf))
        if not math.isfinite(best):
            return empty

        x = np.zeros(request.block.n)
        s = g.lo[-1] + int(np.argmin(prev))
        for t in range(len(ps) - 1, -1, -1):
            p = ps[t]
            if p.stock >= 0:
                x[p.stock] = s * unit
            before, base = (value[t - 1], g.lo[t - 1]) if t else (np.zeros(1), 0)
            level = s + g.demand[t]
            off, on = self._choices(p, request, g.least[t])
            idle = before[level - base] if off and 0 <= level - base < before.size else np.inf
            first, last = (
                max(level - g.most[t], base),
                min(level - g.least[t], base + before.size - 1),
            )
            make = np.inf
            if on and first <= last:
                c = price(p.make) * unit
                k = np.arange(first, last + 1)
                cost = before[first - base : last - base + 1] + c * (level - k)
                at = int(np.argmin(cost))
                make = float(cost[at]) + price(p.setup)
            if make < idle:
                if p.setup >= 0:
                    x[p.setup] = 1.0
                x[p.make] = (level - (first + at)) * unit
                s = first + at
            else:
                s = level
        # Per period a handful of rounded operations on terms no larger than these.
        top = np.maximum(np.abs(request.lb), np.minimum(np.abs(request.ub), INF))
        for t, p in enumerate(ps):
            span = max(abs(g.lo[t]), abs(g.hi[t]), g.most[t]) * unit
            for j in (p.stock, p.make):
                if j >= 0:
                    top[j] = min(top[j], span)
        reach = 1.0 + max(max(abs(a), abs(b)) for a, b in zip(g.lo, g.hi)) * unit
        mag = float(np.abs(d) @ top) + reach * float(np.sum(np.abs(d)))
        loss = 16.0 * (len(ps) + 2) * _EPS * mag
        return PricingResult([x], best - loss, oracle=self.name)

    @staticmethod
    def _choices(p: _Period, req: PricingRequest, least: int) -> tuple[bool, bool]:
        """Whether the period may stand idle, and whether it may produce."""
        if p.setup < 0:
            return least <= 0, p.make >= 0
        return least <= 0 and req.lb[p.setup] <= 0.0, req.ub[p.setup] >= 1.0


def _slice(v: np.ndarray, start: int, size: int) -> np.ndarray:
    """``v[start : start + size]``, infinite outside ``v``."""
    out = np.full(size, np.inf)
    a, b = max(0, start), min(v.size, start + size)
    if a < b:
        out[a - start : b - start] = v[a:b]
    return out


def _window_min(v: np.ndarray, start: int, width: int, size: int) -> np.ndarray:
    """``min(v[k : k + width])`` for ``k = start .. start + size - 1``, infinite outside
    ``v`` (van Herk's two running minima)."""
    total = size + width - 1
    blocks = -(-total // width)
    w = _slice(v, start, blocks * width).reshape(blocks, width)
    head = np.minimum.accumulate(w, axis=1).ravel()
    tail = np.minimum.accumulate(w[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.minimum(tail[:size], head[width - 1 : width - 1 + size])


__all__ = ["LotSizingOracle", "lot_sizing_form"]
