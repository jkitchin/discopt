"""Route pricing for vehicle-routing blocks: a ready-made custom oracle.

For a model with one block per vehicle, in which binary arc variables describe a tour
from the depot, :class:`RouteOracle` prices the block by labelling
(``discopt_core::routing``) instead of a MILP. It handles capacity, time windows,
Ryan-Foster decisions, forbidden and forced arcs, and full or limited-memory
rank-1 cuts, and is exact unless it hits its label or time limit.

The solver treats it like any user oracle: every route is checked against the rows the
model declares for the block, so a route the model forbids raises. The converse cannot be
checked: data *tighter* than the model (a smaller capacity, an earlier due date) hides
routes and makes bounds wrong. The oracle declines a block that
lacks a usable arc, or whose own rows do not make its arcs one tour from the depot.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

from discopt.decomposition.dantzig_wolfe.columns import Column, RankOneCut
from discopt.decomposition.dantzig_wolfe.pricing import PricingRequest, PricingResult
from discopt.decomposition.dantzig_wolfe.problem import Block, Reformulation


class RouteOracle:
    """Elementary shortest paths with resource constraints over ``n`` nodes (depot 0).

    Parameters
    ----------
    arcs : array of int, shape (vehicles, n, n)
        Flat model column of each arc variable, ``-1`` where there is none. The flat
        column of ``x[k, i, j]`` is the offset of ``x`` among
        the model's variables plus its row-major position; :func:`flat_columns` computes
        it for a whole variable.
    demand, capacity
        Vehicle capacity data; zero demand and infinite capacity when omitted.
    travel, windows, service
        Travel times ``(n, n)``, ``(n, 2)`` time windows and service times. The vehicle
        may wait. Omit all three for a problem without time.
    time_columns, load_columns : array of int, shape (vehicles, n), optional
        Flat columns of the variables that hold the start of service and the load after
        each node; filled in for every generated route.
    max_labels : int
        Labels per call before the search gives up its proof.
    """

    name = "route"

    def __init__(
        self,
        arcs: np.ndarray,
        *,
        demand: Sequence[float] | None = None,
        capacity: float = math.inf,
        travel: np.ndarray | None = None,
        windows: np.ndarray | None = None,
        service: Sequence[float] | None = None,
        time_columns: np.ndarray | None = None,
        load_columns: np.ndarray | None = None,
        max_labels: int = 5_000_000,
    ) -> None:
        self.arcs = np.asarray(arcs, dtype=np.int64)
        if self.arcs.ndim != 3 or self.arcs.shape[1] != self.arcs.shape[2]:
            raise ValueError(f"arcs must have shape (vehicles, n, n); got {self.arcs.shape}")
        n = self.n = self.arcs.shape[1]
        if n > 128:
            raise ValueError(f"RouteOracle supports at most 128 nodes; got {n}")
        self.demand = np.zeros(n) if demand is None else np.array(demand, dtype=np.float64)
        self.demand[0] = 0.0
        self.capacity = 1e18 if math.isinf(capacity) else float(capacity)
        s = np.zeros(n) if service is None else np.asarray(service, dtype=np.float64)
        t = np.zeros((n, n)) if travel is None else np.asarray(travel, dtype=np.float64)
        self.time = t + s[:, None]
        w = np.tile([0.0, 1e18], (n, 1)) if windows is None else np.asarray(windows, float)
        self.open, self.close = w[:, 0].copy(), w[:, 1].copy()
        self.time_columns = None if time_columns is None else np.asarray(time_columns)
        self.load_columns = None if load_columns is None else np.asarray(load_columns)
        self.max_labels = max_labels
        self._maps: dict[int, tuple[Block, dict[str, Any] | None]] = {}

    # ── reading the block ─────────────────────────────────────

    def _map(self, blk: Block, model_ub: np.ndarray) -> dict[str, Any] | None:
        hit = self._maps.get(id(blk))
        if hit is None or hit[0] is not blk:
            hit = (blk, self._read(blk, model_ub))
            self._maps[id(blk)] = hit
        return hit[1]

    def _read(self, blk: Block, model_ub: np.ndarray) -> dict[str, Any] | None:
        local = {int(j): t for t, j in enumerate(blk.cols)}
        for k in range(self.arcs.shape[0]):
            flat = self.arcs[k]
            arc = np.array([[local.get(int(c), -1) for c in row] for row in flat], dtype=np.int64)
            if not np.any(arc >= 0):
                continue
            np.fill_diagonal(arc, -1)
            # Every arc that can be used must be in the block. If one is not, some of the
            # tour's rows are coupling rows: the block is then not a set of depot-to-depot
            # tours, and pricing it as one would "prove" bounds that are false (#2793:
            # Solomon C101 was certified infeasible this way).
            free = (flat >= 0) & ~np.eye(self.n, dtype=bool) & (arc < 0)
            if np.any(model_ub[flat[free]] > 0.0):
                return None
            tail, head = np.full(blk.n, -1), np.full(blk.n, -1)
            i, j = np.nonzero(arc >= 0)
            tail[arc[i, j]], head[arc[i, j]] = i, j
            if not _is_tour(blk, tail, head, self.n):
                return None
            # Coupling rows that count the visits to one customer.
            customer: dict[int, int] = {}
            C = blk.coupling
            for r in range(C.shape[0]):
                cols = C.indices[C.indptr[r] : C.indptr[r + 1]]
                if cols.size == 0 or np.any(C.data[C.indptr[r] : C.indptr[r + 1]] != 1.0):
                    continue
                for ends in (head, tail):
                    v = np.unique(ends[cols])
                    if v.size == 1 and v[0] > 0 and cols.size == np.sum(ends == v[0]):
                        customer[r] = int(v[0])
                        break

            def pick(table):
                return None if table is None else [local.get(int(c), -1) for c in table[k]]

            return dict(
                arc=arc,
                tail=tail,
                head=head,
                customer=customer,
                near=None,
                time=pick(self.time_columns),
                load=pick(self.load_columns),
            )
        return None

    # ── oracle interface ──────────────────────────────────────

    def supports(self, request: PricingRequest) -> bool:
        """This vehicle's block, with costs and restrictions on its arcs only."""
        m = self._map(request.block, request.rows.ub)
        if m is None:
            return False
        off = m["tail"] < 0
        arcs = ~off
        if np.any(request.d[off] != 0.0) or np.any(request.block.lb[arcs] > 0.0):
            return False
        if np.any(request.lb[off] != request.block.lb[off]) or np.any(
            request.ub[off] != request.block.ub[off]
        ):
            return False
        cust = m["customer"]
        for i, j, _ in request.pairs:
            if i not in cust or j not in cust:
                return False
        return all(
            isinstance(f, RankOneCut) and s <= 0.0 and all(r in cust for r in f.rows)
            for f, s in request.features
        )

    def _search(self, request: PricingRequest, **kw) -> tuple:
        """``(price_routes_py's answer, block map, rounding loss)``."""
        from discopt._rust import price_routes_py

        m = self._map(request.block, request.rows.ub)
        assert m is not None
        n, arc = self.n, m["arc"]
        cost = np.full((n, n), np.inf)
        use = arc >= 0
        c = np.where(request.ub[arc[use]] >= 0.5, request.d[arc[use]], np.inf)
        cost[use] = c
        cust = m["customer"]
        required: set[int] = set()
        for a in np.flatnonzero((m["tail"] >= 0) & (request.lb >= 0.5)).tolist():
            # A forced arc is the only way out of its tail and into its head.
            i, j = int(m["tail"][a]), int(m["head"][a])
            keep = cost[i, j]
            cost[i, :] = np.inf
            cost[:, j] = np.inf
            cost[i, j] = keep
            required |= {i, j} - {0}
        cuts = []
        for f, s in request.features:
            assert isinstance(f, RankOneCut)
            num = [0] * n
            for r, k in zip(f.rows, f.num):
                num[cust[r]] += k
            cuts.append((num, f.den, -float(s), None if f.memory is None else sorted(f.memory)))
        got = price_routes_py(
            n,
            cost.ravel(),
            np.asarray(self.time, dtype=np.float64).ravel(),
            self.demand,
            self.capacity,
            self.open,
            self.close,
            [(cust[i], cust[j]) for i, j, both in request.pairs if not both],
            cuts,
            max_labels=self.max_labels,
            time_limit_s=None if math.isinf(request.time_limit) else request.time_limit,
            required=sorted(required),
            together=[(cust[i], cust[j]) for i, j, both in request.pairs if both],
            near=m["near"] or self._neighbours(request.block, arc),
            **kw,
        )
        mag = float(np.sum(np.abs(c[np.isfinite(c)]), initial=0.0)) + sum(q[2] for q in cuts)
        return got, m, 2.0**-50 * (n + len(cuts) + 2) * mag

    @staticmethod
    def _idle(request: PricingRequest) -> np.ndarray | None:
        """The vehicle that stays home, when the node allows it."""
        blk = request.block
        x = np.where(blk.lb > 0, blk.lb, np.minimum(0.0, request.ub))
        return x if request.admits(x) else None

    def solve(self, request: PricingRequest) -> PricingResult:
        """Label; heuristic dominance unless ``request.exact``."""
        idle = self._idle(request)
        # A route dearer than staying home neither improves nor lowers the bound.
        cutoff = request.cutoff - request.improvement
        cutoff = min(cutoff, 0.0) if idle is not None else cutoff
        (found, low, _, near), m, loss = self._search(
            request, keep=request.max_columns, exact=request.exact, cutoff=cutoff
        )
        if request.exact:
            m["near"] = near
        points = [self._point(request.block, m, route) for _, route in found]
        if idle is not None:
            points.append(idle)
        bound = None
        if low is not None:
            best = min(low, 0.0) if idle is not None else low
            bound = best - loss if math.isfinite(best) else math.inf
        return PricingResult(points, bound, oracle=self.name)

    def enumerate(self, request: PricingRequest, limit: float, most: int):
        """Every route of value at most ``limit``, and the idle vehicle."""
        idle = self._idle(request)
        (found, low, _, _), m, _ = self._search(
            request, cutoff=limit + 1e-9 * max(1.0, abs(limit)), all_below=most
        )
        if low is None:
            return None
        points = [self._point(request.block, m, route) for _, route in found]
        return points if idle is None else [*points, idle]

    def _neighbours(self, blk: Block, arc: np.ndarray, size: int = 8) -> list[list[int]]:
        """Starting ng-route memories: the customers nearest each node, by arc cost."""
        c = np.where(arc >= 0, blk.c[arc], np.inf)
        c[:, 0] = np.inf
        order = np.argsort(c, axis=1, kind="stable")[:, :size]
        return [
            [int(j) for j in row if np.isfinite(c[i, j]) and j != i] if i else []
            for i, row in enumerate(order)
        ]

    def _point(self, blk: Block, m: dict, route: list[int]) -> np.ndarray:
        x = np.where(blk.lb > 0, blk.lb, np.minimum(0.0, blk.ub))
        stops = [0, *route, 0]
        for i, j in zip(stops, stops[1:]):
            x[m["arc"][i, j]] = 1.0
        for key, first in (("time", self.open[0]), ("load", 0.0)):
            cols = m[key]
            if cols is None:
                continue
            for v in range(self.n):
                if cols[v] >= 0:
                    x[cols[v]] = min(
                        max(self.open[v] if key == "time" else self.demand[v], blk.lb[cols[v]]),
                        blk.ub[cols[v]],
                    )
            at = first
            for i, j in zip(stops, route):
                at = (
                    max(at + self.time[i, j], self.open[j])
                    if key == "time"
                    else at + self.demand[j]
                )
                if cols[j] >= 0:
                    x[cols[j]] = at
        return x

    # ── capacity cuts ─────────────────────────────────────────

    def separate(self, ref: Reformulation, x: np.ndarray, limit: int) -> list[tuple]:
        """Rounded capacity cuts: at least ``ceil(demand(S) / capacity)`` vehicles enter a
        set ``S`` of customers (Laporte & Nobert 1983).

        Every customer of ``S`` must be one that the coupling rows make some vehicle
        visit, and every block one this oracle reads as a tour. The sets are grown
        greedily from each customer by the flow they capture.
        """
        must = self._must_visit(ref)
        if must.size < 2 or not np.any(self.demand > 0.0) or self.capacity >= 1e17:
            return []
        n = self.n
        flow = np.zeros((n, n))
        for flat in self.arcs:
            on = (flat >= 0) & ~np.eye(n, dtype=bool)
            flow[on] += x[flat[on]]
        inside = flow[np.ix_(must, must)]
        pair, dem = inside + inside.T, self.demand[must]
        into = flow[:, must].sum(axis=0)
        found: dict[frozenset[int], float] = {}
        for seed in range(must.size):
            chosen = np.zeros(must.size, dtype=bool)
            chosen[seed] = True
            gain, need, enter = pair[seed].copy(), float(dem[seed]), float(into[seed])
            for _ in range(must.size - 1):
                gain[chosen] = -np.inf
                j = int(np.argmax(gain + 1e-9 * dem))
                if gain[j] <= 1e-9:
                    break  # nothing in the set's neighbourhood is left
                enter += float(into[j]) - float(gain[j])
                need += float(dem[j])
                chosen[j] = True
                gain += pair[j]
                short = self._vehicles(need) - enter
                if short > 1e-3:
                    found[frozenset(np.flatnonzero(chosen).tolist())] = short
        out = []
        for s in sorted(found, key=lambda s: (-found[s], sorted(s)))[:limit]:
            members = must[sorted(s)]
            enters = np.ones((n, n), dtype=bool)
            enters[:, np.setdiff1d(np.arange(n), members)] = False
            enters[members] = False
            coef = np.zeros(ref.rows.n)
            for flat in self.arcs:
                coef[flat[enters & (flat >= 0)]] = -1.0
            out.append((coef, -float(self._vehicles(float(self.demand[members].sum()))), "rcc"))
        return out

    def _vehicles(self, demand: float) -> int:
        """A lower bound on the vehicles that carry ``demand``."""
        return math.ceil(demand / self.capacity - 1e-7)

    def _must_visit(self, ref: Reformulation) -> np.ndarray:
        """Customers some vehicle has to visit, by the coupling rows of ``ref``."""
        maps = [self._map(cls.block, ref.rows.ub) for cls in ref.classes]
        covered = {int(j) for cls in ref.classes for cols in cls.members for j in cols}
        rows = ref.rows
        live = (rows.ub > 0.0) | (rows.lb < 0.0)  # a column fixed at zero carries no flow
        used = self.arcs[self.arcs >= 0]
        used = used[live[used]]
        if not maps or any(m is None for m in maps) or not covered.issuperset(used.tolist()):
            return np.zeros(0, dtype=int)
        fixed = np.diff(sp.csr_matrix(ref.A_static[:, live[ref.static_cols]]).indptr)
        out = []
        for r, v in maps[0]["customer"].items():  # type: ignore[index]
            if (
                ref.sense[r] in ("==", ">=")
                and ref.b[r] >= 1.0
                and fixed[r] == 0
                and all(m["customer"].get(r) == v for m in maps if m is not None)
            ):
                out.append(v)
        return np.unique(np.array(out, dtype=int))

    # ── limited-memory rank-1 cuts ────────────────────────────

    def route(self, block_map: dict, x: np.ndarray) -> list[int]:
        """The customers of the tour ``x`` in visiting order."""
        arc = block_map["arc"]
        succ = {}
        for c in np.flatnonzero((block_map["tail"] >= 0) & (x > 0.5)).tolist():
            succ[int(block_map["tail"][c])] = int(block_map["head"][c])
        out: list[int] = []
        at = succ.get(0, 0)
        while at != 0 and len(out) <= arc.shape[0]:
            out.append(at)
            at = succ.get(at, 0)
        return out

    def limit_memory(self, cut: RankOneCut, columns: Sequence[Column]) -> RankOneCut | None:
        """The cut with the smallest memory that keeps its coefficient on ``columns``."""
        # Per block class: the classes differ in column order. A later block of the same
        # index belongs to a newer reformulation and replaces the earlier one.
        latest = {blk.index: m for blk, m in self._maps.values()}
        maps: dict[int, dict[str, Any]] = {}
        for g, m in latest.items():
            if m is None or not all(r in m["customer"] for r in cut.rows):
                return None  # another oracle prices this class, with full memory only
            maps[g] = m
        if not maps:
            return None

        def multipliers(m) -> dict[int, int]:
            return {m["customer"][r]: k for r, k in zip(cut.rows, cut.num)}

        def route(m, col: Column) -> list[int]:
            if col.note is None or col.note[0] is not m:
                col.note = m, self.route(m, col.x)
            stops: list[int] = col.note[1]
            return stops

        memory = set(multipliers(next(iter(maps.values()))))
        for p in columns:
            if p.cls not in maps:
                continue
            m = maps[p.cls]
            num = multipliers(m)
            total, span = 0, set()
            for v in route(m, p):
                if v in num:
                    total += num[v]
                    span.add(v)
                    if total >= cut.den:
                        memory |= span
                        total -= cut.den
                        span = {v} if total else set()
                elif total:
                    span.add(v)

        def value(c: RankOneCut, col: Column) -> float:
            if col.cls not in maps:
                return cut.value(col)  # full memory: at least as large, still valid
            m = maps[col.cls]
            num = multipliers(m)
            total, coef = 0, 0
            for v in route(m, col):
                if c.memory is not None and v not in c.memory:
                    total = 0
                    continue
                total += num.get(v, 0)
                if total >= c.den:
                    total -= c.den
                    coef += 1
            return float(coef)

        return RankOneCut(cut.rows, cut.num, cut.den, cut.rhs, frozenset(memory), value)


def _is_tour(blk: Block, tail: np.ndarray, head: np.ndarray, n: int) -> bool:
    """Whether the block's own rows make its arcs one tour from the depot: flow balance at
    every node (a combination of its equality rows) and at most one departure.

    Without them the block has points that are not routes; other pricers may generate
    those, and the oracle's bound would not hold for them.
    """
    A = sp.csr_matrix(blk.A)
    eq = np.array([s == "==" for s in blk.sense], dtype=bool) & (np.asarray(blk.b) == 0.0)
    want = np.zeros((n, blk.n))
    on = np.flatnonzero(tail >= 0)
    want[head[on], on] += 1.0
    want[tail[on], on] -= 1.0
    # Arcs fixed at zero carry no flow, so their coefficients do not matter.
    live = (blk.ub > 0.0) | (blk.lb < 0.0)
    E = A[eq][:, live].toarray()
    F = want[:, live]
    if E.shape[0] == 0:
        return False
    y = np.linalg.lstsq(E.T, F.T, rcond=None)[0]
    if float(np.max(np.abs(E.T @ y - F.T), initial=0.0)) > 1e-7:
        return False
    out, back = (tail == 0) & live, (head == 0) & live
    for i in range(A.shape[0]):
        if blk.sense[i] == ">=" or blk.b[i] > 1.0:
            continue
        row = np.zeros(blk.n)
        row[A.indices[A.indptr[i] : A.indptr[i + 1]]] = A.data[A.indptr[i] : A.indptr[i + 1]]
        row[~live] = 0.0
        # Nonnegative terms adding to at most 1, each departure (or return) counting fully.
        if (
            np.all(row >= 0.0)
            and np.all(blk.lb[row > 0.0] >= 0.0)
            and (np.all(row[out] >= 1.0) or np.all(row[back] >= 1.0))
        ):
            return True
    return False


def flat_columns(variable) -> np.ndarray:
    """Flat model columns of ``variable``, in its shape."""
    off = 0
    for v in variable.model._variables:
        if v is variable:
            return off + np.arange(int(v.size)).reshape(v.shape or ())
        off += int(v.size)
    raise ValueError(f"{variable.name!r} is not a variable of its model")


__all__ = ["RouteOracle", "flat_columns"]
