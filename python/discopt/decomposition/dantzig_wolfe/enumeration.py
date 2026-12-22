"""Closing a node by listing the columns that can still matter.

At dual prices ``y`` every solution of the node costs at least ``L(y)``, the Lagrangian
bound, in which each block contributes the minimum ``z_g`` of its pricing problem. A solution
that uses a column of pricing value ``v`` in class ``g`` therefore costs at least
``L(y) + v - z_g``. When that is no better than the incumbent, the column can be left out; the
others are listed, and one MILP over them settles the node (Baldacci, Christofides & Mingozzi
2008). Its bound is a bound of the node, up to the value from which columns were left out.

This needs an oracle that can list every point of a block up to a value (``enumerate``; the
route oracle has it) and a gap small enough for the list to be short.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from discopt.decomposition.dantzig_wolfe.columns import Column
from discopt.decomposition.dantzig_wolfe.pricing import MILP_BOUND_SLACK

if TYPE_CHECKING:
    from discopt.decomposition.dantzig_wolfe.solver import BranchPriceAndCut, Node

logger = logging.getLogger(__name__)

#: Points listed per block class, columns in the MILP, and its node limit.
MOST_POINTS, MOST_COLUMNS, MOST_NODES = 200_000, 5_000, 2_000
#: A list that got too long is tried again once the gap is this much smaller.
SHRINK = 0.6
#: Distance of the first guess at the root from its bound, relative to the bound.
FIRST_GUESS = 0.005


class Enumeration:
    """Tries to settle converged nodes."""

    def __init__(self, bpc: "BranchPriceAndCut") -> None:
        self.bpc = bpc
        self.gap = math.inf  # no attempt at a larger gap than this

    def available(self) -> bool:
        """Whether some oracle can list its points."""
        bpc = self.bpc
        able = any(hasattr(o, "enumerate") for o in bpc.cfg.oracles)
        return bpc.cfg.enumeration and able and not bpc.nonlinear

    def at_root(self, node: "Node", master, sol) -> None:
        """Lists up to a guessed value, doubling its distance from the bound. When the
        optimum is below the guess it is found and proven, without an incumbent; when it
        is not, the guess is a bound."""
        bpc = self.bpc
        if not self.available() or not math.isfinite(node.bound):
            return
        step = FIRST_GUESS * max(1.0, abs(node.bound))
        while bpc.remaining() > 0 and not bpc._prunable(node.bound):
            top = min(node.bound + step, bpc.upper)
            if not self._try(node, master, sol, top) or top >= bpc.upper:
                return
            step *= 2.0

    def at_node(self, node: "Node", master, sol) -> None:
        """Lists up to the incumbent, when the gap is small enough."""
        bpc = self.bpc
        if not self.available() or not math.isfinite(bpc.upper - node.bound):
            return
        if bpc.upper - node.bound <= self.gap and bpc.remaining() > 0:
            self._try(node, master, sol, bpc.upper)

    def _try(self, node: "Node", master, sol, top: float) -> bool:
        """Raises the bound of ``node`` by a MILP over the columns that solutions below
        ``top`` can use; whether there was a complete list."""
        bpc = self.bpc
        gap = top - node.bound
        got = self._list(node, master, sol, top) if gap <= self.gap else None
        done = None if got is None else self._solve(node, got[0])
        logger.debug(
            "enumeration up to %.10g (%.10g above the bound): %s columns, bound %s",
            top,
            gap,
            None if got is None else len(got[0]),
            None if done is None else done[0],
        )
        if got is None or done is None:
            self.gap = min(self.gap, SHRINK * gap)
            return False
        bpc.stats.enumerations += 1
        bound, x = done
        node.bound = max(node.bound, min(bound, got[1]))
        if x is not None:
            bpc.heuristics._complete(x, "enumeration")
        return True

    # ── the list ──────────────────────────────────────────────

    def _targets(self, top: float) -> tuple[float, float]:
        """``(last, dropped)``: solutions above ``last`` do not matter, and they cost at
        least ``dropped``: ``top``, or where a node can be closed."""
        bpc = self.bpc
        z = top
        if top >= bpc.upper:
            tol = max(bpc.cfg.abs_gap_tolerance, bpc.cfg.gap_tolerance * abs(top))
            z = top - tol
        if bpc.step <= 0:
            return z, z
        c0, step = bpc.ref.rows.c0, bpc.step
        k = math.ceil((z - c0) / step - 1e-6)
        while top >= bpc.upper and not bpc._prunable(c0 + k * step):
            k += 1
        return c0 + (k - 1) * step, c0 + k * step

    def _list(self, node: "Node", master, sol, top: float) -> tuple[list[Column], float] | None:
        from discopt.decomposition.dantzig_wolfe.bounds import clip_duals

        bpc = self.bpc
        keys = [*range(master.m0), *(id(r) for r in master.extra)]
        y = np.array([node.center.get(k, 0.0) for k in keys]) if node.center else sol.y
        y = bpc._repair(node, master, clip_duals(y, master.sense))
        reqs, res, losses = bpc._price(node, master, y, sol.mu, farkas=False, exact=True)
        low = bpc._bound(node, master, y, reqs, res, losses, farkas=False, farley=False)
        if not math.isfinite(low):
            return None
        last, dropped = self._targets(top)
        margin = 1e-7 * max(1.0, abs(top))
        out: dict[tuple[int, bytes], Column] = {}
        for g, req in enumerate(reqs):
            listing = getattr(bpc.pricer.oracle_for(req), "enumerate", None)
            z = res[g].bound
            if z is None or listing is None:
                return None
            pts = listing(req, last - low + z + losses[g] + margin, MOST_POINTS)
            if pts is None:
                return None
            C, c = req.block.coupling, req.block.c
            for x in pts:
                a = np.asarray(C @ x, dtype=np.float64).ravel()
                p = Column(g, x, float(c @ x), a)
                # Same rows, dearer: never needed. The cuts are left out of the MILP,
                # since every integral solution satisfies them.
                rows = [r.value(p) for r in node.rows]
                key = g, np.concatenate([a, rows]).tobytes()
                old = out.get(key)
                if old is None or p.cost < old.cost:
                    out[key] = p
            if len(out) > MOST_COLUMNS:
                return None
        return list(out.values()), dropped

    # ── the MILP ──────────────────────────────────────────────

    def _solve(self, node: "Node", cols: list[Column]) -> tuple[float, np.ndarray | None] | None:
        """A certified bound over ``cols`` and the best point found."""
        from discopt.solvers import SolveStatus, lp_backend

        bpc, ref = self.bpc, self.bpc.ref
        ns, ncls = ref.static_cols.size, len(ref.classes)
        top = [sp.csr_matrix(ref.A_static)]
        if node.rows:
            stat: list[Any] = [getattr(r, "static", np.zeros(ns)) for r in node.rows]
            top.append(sp.csr_matrix(np.array(stat).reshape(len(node.rows), ns)))
        top.append(sp.csr_matrix((ncls, ns)))
        lam = [
            np.concatenate([p.a, [r.value(p) for r in node.rows], np.eye(ncls)[p.cls]])
            for p in cols
        ]
        m = ref.b.size + len(node.rows) + ncls
        body = [sp.csc_matrix(np.array(lam[s : s + 1000]).T) for s in range(0, len(lam), 1000)]
        A = sp.csr_matrix(sp.hstack([sp.vstack(top), *body])) if body else sp.vstack(top).tocsr()
        sense = [*ref.sense, *(r.sense for r in node.rows), *["=="] * ncls]
        rhs = np.concatenate([ref.b, [r.rhs for r in node.rows], bpc.K])
        assert A.shape == (m, ns + len(cols)) and len(sense) == m
        eq = np.array([s == "==" for s in sense])
        le = np.flatnonzero(~eq)
        sg = np.array([-1.0 if sense[i] == ">=" else 1.0 for i in le])
        c = np.concatenate([ref.rows.c[ref.static_cols], [p.cost for p in cols]])
        integer = np.concatenate([ref.rows.integer[ref.static_cols], np.ones(len(cols), bool)])
        bounds = list(zip(node.static_lb.tolist(), node.static_ub.tolist()))
        bounds += [(0.0, float(bpc.K[p.cls])) for p in cols]
        # The bound is reported, so this is the engine whose bound is certified.
        milp = lp_backend.get_milp_solver(backend="simplex")
        res = milp(
            c,
            A_ub=sp.csr_matrix(sp.diags(sg) @ A[le]) if le.size else None,
            b_ub=sg * rhs[le] if le.size else None,
            A_eq=A[np.flatnonzero(eq)],
            b_eq=rhs[eq],
            bounds=bounds,
            integrality=integer.astype(np.int32),
            time_limit=max(0.05, bpc.remaining()),
            gap_tolerance=0.1 * bpc.cfg.gap_tolerance,
            max_nodes=MOST_NODES,
        )
        if res.status == SolveStatus.INFEASIBLE:
            return math.inf, None
        if res.status == SolveStatus.ERROR or res.bound is None or not math.isfinite(res.bound):
            return None
        bound, x = float(res.bound) + ref.rows.c0, None
        if res.x is not None:
            v = np.asarray(res.x)
            bound -= MILP_BOUND_SLACK * float(np.abs(c) @ np.abs(v))
            take = [(p, int(round(w))) for p, w in zip(cols, v[ns:]) if w > 0.5]
            x = bpc.heuristics._assemble(take, v[:ns])
        return bpc._round(bound), x


__all__ = ["Enumeration"]
