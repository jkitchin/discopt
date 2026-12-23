"""Cutting planes on the master.

*Robust* cuts are inequalities on the original variables: the separators of the default
solve path (c-MIR, which contains the flow-cover family, and minimal covers) run on the
coupling rows, plus clique cuts from the conflicts of set-packing and pair rows. In the
master a robust cut is one more coupling row, so pricing changes only in its costs. Rows
*inside* a block give no cut here: the convexified block already implies it.

For identical blocks the recovered point is the same for every member, so a cut is replaced
by its average over the cyclic shifts of the members. The shifts map feasible points to
feasible points, hence every shifted cut is valid, and so is their average, with the same
violation.

*Non-robust* cuts depend on whole columns: subset-row cuts (Jepsen et al. 2008) and the
4- and 5-row rank-1 cuts of Pecin et al. (2017), over the partitioning and packing rows.
They need an oracle that prices them; by default they are on only where one does so with
limited memory (routing).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import scipy.sparse as sp

from discopt.decomposition.dantzig_wolfe.branching import Recovered
from discopt.decomposition.dantzig_wolfe.columns import (
    Column,
    FeatureRow,
    LinearRow,
    RankOneCut,
)
from discopt.decomposition.dantzig_wolfe.problem import INF, Reformulation

MIN_VIOLATION = 1e-4
#: Above this many entries the dense row separators are skipped.
_DENSE_LIMIT = 20_000_000


def _coupling_leq(ref: Reformulation) -> tuple[sp.csr_matrix, np.ndarray]:
    parts, rhs = [], []
    for i, s in enumerate(ref.sense):
        row = ref.A[i]
        if s != ">=":
            parts.append(row)
            rhs.append(ref.b[i])
        if s != "<=":
            parts.append(-row)
            rhs.append(-ref.b[i])
    if not parts:
        return sp.csr_matrix((0, ref.rows.n)), np.zeros(0)
    return sp.csr_matrix(sp.vstack(parts)), np.array(rhs, dtype=np.float64)


def symmetrize(ref: Reformulation, coef: np.ndarray, rhs: float, name: str) -> LinearRow:
    """The cut ``coef x <= rhs`` averaged over the members of every class."""
    by: dict[int, np.ndarray] = {}
    for g, cls in enumerate(ref.classes):
        v = sum(coef[cols] for cols in cls.members) / cls.multiplicity
        if np.any(v):
            by[g] = np.asarray(v, dtype=np.float64)
    # The averages are rounded; loosen the row by more than that.
    slack = 1e-9 * max(1.0, abs(rhs))
    return LinearRow(by, coef[ref.static_cols].copy(), "<=", float(rhs) + slack, name)


class CliqueTable:
    """Conflicts ``x_i + x_j <= 1`` between binaries, from set-packing rows and rows with
    two binaries whose coefficients do not fit together."""

    def __init__(self, ref: Reformulation, max_row: int = 500) -> None:
        rows = ref.rows
        is_bin = rows.integer & (rows.lb >= 0) & (rows.ub <= 1)
        r, c = [], []
        for row in rows.rows:
            if row.vals is None or row.cols.size < 2 or row.cols.size > max_row:
                continue
            if not np.all(is_bin[row.cols]):
                continue
            for sign, applies in ((1.0, row.sense != ">="), (-1.0, row.sense != "<=")):
                if not applies:
                    continue
                v, rhs = sign * row.vals, sign * row.rhs
                room = rhs - float(np.minimum(v, 0.0).sum())
                big = row.cols[(v > 0) & (2 * v > room + 1e-9)]
                if big.size >= 2:
                    a, b = np.triu_indices(big.size, 1)
                    r.append(big[a])
                    c.append(big[b])
        self.graph = None
        if r:
            rr, cc = np.concatenate(r), np.concatenate(c)
            g = sp.coo_matrix((np.ones(rr.size), (rr, cc)), shape=(rows.n, rows.n))
            self.graph = sp.csr_matrix((g + g.T) > 0)

    def separate(self, x: np.ndarray, limit: int) -> list[tuple[np.ndarray, float]]:
        """Violated cliques grown greedily from every fractional variable."""
        if self.graph is None:
            return []
        frac = np.flatnonzero(x > 1e-6)
        frac = frac[np.argsort(-x[frac])][:300]
        adj = self.graph[frac][:, frac].toarray().astype(bool)
        out, seen = [], set()
        for s in range(frac.size):
            clique, common = [s], adj[s].copy()
            weight = float(x[frac[s]])
            for t in range(frac.size):
                if common[t]:
                    clique.append(t)
                    common &= adj[t]
                    weight += float(x[frac[t]])
            key = tuple(sorted(clique))
            if len(clique) >= 3 and weight > 1.0 + MIN_VIOLATION and key not in seen:
                seen.add(key)
                coef = np.zeros(x.size)
                coef[frac[list(key)]] = 1.0
                out.append((weight, key, coef))
        out.sort(key=lambda q: (-q[0], q[1]))
        return [(q[2], 1.0) for q in out[:limit]]


class RobustSeparator:
    """Robust cuts at a recovered point. Every cut is globally valid."""

    def __init__(self, ref: Reformulation) -> None:
        self.ref = ref
        self.A, self.b = _coupling_leq(ref)
        self.cliques = CliqueTable(ref)
        self._seen: set[bytes] = set()

    def separate(self, rec: Recovered, limit: int) -> list[LinearRow]:
        """Up to ``limit`` violated cuts, most violated (per unit norm) first."""
        from discopt._relax.cmir_cuts import separate_cmir
        from discopt._relax.cover_cuts import separate_cover_cuts

        rows, x = self.ref.rows, rec.x
        found: list[tuple[np.ndarray, float, str]] = []
        if self.A.shape[0] and self.A.shape[0] * self.A.shape[1] <= _DENSE_LIMIT:
            used = np.unique(self.A.indices)
            A = self.A[:, used].toarray()
            lb = np.where(rows.lb[used] <= -INF, -np.inf, rows.lb[used])
            ub = np.where(rows.ub[used] >= INF, np.inf, rows.ub[used])
            integer = rows.integer[used]
            xu = np.clip(x[used], lb, ub)
            for coef, rhs in separate_cmir(A, self.b, xu, lb, ub, integer, max_cuts=limit):
                full = np.zeros(rows.n)
                full[used] = coef
                found.append((full, float(rhs), "cmir"))
            is_bin = integer & (lb == 0) & (ub == 1)
            for C, rhs in separate_cover_cuts(A, self.b, xu, is_bin, max_cuts=limit, lb=lb, ub=ub):
                full = np.zeros(rows.n)
                full[used[sorted(C)]] = 1.0
                found.append((full, float(rhs), "cover"))
        found += [(c, r, "clique") for c, r in self.cliques.separate(x, limit)]
        scored = []
        for coef, rhs, name in found:
            norm = float(np.linalg.norm(coef))
            if norm == 0.0:
                continue
            row = symmetrize(self.ref, coef, rhs, name)
            key = np.round(np.concatenate([coef, [rhs]]) / norm, 9).tobytes()
            viol = float(coef @ x) - row.rhs
            if viol > MIN_VIOLATION * max(1.0, norm) and key not in self._seen:
                scored.append((viol / norm, key, row))
        scored.sort(key=lambda q: -q[0])
        out = []
        for _, key, row in scored[:limit]:
            if key not in self._seen:
                self._seen.add(key)
                out.append(row)
        return out


def packing_rows(ref: Reformulation) -> list[int]:
    """Coupling rows ``sum x (==, <=) 1`` with unit coefficients on nonnegative integers:
    in any integral master solution a column covers each at most once in total. Columns
    outside the blocks may appear with a nonnegative contribution: it only takes from the
    right-hand side."""
    out = []
    stat = ref.A_static.tocsr()
    lb, ub = ref.rows.lb[ref.static_cols], ref.rows.ub[ref.static_cols]
    for i, s in enumerate(ref.sense):
        lo, hi = ref.A.indptr[i], ref.A.indptr[i + 1]
        cols = ref.A.indices[lo:hi]
        if (
            s != ">="
            and ref.b[i] == 1.0
            and hi > lo
            and np.all(ref.A.data[lo:hi] == 1.0)
            and all(
                (a >= 0 and lb[j] >= 0) or (a <= 0 and ub[j] <= 0)
                for a, j in zip(
                    stat.data[stat.indptr[i] : stat.indptr[i + 1]],
                    stat.indices[stat.indptr[i] : stat.indptr[i + 1]],
                )
            )
            and np.all(ref.rows.integer[cols] & (ref.rows.lb[cols] >= 0))
        ):
            out.append(i)
    return out


def separate_rank1(
    rows: list[int], columns: list[Column], lam: np.ndarray, limit: int, seen: set
) -> list[FeatureRow]:
    """Violated 3-, 4- and 5-row rank-1 cuts at ``lam`` (the last two by extending the most
    violated triples)."""
    use = [(w, p) for w, p in zip(lam.tolist(), columns) if w > 1e-7 and not p.ray]
    if len(rows) < 3 or not use:
        return []
    w = np.array([q[0] for q in use])
    M = np.round(np.array([q[1].a[rows] for q in use]))  # columns x rows
    # Only rows met by a fractional column can be in a violated cut.
    frac = np.abs(w - np.round(w)) > 1e-7
    act = np.flatnonzero(np.any(M[frac] > 0, axis=0)) if frac.any() else np.zeros(0, int)
    if act.size < 3:
        return []

    def viol(idx, num, den) -> float:
        used = float(w @ np.floor(M[:, list(idx)] @ np.array(num) / den + 1e-9))
        return used - float(sum(num) // den)

    found: list[tuple[float, tuple[int, ...], tuple[int, ...], int]] = []
    for a in range(act.size - 2):
        ia = act[a]
        rest = act[a + 1 :]
        two = M[:, [ia]] + M[:, rest]
        for t in range(rest.size - 1):
            s = np.floor((two[:, [t]] + M[:, rest[t + 1 :]]) / 2.0 + 1e-9)
            v = w @ s - 1.0
            for q in np.flatnonzero(v > 0.02):
                found.append(
                    (float(v[q]), (int(ia), int(rest[t]), int(rest[t + 1 + q])), (1, 1, 1), 2)
                )
    found.sort(key=lambda q: (-q[0], q[1]))
    grown = []
    for _, tri, _, _ in found[:20]:
        for extra in act.tolist():
            if extra in tri:
                continue
            idx = (*tri, extra)
            for h in range(4):
                num = tuple(2 if k == h else 1 for k in range(4))
                gv = viol(idx, num, 3)
                if gv > 0.02:
                    grown.append((gv, idx, num, 3))
        for duo in combinations([e for e in act.tolist() if e not in tri][:12], 2):
            idx = (*tri, *duo)
            for num, den in (((1, 1, 1, 1, 1), 2), ((1, 1, 1, 1, 1), 3)):
                gv = viol(idx, num, den)
                if gv > 0.02:
                    grown.append((gv, idx, num, den))
    found += grown
    found.sort(key=lambda q: (-q[0], q[1]))
    out: list[FeatureRow] = []
    for _, idx, num, den in found:
        order = np.argsort(idx)
        key = (tuple(rows[idx[k]] for k in order), tuple(num[k] for k in order), den)
        if key in seen:
            continue
        seen.add(key)
        rhs = float(sum(num) // den)
        out.append(FeatureRow(RankOneCut(key[0], key[1], den, rhs), "<=", rhs, "rank1"))
        if len(out) >= limit:
            break
    return out


__all__ = [
    "CliqueTable",
    "RobustSeparator",
    "packing_rows",
    "separate_rank1",
    "symmetrize",
]
