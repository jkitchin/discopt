"""The restricted master LP: coupling rows, added rows, convexity rows, columns.

In full::

    min   sum_p cost_p lambda_p + c_s x_s
    s.t.  sum_p a_p lambda_p + A_s x_s  <sense>  b          (coupling)
          sum_p row(p) lambda_p + ...   <sense>  rhs         (cuts, branching rows)
          sum_{p in class g} lambda_p = K_g                  (convexity)

New columns enter an LP that stays factorized (``PersistentLp.add_cols`` in the Rust
simplex, ``Highs.addCols``). New rows, bounds and removed columns rebuild it from the last
basis, matched by row and column identity, so the rebuilt LP starts one dual step away.

An infeasible master returns a ray for Farkas pricing instead of big-M columns. The ray of
the simplex is checked against the master's own columns; one that does not check is
replaced by the duals of the phase-one LP.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

from discopt.decomposition.dantzig_wolfe.columns import Column, FeatureRow, LinearRow, positions
from discopt.decomposition.dantzig_wolfe.problem import INF, Reformulation
from discopt.decomposition.dantzig_wolfe.stabilization import Box


class RustLP:
    """The in-house simplex with in-place columns."""

    name = "rust"

    def __init__(self, A: sp.csc_matrix, b, c, lb, ub) -> None:
        from discopt._rust import PersistentLp

        A = sp.csc_matrix(A)
        self.m, self.n = A.shape
        self.c = np.asarray(c, dtype=np.float64)
        self._lp = PersistentLp(
            self.m,
            self.n,
            A.indptr.astype(np.int64),
            A.indices.astype(np.int64),
            A.data.astype(np.float64),
            np.asarray(b, dtype=np.float64),
            np.asarray(lb, dtype=np.float64),
            np.asarray(ub, dtype=np.float64),
        )

    def add_cols(self, A: sp.csc_matrix, c) -> None:
        """Columns with bounds ``[0, inf)``."""
        A = sp.csc_matrix(A)
        k = A.shape[1]
        self._lp.add_cols(
            A.indptr.astype(np.int64),
            A.indices.astype(np.int64),
            A.data.astype(np.float64),
            np.zeros(k),
            np.full(k, INF),
        )
        self.c = np.concatenate([self.c, np.asarray(c, dtype=np.float64)])
        self.n += k

    def solve(self, time_limit: float | None):
        """``(status, x, y)``; ``y`` is a dual, or a ray candidate when infeasible."""
        st, x, _, _ = self._lp.solve(self.c, time_limit_s=time_limit)
        return st, np.asarray(x), np.asarray(self._lp.dual())

    def basis(self):
        """``(status per column, basic column per row)`` or ``None``."""
        got = self._lp.basis()
        return None if got is None else (np.asarray(got[0]), np.asarray(got[1]))

    def set_basis(self, status, basic) -> bool:
        """Start from this basis; ``False`` when it does not fit."""
        return bool(self._lp.set_basis(np.asarray(status, np.int8), np.asarray(basic, np.int64)))


class HighsLP:
    """The same interface on one live ``Highs`` object."""

    name = "highs"

    def __init__(self, A: sp.csc_matrix, b, c, lb, ub) -> None:
        from discopt._optional_highs import require_highspy

        hs = require_highspy("DantzigWolfeConfig(master_engine='highs')")
        self._hs = hs
        A = sp.csc_matrix(A)
        self.m, self.n = A.shape
        h = hs.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("presolve", "off")
        h.setOptionValue("primal_feasibility_tolerance", 1e-9)
        h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        lp = hs.HighsLp()
        lp.num_col_, lp.num_row_ = self.n, self.m
        lp.col_cost_ = np.asarray(c, dtype=np.float64)
        lp.col_lower_ = np.where(np.asarray(lb) <= -INF, -hs.kHighsInf, lb)
        lp.col_upper_ = np.where(np.asarray(ub) >= INF, hs.kHighsInf, ub)
        lp.row_lower_ = lp.row_upper_ = np.asarray(b, dtype=np.float64)
        lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = self.n, self.m
        lp.a_matrix_.start_ = A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = A.indices.astype(np.int32)
        lp.a_matrix_.value_ = A.data.astype(np.float64)
        if h.passModel(lp) == hs.HighsStatus.kError:
            raise RuntimeError("HiGHS refused the Dantzig-Wolfe master LP")
        self._h = h

    def add_cols(self, A: sp.csc_matrix, c) -> None:
        """Columns with bounds ``[0, inf)``."""
        A = sp.csc_matrix(A)
        k = A.shape[1]
        st = self._h.addCols(
            k,
            np.asarray(c, dtype=np.float64),
            np.zeros(k),
            np.full(k, self._hs.kHighsInf),
            A.nnz,
            A.indptr[:-1].astype(np.int32),
            A.indices.astype(np.int32),
            A.data.astype(np.float64),
        )
        if st == self._hs.HighsStatus.kError:
            raise RuntimeError("HiGHS refused new columns of the Dantzig-Wolfe master")
        self.n += k

    def solve(self, time_limit: float | None):
        """See :meth:`RustLP.solve`."""
        from discopt._optional_highs import run_highs

        h, ms = self._h, self._hs.HighsModelStatus
        h.setOptionValue(
            "time_limit", 1e9 if time_limit is None else float(time_limit) + h.getRunTime()
        )
        run_highs(h)
        st = h.getModelStatus()
        if st == ms.kOptimal:
            s = h.getSolution()
            return "optimal", np.asarray(s.col_value), np.asarray(s.row_dual)
        if st == ms.kInfeasible:
            got = h.getDualRay()
            ray = np.asarray(got[2]) if len(got) > 2 and got[1] else np.zeros(0)
            return "infeasible", np.zeros(self.n), ray
        name = {ms.kUnbounded: "unbounded", ms.kTimeLimit: "iter_limit"}.get(st, "numerical")
        return name, np.zeros(self.n), np.zeros(0)

    def basis(self):
        """No basis is carried across rebuilds on this engine."""
        return None

    def set_basis(self, status, basic) -> bool:
        """See :meth:`basis`."""
        return False


def make_lp(engine: str, A, b, c, lb, ub):
    """The LP on ``engine`` (``"auto"`` is the in-house simplex)."""
    return (HighsLP if engine == "highs" else RustLP)(A, b, c, lb, ub)


@dataclass
class MasterSolution:
    """One solve of the restricted master. ``y`` covers coupling rows then added rows,
    ``mu`` the convexity rows. For ``"infeasible"`` they are a Farkas ray, checked."""

    status: str
    value: float = math.inf
    lam: Any = None
    static: Any = None
    y: Any = None
    mu: Any = None
    #: Total use of box-step columns.
    box: float = 0.0
    #: Total use of artificial columns.
    artificial: float = 0.0


def _side_by_side(parts: Sequence[Any], rows: int) -> sp.csc_matrix:
    """``hstack`` of CSC matrices without scipy's block machinery, which cost more than
    the LP of a small master."""
    ptr, at = [np.zeros(1, dtype=np.int64)], 0
    for p in parts:
        ptr.append(p.indptr[1:].astype(np.int64) + at)
        at += int(p.indptr[-1])
    return sp.csc_matrix(
        (
            np.concatenate([p.data for p in parts]),
            np.concatenate([p.indices for p in parts]),
            np.concatenate(ptr),
        ),
        shape=(rows, sum(p.shape[1] for p in parts)),
    )


def _diagonal(values: np.ndarray, rows: int) -> sp.csc_matrix:
    """``values`` on the diagonal of a matrix with ``rows >= len(values)`` rows."""
    k = values.size
    return sp.csc_matrix((values, np.arange(k), np.arange(k + 1)), shape=(rows, k))


class RestrictedMaster:
    """The restricted master of one node."""

    def __init__(
        self,
        ref: Reformulation,
        extra: Sequence[LinearRow | FeatureRow],
        columns: Sequence[Column],
        *,
        blocked: frozenset[int] = frozenset(),
        static_lb: np.ndarray,
        static_ub: np.ndarray,
        multiplicity: Sequence[float] | None = None,
        engine: str = "auto",
        warm: dict | None = None,
        artificial: float | None = None,
    ) -> None:
        self.ref = ref
        self.extra = list(extra)
        self.columns = list(columns)
        #: ``id`` of columns kept only for the basis: their upper bound is zero.
        self.blocked = set(blocked)
        self.static_lb, self.static_ub = static_lb, static_ub
        self.K = np.array(
            [g.multiplicity for g in ref.classes] if multiplicity is None else multiplicity,
            dtype=np.float64,
        )
        self.engine = engine
        self.m0 = ref.b.size
        self.sense = list(ref.sense) + [r.sense for r in self.extra]
        self.b = np.concatenate([ref.b, [r.rhs for r in self.extra]])
        self.rows_total = self.b.size + len(ref.classes)
        self.seconds = 0.0
        self.solves = 0
        self._lp: Any = None
        self.box: Box | None = None
        #: Price per unit of slack on every row; ``None``: no artificial columns.
        self.artificial = artificial
        self._build(warm)

    # layout of LP columns: static | logicals (one per row) | box-step pairs | artificials | lambda
    def _columns_matrix(self, cols: Sequence[Column]) -> sp.csc_matrix:
        parts = []
        for s in range(0, len(cols), 1000):  # dense in between, so a few at a time
            some = cols[s : s + 1000]
            at = positions(some)
            v = np.zeros((self.rows_total, len(some)))
            v[: self.m0] = np.array([c.a for c in some]).T
            for k, r in enumerate(self.extra):
                v[self.m0 + k] = r.values(some, at)
            for t, c in enumerate(some):
                if not c.ray:
                    v[self.b.size + c.cls, t] = 1.0
            parts.append(sp.csc_matrix(v))
        if not parts:
            return sp.csc_matrix((self.rows_total, 0))
        return parts[0] if len(parts) == 1 else _side_by_side(parts, self.rows_total)

    def _static_matrix(self) -> sp.csc_matrix:
        if self.static_lb.size == 0:
            return sp.csc_matrix((self.rows_total, 0))
        S = [self.ref.A_static]
        if self.extra:
            S.append(
                sp.csr_matrix(
                    np.array(
                        [
                            r.static if isinstance(r, LinearRow) else np.zeros(self.static_lb.size)
                            for r in self.extra
                        ]
                    ).reshape(len(self.extra), self.static_lb.size)
                )
            )
        S.append(sp.csr_matrix((len(self.ref.classes), self.static_lb.size)))
        return sp.csc_matrix(sp.vstack(S))

    def _build(self, warm: dict | None) -> None:
        ns, m = self.static_lb.size, self.rows_total
        self.A_static = self._static_matrix()
        sign = np.array([-1.0 if s == ">=" else 1.0 for s in self.sense] + [1.0] * self.K.size)
        slack_ub = np.array([0.0 if s == "==" else INF for s in self.sense] + [0.0] * self.K.size)
        parts = [self.A_static, _diagonal(sign, m)]
        c_box = u_box = np.zeros(0)
        if self.box is not None:
            # y_i <= center + width and y_i >= center - width, at a price of eps per unit.
            nb = self.b.size
            e = _diagonal(np.ones(nb), m)
            parts += [e, -e]
            c_box = np.concatenate(
                [self.box.center + self.box.width, -(self.box.center - self.box.width)]
            )
            u_box = np.full(2 * nb, self.box.eps)
        self._art = ns + m + c_box.size
        if self.artificial is not None:
            # Per row: `price` per unit of the row's largest coefficient.
            big = np.ones(m)
            for M in [self.ref.A_static, *(g.block.coupling for g in self.ref.classes)]:
                if M.shape[1]:
                    top = np.asarray(abs(sp.csr_matrix(M)).max(axis=1).todense()).ravel()
                    big[: self.m0] = np.maximum(big[: self.m0], top)
            e = _diagonal(np.ones(m), m)
            parts += [e, -e]
            c_box = np.concatenate([c_box, self.artificial / big, self.artificial / big])
            u_box = np.concatenate([u_box, np.full(2 * m, INF)])
        parts.append(self._columns_matrix(self.columns))
        A = _side_by_side(parts, m)
        c = np.concatenate(
            [
                self.ref.rows.c[self.ref.static_cols],
                np.zeros(m),
                c_box,
                [p.cost for p in self.columns],
            ]
        )
        lb = np.concatenate([self.static_lb, np.zeros(m + c_box.size + len(self.columns))])
        ub = np.concatenate(
            [
                self.static_ub,
                slack_ub,
                u_box,
                [0.0 if id(p) in self.blocked else INF for p in self.columns],
            ]
        )
        self.data = (A, np.concatenate([self.b, self.K]), c, lb, ub)
        self._first = ns + m + c_box.size
        self._lp = make_lp(self.engine, *self.data)
        if warm:
            self._load(warm)

    def _keys(self) -> list:
        ids: list = [("s", j) for j in range(self.static_lb.size)]
        ids += [("l", i) for i in range(self.m0)]
        ids += [("l", id(r)) for r in self.extra]
        ids += [("g", g) for g in range(self.K.size)]
        if self.box is not None:
            ids += [("b", i) for i in range(2 * self.b.size)]
        if self.artificial is not None:
            ids += [("a", i) for i in range(2 * self.rows_total)]
        ids += [("p", id(p)) for p in self.columns]
        return ids

    def _load(self, warm: dict) -> None:
        keys = self._keys()
        status = np.array([warm.get(k, 0) for k in keys], dtype=np.int8)
        # Rows the old basis did not know start with their logical basic.
        ns = self.static_lb.size
        for i in range(self.rows_total):
            if keys[ns + i] not in warm:
                status[ns + i] = 1
        basic = np.flatnonzero(status == 1)
        if basic.size == self.rows_total:
            self._lp.set_basis(status, basic)

    def warm_start(self) -> dict:
        """The last optimal basis keyed by row and column identity."""
        got = self._lp.basis()
        if got is None:
            return {}
        return dict(zip(self._keys(), got[0].tolist()))

    def add(self, cols: Sequence[Column]) -> int:
        """Append columns not yet in the master; returns how many."""
        have = {id(p) for p in self.columns}
        new = [c for c in cols if id(c) not in have]
        if new:
            more, cost, k = self._columns_matrix(new), [c.cost for c in new], len(new)
            self._lp.add_cols(more, cost)
            self.columns += new
            A, b, c, lb, ub = self.data
            self.data = (
                sp.hstack([A, more], format="csc"),
                b,
                np.concatenate([c, cost]),
                np.concatenate([lb, np.zeros(k)]),
                np.concatenate([ub, np.full(k, INF)]),
            )
        return len(new)

    def rebuild(
        self,
        *,
        keep=None,
        extra: Sequence[LinearRow | FeatureRow] = (),
        box: Any = ...,
        artificial: Any = ...,
    ) -> None:
        """Drop columns ``keep`` rejects (never a basic one), append rows, change the box or
        the price of the artificial columns."""
        warm = self.warm_start()
        if extra and self.box is not None and box is ...:
            box = None
        if extra and self.artificial is not None:
            artificial = None  # its columns are numbered by row
        if artificial is not ...:
            self.artificial = artificial
            if artificial is None:
                warm = {k: v for k, v in warm.items() if k[0] != "a"}
        if box is not ...:
            self.box = box
            warm = {k: v for k, v in warm.items() if k[0] != "b"}
        if keep is not None:
            self.columns = [p for p in self.columns if warm.get(("p", id(p)), 1) == 1 or keep(p)]
        if extra:
            self.extra += list(extra)
            self.sense += [r.sense for r in extra]
            self.b = np.concatenate([self.b, [r.rhs for r in extra]])
            self.rows_total = self.b.size + self.K.size
        self._build(warm)

    def box_active(self, sol: MasterSolution) -> bool:
        """Whether the box columns are part of the solution, so that its value is not the
        value of the master itself."""
        return self.box is not None and sol.box > 1e-9

    def solve(self, time_limit: float | None = None) -> MasterSolution:
        """Solve; an infeasible master comes back with a checked ray."""
        t0 = time.monotonic()
        try:
            return self._solve(time_limit)
        finally:
            self.seconds += time.monotonic() - t0
            self.solves += 1

    def _solve(self, time_limit: float | None) -> MasterSolution:
        st, x, y = self._lp.solve(time_limit)
        if st == "numerical":
            # Measured on lot-sizing masters after a branch: an infeasible LP that both the
            # in-house simplex and HiGHS 1.16 end as "unknown". Phase one decides it.
            y1 = self._phase_one_duals(time_limit)
            if y1 is not None:
                st, y = "infeasible", y1
            elif self.engine == "auto":
                from discopt._optional_highs import highs_available

                if highs_available():
                    self.engine = "highs"
                    self._build(None)
                    st, x, y = self._lp.solve(time_limit)
        ns, nb = self.static_lb.size, self.b.size
        if st == "optimal":
            lam = np.maximum(0.0, x[self._first :])
            static = np.clip(x[:ns], self.static_lb, self.static_ub)
            cost = np.array([p.cost for p in self.columns])
            c_s = self.ref.rows.c[self.ref.static_cols]
            val = self.ref.rows.c0 + float(cost @ lam) + float(c_s @ static)
            used = float(np.sum(np.abs(x[ns + self.rows_total : self._art])))
            art = float(np.sum(np.abs(x[self._art : self._first])))
            return MasterSolution("optimal", val, lam, static, y[:nb], y[nb:], used, art)
        if st == "infeasible":
            ray = self._checked_ray(y)
            if ray is None:
                ray = self._phase_one_duals(time_limit)
            if ray is None:
                return MasterSolution("numerical")
            return MasterSolution("infeasible", y=ray[:nb], mu=ray[nb:])
        return MasterSolution(st)

    def _checked_ray(self, y: np.ndarray) -> np.ndarray | None:
        """``y`` or ``-y`` scaled to unit size, when ``y b > max y A x`` over the box."""
        if y.size != self.rows_total or not np.all(np.isfinite(y)):
            return None
        top = float(np.max(np.abs(y), initial=0.0))
        if top == 0.0:
            return None
        A, b, _, lb, ub = self.data
        for s in (1.0, -1.0):
            r = s * y / top
            r[np.abs(r) < 1e-12] = 0.0
            w = A.T @ r
            w[np.abs(w) < 1e-9] = 0.0
            hi = np.where(w > 0, ub, lb)
            if np.any((np.abs(hi) >= INF) & (w != 0)):
                continue
            if float(r @ b) - float(w @ np.where(w != 0, hi, 0.0)) > 1e-9:
                return r
        return None

    def _phase_one_duals(self, time_limit: float | None) -> np.ndarray | None:
        A, b, _, lb, ub = self.data
        m = self.rows_total
        eye = sp.identity(m, format="csc")
        A1 = sp.hstack([A, eye, -eye], format="csc")
        c = np.concatenate([np.zeros(A.shape[1]), np.ones(2 * m)])
        lp = make_lp(
            self.engine,
            A1,
            b,
            c,
            np.concatenate([lb, np.zeros(2 * m)]),
            np.concatenate([ub, np.full(2 * m, INF)]),
        )
        st, x, y = lp.solve(time_limit)
        if st != "optimal" or float(c @ x) <= 1e-9:
            return None
        return self._checked_ray(y)

    def reduced_costs(self, sol: MasterSolution) -> np.ndarray:
        """``cost_p - y a_p - mu_g`` per column."""
        A, _, c, _, _ = self.data
        y = np.concatenate([sol.y, sol.mu])
        return np.asarray(c[self._first :] - A[:, self._first :].T @ y)


__all__ = ["HighsLP", "MasterSolution", "RestrictedMaster", "RustLP", "make_lp"]
