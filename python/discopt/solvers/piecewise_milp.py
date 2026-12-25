"""Piecewise relaxation MILP of a native-kernel spec (#2894).

The native spatial kernel bounds a node by an LP: McCormick envelopes of every lifted
term, integrality relaxed. On a model whose difficulty is mostly its integer part the
tree then has to find every integer decision by branching, one LP at a time, with none
of a MILP solver's presolve, cuts, conflict analysis or restarts. This module hands that
part to the in-house MILP engine: :class:`PiecewiseRelaxation` keeps the spec's
integrality and its linear rows, relaxes each lifted term over the root box, and
:meth:`PiecewiseRelaxation.solve` solves the result as a MILP. Its dual bound is a valid
lower bound on the spec's optimum and its point is a good start for a local solve.

:meth:`PiecewiseRelaxation.refine` then tightens the terms the last point violates:

* a product ``w = A * B`` gets breakpoints on one of the two affine forms, and its
  McCormick rows are written per piece (the disaggregated, i.e. convex-hull, form:
  Nagarajan et al., "An adaptive, multivariate partitioning algorithm for global
  optimization of nonconvex programs", J. Glob. Optim. 74, 2019);
* a univariate ``w = f(t)`` gets a tangent on its convex side and breakpoints (one
  secant per piece) on the other.

Every row holds at every point of the spec (the pieces cover the root interval), so each
round's bound is valid by itself and the best over the rounds is kept.

Everything here is in the kernel's internal units: minimize ``c @ x``, no objective
constant. Columns ``0 .. n_cols-1`` are the spec's own.
"""

from __future__ import annotations

import math
import time
from typing import Callable, NamedTuple, Optional

import numpy as np
import scipy.sparse as sp

from discopt.solvers import MILPResult, SolveStatus

#: The kernel's infinity sentinel (``INF`` in the Rust LP layer), and the magnitude past
#: which a form's range is treated as unbounded (no rows are written over it).
_INF = 1e20
_RANGE_MAX = 1e9
#: Relative outward shift of every row written here, for the rounding in its data.
_ROW_EPS = 1e-10
#: A term violated by less than this (absolute) is not refined.
_VIOL_TOL = 1e-6
#: :meth:`PiecewiseRelaxation.local_solve`: the first penalty weight, in units of the
#: largest cost, and the first trust radius, as a share of each column's width. From a
#: weight of 1 or 10 two of twelve measured starts ended at infeasible stationary points
#: that 100 left.
_SLP_PENALTY = 100.0
_SLP_RADIUS = 0.2
_SLP_MAX_ITER = 60
#: Simplex pivots one local solve may spend over all its LPs (an operation count, not a
#: clock: #912). The most a measured start needed is about 150,000 (johnall, 2.5 s).
_SLP_MAX_PIVOTS = 200_000


class Form(NamedTuple):
    """The affine form ``cst + sum(coeffs * x[cols])``."""

    cols: tuple[int, ...]
    coeffs: tuple[float, ...]
    cst: float

    def at(self, x) -> float:
        return self.cst + float(sum(a * x[j] for j, a in zip(self.cols, self.coeffs)))


class _Atom(NamedTuple):
    """``f`` with derivative ``df``, convex (``curv = 1``) or concave (``-1``) on
    ``[lo, hi]``."""

    f: Callable[[float], float]
    df: Callable[[float], float]
    curv: int


def _pow_atom(p: float, lo: float, hi: float) -> Optional[_Atom]:
    is_int = float(p).is_integer()
    if p in (0.0, 1.0):
        return None
    if is_int and p >= 2 and int(p) % 2 == 0:
        curv = 1
    elif lo > 0.0 or (lo == 0.0 and p > 0):
        curv = 1 if p > 1 or p < 0 else -1
    elif is_int and (hi < 0.0 or (hi == 0.0 and p > 0)):
        # t^p for t < 0: p(p-1) t^(p-2), whose sign is that of (-1)^p for p outside (0, 1).
        curv = 1 if int(p) % 2 == 0 else -1
    else:
        return None
    q: float | int = int(p) if is_int else float(p)
    return _Atom(lambda t: float(t) ** q, lambda t: q * float(t) ** (q - 1), curv)


def _atom(code: int, p: float, lo: float, hi: float) -> Optional[_Atom]:
    """The atom ``code`` (the kernel's ``uni_meta`` encoding) on ``[lo, hi]``, or
    ``None`` where it has no single curvature there or is not handled."""
    if code == 0:
        return _pow_atom(p, lo, hi)
    if code == 1:
        return _Atom(math.exp, math.exp, 1) if hi <= 100.0 else None
    if code in (2, 3, 4):
        k = {2: 1.0, 3: 1.0 / math.log(10.0), 4: 1.0 / math.log(2.0)}[code]
        return _Atom(lambda t: k * math.log(t), lambda t: k / t, -1) if lo > 0.0 else None
    if code == 5:
        return _pow_atom(0.5, lo, hi)
    if code == 6:
        if hi > 100.0 or p == 0.0:
            return None
        return _Atom(lambda t: p * math.exp(t), lambda t: p * math.exp(t), 1 if p > 0 else -1)
    if code == 12:
        return _Atom(math.expm1, math.exp, 1) if hi <= 100.0 else None
    return None


class _Rows:
    """Row accumulator over a growing set of columns."""

    def __init__(self, lo, hi, integ):
        self.lo, self.hi, self.integ = list(lo), list(hi), list(integ)
        self.ub: list[tuple[dict, float]] = []
        self.eq: list[tuple[dict, float]] = []

    def new(self, lo, hi, integ=0) -> int:
        self.lo.append(lo)
        self.hi.append(hi)
        self.integ.append(integ)
        return len(self.lo) - 1

    def le(self, row: dict, rhs: float) -> None:
        self.ub.append((row, rhs))

    def under(self, row: dict, rhs: float, scale: float) -> None:
        """``row <= rhs``, shifted outward for rounding in data of size ``scale``."""
        self.ub.append((row, rhs + _ROW_EPS * max(1.0, abs(scale))))

    @staticmethod
    def add(row: dict, form: Form, s: float) -> float:
        """Add ``s * form`` to ``row``; returns the constant part."""
        for j, a in zip(form.cols, form.coeffs):
            row[j] = row.get(j, 0.0) + s * a
        return s * form.cst


def _csr(rows: list[tuple[dict, float]], n: int):
    ptr = np.cumsum([0] + [len(r) for r, _ in rows])
    cols = np.fromiter((j for r, _ in rows for j in r), dtype=np.int64, count=int(ptr[-1]))
    vals = np.fromiter((v for r, _ in rows for v in r.values()), float, count=int(ptr[-1]))
    return sp.csr_matrix((vals, cols, ptr), shape=(len(rows), n)), np.array([b for _, b in rows])


class PiecewiseRelaxation:
    """See the module docstring. ``spec`` is ``solve_spatial_tree_py``'s structural
    keyword dict (:mod:`discopt._relax.spatial_producer`)."""

    def __init__(self, spec: dict):
        self.n = int(spec["n_cols"])
        self.c = np.asarray(spec["c"], dtype=np.float64)
        self.lo = np.asarray(spec["global_lo"], dtype=np.float64).copy()
        self.hi = np.asarray(spec["global_hi"], dtype=np.float64).copy()
        self.integ = np.asarray(spec["integrality"]).astype(bool).astype(np.int64)
        ptr = np.asarray(spec["fixed_row_ptr"], dtype=np.int64)
        self.A_fixed = sp.csr_matrix(
            (
                np.asarray(spec["fixed_coeffs"], dtype=np.float64),
                np.asarray(spec["fixed_cols"], dtype=np.int64),
                ptr,
            ),
            shape=(len(ptr) - 1, self.n),
        )
        self.b_fixed = np.asarray(spec["fixed_rhs"], dtype=np.float64)
        #: ``(w, A, B)`` products and ``(w, t, code, p)`` atoms with ``A != B``.
        self.products: list[tuple[int, Form, Form]] = []
        self.atoms: list[tuple[int, Form, int, float]] = []
        #: Lifted terms with no relaxation here (their column keeps only its box).
        self.n_skipped = 0
        self._read_terms(spec)
        #: Breakpoints per partitioned form; tangent points per atom.
        self.pieces: dict[Form, list[float]] = {}
        self.tangents: dict[int, list[float]] = {}
        self.uses: dict[Form, int] = {}
        for _, a, b in self.products:
            self.uses[a] = self.uses.get(a, 0) + 1
            self.uses[b] = self.uses.get(b, 0) + 1
        #: Best valid lower bound over the rounds.
        self.bound = -math.inf
        self.rounds = 0

    # -- reading the spec --------------------------------------------------------------

    def _read_terms(self, spec: dict) -> None:
        def col(j, a=1.0, cst=0.0) -> Form:
            return Form((int(j),), (float(a),), float(cst))

        def packed(s: str, t: int) -> Form:
            p = spec[f"blf_{s}_ptr"]
            u, v = int(p[t]), int(p[t + 1])
            merged: dict[int, float] = {}
            for j, a in zip(spec[f"blf_{s}_cols"][u:v], spec[f"blf_{s}_coeffs"][u:v]):
                merged[int(j)] = merged.get(int(j), 0.0) + float(a)
            return Form(tuple(merged), tuple(merged.values()), float(spec[f"blf_{s}_const"][t]))

        def product(w, a: Form, b: Form) -> None:
            if a == b:
                self.atoms.append((int(w), a, 0, 2.0))
            else:
                self.products.append((int(w), a, b))

        for t, w in enumerate(spec["blf_w"]):
            product(w, packed("a", t), packed("b", t))
        pexp = spec.get("term_pexp")
        for t, kind in enumerate(int(k) for k in spec["term_kind"]):
            w, i = int(spec["term_out"][t]), spec["term_i"][t]
            aff = col(i, spec["term_coeff"][t], spec["term_cst"][t])
            if kind == 0:
                product(w, col(i), col(spec["term_j"][t]))
            elif kind == 1:
                self.atoms.append((w, col(i), 0, float(spec["term_p"][t])))
            elif kind == 2:
                self.atoms.append((w, aff, 0, 2.0))
            elif kind == 3:
                self.atoms.append((w, aff, 5, 0.0))
            elif kind == 4:
                p = float(spec["term_p"][t] if pexp is None else pexp[t])
                self.atoms.append((w, aff, 0, p))
            else:
                self.n_skipped += 1
        uptr = spec.get("uni_ptr")
        if uptr is not None:
            meta = np.asarray(spec["uni_meta"], dtype=np.float64).reshape(-1, 4)
            for t in range(len(uptr) - 1):
                u, v = int(uptr[t]), int(uptr[t + 1])
                form = Form(
                    tuple(int(j) for j in spec["uni_cols"][u:v]),
                    tuple(float(a) for a in spec["uni_coeffs"][u:v]),
                    float(meta[t, 3]),
                )
                self.atoms.append((int(meta[t, 0]), form, int(meta[t, 1]), float(meta[t, 2])))

    def range(self, form: Form) -> Optional[tuple[float, float]]:
        """The form's range over the root box; ``None`` when (nearly) unbounded."""
        u = v = form.cst
        for j, a in zip(form.cols, form.coeffs):
            if self.lo[j] <= -_RANGE_MAX or self.hi[j] >= _RANGE_MAX:
                return None
            u += min(a * self.lo[j], a * self.hi[j])
            v += max(a * self.lo[j], a * self.hi[j])
        return (u, v) if -_RANGE_MAX < u <= v < _RANGE_MAX else None

    def _is_binary(self, form: Form) -> bool:
        j = form.cols[0] if len(form.cols) == 1 else -1
        return j >= 0 and bool(self.integ[j]) and self.hi[j] - self.lo[j] <= 1.0

    def _is_integral(self, form: Form) -> bool:
        return (
            form.cst.is_integer()
            and all(a.is_integer() for a in form.coeffs)
            and all(self.integ[j] for j in form.cols)
        )

    # -- building the MILP -------------------------------------------------------------

    def build(self, cutoff: Optional[float] = None):
        """``(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality)`` of the current round.
        ``cutoff`` adds ``c @ x <= cutoff``; the bound is then valid only for points
        that good."""
        r = _Rows(self.lo, self.hi, self.integ)
        seg = {}
        for form, pts in self.pieces.items():
            k = len(pts) - 1
            z = [r.new(0.0, 1.0, 1) for _ in range(k)]
            v = [r.new(min(0.0, pts[i]), max(0.0, pts[i + 1])) for i in range(k)]
            r.eq.append(({j: 1.0 for j in z}, 1.0))
            link = {j: -1.0 for j in v}
            e = r.add(link, form, 1.0)
            r.eq.append((link, -e))
            for i in range(k):
                r.le({v[i]: 1.0, z[i]: -pts[i + 1]}, 0.0)
                r.le({v[i]: -1.0, z[i]: pts[i]}, 0.0)
            seg[form] = (pts, z, v)
        for w, a, b in self.products:
            if a not in seg and b in seg:
                a, b = b, a
            ra, rb = self.range(a), self.range(b)
            if ra is not None and rb is not None:
                self._product_rows(r, w, a, b, ra, rb, seg.get(a))
        for t, (w, form, code, p) in enumerate(self.atoms):
            rng = self.range(form)
            if rng is not None:
                self._atom_rows(r, t, w, form, code, p, rng, seg.get(form))
        if cutoff is not None:
            r.le({int(j): float(self.c[j]) for j in np.flatnonzero(self.c)}, float(cutoff))
        n = len(r.lo)
        c = np.zeros(n)
        c[: self.n] = self.c
        A_new, b_new = _csr(r.ub, n)
        fixed = self.A_fixed.copy()
        fixed.resize((fixed.shape[0], n))
        A_ub = sp.vstack([fixed, A_new], format="csr")
        A_eq, b_eq = _csr(r.eq, n) if r.eq else (None, None)
        bounds = list(zip(r.lo, r.hi))
        return c, A_ub, np.concatenate([self.b_fixed, b_new]), A_eq, b_eq, bounds, np.array(r.integ)

    def _product_rows(self, r: _Rows, w, a: Form, b: Form, ra, rb, seg) -> None:
        (la, ua), (lb, ub) = ra, rb
        size = max(abs(la), abs(ua)) * max(abs(lb), abs(ub))
        if seg is None:
            for x, y, s in ((la, lb, 1), (ua, ub, 1), (la, ub, -1), (ua, lb, -1)):
                row = {w: -float(s)}
                e = r.add(row, b, s * x) + r.add(row, a, s * y)
                r.under(row, s * x * y - e, size)
            return
        pts, z, v = seg
        k = len(z)
        # y[i] = B on the piece i that is active, 0 on the others.
        y = [r.new(min(0.0, lb), max(0.0, ub)) for _ in range(k)]
        link = {j: -1.0 for j in y}
        e = r.add(link, b, 1.0)
        r.eq.append((link, -e))
        for i in range(k):
            r.le({y[i]: 1.0, z[i]: -ub}, 0.0)
            r.le({y[i]: -1.0, z[i]: lb}, 0.0)
        for s, at, yb in ((1, 0, lb), (1, 1, ub), (-1, 0, ub), (-1, 1, lb)):
            row = {w: -float(s)}
            for i in range(k):
                x = pts[i + at]
                row[y[i]], row[v[i]], row[z[i]] = s * x, s * yb, -s * x * yb
            r.under(row, 0.0, size)

    def _atom_rows(self, r: _Rows, t: int, w, form: Form, code, p, rng, seg) -> None:
        lo, hi = rng
        atom = _atom(code, p, lo, hi)
        if atom is None:
            return
        s = atom.curv  # s * f is convex: tangents below it, secants above it
        try:
            size = max(abs(atom.f(lo)), abs(atom.f(hi)))
            if not size < 1e15:
                return
            for q in [lo, 0.5 * (lo + hi), hi, *self.tangents.get(t, [])]:
                if q == 0.0 and atom.f is not math.exp and not self._smooth_at_zero(code, p):
                    continue
                g, fq = atom.df(q), atom.f(q)
                if not (abs(g) < 1e7 and abs(fq) < 1e15):
                    continue
                row = {w: -float(s)}
                e = r.add(row, form, s * g)
                r.under(row, s * (g * q - fq) - e, max(size, abs(g) * max(abs(lo), abs(hi))))

            def chord(u, v):
                return (
                    (atom.f(v) - atom.f(u)) / (v - u) if v - u > 1e-12 * max(1.0, abs(u)) else None
                )

            if seg is None:
                m = chord(lo, hi)
                if m is not None:
                    row = {w: float(s)}
                    e = r.add(row, form, -s * m)
                    r.under(row, s * (atom.f(lo) - m * lo) - e, max(size, abs(m * lo)))
                return
            pts, z, v = seg
            row = {w: float(s)}
            for i in range(len(z)):
                m = chord(pts[i], pts[i + 1])
                if m is None:
                    return
                row[v[i]] = -s * m
                row[z[i]] = -s * (atom.f(pts[i]) - m * pts[i])
            r.under(row, 0.0, size)
        except (OverflowError, ZeroDivisionError):
            return  # no finite row over this range: the term keeps its box

    @staticmethod
    def _smooth_at_zero(code, p) -> bool:
        return code in (1, 6, 12) or (code == 0 and p >= 1.0)

    # -- solving -----------------------------------------------------------------------

    def solve(
        self, time_limit: Optional[float], cutoff: Optional[float] = None, gap: float = 1e-4
    ) -> tuple[Optional[float], Optional[np.ndarray], MILPResult]:
        """One round: ``(bound, x, result)`` with ``bound`` this round's valid lower
        bound (``None`` when it proved none) and ``x`` its best point over the spec's
        columns. With ``cutoff``, an infeasible MILP proves the bound ``cutoff``.

        What the bound rests on, in the Rust driver (``bnb/milp_driver.rs``): a node's
        bound is the Neumaier-Shcherbina safe bound of its LP on the rows given here
        (``ns_node_bound_enabled``), not a vertex value, so its LP's feasibility
        tolerance does not enter it, whatever the size of the coefficients.
        ``INFEASIBLE`` comes only from a finished search on these same rows with no
        unresolved node (``decide_status``); presolve's own verdict is searched again on
        them, never returned. The shift below covers rounding, not a missing proof."""
        from discopt.solvers.milp_simplex import solve_milp

        c, A_ub, b_ub, A_eq, b_eq, bounds, integ = self.build(cutoff)
        res = solve_milp(
            c, A_ub, b_ub, A_eq, b_eq, bounds=bounds, integrality=integ,
            time_limit=time_limit, gap_tolerance=gap,
        )  # fmt: skip
        self.rounds += 1
        bound: Optional[float] = None
        if res.status == SolveStatus.INFEASIBLE:
            bound = cutoff
        elif res.bound is not None and math.isfinite(res.bound):
            bound = float(res.bound) if cutoff is None else min(float(res.bound), cutoff)
        if bound is not None:
            # For the rounding in the rows' data and in the bound; see the docstring.
            bound -= 1e-6 * max(1.0, abs(bound))
            self.bound = max(self.bound, bound)
        x = None if res.x is None else np.asarray(res.x, dtype=np.float64)[: self.n]
        return bound, x, res

    def local_solve(self, x0, time_limit: float) -> Optional[np.ndarray]:
        """A feasible point near ``x0`` with its integers rounded and fixed, or ``None``.

        Successive linear programming: each term is linearized at the current point with
        an exact (L1) penalty on its residual, inside a trust region on the columns the
        terms read. What is left of a blending, pooling or scheduling model once its
        integers are fixed is nearly an LP, and very degenerate: on MINLPLib
        ``crudeoil_lee2_07`` an interior-point solve from the same point took 14 to 22 s
        and this one 0.1 s, to the same value. The point is a candidate: the caller
        verifies it on the model.
        """
        from discopt.solvers.lp_simplex import solve_lp

        stop = time.perf_counter() + time_limit
        lo, hi = self.lo.copy(), self.hi.copy()
        ints = self.integ.astype(bool)
        lo[ints] = hi[ints] = np.clip(np.round(x0[ints]), lo[ints], hi[ints])
        # The rest of the box is left as it is: narrowed by the kernel's propagator, the
        # LPs were infeasible by less than a tolerance or failed (crudeoil_lee3_05).
        pinned = lo == hi
        x = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
        free = np.flatnonzero(~pinned)
        prods = self.products
        atoms = []
        for w, form, code, p in self.atoms:
            rng = self.range(form)
            atom = None if rng is None else _atom(code, p, *rng)
            if atom is None or self.n_skipped:
                return None  # a term this cannot evaluate
            assert rng is not None
            atoms.append((w, form, atom, *rng))
        n, k = self.n, len(prods) + len(atoms)
        read = np.array(
            sorted(
                {j for _, a, b in prods for f in (a, b) for j in f.cols}
                | {j for q in atoms for j in q[1].cols}
            ),
            dtype=np.int64,
        )
        width = np.minimum(hi - lo, 1e6)[read]
        A_ub, b_ub = self.A_fixed[:, free], self.b_fixed - self.A_fixed[:, pinned] @ lo[pinned]
        with np.errstate(invalid="ignore"):
            top = A_ub.maximum(0) @ hi[free] + A_ub.minimum(0) @ lo[free]
        kept = ~(top <= b_ub)  # a row no point of the box breaks constrains nothing
        A_ub, b_ub = A_ub[kept], b_ub[kept]
        A_ub = sp.hstack([A_ub, sp.csr_matrix((A_ub.shape[0], 2 * k))], format="csr")

        def residuals(x):
            out = [x[w] - a.at(x) * b.at(x) for w, a, b in prods]
            out += [x[w] - at.f(min(max(f.at(x), u), v)) for w, f, at, u, v in atoms]
            return np.asarray(out, dtype=np.float64)

        big = _SLP_PENALTY * max(1.0, float(np.abs(self.c).max(initial=0.0)))
        most = 1e8 * big
        radius, failed = _SLP_RADIUS, 0
        res = residuals(x)
        merit = float(self.c @ x) + big * float(np.abs(res).sum())
        pivots = _SLP_MAX_PIVOTS
        for _ in range(_SLP_MAX_ITER):
            left = stop - time.perf_counter()
            if left <= 0.0 or pivots <= 0:
                break
            rows: list[tuple[dict, float]] = []
            for w, a, b in prods:
                va, vb = a.at(x), b.at(x)
                row = {w: 1.0}
                e = _Rows.add(row, a, -vb) + _Rows.add(row, b, -va)
                rows.append((row, -va * vb - e))
            for w, f, at, u, v in atoms:
                t = min(max(f.at(x), u), v)
                if t == 0.0 and u == 0.0:  # a root's slope is infinite at 0
                    t = min(v, 1e-9)
                g = at.df(t)
                row = {w: 1.0}
                e = _Rows.add(row, f, -g)
                rows.append((row, at.f(t) - g * t - e))
            A, rhs = _csr(rows, n)
            size = np.maximum(1.0, abs(A[:, free]).max(axis=1).toarray().ravel())
            shrink, eye = sp.diags(1.0 / size), sp.identity(k, format="csr")
            low, high = lo.copy(), hi.copy()
            # Never below the LP's own feasibility tolerance, to which x is known.
            step = np.maximum(radius * width, 1e-6 * np.maximum(1.0, np.abs(x[read])))
            low[read] = np.maximum(low[read], x[read] - step)
            high[read] = np.minimum(high[read], x[read] + step)
            lp = solve_lp(
                np.concatenate([self.c[free] / big, size, size]),
                A_ub,
                b_ub,
                sp.hstack([shrink @ A[:, free], eye, -eye], format="csr"),
                (rhs - A[:, pinned] @ lo[pinned]) / size,
                bounds=list(zip(low[free], high[free])) + [(0.0, _INF)] * (2 * k),
                time_limit=left,
                max_iter=pivots,
                cold_dual=True,
            )
            pivots -= int(lp.iterations or 0)
            if lp.status != SolveStatus.OPTIMAL or lp.x is None or lp.objective is None:
                failed += 1
                if failed > 3:
                    break
                radius *= 0.25  # another LP from the same point
                continue
            y = lo.copy()
            y[free] = np.asarray(lp.x, dtype=np.float64)[: free.size]
            gain = merit - big * float(lp.objective) - float(self.c[pinned] @ lo[pinned])
            if gain < 1e-9 * max(1.0, abs(merit)):
                if np.abs(res).max(initial=0.0) <= 1e-7 or big >= most:
                    break
                big *= 10.0  # stationary for the penalty, not feasible
                radius = max(radius, _SLP_RADIUS)
                merit = float(self.c @ x) + big * float(np.abs(res).sum())
                continue
            res_y = residuals(y)
            merit_y = float(self.c @ y) + big * float(np.abs(res_y).sum())
            if merit_y < merit - 1e-4 * gain:
                x, res, merit = y, res_y, merit_y
                radius = min(1.0, 2.0 * radius)
            else:
                radius *= 0.25
                if radius < 1e-9:
                    break
        return x if np.abs(res).max(initial=0.0) <= _VIOL_TOL else None

    def violations(self, x) -> list[tuple[float, float, int, int]]:
        """``(|e|, e, kind, index)`` per term, largest first, ``e = w - term(x)``."""
        out = []
        for i, (w, a, b) in enumerate(self.products):
            e = float(x[w]) - a.at(x) * b.at(x)
            out.append((abs(e), e, 0, i))
        for i, (w, form, code, p) in enumerate(self.atoms):
            rng = self.range(form)
            atom = None if rng is None else _atom(code, p, *rng)
            if atom is None:
                continue
            assert rng is not None
            e = float(x[w]) - atom.f(min(max(form.at(x), rng[0]), rng[1]))
            out.append((abs(e), e, 1, i))
        out.sort(key=lambda q: -q[0])
        return out

    def refine(self, x, max_splits: int = 20) -> int:
        """Tighten the terms most violated at ``x``, at most ``max_splits`` of them by
        new pieces (a tangent adds no binary); returns how many were."""
        viol = self.violations(x)
        n = cuts = 0
        for mag, e, kind, i in viol:
            if n >= max_splits or mag < _VIOL_TOL or mag < 1e-3 * viol[0][0]:
                break
            if kind == 1:
                _, form, code, p = self.atoms[i]
                rng = self.range(form)
                assert rng is not None
                atom = _atom(code, p, *rng)
                assert atom is not None
                if atom.curv * e < 0:  # on the convex side: a tangent, no binaries
                    q = min(max(form.at(x), rng[0]), rng[1])
                    q = max(q, rng[0] + 1e-6 * (rng[1] - rng[0]))
                    seen = self.tangents.setdefault(i, [])
                    if all(abs(q - s) > 1e-9 * max(1.0, abs(q)) for s in seen):
                        seen.append(q)
                        cuts += 1
                    continue
                n += self._split(form, x)
                continue
            _, a, b = self.products[i]
            cand = [f for f in (a, b) if self.range(f) is not None and not self._is_binary(f)]
            if len(cand) == 0 or self.range(a) is None or self.range(b) is None:
                continue
            cand.sort(key=lambda f: (f not in self.pieces, -self.uses[f]))
            n += self._split(cand[0], x)
        return n + cuts

    def _split(self, form: Form, x) -> int:
        rng = self.range(form)
        assert rng is not None
        if rng[1] - rng[0] <= 1e-9:
            return 0
        pts = self.pieces.get(form, [rng[0], rng[1]])
        t = min(max(form.at(x), rng[0]), rng[1])
        i = max(0, min(len(pts) - 2, int(np.searchsorted(pts, t)) - 1))
        gap = pts[i + 1] - pts[i]
        if gap < 1e-7 * max(1.0, abs(t)):
            return 0
        if self._is_integral(form):
            new = [float(round(t))]
        else:
            new = [min(max(t, pts[i] + 0.1 * gap), pts[i + 1] - 0.1 * gap)]
        new = [q for q in new if all(abs(q - s) > 1e-9 * max(1.0, abs(q)) for s in pts)]
        if not new:
            return 0
        self.pieces[form] = sorted(pts + new)
        return 1


#: Tree seconds before the MILP is first tried: a model the tree closes sooner never
#: meets it.
TREE_FIRST_S = 3.0
#: Share of the time left that the first MILP may take, and that all of them together
#: may take while their bound leads the tree's.
FIRST_SHARE = 0.25
TOTAL_SHARE = 0.8
#: The rounds end once two in a row each closed less than this share of the gap.
STALL_SHARE = 0.01


class FloorHook:
    """``solve_spatial_tree_py(floor_hook=...)``: :class:`PiecewiseRelaxation` of
    ``spec`` solved, and refined, from inside the tree.

    Called with the tree's incumbent and global bound, it solves the relaxation MILP,
    hands each point to ``primal_hook`` (the tree's own local solve, which verifies what
    it returns) and refines, for as long as its bound leads the tree's and still moves;
    then it hands control back for good. A MILP stopped by its time slice is no proof
    that a longer one pays: the tree gets as much time as the call took, and the MILP
    comes back, with twice the slice, only if its bound still leads then. (Finishing it
    at once cost ``edgecross10-060`` 22 s for no movement, while the tree alone passed
    that bound.) ``deadline`` is on the ``time.perf_counter`` clock, ``gap`` relative.
    """

    def __init__(self, spec: dict, primal_hook, deadline: float, gap: float):
        self.spec = spec
        self.primal_hook = primal_hook
        self.deadline = deadline
        self.gap = gap
        self.stats: dict = {"calls": 0, "rounds": 0, "wall_s": 0.0, "points": 0}
        self.relax: Optional[PiecewiseRelaxation] = None
        self.slice_s = 0.0  # what one MILP may take
        self.budget_s = 0.0  # what all calls together may take

    def _local_solve(self, x, incumbent):
        """The MILP point made feasible by :meth:`PiecewiseRelaxation.local_solve`, then
        verified (or, where that did not converge, re-solved) by the tree's own hook."""
        room = self.deadline - time.perf_counter()
        y = self.relax.local_solve(x, room)
        return self.primal_hook(x if y is None else y, incumbent)

    def __call__(self, incumbent, global_bound):
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        left = max(0.0, self.deadline - t0)
        relax = self.relax
        if relax is None:
            relax = self.relax = PiecewiseRelaxation(self.spec)
            self.slice_s = FIRST_SHARE * left
            self.budget_s = TOTAL_SHARE * left
        elif not relax.bound > global_bound:
            return None, None, None  # the tree caught up by itself
        inc, best, stalled, again = incumbent, None, 0, False
        stop = t0 + min(self.budget_s - self.stats["wall_s"], TOTAL_SHARE * left)
        while (room := stop - time.perf_counter()) > 0.5:
            before = relax.bound
            _, x, res = relax.solve(min(self.slice_s, room), cutoff=inc, gap=self.gap)
            if x is not None and self.primal_hook is not None:
                got = self._local_solve(x, inc)
                if got is not None:
                    self.stats["points"] += 1
                    inc, best = float(got[0]), got
            if inc is not None and relax.bound >= inc - self.gap * abs(inc):
                break
            if not relax.bound > global_bound:
                break  # the tree does better
            if res.status not in (SolveStatus.OPTIMAL, SolveStatus.INFEASIBLE):
                again = self.slice_s < room
                self.slice_s *= 2.0
                break
            if inc is not None and math.isfinite(before):
                small = relax.bound - before < STALL_SHARE * (inc - before)
                stalled = stalled + 1 if small else 0
                if stalled == 2:
                    break
            if x is None or relax.refine(x) == 0:
                break
        self.stats["rounds"] = relax.rounds
        spent = time.perf_counter() - t0
        self.stats["wall_s"] += spent
        floor = relax.bound if math.isfinite(relax.bound) else None
        return floor, best, spent if again else None
