"""Certified interval enclosures of an implicit function ``y(u)``, ``F(u, y) = 0``.

Provenance
----------
The algorithm is a numpy translation of ``jaxglobal/implicit.py`` from jax-go
(https://github.com/jkitchin/jax-go), contributed by Roberto X. Jiménez J. in
jax-go pull request #99, "Implicit functions and backward Euler trajectories as
primitives" (2026) {cite:p}`Jimenez2026implicit`. jax-go is MIT-licensed,
Copyright (c) 2026 John R. Kitchin; the license text is in
``THIRD_PARTY_NOTICES.md``. What is carried over: the state enclosure
(Hansen-Sengupta sweep, then a Krawczyk test on an epsilon-inflated box, with
the contraction certificate ``q = ||I - R [F_y]||_inf < 1``), the
linear-system enclosure used for the sensitivities ``F_y S = -F_x``, and the
constants (8 Krawczyk steps, 4 linear-system steps, 10 % inflation). What
differs: interval values and Jacobians come from discopt's outward-rounded
:mod:`~discopt._relax.convexity.interval_ad` on a symbolic residual instead of a
jaxpr interpreter, the padding that jax-go applies only under ``safe=True`` is
always on here (a discopt bound must survive rounding), and the result feeds an
MCBox relaxation (:mod:`discopt._relax.mccormick_subgradient`) instead of
alphaBB.

What is guaranteed
------------------
:meth:`ImplicitBlock.enclose_state` returns a box that holds **every root of
``F(u, .)`` in ``Y``** for every ``u`` in the input box, certified or not. With
``ok=True`` it also proves that the root is unique in ``Y`` and that ``F_y`` is
nonsingular on the returned box (Krawczyk inclusion plus ``q < 1``); only then
are the sensitivities enclosed, because a slope needs ``y(u)`` to be one
differentiable branch over the whole box. The Newton point solve only chooses
the preconditioner ``R`` and the centre ``y_c``; no enclosure depends on its
accuracy (any nonsingular ``R`` is valid).

References: Krawczyk (1969); Moore (1977); Neumaier, *Interval Methods for
Systems of Equations* (1990), ch. 4-5; Rump (1983) for epsilon-inflation;
Stuber, Scott and Barton (2015) for implicit functions in global optimisation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from discopt._relax.convexity.interval import Interval

EPS = float(np.finfo(np.float64).eps)
TINY = float(np.finfo(np.float64).tiny)
#: Rounding margin in ulps per operation (jax-go's ``SAFE_K``). A dot product of
#: length ``p`` errs by at most ``gamma_p = p u / (1 - p u)`` of its magnitude sum
#: (Higham, *Accuracy and Stability*, Lemma 3.1, ``u = EPS / 2``); ``SAFE_K * EPS *
#: (p + 2)`` exceeds that by a factor of eight.
SAFE_K = 4.0
NEWTON_ITERS = 30
KRAWCZYK_ITERS = 8
LINSOLVE_ITERS = 4
#: Epsilon-inflation of the Krawczyk test box: relative to its width, absolute.
INFLATE, INFLATE_ABS = 0.1, 1e-12
#: Relative margin before an empty Gauss-Seidel intersection counts as a proof
#: that ``Y`` holds no root (jax-go's ``NO_ROOT_TOL``).
NO_ROOT_TOL = 1e-9
#: Slices per component in the range-exclusion shave of ``Y`` (not in jax-go):
#: a slice on which some ``[F_j]`` excludes 0 holds no root and is cut off.
SHAVE_SLICES = 16
#: Shave passes; each pass re-slices what the previous one kept.
SHAVE_ROUNDS = 4
#: Input boxes whose state enclosure each block remembers (`enclose_state_cached`).
_STATE_CACHE_SIZE = 256


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _pad(lo, hi, scale, count):
    """Widen ``[lo, hi]`` by the rounding error of ``count`` operations on magnitudes ``scale``."""
    m = SAFE_K * EPS * (count + 2) * np.asarray(scale, dtype=float) + (count + 2) * TINY
    return _down(lo - m), _up(hi + m)


def _pmat(R, lo, hi):
    """``R @ [lo, hi]`` for a point matrix ``R`` (m, p) and an interval matrix (p, k)."""
    c = 0.5 * (lo + hi)
    r = _up(np.maximum(hi - c, c - lo))  # [c - r, c + r] holds [lo, hi]
    aR = np.abs(R)
    mid = R @ c
    rad = aR @ r
    scale = aR @ (np.abs(c) + r)
    return _pad(mid - rad, mid + rad, scale + rad, R.shape[-1])


def _imat(Alo, Ahi, Blo, Bhi):
    """Interval matrix product ``[A] @ [B]``: (m, p) x (p, k) -> (m, k)."""
    a = (Alo[:, :, None], Ahi[:, :, None])
    b = (Blo[None, :, :], Bhi[None, :, :])
    with np.errstate(invalid="ignore"):
        ps = [np.nan_to_num(u * v, nan=0.0) for u in a for v in b]  # 0 * inf = 0 (interval rule)
    lo = np.sum(np.minimum(np.minimum(ps[0], ps[1]), np.minimum(ps[2], ps[3])), axis=1)
    hi = np.sum(np.maximum(np.maximum(ps[0], ps[1]), np.maximum(ps[2], ps[3])), axis=1)
    scale = np.sum(np.maximum.reduce([np.abs(p) for p in ps]), axis=1)
    return _pad(lo, hi, scale, Alo.shape[-1])


def _norm_inf_up(Clo, Chi) -> float:
    """Upper bound on ``max_{C in [C]} ||C||_inf``."""
    row = np.sum(np.maximum(np.abs(Clo), np.abs(Chi)), axis=-1)
    return float(_up(np.max(row) * (1.0 + SAFE_K * EPS * (Clo.shape[-1] + 2))))


def _eye_minus(Plo, Phi):
    """``I - [P]``, outward-rounded."""
    eye = np.eye(Plo.shape[-1])
    return _down(eye - Phi), _up(eye - Plo)


def _inflate(lo, hi, clo, chi):
    """``[lo - w, hi + w] cap [clo, chi]``, ``w = INFLATE * width + INFLATE_ABS * magnitude``."""
    w = INFLATE * (hi - lo) + INFLATE_ABS * (1.0 + np.abs(lo) + np.abs(hi))
    return np.maximum(lo - w, clo), np.minimum(hi + w, chi)


@dataclass
class StateEnclosure:
    """Result of :meth:`ImplicitBlock.enclose_state` on one input box."""

    lo: np.ndarray  # (m,) holds every root in Y, for every u in the box
    hi: np.ndarray
    ok: bool  # unique root in Y and F_y nonsingular on [lo, hi] (certificate)
    none: bool  # proved: Y holds no root for any u in the box


@dataclass
class BlockRelaxationData:
    """Everything the MCBox rule needs for one input box ``[ulo, uhi]``.

    ``state`` is always present. The slopes and the corner enclosures are present
    only when ``state.ok``: then ``S = dy/du`` lies in ``[s_lo, s_hi]`` on the whole
    box and ``y(ulo)`` / ``y(uhi)`` lie in the corner boxes.
    """

    ulo: np.ndarray
    uhi: np.ndarray
    state: StateEnclosure
    s_lo: Optional[np.ndarray] = None  # (m, n)
    s_hi: Optional[np.ndarray] = None
    at_lo: Optional[StateEnclosure] = None
    at_hi: Optional[StateEnclosure] = None


class ImplicitBlock:
    """A square system ``F(u, y) = 0`` with a state box ``Y = [y_lo, y_hi]``.

    ``residual(u, v)`` is called once, with ``u`` a list of ``n`` scalar
    expressions and ``v`` a vector variable of length ``m`` of a private scratch
    model, and must return ``m`` discopt expressions (``+ - * / **``,
    ``dm.exp``, ``dm.log``, ...). The block defines ``y(u)`` as the root of
    ``F(u, .)`` in ``Y``.
    """

    def __init__(self, residual: Callable, n: int, m: int, y_lo, y_hi, *, name: str = "implicit"):
        from discopt.modeling.core import Expression, Model, _wrap

        if n < 1 or m < 1:
            raise ValueError(
                f"an implicit block needs n >= 1 inputs and m >= 1 unknowns; got {n}, {m}"
            )
        self.n, self.m, self.name = int(n), int(m), name
        self._state_cache: "OrderedDict[tuple, StateEnclosure]" = OrderedDict()
        self.y_lo = np.broadcast_to(np.asarray(y_lo, dtype=float), (m,)).copy()
        self.y_hi = np.broadcast_to(np.asarray(y_hi, dtype=float), (m,)).copy()
        if not (np.all(np.isfinite(self.y_lo)) and np.all(np.isfinite(self.y_hi))):
            raise ValueError("the state box Y must be finite")
        if np.any(self.y_lo >= self.y_hi):
            raise ValueError("the state box Y must have y_lo < y_hi in every component")
        sm = Model(f"{name}_block")
        # The scratch bounds are never read: every evaluation passes its own box.
        self._U = sm.continuous("u", shape=(n,), lb=-1e19, ub=1e19)
        self._V = sm.continuous("v", shape=(m,), lb=self.y_lo, ub=self.y_hi)
        rows = residual([self._U[i] for i in range(n)], self._V)
        try:
            n_rows = len(rows)
        except TypeError as e:
            raise ValueError(
                f"residual must return a sequence of {m} expressions, got {type(rows).__name__}"
            ) from e
        if n_rows != m:
            raise ValueError(f"residual must return {m} entries, got {n_rows}")
        self.rows = [r if isinstance(r, Expression) else _wrap(r) for r in rows]
        self.model = sm

    # ------------------------------------------------------------ evaluation
    def interval(self, ulo, uhi, ylo, yhi):
        """``([F], [dF/du], [dF/dy])`` over ``[ulo, uhi] x [ylo, yhi]``, outward-rounded."""
        from discopt._relax.convexity.interval_ad import interval_hessian

        box = {
            self._U: Interval(np.asarray(ulo, float), np.asarray(uhi, float)),
            self._V: Interval(np.asarray(ylo, float), np.asarray(yhi, float)),
        }
        n, m = self.n, self.m
        Flo, Fhi = np.empty(m), np.empty(m)
        Glo, Ghi = np.empty((m, n + m)), np.empty((m, n + m))
        for i, row in enumerate(self.rows):
            ad = interval_hessian(row, self.model, box)
            Flo[i], Fhi[i] = float(ad.value.lo), float(ad.value.hi)
            Glo[i], Ghi[i] = np.asarray(ad.grad.lo, float), np.asarray(ad.grad.hi, float)
        return (Flo, Fhi), (Glo[:, :n], Ghi[:, :n]), (Glo[:, n:], Ghi[:, n:])

    def value(self, ulo, uhi, ylo, yhi):
        """``[F]`` over ``[ulo, uhi] x [ylo, yhi]`` only (no derivatives), outward-rounded."""
        from discopt._relax.convexity.interval_eval import evaluate_interval

        box = {
            self._U: Interval(np.asarray(ulo, float), np.asarray(uhi, float)),
            self._V: Interval(np.asarray(ylo, float), np.asarray(yhi, float)),
        }
        cache: dict = {}
        Flo, Fhi = np.empty(self.m), np.empty(self.m)
        for i, row in enumerate(self.rows):
            iv = evaluate_interval(row, self.model, box, cache)
            Flo[i], Fhi[i] = float(iv.lo), float(iv.hi)
        return Flo, Fhi

    def point(self, u, y):
        """``(F, F_u, F_y)`` at a point (midpoints of a point-box enclosure)."""
        (Fl, Fh), (Ul, Uh), (Yl, Yh) = self.interval(u, u, y, y)
        return 0.5 * (Fl + Fh), 0.5 * (Ul + Uh), 0.5 * (Yl + Yh)

    def newton(self, u, y0=None) -> Optional[np.ndarray]:
        """Projected Newton root of ``F(u, .)`` in ``Y`` (approximate; never a certificate)."""
        y = np.clip(
            0.5 * (self.y_lo + self.y_hi) if y0 is None else np.asarray(y0, float),
            self.y_lo,
            self.y_hi,
        )
        for _ in range(NEWTON_ITERS):
            F, _, Jy = self.point(u, y)
            if not (np.all(np.isfinite(F)) and np.all(np.isfinite(Jy))):
                return None
            try:
                step = np.linalg.solve(Jy, F)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(step)):
                return None
            y = np.clip(y - step, self.y_lo, self.y_hi)
            if np.max(np.abs(step)) <= 1e-14 * (1.0 + np.max(np.abs(y))):
                break
        return y

    # ------------------------------------------------------------ enclosures
    def shave(self, ulo, uhi, ylo, yhi):
        """``(lo, hi, empty)``: ``[ylo, yhi]`` with root-free end slices removed.

        Sound: a point of a removed slice has some ``F_j`` of one sign for every
        ``u`` in the box, so it is no root. ``empty`` means a whole component
        was removed, i.e. no root in ``[ylo, yhi]``. Not in jax-go: it is what
        lets the Gauss-Seidel step start when ``[F_y]`` on all of ``Y`` holds 0.
        """
        lo, hi = np.array(ylo, float), np.array(yhi, float)
        for _ in range(SHAVE_ROUNDS):
            w0 = hi - lo
            lo, hi, empty = self._shave_once(ulo, uhi, lo, hi)
            if empty:
                return lo, hi, True
            if np.all(hi - lo > 0.75 * w0):
                break
        return lo, hi, False

    def _shave_once(self, ulo, uhi, lo, hi):
        lo, hi = lo.copy(), hi.copy()
        for i in range(self.m):
            edges = np.linspace(lo[i], hi[i], SHAVE_SLICES + 1)
            edges[0], edges[-1] = lo[i], hi[i]
            keep = []
            for k in range(SHAVE_SLICES):
                slo, shi = lo.copy(), hi.copy()
                slo[i], shi[i] = edges[k], edges[k + 1]
                Flo, Fhi = self.value(ulo, uhi, slo, shi)
                keep.append(not bool(np.any((Flo > 0) | (Fhi < 0))))
            if not any(keep):
                return lo, hi, True
            first, last = keep.index(True), len(keep) - 1 - keep[::-1].index(True)
            lo[i], hi[i] = edges[first], edges[last + 1]
        return lo, hi, False

    def enclose_state(self, ulo, uhi) -> StateEnclosure:
        """Enclose every root of ``F(u, .)`` in ``Y`` for every ``u`` in ``[ulo, uhi]``."""
        ulo = np.asarray(ulo, float)
        uhi = np.asarray(uhi, float)
        m = self.m
        Ulo, Uhi = self.y_lo, self.y_hi
        Ylo, Yhi, empty = self.shave(ulo, uhi, self.y_lo, self.y_hi)
        if empty:
            return StateEnclosure(lo=self.y_lo.copy(), hi=self.y_hi.copy(), ok=False, none=True)
        uc = 0.5 * (ulo + uhi)
        yn = self.newton(uc, 0.5 * (Ylo + Yhi))
        if yn is None:
            yn = 0.5 * (Ylo + Yhi)
        try:
            _, _, Jy = self.point(uc, yn)
            R = np.linalg.inv(Jy)
            good = bool(np.all(np.isfinite(R)))
        except (np.linalg.LinAlgError, ValueError):
            R, good = np.eye(m), False
        ok = none = False
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            for _ in range(KRAWCZYK_ITERS):
                yc = np.clip(yn, Ylo, Yhi)
                Plo, Phi = _inflate(Ylo, Yhi, Ulo, Uhi)
                Flo, Fhi = self.value(ulo, uhi, yc, yc)
                _, _, (Jlo, Jhi) = self.interval(ulo, uhi, Plo, Phi)
                blo, bhi = (v[:, 0] for v in _pmat(R, Flo[:, None], Fhi[:, None]))
                Mlo, Mhi = _pmat(R, Jlo, Jhi)
                finite = bool(
                    np.all(np.isfinite(blo))
                    and np.all(np.isfinite(bhi))
                    and np.all(np.isfinite(Mlo))
                    and np.all(np.isfinite(Mhi))
                )
                if not finite:
                    break  # nothing more can be learned; Y_k still holds every root
                # Hansen-Sengupta sweep: every root in Y_k satisfies
                # M_ii (y_i - yc_i) = -b_i - sum_{j != i} M_ij (y_j - yc_j).
                Glo, Ghi = Ylo.copy(), Yhi.copy()
                for i in range(m):
                    off = np.arange(m) != i
                    plo, phi = _imat(
                        Mlo[i : i + 1],
                        Mhi[i : i + 1],
                        np.where(off, Glo - yc, 0.0)[:, None],
                        np.where(off, Ghi - yc, 0.0)[:, None],
                    )
                    nlo, nhi = _pad(
                        blo[i] + plo[0, 0],
                        bhi[i] + phi[0, 0],
                        abs(blo[i]) + abs(bhi[i]) + abs(plo[0, 0]) + abs(phi[0, 0]),
                        2,
                    )
                    dlo, dhi = Mlo[i, i], Mhi[i, i]
                    if not (dlo > 0 or dhi < 0):
                        continue
                    qs = np.array([nlo / dlo, nlo / dhi, nhi / dlo, nhi / dhi])
                    qlo, qhi = _pad(qs.min(), qs.max(), np.abs(qs).max(), 1)
                    new_lo, new_hi = _pad(
                        yc[i] - qhi, yc[i] - qlo, abs(yc[i]) + abs(qlo) + abs(qhi), 1
                    )
                    lo_i, hi_i = max(Glo[i], new_lo), min(Ghi[i], new_hi)
                    margin = NO_ROOT_TOL * (1.0 + max(abs(lo_i), abs(hi_i)))
                    if lo_i > hi_i + margin:
                        none = True
                    if lo_i <= hi_i:
                        Glo[i], Ghi[i] = lo_i, hi_i
                # Krawczyk test on E = (G inflated) cap P: T(u, E) is in
                # K = y_c - b + (I - M)(E - y_c).
                Elo, Ehi = _inflate(Glo, Ghi, Plo, Phi)
                Clo, Chi = _eye_minus(Mlo, Mhi)
                q = _norm_inf_up(Clo, Chi)
                Dlo, Dhi = (
                    v[:, 0] for v in _imat(Clo, Chi, (Elo - yc)[:, None], (Ehi - yc)[:, None])
                )
                Klo, Khi = _pad(
                    yc - bhi + Dlo,
                    yc - blo + Dhi,
                    np.abs(yc) + np.abs(bhi) + np.abs(blo) + np.abs(Dlo) + np.abs(Dhi),
                    3,
                )
                inside = bool(np.all(Klo >= Elo) and np.all(Khi <= Ehi))
                if good and not inside:
                    # Rump's epsilon-inflation retry (not in jax-go): the test box
                    # may be any E with G in E in Y, so grow it around K and test
                    # again with [M] re-evaluated on hull(E2, y_c).
                    E2lo, E2hi = _inflate(
                        np.minimum(Elo, Klo), np.maximum(Ehi, Khi), self.y_lo, self.y_hi
                    )
                    E2lo, E2hi = np.minimum(E2lo, yc), np.maximum(E2hi, yc)
                    _, _, (J2lo, J2hi) = self.interval(ulo, uhi, E2lo, E2hi)
                    M2lo, M2hi = _pmat(R, J2lo, J2hi)
                    if np.all(np.isfinite(M2lo)) and np.all(np.isfinite(M2hi)):
                        C2lo, C2hi = _eye_minus(M2lo, M2hi)
                        q = _norm_inf_up(C2lo, C2hi)
                        D2lo, D2hi = (
                            v[:, 0]
                            for v in _imat(C2lo, C2hi, (E2lo - yc)[:, None], (E2hi - yc)[:, None])
                        )
                        Klo, Khi = _pad(
                            yc - bhi + D2lo,
                            yc - blo + D2hi,
                            np.abs(yc) + np.abs(bhi) + np.abs(blo) + np.abs(D2lo) + np.abs(D2hi),
                            3,
                        )
                        inside = bool(np.all(Klo >= E2lo) and np.all(Khi <= E2hi))
                if good and inside and np.isfinite(q) and q < 1.0:
                    ok = True
                Nlo, Nhi = np.maximum(Glo, Klo), np.minimum(Ghi, Khi)
                if np.all(Nlo <= Nhi):
                    Ylo, Yhi = Nlo, Nhi
                else:
                    Ylo, Yhi = Glo, Ghi
        return StateEnclosure(lo=Ylo, hi=Yhi, ok=ok, none=none)

    def enclose_state_cached(self, ulo, uhi) -> StateEnclosure:
        """:meth:`enclose_state`, memoised on the exact input box (bounded LRU).

        The interval evaluator asks for the same box many times per node (every
        expression that contains the block); the enclosure is a pure function of
        ``(ulo, uhi)``, so a cache changes cost only.
        """
        key = (np.asarray(ulo, float).tobytes(), np.asarray(uhi, float).tobytes())
        hit = self._state_cache.get(key)
        if hit is not None:
            self._state_cache.move_to_end(key)
            return hit
        st = self.enclose_state(ulo, uhi)
        self._state_cache[key] = st
        if len(self._state_cache) > _STATE_CACHE_SIZE:
            self._state_cache.popitem(last=False)
        return st

    def relaxation_data(self, ulo, uhi) -> BlockRelaxationData:
        """State enclosure on ``[ulo, uhi]``, plus slopes and corners when certified."""
        ulo = np.asarray(ulo, float)
        uhi = np.asarray(uhi, float)
        st = self.enclose_state_cached(ulo, uhi)
        data = BlockRelaxationData(ulo=ulo, uhi=uhi, state=st)
        if not st.ok:
            return data
        _, (Ulo, Uhi), (Ylo, Yhi) = self.interval(ulo, uhi, st.lo, st.hi)
        # F_y S = -F_u  =>  S in enclose_linsolve([F_y], -[F_u])
        Slo, Shi, sok = enclose_linsolve(Ylo, Yhi, _down(-Uhi), _up(-Ulo))
        if not sok:
            return data
        at_lo = self.enclose_state_cached(ulo, ulo)
        at_hi = self.enclose_state_cached(uhi, uhi)
        if not (at_lo.ok and at_hi.ok):
            return data
        data.s_lo, data.s_hi, data.at_lo, data.at_hi = Slo, Shi, at_lo, at_hi
        return data


def enclose_linsolve(Alo, Ahi, Blo, Bhi, iters: int = LINSOLVE_ITERS):
    """``(S_lo, S_hi, ok)`` enclosing ``{A^{-1} B : A in [A], B in [B]}``.

    ``ok`` is True when ``q = ||I - mid([A])^{-1} [A]||_inf < 1``, which also
    proves every ``A`` in ``[A]`` nonsingular. Then every solution satisfies
    ``S = R B + (I - R A) S``, so column-wise ``||S_j|| <= ||(R [B])_j|| / (1 - q)``
    and ``S`` stays in ``(R [B] + C S_k) cap S_k``.
    """
    m = Alo.shape[-1]
    if not (np.all(np.isfinite(Alo)) and np.all(np.isfinite(Ahi))):
        return None, None, False
    if not (np.all(np.isfinite(Blo)) and np.all(np.isfinite(Bhi))):
        return None, None, False
    try:
        R = np.linalg.inv(0.5 * (Alo + Ahi))
    except np.linalg.LinAlgError:
        return None, None, False
    if not np.all(np.isfinite(R)):
        return None, None, False
    Clo, Chi = _eye_minus(*_pmat(R, Alo, Ahi))
    q = _norm_inf_up(Clo, Chi)
    if not (np.isfinite(q) and q < 1.0):
        return None, None, False
    Zlo, Zhi = _pmat(R, Blo, Bhi)
    beta = np.max(np.maximum(np.abs(Zlo), np.abs(Zhi)), axis=0, keepdims=True)
    beta = _up(beta / _down(1.0 - q) * (1.0 + SAFE_K * EPS * 4))
    Slo = np.broadcast_to(-beta, Zlo.shape).copy()
    Shi = np.broadcast_to(beta, Zhi.shape).copy()
    del m
    for _ in range(iters):
        CSlo, CShi = _imat(Clo, Chi, Slo, Shi)
        Nlo, Nhi = _pad(
            Zlo + CSlo, Zhi + CShi, np.abs(Zlo) + np.abs(Zhi) + np.abs(CSlo) + np.abs(CShi), 2
        )
        Tlo, Thi = np.maximum(Slo, Nlo), np.minimum(Shi, Nhi)
        keep = Tlo <= Thi
        Slo, Shi = np.where(keep, Tlo, Slo), np.where(keep, Thi, Shi)
    return Slo, Shi, True


def block_of(expr) -> Optional["ImplicitBlock"]:
    """The :class:`ImplicitBlock` behind an ``implicit(formulation="reduced")`` node."""
    fn = getattr(expr, "fn", None)
    return getattr(fn, "_discopt_implicit_block", None)


def input_box(cc, model, lb, ub):
    """Interval box ``[ulo, uhi]`` of a block node's inputs over the flat box ``[lb, ub]``.

    Returns ``(ulo, uhi)``, or a string naming why there is none (an input that is
    not scalar, or unbounded on this box); callers treat that as "no enclosure".
    Inputs may be arbitrary expressions: the box is discopt's interval evaluation of
    each argument, so it encloses every value the argument takes on ``[lb, ub]``.
    """
    from discopt._relax.convexity.interval_eval import evaluate_interval

    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    box = {}
    off = 0
    for v in model._variables:
        size = int(v.size)
        box[v] = Interval(
            lb[off : off + size].reshape(v.shape), ub[off : off + size].reshape(v.shape)
        )
        off += size
    if off != lb.size:
        return "node box does not match the model layout"
    ulo = np.empty(len(cc.args))
    uhi = np.empty(len(cc.args))
    cache: dict = {}
    for j, arg in enumerate(cc.args):
        iv = evaluate_interval(arg, model, box, cache)
        lo_j, hi_j = np.asarray(iv.lo, float), np.asarray(iv.hi, float)
        if lo_j.size != 1:
            return f"input {j} is not scalar"
        ulo[j], uhi[j] = float(lo_j.reshape(())), float(hi_j.reshape(()))
    if not (np.all(np.isfinite(ulo)) and np.all(np.isfinite(uhi))):
        return "an input is unbounded on this box"
    return ulo, uhi
