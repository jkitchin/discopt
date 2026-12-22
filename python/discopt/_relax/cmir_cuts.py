"""Aggregation / complemented mixed-integer rounding (c-MIR) cut separator.

discopt's existing single-row MIR (and GMI) plateau on the McCormick LP of an
integer-product MINLP: they separate a vertex but not the optimal face, so the
dual bound barely moves (see docs/dev/scip-gap-nvs-diagnosis.md). SCIP closes the
same instances with its ``aggregation`` separator — *multi-row complemented MIR*
(Marchand & Wolsey, "Aggregation and mixed integer rounding to solve MIPs",
Oper. Res. 2001). This module implements that procedure:

1. **Aggregation** — combine several ``a·x <= b`` rows with nonnegative weights into
   one valid mixed-integer row (here: each single row, plus dual-weighted and
   pairwise aggregations of the rows binding at the LP optimum).
2. **Bound substitution / complementation** — replace each variable by its distance
   from the *nearer* bound (``x_j - l_j`` or ``u_j - x_j``); the complementation
   choice is the extra degree of freedom plain MIR lacks and is what lets the cut
   reach the optimal face.
3. **Scaling + MIR** — divide by ``delta`` (1 and ``|a_j|`` for integer columns) and
   apply the MIR function, keeping the most violated valid cut.

Every produced inequality is a valid MIR inequality of a nonnegative aggregation of
valid rows, hence valid for the integer-feasible set; a small violation threshold
plus integer snapping keeps it from cutting a feasible point on floating-point
noise. The separator only ever tightens — it cannot change the optimum.
"""

from __future__ import annotations

from math import floor
from typing import Optional

import numpy as np

from discopt._relax._numeric import box_magnitude, row_roundoff_slack

_SNAP = 1e-9
_F0_LO, _F0_HI = 1e-4, 1 - 1e-4
_VIOL = 1e-5
_MAX_COEF = 1e7
_INT_BOUND_TOL = 1e-6


def _snap(v: np.ndarray) -> np.ndarray:
    r = np.round(v)
    return np.where(np.abs(v - r) <= _SNAP, r, v)


def _cmir_row(a, b, xstar, lb, ub, is_int) -> Optional[tuple[np.ndarray, float, float]]:
    """Complemented-MIR on one aggregated row ``a·x <= b``. Returns
    ``(coeffs, rhs, violation)`` for a cut ``coeffs·x <= rhs`` violated at
    ``xstar``, or ``None``.

    Every column with a nonzero coefficient is substituted by its distance from a
    FINITE bound it really has; a row with a nonzero coefficient on a column with
    no finite bound has no valid substitution and is declined (``None``). The
    integer columns' bounds must already be integral (``separate_cmir`` rounds
    them): ``y_j = x_j - l_j`` is integer only when ``l_j`` is (#2262).

    ``separate_cmir`` runs the Rust translation of this function,
    ``discopt._rust.cmir_rows_py`` (``crates/discopt-core/src/lp/cmir_row.rs``, #2303),
    which returns the same bits. This one is the reference it is tested against
    (``test_2303_cmir_rust_parity.py``): change both together."""
    a = _snap(np.asarray(a, dtype=np.float64))
    nz = np.abs(a) > 0.0
    has_lb = np.isfinite(lb)
    has_ub = np.isfinite(ub)
    if np.any(nz & ~has_lb & ~has_ub):
        return None
    # complement variables sitting nearer their upper bound -> y_j = u_j - x_j >= 0,
    # else y_j = x_j - l_j >= 0. y* is then small, which strengthens the MIR cut. A
    # column with only one finite bound is substituted against that one (#2262:
    # never against a bound the column does not have).
    comp = np.where(has_lb & has_ub, xstar > 0.5 * (lb + ub), has_ub & ~has_lb)
    comp &= nz
    lbz = np.where(has_lb, lb, 0.0)  # read only where ``~comp & nz`` (finite there)
    ubz = np.where(has_ub, ub, 0.0)  # read only where ``comp`` (finite there)
    atil = np.where(comp, -a, a)
    btil = float(b - np.sum(np.where(comp, a * ubz, np.where(nz, a * lbz, 0.0))))
    ystar = np.where(comp, ubz - xstar, np.where(nz, xstar - lbz, 0.0))

    deltas = [1.0]
    deltas += sorted(
        {abs(float(atil[j])) for j in range(len(a)) if is_int[j] and abs(atil[j]) > _SNAP}
    )
    best = None
    for d in deltas:
        if d < _SNAP:
            continue
        ar = _snap(atil / d)
        br = btil / d
        f0 = br - floor(br)
        if f0 < _F0_LO or f0 > _F0_HI:
            continue
        gamma = np.empty(len(a), dtype=np.float64)
        for j in range(len(a)):
            if is_int[j]:
                fj = ar[j] - floor(ar[j])
                gamma[j] = floor(ar[j]) + max(0.0, (fj - f0) / (1.0 - f0))
            else:
                gamma[j] = min(ar[j], 0.0) / (1.0 - f0)
        rhs = float(floor(br))
        if np.max(np.abs(gamma)) > _MAX_COEF:
            continue
        # A pairwise sum, not ``gamma @ ystar``: BLAS ``ddot``'s summation order depends
        # on the OpenBLAS kernel, and ``discopt._rust.cmir_rows_py`` reproduces numpy's
        # pairwise sum bit for bit (#2303).
        viol = float(np.sum(gamma * ystar)) - rhs
        # also require the cut to be (weakly) violated in y>=0 space: bounded width
        if viol > _VIOL and (best is None or viol > best[2]):
            best = (gamma.copy(), rhs, viol)
    if best is None:
        return None
    gamma, rhs, viol = best
    # un-complement back to x:  gamma·y = sum( comp? gamma_j(u_j-x_j) : gamma_j(x_j-l_j) )
    # A column with a zero row coefficient gets gamma_j = 0 (floor(0) for an integer,
    # min(0, 0) for a continuous), so it contributes nothing and needs no bound.
    gamma = np.where(nz, gamma, 0.0)
    cx = np.where(comp, -gamma, gamma)
    const = float(np.sum(np.where(comp, gamma * ubz, np.where(nz, -gamma * lbz, 0.0))))
    crhs = rhs - const
    # margin so floating-point error can't cut a feasible integer point
    margin = 1e-7 * (1.0 + float(np.abs(cx).sum()))
    return cx, crhs + margin, viol


def separate_cmir(
    A, b, xstar, lb, ub, is_int, *, max_cuts: int = 16, duals: Optional[np.ndarray] = None
):
    """Separate complemented-MIR cuts from ``A x <= b`` at ``xstar``.

    Aggregations tried: every single row; a dual-weighted aggregation of the rows
    binding at ``xstar`` (if ``duals`` given); and pairwise sums of binding rows.
    Returns a list of ``(coeffs, rhs)`` cuts ``coeffs·x <= rhs`` (most-violated
    first, de-duplicated), each valid for the integer-feasible set.

    ``lb``/``ub`` may be infinite: a row that puts weight on a column with no finite
    bound is skipped, and a column with one finite bound is complemented against it.
    Never substitute a placeholder for a missing bound -- the cut is then valid only
    inside that placeholder box (#2262)."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).ravel()
    xstar = np.asarray(xstar, dtype=np.float64).ravel()
    lb = np.asarray(lb, dtype=np.float64).ravel()
    ub = np.asarray(ub, dtype=np.float64).ravel()
    is_int = np.asarray(is_int, dtype=bool).ravel()
    m = A.shape[0]
    # #2262: the MIR step needs ``y_j = x_j - l_j`` (or ``u_j - x_j``) to be an
    # INTEGER for an integer column, which holds only for an integral bound. A box
    # tightened by FBBT over linear rows is not integral (the root-cut stage handed
    # ``x <= 0.445`` for an integer ``x``), and complementing against it produced
    # cuts that removed the true optimum -- a certified false bound. Rounding an
    # integer column's bounds inward is valid (the column is integer) and is what
    # makes the substitution exact. The tolerance rounds a bound within 1e-6 of an
    # integer OUTWARD, which only weakens. An empty rounded box means no
    # integer-feasible point; separating nothing is the sound answer there.
    lb = lb.copy()
    ub = ub.copy()
    _ilb = is_int & np.isfinite(lb)
    _iub = is_int & np.isfinite(ub)
    lb[_ilb] = np.ceil(lb[_ilb] - _INT_BOUND_TOL)
    ub[_iub] = np.floor(ub[_iub] + _INT_BOUND_TOL)
    if np.any(lb > ub):
        return []

    # #2788: each row carries the magnitudes its own arithmetic worked at, so the
    # substitution below can be charged for its rounding. An aggregation's magnitudes
    # are those of its terms, not of the (possibly cancelled) sums.
    abs_a, abs_b = np.abs(A), np.abs(b)
    rows: list[tuple[np.ndarray, float]] = []
    mags: list[tuple[np.ndarray, float]] = []
    # 1) single rows
    for r in range(m):
        rows.append((A[r], float(b[r])))
        mags.append((abs_a[r], float(abs_b[r])))
    # binding rows at xstar
    resid = b - A @ xstar
    binding = [r for r in range(m) if abs(resid[r]) < 1e-6]
    # 2) dual-weighted aggregation of binding rows
    if duals is not None and len(binding) > 1:
        w = np.asarray(duals, dtype=np.float64).ravel()
        if w.shape[0] == m:
            agg_a = np.zeros(A.shape[1])
            agg_b = 0.0
            mag_a = np.zeros(A.shape[1])
            mag_b = 0.0
            for r in binding:
                wr = abs(float(w[r]))
                agg_a += wr * A[r]
                agg_b += wr * b[r]
                mag_a += wr * abs_a[r]
                mag_b += wr * float(abs_b[r])
            rows.append((agg_a, agg_b))
            mags.append((mag_a, mag_b))
    # 3) pairwise aggregations of binding rows (bounded count)
    for ii in range(min(len(binding), 8)):
        for jj in range(ii + 1, min(len(binding), 8)):
            r1, r2 = binding[ii], binding[jj]
            rows.append((A[r1] + A[r2], float(b[r1] + b[r2])))
            mags.append((abs_a[r1] + abs_a[r2], float(abs_b[r1] + abs_b[r2])))

    found: list[tuple[float, tuple[float, ...], np.ndarray, float]] = []
    seen: set[tuple[int, ...]] = set()
    if not rows:
        return []
    # #2303: every row in one call to the Rust translation of ``_cmir_row``, which
    # returns the same bits (``test_2303_cmir_rust_parity.py``). The Python loop over
    # rows was ~85% of the NLP-BB root-cut stage. The first row on which ``_cmir_row``
    # would raise raises here too, with the same exception type.
    from discopt._rust import cmir_rows_py

    # #2788: MIR takes ``f0`` from ``b - sum(a_j bound_j)``. With ``a_j bound_j ~ 1e8``
    # that difference is off by ~1e-5 however small it is, and a fraction that lands on
    # the wrong side turned ``0.03 z <= 0.03001`` into ``z <= 0``. The MIR inequality of
    # ``a x <= b + e`` is valid whenever ``a x <= b`` is, so the rounding is added to the
    # rhs BEFORE the rounding step, not to the cut after it. Snapping a coefficient to an
    # integer (``_snap``) moves the row by at most ``(snapped - a) x`` over the box.
    big = box_magnitude(lb, ub)
    A_rows = np.array([a_row for a_row, _ in rows], dtype=np.float64)
    b_rows = np.array([b_row for _, b_row in rows], dtype=np.float64)
    mag_rows = np.array([ma for ma, _ in mags]) @ big + np.array([mb for _, mb in mags])
    b_rows = b_rows + row_roundoff_slack(mag_rows) + np.abs(_snap(A_rows) - A_rows) @ big
    results = cmir_rows_py(
        np.ascontiguousarray(A_rows),
        b_rows,
        np.ascontiguousarray(xstar),
        np.ascontiguousarray(lb),
        np.ascontiguousarray(ub),
        np.ascontiguousarray(is_int),
    )
    for res in results:
        if res is None:
            continue
        cx, crhs, viol = res
        # Undoing the substitution sums ``gamma_j bound_j``: the same rounding again.
        crhs += row_roundoff_slack(float(np.abs(cx) @ big) + abs(crhs))
        key = tuple(np.round(cx, 5))
        if key in seen:
            continue
        seen.add(key)
        found.append((viol, key, cx, crhs))
    found.sort(key=lambda t: -t[0])
    return [(cx, crhs) for _v, _k, cx, crhs in found[:max_cuts]]
