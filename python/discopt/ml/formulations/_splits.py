"""Separating the two sides of a tree split whose inputs are integer.

A tree is discontinuous at its splits, so the encodings hold the two sides
``a . x <= t`` and ``a . x > t`` apart by a band of half-width ``split_eps`` and give
up the points inside it (#1447). For a continuous input that costs a set of measure
zero. For an integer input it cost a whole value: ``x == 2`` was infeasible for a
split at ``2``, and the solve certified an optimum below the tree's own maximum.

There the band is not needed. ``a . x`` only takes values on a lattice ``g Z``, so
``a . x <= t`` is ``a . x <= g floor(t/g)`` and ``a . x > t`` is
``a . x >= g (floor(t/g) + 1)``, which excludes nothing and separates the sides by
``g``.

Decimal coefficients have no useful lattice as doubles (``0.1`` is a multiple of
``2**-55``, not of ``0.1``), and there a point *on* the threshold is common: ``x == 3``
for ``0.1 x <= 0.3``. A split that takes few values on the box is settled by listing
them (:func:`enumerated_split`). A fixed column (``lb == ub``) has one value, so it may
appear in such a split whatever its type.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

#: Most points of the box a split may read and still be settled by listing them.
_MAX_POINTS = 4096


def integer_feature_mask(integer_features, n_features: int) -> np.ndarray:
    """``integer_features`` as a boolean array of length ``n_features`` (``None``: none)."""
    if integer_features is None:
        return np.zeros(n_features, dtype=bool)
    mask = np.asarray(integer_features)
    if mask.dtype != bool or mask.shape not in ((), (n_features,)):
        raise ValueError(
            f"integer_features must be a bool or {n_features} bools, got dtype {mask.dtype} "
            f"and shape {mask.shape}"
        )
    return np.broadcast_to(mask, (n_features,)).copy()


def integer_split(
    a: np.ndarray, t: float, mask: np.ndarray, lb: np.ndarray, ub: np.ndarray, min_step: float
) -> tuple[float, float] | None:
    """``(lo, hi)``: over integer ``x`` in ``[lb, ub]``, ``a . x <= t`` exactly when
    ``a . x <= lo`` and ``a . x > t`` exactly when ``a . x >= hi``.

    ``None`` when the band must be used instead: a column of the split is not integer
    (``mask``), the lattice step is below ``min_step`` (the sides would be closer than
    the band holds them), or the tree's own double arithmetic for ``a . x`` could round
    across ``t``, so the exact lattice need not agree with ``predict``.
    """
    cols = np.flatnonzero(a)
    if cols.size == 0 or not np.all(mask[cols]) or not math.isfinite(t):
        return None
    coefs = [Fraction(float(a[j])) for j in cols]
    den = math.lcm(*(c.denominator for c in coefs))
    step = Fraction(math.gcd(*(int(c * den) for c in coefs)), den)
    if step < Fraction(min_step):
        return None
    exact_t = Fraction(t)
    k = math.floor(exact_t / step)
    lo, hi = step * k, step * (k + 1)
    # Every partial sum of ``a . x`` is a multiple of ``step`` no larger than
    # ``reach``; it is a double, hence computed exactly, when it fits in 53 bits.
    reach = sum(abs(c) * Fraction(max(abs(lb[j]), abs(ub[j]))) for c, j in zip(coefs, cols))
    if step.numerator.bit_length() + math.ceil(reach / step).bit_length() > 53:
        noise = Fraction(4 * (len(coefs) + 1) * np.finfo(float).eps) * (reach + abs(exact_t))
        if exact_t - lo <= noise or hi - exact_t <= noise:
            return None
    return float(lo), float(hi)


def enumerated_split(
    a: np.ndarray,
    t: float,
    mask: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    min_step: float,
    goes_left: Callable[[np.ndarray], bool],
) -> tuple[float, float] | None:
    """The pair of :func:`integer_split`, from every value ``a . x`` takes on the box.

    ``goes_left(x)`` is the tree's own test. It decides a point whose ``a . x`` is within
    rounding of ``t``, where another way of summing the terms could answer differently.

    ``None`` when a column of the split is neither integer nor fixed, when there are more
    than :data:`_MAX_POINTS` points, or when the two sides come closer than ``min_step``.
    """
    cols = np.flatnonzero(a)
    if not np.all(mask[cols] | (lb[cols] == ub[cols])) or not math.isfinite(t):
        return None
    fixed = lb[cols] == ub[cols]
    first = np.where(fixed, lb[cols], np.ceil(lb[cols]))
    sizes = [int(n) for n in np.where(fixed, 1.0, np.floor(ub[cols]) - first + 1.0)]
    count = math.prod(sizes)
    if min(sizes, default=1) < 1 or count > _MAX_POINTS:
        return None
    points = first + np.indices(sizes).reshape(cols.size, count).T
    sums = points @ a[cols]
    left = sums <= t
    reach = np.abs(points) @ np.abs(a[cols]) + abs(t)
    x = np.zeros(len(a))
    for i in np.flatnonzero(np.abs(sums - t) <= 4 * (cols.size + 1) * np.finfo(float).eps * reach):
        x[cols] = points[i]
        left[i] = goes_left(x)
    # A side nothing takes is put out of reach of the other.
    gap = max(1.0, min_step)
    lo = float(sums[left].max()) if left.any() else float(sums.min()) - gap
    hi = float(sums[~left].min()) if not left.all() else lo + gap
    return (lo, hi) if hi - lo >= min_step and hi > lo else None
