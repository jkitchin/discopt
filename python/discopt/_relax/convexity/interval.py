"""Sound interval arithmetic with outward rounding.

This module implements the interval arithmetic primitives used by the
box-local convexity certificate. The design goal is **soundness**: an
:class:`Interval` ``[lo, hi]`` returned by any operation must enclose
every possible result of the true computation on any point in its
arguments' intervals, *including* all floating-point roundoff errors.

Soundness is achieved by outward rounding after every arithmetic
operation:

* Lower endpoints are pushed toward ``-inf`` with ``np.nextafter``.
* Upper endpoints are pushed toward ``+inf`` with ``np.nextafter``.

This loses at most one ULP per operation and composes safely — the
resulting enclosure is always conservative. The implementation stays
in plain numpy (no JAX): interval arithmetic does not flow through a
differentiable tracer, and the per-constraint work is small enough
that the JAX overhead is not warranted.

References
----------
Moore, R. E. (1966). *Interval Analysis*. Prentice-Hall.
Neumaier, A. (1990). *Interval Methods for Systems of Equations*.
Cambridge University Press.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Union

import numpy as np

Number = Union[int, float, np.ndarray]


# ──────────────────────────────────────────────────────────────────────
# Outward rounding helpers
# ──────────────────────────────────────────────────────────────────────


def _round_down(x: Number) -> np.ndarray:
    """Push ``x`` one ULP toward ``-inf`` (sound lower bound).

    Accepts a scalar or ndarray; returns the matching shape. Zero and
    finite values are nudged toward -inf; infinities are left alone
    (``nextafter(-inf, -inf) = -inf``).
    """
    return np.nextafter(x, np.float64(-np.inf))


def _round_up(x: Number) -> np.ndarray:
    """Push ``x`` one ULP toward ``+inf`` (sound upper bound)."""
    return np.nextafter(x, np.float64(np.inf))


#: Library-result widening, in ulps beyond the one-ulp nudge: the same margin as
#: the Rust layer's ``presolve::directed::LIB_ULPS``. It is the *default* for a
#: library atom, and applies to every atom not measured faithful (see
#: :data:`ATOM_ULPS`).
LIB_ULPS = 4.0

#: Per-atom extra widening, in ulps beyond the one-ulp nudge of
#: :func:`_round_down`/:func:`_round_up`. ``0.0`` means the atom was measured
#: *faithful* (error under one ulp), so the one-ulp nudge alone is sound, and the
#: enclosure is bit-identical to the pre-``LIB_ULPS`` one. Anything else gets
#: :data:`LIB_ULPS`. Measured against a 50-digit mpmath reference (20k points per
#: atom, broad log-uniform sweeps over each domain, 2026-11-07). Max error in
#: ulps, macOS arm64 libm / glibc 2.41 aarch64 (numpy 2.4, scipy 1.17):
#:
#: * faithful on both: ``sqrt`` 0.50, ``log`` 0.50, ``exp`` 0.51 / 0.50,
#:   ``log1p`` 0.58 / 0.63, ``asin`` 0.63 / 0.51, ``atan`` 0.76 / 0.51;
#: * widened: ``sinh`` 0.505 / 1.52 (CI's x86_64 glibc measured 1.24),
#:   ``cosh`` 0.51 / 0.99 (too close to one ulp to rely on a one-ulp nudge),
#:   ``acos`` 0.92 / 0.52, ``asinh`` 0.98 / 1.16, ``tanh`` 1.15 / 1.17,
#:   ``softplus`` 1.20 / 1.38, ``atanh`` 1.24 / 1.49, ``acosh`` 1.42 / 1.52,
#:   ``tan`` 2.20 / 0.54, ``erf`` 2.37 / 2.36, ``expit`` 2.01 / 1.98 (plus its
#:   subnormal underflow, guarded separately in :func:`sigmoid`).
#:
#: An atom is kept faithful only if it measured below 0.8 ulp on every platform
#: measured. ``test_interval_atom_ulp_budget`` re-measures every entry on the
#: platform the suite runs on, so a libm worse than this table fails there
#: instead of silently cutting.
ATOM_ULPS: dict[str, float] = {
    "exp": 0.0,
    "log1p": 0.0,
    "atan": 0.0,
    "asin": 0.0,
    "expm1": LIB_ULPS,
    "sinh": LIB_ULPS,
    "cosh": LIB_ULPS,
    "acos": LIB_ULPS,
    "asinh": LIB_ULPS,
    "tanh": LIB_ULPS,
    "softplus": LIB_ULPS,
    "atanh": LIB_ULPS,
    "acosh": LIB_ULPS,
    "tan": LIB_ULPS,
    "erf": LIB_ULPS,
    "expit": LIB_ULPS,
}

#: Largest integer power ``Interval.__pow__`` takes by repeated multiplication.
_POW_LOOP_MAX = 64


def _lib_down(x: Number, ulps: float = LIB_ULPS) -> np.ndarray:
    """Sound lower bound on the exact value of a *library* result ``x``.

    Widens by ``ulps`` relative ulps plus one, like the Rust
    ``directed::lib_down``; ``ulps=0`` is exactly :func:`_round_down`.
    Infinities and NaN pass through unchanged.
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        w = np.where(np.isfinite(x), x - ulps * np.finfo(np.float64).eps * np.abs(x), x)
    return np.nextafter(w, np.float64(-np.inf))


def _lib_up(x: Number, ulps: float = LIB_ULPS) -> np.ndarray:
    """Upward twin of :func:`_lib_down`."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        w = np.where(np.isfinite(x), x + ulps * np.finfo(np.float64).eps * np.abs(x), x)
    return np.nextafter(w, np.float64(np.inf))


def _round_down_exact0(x: Number) -> np.ndarray:
    """:func:`_round_down`, but leaving an **exact zero** exactly zero (#957).

    ``nextafter(0.0, -inf)`` is ``-5e-324``. At every other magnitude "one
    ULP" is a negligible *relative* widening; at zero it crosses into the
    subnormal range and manufactures a coefficient ~300 orders of magnitude
    below everything else in the model. That value is still a sound
    enclosure, but it defeats downstream code that reasons about
    *magnitudes* — the motivating case was the coefficient-spread test in
    ``milp_relaxation``, which in its pre-#957 naive
    ``nz.max() / nz.min() > trigger`` form divided by the smallest nonzero
    entry and overflowed to ``inf`` on such a value.

    That consumer is no longer vulnerable, and this sentence used to read as
    though it still were: #957 hardened BOTH ends in one pass, so today
    ``_coefficient_spread_exceeds`` cross-multiplies instead of dividing *and*
    filters entries below ``_SUBNORMAL_FLOOR`` before measuring. The producer-
    side rule below is still worth having — a manufactured ``±5e-324`` is a
    magnitude-reasoning hazard for any consumer, not only that one — but it is
    a general precaution now, not a live bug being patched around, and reading
    it as the latter sends the next person hunting an overflow that cannot
    happen.

    Skipping the nudge is sound **only** where a floating-point result of
    exactly ``0`` implies the exact real result is ``0`` — i.e. where the
    producing operation cannot underflow to zero. That is a property of the
    operation, not of the value, so this variant is strictly opt-in: reach
    for :func:`_round_down`, which is sound unconditionally, unless the call
    site carries the argument for its own operation. ``exp`` is the
    counter-example that makes the distinction real, not theoretical:
    ``fl(exp(-800))`` is ``0.0`` while the exact value is ``3.6e-348 > 0``,
    so ``exp``'s upper endpoint must keep the nudge or the enclosure would
    exclude the true image.
    """
    return np.where(x == 0.0, np.float64(0.0), np.nextafter(x, np.float64(-np.inf)))


def _round_up_exact0(x: Number) -> np.ndarray:
    """:func:`_round_up`, but leaving an **exact zero** exactly zero (#957).

    The upward twin of :func:`_round_down_exact0`; the same opt-in rule and
    the same underflow caveat apply.
    """
    return np.where(x == 0.0, np.float64(0.0), np.nextafter(x, np.float64(np.inf)))


def _nan_corner_to_zero(x: Number) -> np.ndarray:
    """Replace ``NaN`` corner products with ``0``, preserving ±inf (C-36).

    Used by :meth:`Interval.__mul__`, where a NaN corner can arise *only*
    from ``0 * ±∞``, whose interval-convention value is ``0``. ``±inf`` is
    left untouched so genuine unbounded corners still dominate the min/max.
    """
    return np.nan_to_num(x, nan=0.0, posinf=np.inf, neginf=-np.inf)


def _mul_scalar(sl: float, sh: float, ol: float, oh: float) -> "Interval":
    """:meth:`Interval.__mul__` for two 0-d intervals, in Python floats (#2469).

    The same computation step for step: Python's float ``*`` is the IEEE-754
    double product numpy computes, ``0 * ±inf`` is NaN in both and is mapped to
    ``0`` the same way (C-36), the min/max of four non-NaN values are the same
    values (a signed zero can differ, and every rounding below maps ``±0`` to the
    same result), the #957 underflow test reads the same corners, and
    :func:`math.nextafter` is :func:`numpy.nextafter`. What it skips is the
    ``np.errstate`` context and a dozen 0-d ufunc calls: the native kernel's
    relaxation build makes one product enclosure per bilinear term (109,592 on
    ``hadamard_8``), and those cost ~67 us each, ~18 us of it entering
    ``np.errstate``. ``test_2469_interval_mul_scalar`` checks it against the array
    path bit for bit.
    """
    lo, hi = mul_scalar_floats(sl, sh, ol, oh)
    return Interval(np.float64(lo), np.float64(hi))


def mul_scalar_floats(sl: float, sh: float, ol: float, oh: float) -> tuple[float, float]:
    """The endpoints :func:`_mul_scalar` returns, as Python floats (#2469).

    ``uniform_relax._Builder.bounds`` folds a product of plain variables with this
    directly, skipping the reconstruct-and-evaluate walk that would land here anyway.
    """
    a = sl * ol
    b = sl * oh
    c = sh * ol
    d = sh * oh
    if a != a or b != b or c != c or d != d:
        a = 0.0 if a != a else a
        b = 0.0 if b != b else b
        c = 0.0 if c != c else c
        d = 0.0 if d != d else d
    lo = min(a, b, c, d)
    hi = max(a, b, c, d)
    if lo == 0.0 or hi == 0.0:
        underflowed = (
            (a == 0.0 and sl != 0.0 and ol != 0.0)
            or (b == 0.0 and sl != 0.0 and oh != 0.0)
            or (c == 0.0 and sh != 0.0 and ol != 0.0)
            or (d == 0.0 and sh != 0.0 and oh != 0.0)
        )
        if not underflowed:
            return (
                0.0 if lo == 0.0 else math.nextafter(lo, -math.inf),
                0.0 if hi == 0.0 else math.nextafter(hi, math.inf),
            )
    return math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)


# ──────────────────────────────────────────────────────────────────────
# Interval
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Interval:
    """Closed real interval ``[lo, hi]`` with numpy-array endpoints.

    Endpoints broadcast against each other and support element-wise
    operations. A degenerate interval ``lo == hi`` is allowed and
    represents a (floating-point) point value. Scalars are accepted
    and normalised to 0-d arrays in ``__post_init__``.
    """

    # ``__post_init__`` normalises both endpoints to contiguous
    # ``float64`` ndarrays. The runtime invariant is that both fields
    # are 0-d or higher ndarrays after construction; the annotation
    # is kept generic so callers can pass Python scalars or 0-d numpy
    # scalars without tripping strict type-checking.
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self) -> None:
        # Frozen dataclass: use object.__setattr__ to normalize inputs.
        #
        # This constructor is extremely hot — the interval AD / monotonicity
        # walkers build millions of tiny (mostly 0-d) intervals. The general
        # ``np.broadcast_arrays`` + ``np.ascontiguousarray`` + ``np.any`` path
        # dominates those walks, so the common case (both endpoints already
        # ``float64`` ndarrays of identical shape, which every internal
        # arithmetic result satisfies) takes a fast path that skips the
        # broadcasting machinery entirely. Soundness is unchanged: the
        # ``lo <= hi`` invariant is still validated.
        lo = self.lo
        hi = self.hi
        if type(lo) is not np.ndarray or lo.dtype != np.float64:
            lo = np.asarray(lo, dtype=np.float64)
        if type(hi) is not np.ndarray or hi.dtype != np.float64:
            hi = np.asarray(hi, dtype=np.float64)
        if lo.shape != hi.shape:
            # Differing shapes: broadcast to a common shape once and force
            # contiguity so downstream ops can assume shape agreement.
            lo, hi = np.broadcast_arrays(lo, hi)
            lo = np.ascontiguousarray(lo)
            hi = np.ascontiguousarray(hi)
        if lo.ndim == 0:
            # Scalar fast path: a direct comparison avoids the ``np.any``
            # ufunc-reduction wrapper that otherwise shows up by the million.
            if lo > hi:
                raise ValueError(f"Interval lo > hi: lo={lo}, hi={hi}")
        elif np.any(lo > hi):
            raise ValueError(f"Interval lo > hi: lo={lo}, hi={hi}")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def point(cls, x: Number) -> "Interval":
        """Degenerate interval ``[x, x]`` (exact floating-point point)."""
        arr = np.asarray(x, dtype=np.float64)
        return cls(arr, arr)

    @classmethod
    def from_bounds(cls, lb: Number, ub: Number) -> "Interval":
        """Construct an interval from separate lower and upper bounds."""
        return cls(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64))

    # ------------------------------------------------------------------
    # Basic queries
    # ------------------------------------------------------------------

    @property
    def width(self) -> np.ndarray:
        """Element-wise width ``hi - lo``."""
        # ``_exact0`` (#957): IEEE-754 subtraction of two doubles cannot
        # underflow to a false zero — the exact difference is a multiple of
        # ``2**-1074``, so it is either representable or nonzero-after-rounding.
        # ``fl(hi - lo) == 0`` therefore means the width really is zero.
        return _round_up_exact0(self.hi - self.lo)

    @property
    def mid(self) -> np.ndarray:
        """Element-wise midpoint (no rounding guarantee — diagnostic only)."""
        return 0.5 * (self.lo + self.hi)

    def contains_zero(self) -> np.ndarray:
        """Element-wise test for ``0 ∈ [lo, hi]``."""
        return (self.lo <= 0) & (self.hi >= 0)

    # ------------------------------------------------------------------
    # Arithmetic — always with outward rounding
    # ------------------------------------------------------------------

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __add__(self, other: Union["Interval", Number]) -> "Interval":
        # ``_exact0`` (#957): see :attr:`width` — a floating-point sum of two
        # doubles is zero only when the exact sum is zero, so there is no
        # underflow for the outward nudge to cover here.
        other = _as_interval(other)
        return Interval(
            _round_down_exact0(self.lo + other.lo), _round_up_exact0(self.hi + other.hi)
        )

    __radd__ = __add__

    def __sub__(self, other: Union["Interval", Number]) -> "Interval":
        other = _as_interval(other)
        return Interval(
            _round_down_exact0(self.lo - other.hi), _round_up_exact0(self.hi - other.lo)
        )

    def __rsub__(self, other: Union["Interval", Number]) -> "Interval":
        return _as_interval(other) - self

    def __mul__(self, other: Union["Interval", Number]) -> "Interval":
        other = _as_interval(other)
        if self.lo.ndim == 0 and other.lo.ndim == 0:
            return _mul_scalar(float(self.lo), float(self.hi), float(other.lo), float(other.hi))
        # The four corner products enclose the result on any sign
        # combination; pick element-wise min/max to handle all cases.
        #
        # A finite ``0`` endpoint times an infinite endpoint gives
        # ``0 * ±∞ = NaN`` in IEEE-754, and ``np.minimum``/``np.maximum``
        # then propagate that NaN, collapsing the interval to ``[NaN, NaN]``
        # (C-36). By the interval-multiplication convention the product of a
        # zero factor with any interval — including an unbounded one — is
        # ``0``, so we map those NaN corners to ``0`` before the min/max.
        # NaN can arise here *only* from ``0 * ±∞``; every other operand pair
        # is finite×finite (never NaN) or a genuine ±∞ product, so the
        # substitution never masks a real value. The result stays a rigorous
        # outer enclosure that never excludes a point: ``[0,0]·[−∞,∞] = [0,0]``
        # (correct) while ``[0,5]·[−∞,∞] = [−∞,∞]`` (the ±∞ corners still
        # dominate). Genuine ±∞ corners are left untouched — only NaN is
        # replaced.
        with np.errstate(invalid="ignore"):
            a = self.lo * other.lo
            b = self.lo * other.hi
            c = self.hi * other.lo
            d = self.hi * other.hi
            lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
            hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
            # #723: a NaN corner can arise *only* from ``0 * ±∞`` (every other
            # operand pair is finite×finite or a genuine ±∞ product), and
            # ``np.minimum``/``np.maximum`` propagate it into ``lo``/``hi``. So
            # we detect it on the (already computed) result rather than paying
            # four ``np.nan_to_num`` calls on every multiply — the interval AD /
            # monotonicity walkers build millions of these and the vast majority
            # have finite endpoints, where the cleanup is a no-op. Bound-neutral:
            # on the finite fast path ``_nan_corner_to_zero`` is the identity, so
            # the min/max are identical; only when a NaN actually appears do we
            # redo the corners with the ``0 * ±∞ -> 0`` convention (C-36).
            if bool(np.isnan(lo).any()) or bool(np.isnan(hi).any()):
                a = _nan_corner_to_zero(a)
                b = _nan_corner_to_zero(b)
                c = _nan_corner_to_zero(c)
                d = _nan_corner_to_zero(d)
                lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
                hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
        # #957: an endpoint of exactly ``0`` is either a *genuine* zero — some
        # corner had a zero factor, and ``0 * x`` is exact in IEEE-754,
        # including the ``0 * ±∞ -> 0`` convention applied just above — or an
        # *underflowed* nonzero product (``1e-200 * 1e-200`` flushes to zero
        # with the exact value ~1e-400). Only the second needs the outward
        # nudge; nudging the first manufactures a ±5e-324 subnormal, and
        # ``[0,0] * [-3,7]`` (a very common shape: a zero gradient or Hessian
        # entry) is exactly that case. A corner is an exact zero iff one of its
        # factors is zero, so scanning for a zero corner with two nonzero
        # factors *is* the underflow test. Detect on the already-computed
        # endpoints — the same "pay only when it happens" shape as the NaN
        # cleanup above, since the interval AD / monotonicity walkers build
        # millions of these and the vast majority have no zero endpoint at all.
        if bool(np.any(lo == 0.0)) or bool(np.any(hi == 0.0)):
            underflowed = (
                ((a == 0.0) & (self.lo != 0.0) & (other.lo != 0.0))
                | ((b == 0.0) & (self.lo != 0.0) & (other.hi != 0.0))
                | ((c == 0.0) & (self.hi != 0.0) & (other.lo != 0.0))
                | ((d == 0.0) & (self.hi != 0.0) & (other.hi != 0.0))
            )
            if not bool(np.any(underflowed)):
                return Interval(_round_down_exact0(lo), _round_up_exact0(hi))
        return Interval(_round_down(lo), _round_up(hi))

    __rmul__ = __mul__

    def __truediv__(self, other: Union["Interval", Number]) -> "Interval":
        other = _as_interval(other)
        # Division is only well-defined when 0 is not in the
        # denominator. When it is, return an unbounded enclosure so
        # soundness is preserved — downstream certificate code
        # treats unbounded Hessian entries as UNKNOWN.
        contains = other.contains_zero()
        if np.any(contains):
            # In the BROADCAST shape, not the numerator's: ``1.0 / x`` for a vector
            # ``x`` built a 0-d result here, which a later ``c @ (1/x)`` then fed to
            # ``np.matmul`` as a scalar operand and crashed (#1842).
            shape = np.broadcast_shapes(self.lo.shape, other.lo.shape)
            return Interval(np.full(shape, -np.inf), np.full(shape, np.inf))
        inv_lo = 1.0 / other.hi
        inv_hi = 1.0 / other.lo
        # ``_exact0`` (#957): ``1/x`` is zero only for ``x = ±inf``, where the
        # exact reciprocal is zero too — the smallest finite reciprocal,
        # ``1/1.8e308``, is ~5.6e-309, so this division never underflows to a
        # false zero.
        return self * Interval(_round_down_exact0(inv_lo), _round_up_exact0(inv_hi))

    def __rtruediv__(self, other: Union["Interval", Number]) -> "Interval":
        return _as_interval(other) / self

    def __pow__(self, n: int) -> "Interval":
        """Integer power. Sound for ``n >= 0``."""
        if not isinstance(n, (int, np.integer)):
            raise TypeError("Interval power supports integer exponents only")
        if n < 0:
            # x^(-k) = 1 / x^k
            return Interval.point(1.0) / (self**-n)
        if n == 0:
            shape = self.lo.shape
            return Interval(np.ones(shape), np.ones(shape))
        if n == 1:
            return self
        if n == 2:
            # Special-case squaring — tighter than the generic product
            # because the corner products from __mul__ would not use
            # the fact that both factors are the same interval.
            zero_in = self.contains_zero()
            lo_sq = self.lo * self.lo
            hi_sq = self.hi * self.hi
            sq_max = np.maximum(lo_sq, hi_sq)
            sq_min = np.minimum(lo_sq, hi_sq)
            lo = np.where(zero_in, 0.0, sq_min)
            hi = sq_max
            # #957, same rule as ``__mul__``: a squared endpoint is exactly
            # zero either because the endpoint itself was zero (exact) or
            # because the square underflowed. Only the latter needs the nudge,
            # and a *negative* subnormal lower endpoint on a square — which is
            # what the unconditional nudge produces for any box containing
            # zero — is precisely the artifact #957 is about.
            if bool(np.any(lo == 0.0)) or bool(np.any(hi == 0.0)):
                underflowed = ((lo_sq == 0.0) & (self.lo != 0.0)) | (
                    (hi_sq == 0.0) & (self.hi != 0.0)
                )
                if not bool(np.any(underflowed)):
                    return Interval(_round_down_exact0(lo), _round_up_exact0(hi))
            # A square is nonnegative whatever underflowed, so the nudge stops at 0:
            # past it, ``sqrt`` of a sum of squares loses its domain at the origin.
            return Interval(np.maximum(_round_down(lo), 0.0), _round_up(hi))
        # General integer power: ``t**n`` is nondecreasing on R for odd ``n`` and a
        # function of ``|t|`` for even ``n``. Up to ``_POW_LOOP_MAX`` it is repeated
        # multiplication, sound because every op outward-rounds. On a box with 0
        # inside, the product of the factors as intervals is wider than the range
        # (``[-1, 5]**4`` had -125 for its lower end), so there an odd power is taken at
        # the two ends and an even one starts at 0 (:func:`power_range_enabled`).
        # ``_monomial_aux_bounds``, the
        # kernel's ``monomial_aux_bounds`` and ``iv_pow`` in Rust give the same range:
        # change all four together. Past the limit the loop is impractical (it is
        # O(n): ``x**1e19`` hung a solve far past its ``time_limit``) and ``np.power``
        # is taken instead, a libm ``pow`` widened by :data:`LIB_ULPS`; an underflow
        # to ``0`` is covered by the widening's trailing ``nextafter``.
        if n <= _POW_LOOP_MAX:
            result = _repeated_product(self, n)
            zero_in = self.contains_zero()
            if not bool(np.any(zero_in)) or not power_range_enabled():
                return result
            if n % 2 == 1:
                p_lo = _repeated_product(Interval(self.lo, self.lo), n).lo
                p_hi = _repeated_product(Interval(self.hi, self.hi), n).hi
            else:
                p_lo, p_hi = np.zeros_like(self.lo), result.hi
            return Interval(np.where(zero_in, p_lo, result.lo), np.where(zero_in, p_hi, result.hi))
        lo = np.asarray(self.lo, dtype=np.float64)
        hi = np.asarray(self.hi, dtype=np.float64)
        p = float(n)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if n % 2 == 1:
                r_lo = np.power(lo, p)
                r_hi = np.power(hi, p)
                return Interval(_lib_down(r_lo), _lib_up(r_hi))
            a_lo = np.abs(lo)
            a_hi = np.abs(hi)
            m_lo = np.where(self.contains_zero(), 0.0, np.minimum(a_lo, a_hi))
            m_hi = np.maximum(a_lo, a_hi)
            r_lo = np.power(m_lo, p)
            r_hi = np.power(m_hi, p)
        # An even power is nonnegative: ``0 ** n`` is an exact zero, and a
        # library lower bound below zero is clipped to zero (still sound).
        return Interval(np.maximum(_lib_down(r_lo), 0.0), _lib_up(r_hi))


def power_range_enabled() -> bool:
    """``DISCOPT_POWER_RANGE`` (#2948): a whole power over a box with 0 inside gets its own
    range. Default ON (performance-plan section 280); ``0`` gives it the product of its
    factors as intervals, as before: ``[-54, 81]`` and not ``[0, 81]`` for ``x**4`` over
    ``[-2, 3]``. The kernel and the Rust builder read the same switch
    (``mccormick_patch::power_range_enabled``), once per process: set it before the first solve.
    """
    value = os.environ.get("DISCOPT_POWER_RANGE", "1").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"DISCOPT_POWER_RANGE={value!r} is not recognized (0|1)")
    return value != "0"


def _repeated_product(x: Interval, n: int) -> Interval:
    """``x * x * ... * x``, ``n`` factors, each taken as an interval of its own."""
    result = x
    for _ in range(n - 1):
        result = result * x
    return result


# ──────────────────────────────────────────────────────────────────────
# Unary elementary functions
# ──────────────────────────────────────────────────────────────────────


def _monotonic_nondec(x: Interval, f, ulps: float = LIB_ULPS) -> Interval:
    """Image of ``x`` under a nondecreasing function ``f``, outward-rounded."""
    # Deliberately the *unconditional* ``_round_down``/``_round_up``, not the
    # ``_exact0`` variants (#957): this wrapper is generic over ``f``, and
    # ``exp`` underflows — ``fl(exp(-800))`` is ``0.0`` while the exact value
    # is ``3.6e-348``, so dropping the nudge here would produce an upper
    # endpoint *below* the true image. Any future atom routed through this
    # wrapper inherits the safe behaviour by default.
    #
    # Wide boxes can intentionally overflow to unbounded enclosures. The
    # certificate code treats non-finite endpoints as an abstention signal, so
    # keep the interval sound without emitting benchmark-visible warnings.
    with np.errstate(over="ignore", invalid="ignore"):
        lo = f(x.lo)
        hi = f(x.hi)
    return Interval(_lib_down(lo, ulps), _lib_up(hi, ulps))


def _monotonic_nonincr(x: Interval, f, ulps: float = LIB_ULPS) -> Interval:
    """Image of ``x`` under a nonincreasing function ``f``, outward-rounded."""
    with np.errstate(over="ignore", invalid="ignore"):
        lo = f(x.hi)
        hi = f(x.lo)
    return Interval(_lib_down(lo, ulps), _lib_up(hi, ulps))


def _monotonic_nondec_safe(x: Interval, f, ulps: float = LIB_ULPS) -> Interval:
    """Image of ``x`` under a nondecreasing ``f`` restricted to its domain.

    Like :func:`_monotonic_nondec`, but for partial-domain atoms (``asin``,
    ``acosh``, ``atanh``, ``log1p``, …). When an endpoint falls outside the
    natural domain numpy returns ``NaN``; an open-domain asymptote yields
    ``±inf``. Either way the endpoint collapses to a conservative unbounded
    value (``-inf`` for the lower, ``+inf`` for the upper), so the certificate
    soundly abstains instead of trusting an undefined evaluation.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lo = _lib_down(f(x.lo), ulps)
        hi = _lib_up(f(x.hi), ulps)
    lo = np.where(np.isnan(lo), -np.inf, lo)
    hi = np.where(np.isnan(hi), np.inf, hi)
    return Interval(lo, hi)


def _monotonic_nonincr_safe(x: Interval, f, ulps: float = LIB_ULPS) -> Interval:
    """Image of ``x`` under a nonincreasing ``f`` restricted to its domain.

    The nonincreasing analogue of :func:`_monotonic_nondec_safe` (used by
    ``acos``): the lower endpoint comes from ``f(x.hi)`` and the upper from
    ``f(x.lo)``; out-of-domain ``NaN`` endpoints collapse outward.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lo = _lib_down(f(x.hi), ulps)
        hi = _lib_up(f(x.lo), ulps)
    lo = np.where(np.isnan(lo), -np.inf, lo)
    hi = np.where(np.isnan(hi), np.inf, hi)
    return Interval(lo, hi)


def exp(x: Interval) -> Interval:
    """Sound enclosure of ``exp([lo, hi])``."""
    return _monotonic_nondec(x, np.exp, ATOM_ULPS["exp"])


def log(x: Interval) -> Interval:
    """Sound enclosure of ``log([lo, hi])``.

    Domain: requires ``lo > 0``. Returns an unbounded lower endpoint if
    the argument touches zero, preserving soundness (downstream checks
    should then refuse to certify).
    """
    lo = x.lo
    if np.any(lo <= 0):
        # Replace nonpositive parts with -inf to keep the enclosure
        # sound without poisoning well-defined entries.
        with np.errstate(divide="ignore", invalid="ignore"):
            safe_lo = np.where(lo > 0, np.log(np.where(lo > 0, lo, 1.0)), -np.inf)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            safe_lo = np.log(lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        hi = np.log(x.hi)
    # ``_exact0`` (#957): ``log`` has no underflow region — ``log(t) == 0``
    # only at ``t == 1``, and the nearest other double, ``1 ± 1.1e-16``, maps
    # to ``±1.1e-16``, nowhere near zero. So a zero endpoint here is exact.
    return Interval(_round_down_exact0(safe_lo), _round_up_exact0(hi))


def sqrt(x: Interval) -> Interval:
    """Sound enclosure of ``sqrt([lo, hi])`` on the nonneg domain."""
    lo = x.lo
    with np.errstate(invalid="ignore"):
        safe_lo = np.where(lo >= 0, np.sqrt(np.where(lo >= 0, lo, 0.0)), -np.inf)
        hi = np.sqrt(x.hi)
    # ``_exact0`` (#957): ``sqrt`` moves toward 1, so it cannot underflow
    # (``sqrt(5e-324)`` is ~2.2e-162); IEEE-754 requires it to be correctly
    # rounded, and ``sqrt(t) == 0`` only for ``t == 0``, where it is exact.
    return Interval(_round_down_exact0(safe_lo), _round_up_exact0(hi))


def absolute(x: Interval) -> Interval:
    """Sound enclosure of ``|[lo, hi]|``."""
    zero_in = x.contains_zero()
    abs_lo = np.abs(x.lo)
    abs_hi = np.abs(x.hi)
    lo = np.where(zero_in, 0.0, np.minimum(abs_lo, abs_hi))
    hi = np.maximum(abs_lo, abs_hi)
    # ``_exact0`` (#957): ``abs`` and min/max are exact operations — they only
    # select and re-sign existing doubles — so a zero endpoint is a real zero.
    # (The unconditional nudge would give ``|[-1, 1]|`` a *negative* lower
    # endpoint, which is the artifact in its most visible form.)
    return Interval(_round_down_exact0(lo), _round_up_exact0(hi))


def tanh(x: Interval) -> Interval:
    """``tanh`` is nondecreasing on all of R."""
    return _monotonic_nondec(x, np.tanh, ATOM_ULPS["tanh"])


def sinh(x: Interval) -> Interval:
    """``sinh`` is nondecreasing on all of R."""
    return _monotonic_nondec(x, np.sinh, ATOM_ULPS["sinh"])


def cosh(x: Interval) -> Interval:
    """``cosh`` has a minimum at 0 and is otherwise monotone.

    Returns an enclosure whose lower endpoint is ``1`` when ``0 ∈ x``
    and the pointwise minimum of ``cosh(lo), cosh(hi)`` otherwise.
    """
    zero_in = x.contains_zero()
    ch_lo = np.cosh(x.lo)
    ch_hi = np.cosh(x.hi)
    u = ATOM_ULPS["cosh"]
    lo = np.where(zero_in, 1.0, np.minimum(_lib_down(ch_lo, u), _lib_down(ch_hi, u)))
    hi = np.maximum(ch_lo, ch_hi)
    # cosh >= 1 everywhere, so the library lower bound is clipped at 1.
    return Interval(np.maximum(lo, 1.0), _lib_up(hi, u))


def entropy(x: Interval) -> Interval:
    """``entropy(t) = t*log(t)`` is convex on ``t > 0`` with a single interior
    minimum at ``t = 1/e`` (value ``-1/e``), extended by continuity to
    ``entropy(0) = 0``.

    Convexity gives a tight enclosure: the lower endpoint is ``-1/e`` when the
    minimizer ``1/e`` lies in the box, else the smaller endpoint value; the upper
    endpoint is the larger endpoint value. That reasoning needs only convexity
    and continuity on the CLOSED domain ``[0, inf)``, so a box whose lower end is
    exactly ``0`` is enclosed exactly, using ``f(0) = 0`` -- the limit
    ``t log t -> 0`` as ``t -> 0+`` (#1242). It has to be: an ideal-mixing term
    over site or mole fractions always sits on a box that starts at 0, and the
    previous ``lo > 0`` guard made the certificate abstain on every one of them.

    ``lo < 0`` is genuinely outside the domain and still collapses outward to
    ``[-inf, +inf]``, so the certificate soundly abstains rather than guessing.
    """
    xstar = 1.0 / np.e
    fstar = -1.0 / np.e
    in_domain = x.lo >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        # ``0 * log(0)`` is ``nan`` in IEEE arithmetic; the continuous extension
        # ``f(0) = 0`` is the value the whole rule rests on, so substitute it
        # explicitly rather than letting a nan propagate into min/max (where it
        # would be silently absorbed by ``np.minimum``'s nan handling).
        f_lo = np.where(x.lo == 0, 0.0, x.lo * np.log(np.where(x.lo == 0, 1.0, x.lo)))
        f_hi = np.where(x.hi == 0, 0.0, x.hi * np.log(np.where(x.hi == 0, 1.0, x.hi)))
    contains_min = (x.lo <= xstar) & (x.hi >= xstar)
    lo = np.where(contains_min, fstar, np.minimum(f_lo, f_hi))
    hi = np.maximum(f_lo, f_hi)
    lo = np.where(in_domain, lo, -np.inf)
    hi = np.where(in_domain, hi, np.inf)
    # ``t * log(t)`` is a library ``log`` and one product: library widening.
    return Interval(_lib_down(lo), _lib_up(hi))


def centropy(x: Interval, y: Interval) -> Interval:
    """``centropy(x, y) = x*log(x/y)`` (relative entropy) on ``x >= 0, y > 0``.

    Enclosed soundly (if loosely) via the identity ``centropy = entropy(x) -
    x*log(y)`` composed in interval arithmetic. The ``x -> 0+`` limit of
    ``centropy`` is 0, matching ``entropy``'s continuous extension at 0, so
    ``x.lo == 0`` is inside the domain here too. When the box leaves the domain
    (``x.lo < 0`` or ``y.lo <= 0``) the constituent enclosures collapse to
    ``[-inf, +inf]`` so the certificate soundly abstains.
    """
    return entropy(x) - x * log(y)


def sin(x: Interval) -> Interval:
    """Sound enclosure of ``sin([lo, hi])``.

    Endpoint values come from ``np.sin`` of the *unreduced* endpoints; the
    reduced arguments are used only to locate the ``±π/2`` critical points,
    with a margin that covers the reduction error (#2190). Falls back to the
    safe enclosure ``[-1, 1]`` when the interval spans a full period, or an
    endpoint is not finite.
    """
    return _sinusoid(x, np.sin, crit0=np.pi / 2)


def cos(x: Interval) -> Interval:
    """Sound enclosure of ``cos([lo, hi])``; critical points at ``kπ`` (#2190)."""
    return _sinusoid(x, np.cos, crit0=0.0)


def _sinusoid(x: Interval, fn: Callable[[np.ndarray], np.ndarray], *, crit0: float) -> Interval:
    """Enclosure of ``fn`` = ``sin`` or ``cos``, whose extrema are ``crit0 + mπ``.

    ``m`` even is a maximum (``+1``), ``m`` odd a minimum (``-1``).

    Soundness (#2190). The pre-fix code reduced ``lo`` modulo the double
    ``2π`` (below the real one by ~2.4e-16) and evaluated ``np.sin`` on the
    *reduced* arguments, and ``cos`` added the rounded ``π/2``. Neither shift
    was enclosed: the error is ~``|x| * 1e-16`` radians, so ``sin(1e15)``
    was returned as the point ``0.850`` (true ``0.858``) and a solve certified
    a wrong optimum. Now:

    * the endpoint values are ``fn(lo)``, ``fn(hi)`` on the exact endpoints --
      libm reduces the argument accurately, and the final one-ulp outward
      rounding covers its result error;
    * a critical point counts as inside whenever it lies within ``margin`` of
      the box. ``t = (x - crit0) / π`` carries an absolute error of a few
      ``eps * (|x| + |crit0|) / π`` (one rounding for the subtraction, one for
      the division, ~1 relative ulp from the double ``π``); ``margin`` is
      ``8 eps (max(|lo|, |hi|) + 4π) / π`` in ``t`` units, several times that.
      Over-counting a critical point only widens the image to ``±1``, which
      is sound;
    * two or more candidate critical points (one of each kind) give
      ``[-1, 1]``, which also covers the full-period case, and so does any
      non-finite endpoint. At ``|x| >~ 1e15`` the margin itself spans an
      integer, so huge arguments degrade to ``[-1, 1]`` instead of trusting
      a parity the double cannot resolve.
    """
    lo = np.asarray(x.lo, dtype=np.float64)
    hi = np.asarray(x.hi, dtype=np.float64)
    finite = np.isfinite(lo) & np.isfinite(hi)
    # Non-finite ends are replaced by 0 for the arithmetic only; ``finite``
    # sends them to ``[-1, 1]`` below.
    lo_f = np.where(finite, lo, 0.0)
    hi_f = np.where(finite, hi, 0.0)

    eps = np.finfo(np.float64).eps
    pi = np.pi
    mag = np.maximum(np.abs(lo_f), np.abs(hi_f))
    margin = 8.0 * eps * (mag + 4.0 * pi) / pi
    t_lo = (lo_f - crit0) / pi
    t_hi = (hi_f - crit0) / pi
    m_first = np.ceil(t_lo - margin)
    m_last = np.floor(t_hi + margin)
    n_crit = m_last - m_first + 1.0  # candidate critical points in the box

    one_crit = n_crit == 1.0
    first_is_max = np.mod(m_first, 2.0) == 0.0
    hits_max = (n_crit >= 2.0) | (one_crit & first_is_max)
    hits_min = (n_crit >= 2.0) | (one_crit & ~first_is_max)

    f_lo = fn(lo_f)
    f_hi = fn(hi_f)
    lo_out = np.where(hits_min, -1.0, np.minimum(f_lo, f_hi))
    hi_out = np.where(hits_max, 1.0, np.maximum(f_lo, f_hi))
    lo_out = np.where(finite, lo_out, -1.0)
    hi_out = np.where(finite, hi_out, 1.0)

    # The real image lies in [-1, 1]; clipping after the outward step keeps
    # the enclosure sound and drops the ``1 + ulp`` artefact.
    return Interval(
        np.maximum(_round_down(lo_out), -1.0),
        np.minimum(_round_up(hi_out), 1.0),
    )


def tan(x: Interval) -> Interval:
    """Sound enclosure of ``tan([lo, hi])``.

    ``tan`` has vertical asymptotes at ``π/2 + kπ`` so any interval
    straddling one of these produces an unbounded enclosure. Intervals
    within a single continuous branch are handled by the monotonic
    rule.
    """
    pi = np.pi
    lo = np.asarray(x.lo, dtype=np.float64)
    hi = np.asarray(x.hi, dtype=np.float64)

    # The box must lie strictly between *enclosures* of the two poles of one
    # branch, ``(k - 1/2)π`` and ``(k + 1/2)π`` (#1908). A per-endpoint
    # ``floor((x + π/2) / π)`` is not enough: the double ``π/2`` is just below
    # the real pole, on branch 0, but ``(π/2 + π/2) / π`` rounds to exactly 1,
    # so ``[π/2, 2]`` -- which straddles the pole -- was called one branch and
    # given the inverted image ``[1.6e16, -2.19]``. ``k ∓ 1/2`` is exact; the
    # product and the double ``π`` err by under one ulp, inside the margin.
    with np.errstate(invalid="ignore", over="ignore"):
        k = np.round((0.5 * lo + 0.5 * hi) / pi)
        left = (k - 0.5) * pi
        right = (k + 0.5) * pi
        margin = 4.0 * np.finfo(np.float64).eps
        left_hi = _round_up(left + margin * np.abs(left))
        right_lo = _round_down(right - margin * np.abs(right))
        same_branch = np.isfinite(lo) & np.isfinite(hi) & (lo > left_hi) & (hi < right_lo)

    inf = np.float64(np.inf)
    with np.errstate(invalid="ignore"):
        tan_lo = np.tan(lo)
        tan_hi = np.tan(hi)
    out_lo = np.where(same_branch, tan_lo, -inf)
    out_hi = np.where(same_branch, tan_hi, inf)
    return Interval(_lib_down(out_lo, ATOM_ULPS["tan"]), _lib_up(out_hi, ATOM_ULPS["tan"]))


# ──────────────────────────────────────────────────────────────────────
# Monotone inverse-trig / inverse-hyperbolic / error / log1p atoms
#
# Every atom below is monotone on its (possibly restricted) domain, so a
# sound enclosure is the image of the endpoints — the "easy group" of
# transcendental certification (issue #136).
# ──────────────────────────────────────────────────────────────────────


def atan(x: Interval) -> Interval:
    """``atan`` is nondecreasing on all of R; image in ``(-π/2, π/2)``."""
    return _monotonic_nondec(x, np.arctan, ATOM_ULPS["atan"])


def asinh(x: Interval) -> Interval:
    """``asinh`` is nondecreasing on all of R."""
    return _monotonic_nondec(x, np.arcsinh, ATOM_ULPS["asinh"])


def erf(x: Interval) -> Interval:
    """``erf`` is nondecreasing on all of R; image in ``(-1, 1)``."""
    from scipy.special import erf as _erf

    return _monotonic_nondec(x, _erf, ATOM_ULPS["erf"])


def asin(x: Interval) -> Interval:
    """``asin`` is nondecreasing on its domain ``[-1, 1]``."""
    return _monotonic_nondec_safe(x, np.arcsin, ATOM_ULPS["asin"])


def acos(x: Interval) -> Interval:
    """``acos`` is nonincreasing on its domain ``[-1, 1]``; image ``[0, π]``."""
    return _monotonic_nonincr_safe(x, np.arccos, ATOM_ULPS["acos"])


def acosh(x: Interval) -> Interval:
    """``acosh`` is nondecreasing on its domain ``[1, ∞)``; image ``[0, ∞)``."""
    return _monotonic_nondec_safe(x, np.arccosh, ATOM_ULPS["acosh"])


def atanh(x: Interval) -> Interval:
    """``atanh`` is nondecreasing on ``(-1, 1)`` with asymptotes at ``±1``."""
    return _monotonic_nondec_safe(x, np.arctanh, ATOM_ULPS["atanh"])


def log1p(x: Interval) -> Interval:
    """``log1p`` is nondecreasing on ``(-1, ∞)`` with an asymptote at ``-1``."""
    return _monotonic_nondec_safe(x, np.log1p, ATOM_ULPS["log1p"])


def expm1(x: Interval) -> Interval:
    """``expm1`` is nondecreasing on all of R; image in ``(-1, ∞)``."""
    out = _monotonic_nondec(x, np.expm1, ATOM_ULPS["expm1"])
    return Interval(np.maximum(out.lo, -1.0), out.hi)


def sigmoid(x: Interval) -> Interval:
    """``sigmoid`` is nondecreasing on all of R; image in ``(0, 1)``."""
    from scipy.special import expit as _expit

    out = _monotonic_nondec(x, _expit, ATOM_ULPS["expit"])
    # ``expit`` loses the subnormal range: ``expit(-711)`` returns ``0`` while
    # the exact value is ``1.6e-309``, so even the widened upper endpoint
    # (``2e-323``) excluded it. ``sigmoid(t) = e^t / (1 + e^t) < e^t`` for
    # every ``t``, and ``exp`` keeps its subnormal range, so the upper endpoint
    # is capped below by the widened ``exp`` where ``expit`` has gone tiny.
    with np.errstate(over="ignore", under="ignore"):
        exp_hi = _lib_up(np.exp(x.hi))
    hi = np.where(np.asarray(x.hi) < -30.0, np.maximum(out.hi, exp_hi), out.hi)
    return Interval(np.maximum(out.lo, 0.0), np.minimum(hi, 1.0))


def softplus(x: Interval) -> Interval:
    """``softplus`` is nondecreasing on all of R; image in ``(0, ∞)``."""
    return _monotonic_nondec(x, lambda v: np.logaddexp(v, 0.0), ATOM_ULPS["softplus"])


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────


def _as_interval(x) -> Interval:
    """Coerce a scalar / array / Interval to an :class:`Interval`."""
    if isinstance(x, Interval):
        return x
    arr = np.asarray(x, dtype=np.float64)
    return Interval(arr, arr)


__all__ = [
    "Interval",
    "exp",
    "log",
    "sqrt",
    "absolute",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    "atan",
    "asin",
    "acos",
    "asinh",
    "acosh",
    "atanh",
    "erf",
    "log1p",
    "expm1",
    "sigmoid",
    "softplus",
]
