"""#2469: ``Interval.__mul__``'s scalar fast path is bit-identical to the array path.

The array path runs on shape-(1,) endpoints, which take the unchanged numpy code;
the scalar path runs on 0-d endpoints. Every endpoint is compared by its bit
pattern, so a signed zero or a one-ulp difference fails.
"""

from __future__ import annotations

import itertools

import numpy as np

from discopt._relax.convexity.interval import Interval

SPECIAL = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    np.inf,
    -np.inf,
    5e-324,
    -5e-324,
    1e-200,
    -1e-200,
    1e-160,
    1e200,
    -1e200,
    np.finfo(np.float64).max,
    -np.finfo(np.float64).max,
    0.1,
    -3.7,
    2.0**-1074 * 3,
]


def _bits(x) -> int:
    return int(np.asarray(x, dtype=np.float64).reshape(()).view(np.int64))


def _intervals(values):
    for lo, hi in itertools.product(values, repeat=2):
        if lo <= hi:
            yield lo, hi


def _check(pairs) -> int:
    n = 0
    for (al, ah), (bl, bh) in pairs:
        scalar = Interval(np.float64(al), np.float64(ah)) * Interval(np.float64(bl), np.float64(bh))
        array = Interval(np.array([al]), np.array([ah])) * Interval(np.array([bl]), np.array([bh]))
        assert scalar.lo.ndim == 0 and array.lo.shape == (1,)
        got = (_bits(scalar.lo), _bits(scalar.hi))
        want = (_bits(array.lo[0]), _bits(array.hi[0]))
        assert got == want, ((al, ah), (bl, bh), scalar, array)
        n += 1
    return n


def test_special_values_match_bit_for_bit():
    ivs = list(_intervals(SPECIAL))
    n = _check(itertools.product(ivs, repeat=2))
    assert n > 10_000


def test_random_values_match_bit_for_bit():
    rng = np.random.default_rng(2469)
    pairs = []
    for _ in range(20_000):
        e = rng.integers(-330, 330, size=4)
        v = rng.standard_normal(4) * np.power(10.0, e.astype(np.float64))
        v = np.nan_to_num(v, nan=0.0)
        a = sorted(v[:2])
        b = sorted(v[2:])
        pairs.append(((a[0], a[1]), (b[0], b[1])))
    assert _check(pairs) == 20_000


def test_a_number_operand_takes_the_scalar_path_too():
    r = Interval(np.float64(-2.0), np.float64(3.0)) * 0.5
    assert r.lo.ndim == 0
    assert float(r.lo) <= -1.0 and float(r.hi) >= 1.5
