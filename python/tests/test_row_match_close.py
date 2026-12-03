"""The row-matching closeness test behind ``SolveResult.constraint_duals`` must give
``np.allclose(a, b, rtol=1e-9, atol=1e-12)``'s answer on every input: it replaced
that call for speed (~178k calls on a 20k-row LP), and a different answer would
name a different constraint's dual."""

import numpy as np
import pytest
from discopt.solver import _row_match_close, _row_match_close_scalar

pytestmark = pytest.mark.smoke

SPECIAL = [0.0, -0.0, 1.0, -1.0, 1e-12, 2e-12, 1e300, -1e300, np.inf, -np.inf, np.nan, 5e-324]


def _want(a, b):
    return bool(np.allclose(a, b, rtol=1e-9, atol=1e-12))


def test_scalar_matches_allclose():
    rng = np.random.default_rng(1)
    vals = SPECIAL + list(rng.normal(size=200) * 10.0 ** rng.integers(-15, 15, size=200))
    checked = 0
    for a in vals:
        for b in vals:
            # Near-ties: b nudged by about the tolerance, both ways.
            for bb in (b, b * (1 + 1e-9), b * (1 - 1e-9), b + 1e-12, b - 1.0000001e-12):
                assert _row_match_close_scalar(float(a), float(bb)) == _want(a, bb), (a, bb)
                checked += 1
    assert checked > 100_000


def test_array_matches_allclose():
    rng = np.random.default_rng(2)
    checked = differ = 0
    for _ in range(20_000):
        n = int(rng.integers(0, 6))
        a = rng.normal(size=n) * 10.0 ** rng.integers(-13, 13, size=n)
        b = a * (1 + rng.choice([0.0, 5e-10, 2e-9, -2e-9], size=n)) + rng.choice(
            [0.0, 5e-13, 3e-12], size=n
        )
        if n and rng.random() < 0.1:
            b[rng.integers(n)] = rng.choice(SPECIAL)
        if n and rng.random() < 0.1:
            a[rng.integers(n)] = rng.choice(SPECIAL)
        want = _want(a, b)
        assert _row_match_close(a, b) == want, (a, b)
        differ += not want
        checked += 1
    # Mismatched shapes go to allclose's broadcasting.
    assert _row_match_close(np.ones(3), np.ones(1)) == _want(np.ones(3), np.ones(1))
    assert checked == 20_000 and 1_000 < differ < 19_000, differ
