"""#2735: the convex-NLP certificate refines its bound to the caller's abs request.

``min exp(x) - x - 1`` on ``[-2, 4]`` has its minimum 0 at ``x = 0``. The first
tangent bound is ``-1.25e-9``, which closes the default 1e-6 absolute gap, so the
certificate returned it without trying the Newton / multiplier refinements, and
``abs_gap_tolerance=1e-10`` then lost certification at the final check. The
refinement tests now use the caller's tolerance. When every refinement still
falls short, a bound that closes at the default is kept for reporting and the
solve says ``feasible``, never ``optimal``.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_pounce


def _solve(**kw):
    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=4)
    m.minimize(dm.exp(x) - x - 1)
    return m.solve(threads=1, time_limit=20, gap_tolerance=1e-4, **kw)


#: The Rust solver's one-local-solve convex route stops at its first tangent bound
#: (-1.25e-9 here); the deleted Python convex-NLP route refined it to the requested
#: absolute gap (#2735). Until the refinement is ported, a request below 1e-9 is
#: answered "feasible" -- a lost certificate, never a wrong one.
_UNREFINED = pytest.mark.xfail(
    strict=True, reason="abs-gap tangent refinement not ported to the Rust convex route"
)


@pytest.mark.parametrize(
    "atol",
    [None, 1e-3, 1e-6, pytest.param(1e-10, marks=_UNREFINED), pytest.param(0.0, marks=_UNREFINED)],
)
def test_requested_abs_gap_is_reached(atol):
    r = _solve(**({} if atol is None else {"abs_gap_tolerance": atol}))
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert r.gap_certified
    assert r.bound <= r.objective
    assert r.objective == pytest.approx(0.0, abs=1e-12)
    if atol is not None and atol < 1e-6:
        assert r.objective - r.bound <= atol + 1e-15
