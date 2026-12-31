"""#2732: ``pounce_options`` and ``ipopt_options`` are aliases, so they route alike.

The early convex-kernel deferral (``Model.solve``) read the raw keyword arguments
and looked only at ``ipopt_options``, while the later decision saw the resolved
alias. ``pounce_options`` therefore deferred to the MIP-NLP route and was then
declined onto NLP branch-and-bound with a warning, whereas the same dict under
``ipopt_options`` ran the convex kernel silently. An empty dict, under either
spelling, now requests nothing; conflicting dicts are refused before any route
can return early.
"""

from __future__ import annotations

import warnings

import pytest
from discopt.modeling import Model

pytestmark = pytest.mark.requires_pounce


def _model():
    m = Model()
    t = m.continuous("t", lb=0, ub=2)
    b = m.binary("b")
    d = 0.25
    m.subject_to(t - d * (1 - b) <= 1 + d / 4)
    m.subject_to(t + 4 * d * (1 - b) <= 1 + 4 * d)
    m.subject_to(t**2 <= 2)
    m.maximize(t)
    return m


def _solve(**kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = _model().solve(threads=1, time_limit=30, **kw)
    return r, sorted({str(w.message) for w in seen})


@pytest.mark.parametrize("options", [{}, {"tol": 1e-9}], ids=["empty", "tol"])
def test_both_spellings_select_the_same_route(options):
    rp, wp = _solve(pounce_options=dict(options))
    ri, wi = _solve(ipopt_options=dict(options))
    assert rp.algorithm_route == ri.algorithm_route
    # A warning names the option as it was written (#3019).
    assert [w.replace("pounce_options", "ipopt_options") for w in wp] == wi
    assert rp.status == ri.status == "optimal"
    assert rp.objective == pytest.approx(1.0625, abs=1e-6)
    assert ri.objective == pytest.approx(1.0625, abs=1e-6)


def test_empty_dict_requests_nothing():
    r0, w0 = _solve()
    for key in ("pounce_options", "ipopt_options"):
        r, w = _solve(**{key: {}})
        assert r.algorithm_route == r0.algorithm_route, key
        assert w == w0, key


def test_equal_aliases_are_accepted():
    r, _ = _solve(pounce_options={"tol": 1e-9}, ipopt_options={"tol": 1e-9})
    rp, _ = _solve(pounce_options={"tol": 1e-9})
    assert r.algorithm_route == rp.algorithm_route
    assert r.status == "optimal"


def test_conflicting_aliases_are_refused():
    with pytest.raises(ValueError):
        _model().solve(time_limit=30, pounce_options={"tol": 1e-9}, ipopt_options={"tol": 1e-7})
