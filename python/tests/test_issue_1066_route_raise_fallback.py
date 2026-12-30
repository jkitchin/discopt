"""#1066: an auto-routed MIP-NLP solve that RAISES must fall back, not propagate.

The convex-MINLP router retargeted from ``oa`` to ``lp_nlp_bb`` on the HiGHS
master. That master refuses -- loudly, and correctly -- to accept a lazy cut
whose coefficients it cannot represent on an unbounded column, rather than
silently dropping terms. But a refusal from an algorithm the *router* picked is
not an answer to give the caller: on the 104-instance route panel (2026-08-29)
``st_test1`` and ``st_test5`` were ``optimal`` on the default path and came back
as ``HiGHS rejected the master model`` once the retarget sent them to the
single-tree master.

So an auto-routed raise is treated exactly like an auto-routed non-certificate:
spend the rest of the budget on the default path. An EXPLICIT
``solver="mip-nlp"`` still raises -- the caller chose the algorithm.
"""

import discopt.modeling as dm
import discopt.solvers.mip_nlp as mip_nlp_mod
import pytest


def _convex_minlp():
    """A small convex MINLP the auto-route accepts (miqp, integral, convex)."""
    m = dm.Model("route_raise")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.binary("y")
    m.subject_to(x >= 2.0 * y)
    m.subject_to(x + y >= 1.5)
    m.minimize((x - 3.0) ** 2 + y)
    return m


class _Boom(RuntimeError):
    pass


def test_explicit_mip_nlp_still_raises(monkeypatch):
    """No fallback when the caller named the algorithm."""
    model = _convex_minlp()

    def _raising(*args, **kwargs):
        raise _Boom("HiGHS rejected the master model")

    monkeypatch.setattr(mip_nlp_mod, "solve_mip_nlp", _raising)

    with pytest.raises(_Boom):
        model.solve(solver="mip-nlp", time_limit=30.0, gap_tolerance=1e-4)
