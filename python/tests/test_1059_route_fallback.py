"""#1059: the convex-MINLP auto-route must certify or fall back, never strand.

The §5 graduation panel refused ``DISCOPT_CONVEX_MINLP_ROUTE`` for a specific,
reproducible reason: on three in-repo instances the routed OA path terminated
*without a dual bound*, and on ``alan`` — a 9-variable convex MIQP — it burned
the entire 180 s budget and returned an uncertified 3.000 where the default
spatial path certifies 2.925 in 0.18 s (3/3 reps). A route is a decision, not a
commitment; these tests pin the decision being revisited.

Two mechanisms, tested separately:

* the auto-route is **budgeted** to a fraction of the caller's limit, so there
  is a remainder left to recover with (an explicit ``solver="mip-nlp"`` is a
  caller's choice and keeps the whole budget);
* an auto-routed result that did not certify **falls back** to the default path
  with the remainder, seeded by whatever the route did find, and says so on
  ``SolveResult.algorithm_route``.
"""

from pathlib import Path

import pytest
from discopt.modeling.core import Model, SolveResult, from_nl

NL_DIR = Path(__file__).parent / "data" / "minlplib_nl"

pytest.importorskip("highspy", reason="the OA master needs a MILP backend")


def _load(name: str) -> Model:
    path = NL_DIR / f"{name}.nl"
    assert path.exists(), f"missing corpus instance {path}"
    m = from_nl(str(path))
    m._convexity_time_budget = 10.0
    return m


GAP_TOL = 1e-4


class _Res:
    """Minimal stand-in with just the fields the predicate reads."""

    def __init__(self, status=None, gap_certified=False, x=None, gap=0.0):
        self.status = status
        self.gap_certified = gap_certified
        self.x = x
        self.gap = gap


def _sr(obj=None, bound=None, gap_certified=False, status="feasible", gap=None, bound_valid=False):
    """A real ``SolveResult``, so the merge is tested against the real dataclass.

    ``bound_valid=True`` claims an uncertified bound valid, as a time-limited
    B&B does for its global dual bound; the merge adopts only a claimed bound
    over a claimed one (#2271).
    """
    r = SolveResult(
        status=status, objective=obj, bound=bound, gap_certified=gap_certified, gap=gap, x={}
    )
    if bound_valid:
        r._set_bound(bound, valid=True, source="bnb_tree")
    return r


@pytest.mark.unit
class TestRouteBudget:
    """An auto-route is budgeted; an explicit choice is not."""

    @staticmethod
    def _capture(monkeypatch):
        seen = {}
        import discopt.solvers.mip_nlp as mn

        real = mn.solve_mip_nlp

        def spy(model, **kw):
            seen["time_limit"] = kw.get("time_limit")
            return real(model, **kw)

        monkeypatch.setattr(mn, "solve_mip_nlp", spy)
        return seen

    def test_explicit_mip_nlp_keeps_the_whole_limit(self, monkeypatch, route_budget):
        """The caller chose the algorithm; there is no fallback to reserve for."""
        seen = self._capture(monkeypatch)
        _load("gbd").solve(solver="mip-nlp", mip_nlp_method="oa", time_limit=20.0)
        assert seen, "solve_mip_nlp was never called"
        from discopt.modeling.core import last_solve_prework_seconds

        # The whole limit less only the pre-work already spent on it (#2470): no
        # kernel attempt and no route share are taken from it.
        assert seen["time_limit"] == route_budget(20.0)
        assert last_solve_prework_seconds() < 1.0
