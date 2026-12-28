"""#1066: the convex-MINLP auto-route is budgeted by *progress*, not by a clock.

#1059 cut the auto-route off at a fixed half of the caller's limit so there was
always a remainder to fall back with. That wall is blind in both directions, and
the #1066 reporter panel (15 convex MINLPLib instances, default settings, 60 s;
600 s on two rows) measured both failures:

* it cuts off a route that is converging -- ``syn40m``'s relative gap falls
  0.770 -> 0.391 -> 0.147 and OA certifies the oracle optimum 67.713256 at
  43.5 s, but the wall lands at 30 s, so the panel reported ``feasible``
  58.210 and neither path certified;
* it lets a dead route hold the budget to the wall -- ``portfol_classical050_1``
  sits at relative gap 0.0033823 from 49.4 s to 59.9 s, identical bounds, and
  ``alan`` holds a gap of 1.0 flat for all 51 of its iterations.

Every trace in these tests is real, copied from the measured run
(``scratchpad/issue1066/charac.json``); the two extrapolated points are labelled
where they appear. Replaying the guard over all 15 recorded traces: certified
7 -> **8**, total wall 1388.2 s -> **1376.4 s**, no row left without a dual
bound, nothing regressed.
"""

from pathlib import Path

import pytest
from discopt.modeling.core import Model, from_nl
from discopt.solvers.oa import _master_time_budget, solve_oa

NL_DIR = Path(__file__).parent / "data" / "minlplib_nl"
ROUTE_ENV = "DISCOPT_CONVEX_MINLP_ROUTE"
GUARD_ENV = "DISCOPT_CONVEX_ROUTE_GUARD"

pytest.importorskip("highspy", reason="the OA master needs a MILP backend")

#: #1143 graduated an earlier *decision point* to default-on, which replaces the
#: half-budget checkpoint and the gap-trend verdict this module is about. That is
#: not a conflict: §5 requires the superseded policy to be KEPT INTACT AND TESTED
#: behind its opt-out, and this module is that test. Pin it explicitly for the
#: whole module rather than letting these assertions read whichever policy happens
#: to be the default -- a test of the legacy path must select the legacy path.
DECISION_POINT_ENV = "DISCOPT_CONVEX_ROUTE_DECISION_POINT"
#: #2021 graduated the #2013 fallback reserve to default-on. It is a separate rule
#: (a hand-over at 80% of the budget) with its own class, ``TestFallbackReserve``,
#: which sets it explicitly; the trend and bound-stall tests replay traces to the
#: wall and pin it off so they judge their own rule.
RESERVE_ENV = "DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE"


@pytest.fixture(autouse=True)
def _pin_the_1066_policy(monkeypatch):
    monkeypatch.setenv(DECISION_POINT_ENV, "0")
    monkeypatch.setenv(RESERVE_ENV, "0")


def _load(name: str) -> Model:
    path = NL_DIR / f"{name}.nl"
    assert path.exists(), f"missing corpus instance {path}"
    m = from_nl(str(path))
    m._convexity_time_budget = 10.0
    return m


def _ctx(elapsed, gap, *, bounded=True):
    """One OA ``termination_hook`` context, shaped like the real one.

    ``bounded=False`` is the OA driver's pre-dual-bound state: it reports
    ``relative_gap=1.0`` with ``current_dual_bound=None``, a placeholder rather
    than a measurement, and the guard has to tell the two apart.

    The bounds are consistent with ``gap``: the incumbent is pinned at 1.0 and
    the dual bound carries the whole gap, as on an OA route whose incumbent is
    already optimal. The #2013 bound-stall rule reads the bounds, so a fixture
    whose bound never moves while its gap shrinks would be a different trace.
    """
    return {
        "elapsed": float(elapsed),
        "relative_gap": gap,
        "current_dual_bound": (1.0 - (gap or 0.0)) if bounded else None,
        "current_primal_bound": 1.0 if bounded else None,
    }


def _replay(guard, points):
    """Feed ``(elapsed, gap)`` points until the guard fires. Returns the time."""
    for elapsed, gap in points:
        if guard(_ctx(elapsed, gap)):
            return elapsed
    return None


# The measured OA gap traces, ``(elapsed, relative_gap)``. ``None`` gaps are the
# iterations that had no finite dual bound yet.
SYN40M = [
    (0.06, None),
    (4.06, 0.7703621580824017),
    (10.77, 0.39143864188149563),
    (24.6, 0.14672035380698015),
]
RSYN0840M = [(0.14, None), (54.82, 1.014735195337869)]
PORTFOL_TAIL = [
    (30.5, 0.0033823455725941615),
    (35.4, 0.0033823455725941615),
    (44.1, 0.0033823455725941615),
    (49.36, 0.0033823455725941615),
    (54.41, 0.0033823455725941615),
    (59.87, 0.0033823455725941615),
]


#: ``cvxnonsep_pcon30`` under ``DISCOPT_HIGHS_MASTER_LP_CUTS=1`` at 30 s (#2013),
#: measured ``(elapsed, dual_bound, primal_bound)`` at the master restarts: the
#: dual bound never leaves -36.156283 while incumbents close the gap 0.275 ->
#: 0.011. The #1066 gap test passes at every check and the guard never fires; the
#: solve ended ``feasible``. With the rule the guard fires at the first restart
#: past the 15 s checkpoint and the fallback certifies -35.986842 at 24.2 s. (The
#: trace keeps every 10th check-in; times are rounded to 0.01 s.)
PCON30_LP_CUTS = [
    (0.11, -36.15628293609323, -26.205452783208024),
    (3.69, -36.15628290334783, -30.309674567899048),
    (6.31, -36.15628290334783, -31.202434348179253),
    (7.52, -36.15628290334783, -32.51191469133501),
    (9.41, -36.15628290334783, -33.92346217335541),
    (11.05, -36.15628290334783, -34.95204068797755),
    (13.31, -36.15628290334783, -34.95204068797755),
    (14.99, -36.15628290334783, -35.221484270984604),
    (16.18, -36.15628290334783, -35.221484270984604),
    (19.16, -36.15628290334783, -35.42008379981217),
    (21.97, -36.15628290334783, -35.679637809096604),
    (25.06, -36.15628290334783, -35.745393635266645),
]


def _bound_ctx(elapsed, dual, primal):
    """A minimisation context with real bounds; the gap is OA's relative gap."""
    return {
        "elapsed": float(elapsed),
        "relative_gap": abs(primal - dual) / max(abs(primal), 1e-10),
        "current_dual_bound": float(dual),
        "current_primal_bound": float(primal),
    }


def _replay_bounds(guard, points):
    for point in points:
        if guard(_bound_ctx(*point)):
            return point[0]
    return None


@pytest.mark.unit
class TestRouteBudgetWiring:
    """What ``solve_mip_nlp`` actually receives."""

    @staticmethod
    def _capture(monkeypatch):
        seen = {}
        import discopt.solvers.mip_nlp as mn

        real = mn.solve_mip_nlp

        def spy(model, **kw):
            seen["time_limit"] = kw.get("time_limit")
            seen["options"] = kw.get("mip_nlp_options")
            return real(model, **kw)

        monkeypatch.setattr(mn, "solve_mip_nlp", spy)
        return seen

    def test_an_explicit_choice_is_never_guarded(self, monkeypatch, route_budget):
        """An explicit ``solver='mip-nlp'`` has no fallback to reserve for, so
        there is nothing for the guard to hand the budget back to."""
        monkeypatch.delenv(ROUTE_ENV, raising=False)
        monkeypatch.setenv(GUARD_ENV, "1")
        seen = self._capture(monkeypatch)
        _load("gbd").solve(solver="mip-nlp", mip_nlp_method="oa", time_limit=20.0)
        from discopt.modeling.core import last_solve_prework_seconds

        # The whole limit less only the pre-work already spent on it.
        assert seen["time_limit"] == route_budget(20.0)
        assert last_solve_prework_seconds() < 1.0
        assert seen["options"] is None or "termination_hook" not in seen["options"]


@pytest.mark.slow
class TestGuardEndToEnd:
    def test_alan_still_recovers_its_certificate_through_the_fallback(self, monkeypatch):
        """The #1059 regression the whole budget split exists to prevent.

        ``alan``'s OA gap is 1.0 flat, so the guard must take the budget off it
        at the checkpoint and leave the fallback enough to certify 2.925.
        """
        monkeypatch.setenv(ROUTE_ENV, "1")
        monkeypatch.setenv(GUARD_ENV, "1")
        result = _load("alan").solve(time_limit=60.0)
        assert result.gap_certified is True
        assert result.objective == pytest.approx(2.925, abs=1e-3)


class TestMasterCheckinDeadline:
    """The guard can only budget by progress if OA gets back to the top of the loop.

    OA's first master expands to fill whatever budget it is given
    (``_MASTER_NO_INCUMBENT_BUDGET_FRAC``), so widening the route from half the
    limit to all of it also widened the master. Measured on ``rsyn0840m`` at 60 s:
    the guard's second call landed at 55.1 s, so abandoning there left the spatial
    fallback ~5 s and the row's incumbent collapsed from 151.97 to -11.41 on a
    maximization model. ``master_checkin_deadline`` is how the route tells OA when
    it intends to look.
    """

    def test_the_deadline_binds_only_when_it_is_tighter(self):
        budget = _master_time_budget
        # No incumbent: the pre-existing fixed-NLP reserve, untouched.
        assert budget(60.0, has_incumbent=False) == pytest.approx(54.0)
        assert budget(60.0, has_incumbent=True) == pytest.approx(60.0)
        # A deadline inside that budget wins, with or without an incumbent.
        assert budget(60.0, has_incumbent=False, checkin_remaining=30.0) == pytest.approx(30.0)
        assert budget(60.0, has_incumbent=True, checkin_remaining=30.0) == pytest.approx(30.0)
        # A deadline outside it changes nothing.
        assert budget(60.0, has_incumbent=False, checkin_remaining=100.0) == pytest.approx(54.0)

    def test_a_deadline_already_past_does_not_starve_the_master(self):
        """After the checkpoint the clamp must lift, not hand out a negative budget.

        The route sets one absolute deadline for the whole solve, so every
        iteration after the checkpoint sees ``checkin_remaining <= 0``. Treating
        that as a limit would make every subsequent master unsolvable -- which is
        the opposite of the intent, since past the checkpoint the guard has
        already decided to let the route keep running.
        """
        for past in (0.0, -1.0, -45.0):
            assert _master_time_budget(
                30.0, has_incumbent=True, checkin_remaining=past
            ) == pytest.approx(30.0)
            assert _master_time_budget(
                30.0, has_incumbent=False, checkin_remaining=past
            ) == pytest.approx(27.0)

    def test_oa_refuses_a_deadline_with_no_reader(self):
        model = _load("alan")
        with pytest.raises(ValueError, match="only has an effect alongside termination_hook"):
            solve_oa(model, time_limit=5.0, master_checkin_deadline=2.0)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
    def test_oa_refuses_a_nonsense_deadline(self, bad):
        model = _load("alan")
        with pytest.raises(ValueError, match="finite positive number of seconds"):
            solve_oa(
                model,
                time_limit=5.0,
                master_checkin_deadline=bad,
                termination_hook=lambda ctx: False,
            )

    def test_mip_nlp_accepts_the_option(self):
        """It must survive the option whitelist, or the route's install is rejected."""
        from discopt.solvers.mip_nlp import _OA_OPTION_KEYS

        assert "master_checkin_deadline" in _OA_OPTION_KEYS
