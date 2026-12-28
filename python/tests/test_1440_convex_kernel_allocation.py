"""#1440 -- the convex kernel's budget allocation, made visible to CI.

`try_convex_solve` gets ``min(time_limit, DISCOPT_CONVEX_KERNEL_BUDGET)`` -- the
*whole* budget for any ``time_limit <= 120``. On a model it then DECLINES, the
default path gets what is left, which is ~0 s, and short-circuits at 0 nodes.
#1429 made that spend stop being a total loss by adopting the rigorous dual bound
the declined attempt proved; the allocation itself is #1440 and is open.

**Why this file exists.** #1422's panel comment recorded that the in-repo corpus
"cannot measure this class at all -- of 66 vendored instances, 3 are
kernel-eligible, and the single decliner among them declines in 0.000 s. Zero
members of the harmed class are present in this repository."

That is not correct, and the correction is the point of this file. Of the three
eligible instances, ``clay0303hfsg`` declines at every budget up to 12 s while
consuming essentially all of it -- the exact harmed-class signature -- and only
certifies at 16 s. So the class IS reproducible here, on the very instance #911
cites to foreclose a fractional cap.

**The subject has moved.** The kernel now certifies ``clay0303hfsg`` in 0.3 s, so a budget
of seconds is no longer consumed there and the tests of a declined attempt had nothing to
look at: three failed and three skipped. ``rsyn0805m`` (``data/issue_2588``) is the decliner
now: eligible, 2.4 s to its certificate in the kernel alone and 1.6 s behind the presolve of
``Model.solve``, and at 0.5 s declined after 0.51 s. The tests of a recovered incumbent stay
on ``clay0303hfsg`` and look for a budget that ends just before the certificate.

These tests pin the **soundness invariants** that must hold however #1440 is
eventually settled, plus one characterization of the current allocation that is
labelled as such. They deliberately assert structure rather than wall-clock
seconds, so they do not become a speed test on a loaded runner.
"""

from __future__ import annotations

import logging
import os

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling import from_nl
from discopt.solvers import _convex_kernel as ck

_NL = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl", "clay0303hfsg.nl")


#: The instance on which an attempt declines after spending its budget.
_DECLINER = os.path.join(os.path.dirname(__file__), "data", "issue_2588", "rsyn0805m.nl")


def _reference_optimum(name: str = "clay0303hfsg") -> float:
    """Read the optimum from the shared registry -- never a transcribed literal."""
    from _optima import known_optimum

    return float(known_optimum(name))


#: ``known_optima.toml``: the exact optimum at 1e-9 feasibility, 26669.1095724859
#: (BARON via GAMS; MINLPLib ``=opt=`` 26669.10957). This file used to transcribe
#: 26669.10955143, a 1e-6-tolerance incumbent 2.1e-5 below the optimum, against
#: which the kernel's sound certified bound (26669.109572282887) read as a false
#: bound -- and ``test_a_generous_budget_certifies_the_reference_optimum`` failed
#: from the commit that added it. The registry entry records the evidence.
REFERENCE_OPTIMUM = _reference_optimum()

#: A maximization: a valid bound is at or ABOVE this.
DECLINER_OPTIMUM = _reference_optimum("rsyn0805m")

#: Budget at which the decline is robust on ``rsyn0805m``: a third or less of what either
#: way to its certificate takes. Measured: declines at 0.25, 0.5, 0.8, 1.0, 1.3, 1.6, 1.9,
#: 2.1 and 2.3 s, consuming ~100% of each.
TIGHT = 0.5

#: Shares of the time to the certificate at which to look for a declined attempt that HOLDS
#: a feasible point (#1440). The kernel's work is back-loaded, so its first incumbent
#: arrives essentially at convergence: with a certificate at 0.33 s an attempt at 0.30 s
#: held one and those at 0.25 s and below did not.
RECOVERY_SHARES = (0.95, 0.9, 0.85, 0.8, 0.98, 0.92, 0.88)


def _fresh():
    return from_nl(_NL)


def _decliner():
    return from_nl(_DECLINER)


def _declined_with_an_incumbent(attempt):
    """Run ``attempt(time_limit)`` at budgets that end just before the certificate until one
    declines and publishes a point; ``(what it returned, the point)``, or ``None``."""
    attempt(60.0)
    needed = ck.last_attempt_seconds()
    for share in RECOVERY_SHARES:
        result = attempt(share * needed)
        published = ck.last_declined_incumbent()
        if published is not None:
            return result, published
    return None


#: Applied per class rather than module-wide: the adoption guards below drive the
#: block with a synthetic point on a model built in-process, so they must keep
#: running on a tree that does not vendor this instance.
needs_nl = pytest.mark.skipif(
    not os.path.exists(_NL), reason="vendored clay0303hfsg.nl not present"
)


@needs_nl
class TestTheHarmedClassIsPresentInThisRepository:
    """Corrects #1422's "zero members of the harmed class" record."""

    def test_the_instance_is_kernel_eligible(self):
        spec = ck.build_convex_spec(_fresh())
        assert spec is not None, (
            "clay0303hfsg is no longer accepted by build_convex_spec; the #1440 "
            "fixture has lost its subject and these tests measure nothing"
        )

    @pytest.mark.slow
    def test_a_tight_budget_is_consumed_and_the_attempt_declines(self):
        """The harmed-class signature: eligible, spends the budget, declines.

        CHARACTERIZATION, not an endorsement -- this is the behaviour #1440 exists
        to change. A fix that makes the attempt cheaper, or that stops it taking
        the whole budget, SHOULD break this test, and the replacement should
        assert the new allocation.
        """
        result = ck.try_convex_solve(_decliner(), time_limit=TIGHT, gap_tolerance=1e-4)
        assert result is None, "expected a decline at a tight budget"
        spent = ck.last_attempt_seconds()
        assert spent >= 0.5 * TIGHT, (
            f"the attempt returned after {spent:.3f}s of a {TIGHT}s budget; the "
            f"harmed class is 'declines AFTER spending', and a cheap decline "
            f"(cvxnonsep_psig40r declines in ~0 s) is not this class"
        )


@needs_nl
class TestTheSoundnessInvariantsAnyFixMustKeep:
    @pytest.mark.slow
    def test_a_recovered_declined_bound_never_exceeds_the_optimum(self):
        """#1429 adopts a declined attempt's bound; it must stay a valid bound."""
        ck.try_convex_solve(_decliner(), time_limit=TIGHT, gap_tolerance=1e-4)
        bound = ck.last_declined_bound()
        if bound is None:
            pytest.skip("no bound was published at this budget on this machine")
        assert bound >= DECLINER_OPTIMUM - 1e-6, (
            f"recovered declined bound {bound!r} is below the reference maximum "
            f"{DECLINER_OPTIMUM!r} -- this is a FALSE bound"
        )

    @pytest.mark.slow
    def test_the_attempt_wall_is_billed_not_hidden(self):
        """#1426: a solve that spends its budget in the kernel must say so.

        Before #1426 this read as a 4 ms solve that timed out, which poisoned the
        benchmark runner's median-time and total-wall columns.
        """
        r = _decliner().solve(time_limit=TIGHT, gap_tolerance=1e-4)
        spent = ck.last_attempt_seconds()
        assert spent >= 0.5 * TIGHT, f"the attempt spent {spent:.3f}s: nothing to bill"
        assert r.wall_time >= spent, (
            f"reported wall_time {r.wall_time:.3f}s is below the {spent:.3f}s that the "
            f"kernel attempt alone took -- it is not being billed (#1426 regression)"
        )

    @pytest.mark.slow
    def test_the_solve_never_reports_a_bound_above_the_optimum(self):
        """Whatever the allocation, the reported bound must remain sound."""
        # clay0303hfsg is minimized, rsyn0805m maximized: +1 where a bound lies below.
        for fresh, optimum, sign in (
            (_fresh, REFERENCE_OPTIMUM, 1.0),
            (_decliner, DECLINER_OPTIMUM, -1.0),
        ):
            for tl in (TIGHT, 2 * TIGHT, 4 * TIGHT):
                r = fresh().solve(time_limit=tl, gap_tolerance=1e-4)
                if r.bound is not None and np.isfinite(r.bound):
                    assert sign * (r.bound - optimum) <= 1e-6, (
                        f"tl={tl}: bound {r.bound!r} is past the reference optimum {optimum!r}"
                    )
                if r.objective is not None:
                    assert sign * (r.objective - optimum) >= -1e-3, (
                        f"tl={tl}: incumbent {r.objective!r} is better than the reference "
                        f"optimum {optimum!r} -- a false primal"
                    )


@needs_nl
class TestTheKernelStillEarnsItsKeepHere:
    """The other half: a fix must not stop this instance certifying.

    #911 foreclosed a fractional cap because the kernel needs the large majority of
    a tight budget where it wins. Measured on this instance: it certifies at 16 s
    using **99.6%** of the budget, so any cap below that gives the certification
    back. This test is the guard on that.
    """

    @pytest.mark.slow
    def test_a_generous_budget_certifies_the_reference_optimum(self):
        r = ck.try_convex_solve(_fresh(), time_limit=60.0, gap_tolerance=1e-4)
        if r is None:
            pytest.skip("did not certify within 60 s on this machine")
        assert r.gap_certified
        assert r.objective == pytest.approx(REFERENCE_OPTIMUM, rel=1e-6), (
            f"certified {r.objective!r} against the reference optimum {REFERENCE_OPTIMUM!r}"
        )
        assert r.bound <= REFERENCE_OPTIMUM + 1e-6


@needs_nl
class TestTheDeclinedAttemptsIncumbentIsRecovered:
    """#1440: a declined attempt also discards any FEASIBLE POINT it found.

    Same waste as #1422's discarded dual bound, the other half of it, and free in
    the same way: it recovers what the spend already produced rather than changing
    the allocation. ``DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT`` gates it (default ON).
    """

    def test_the_flag_is_on_by_default_and_has_a_working_opt_out(self, monkeypatch):
        monkeypatch.delenv("DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT", raising=False)
        assert ck.keep_declined_incumbent_enabled() is True
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT", "0")
        assert ck.keep_declined_incumbent_enabled() is False

    @pytest.mark.slow
    def test_a_published_point_is_feasible_in_the_pristine_model(self):
        """Whatever is published must be a point, not a number someone hopes is one.

        ``_incumbent_is_feasible`` runs before publication; this re-checks it here
        with the same verifier on a FRESH parse, so the test does not take the
        publisher's word for its own guard.
        """
        from discopt.validation.feasibility import verify_point

        found = _declined_with_an_incumbent(
            lambda tl: ck.try_convex_solve(_fresh(), time_limit=tl, gap_tolerance=1e-4)
        )
        if found is None:
            pytest.skip("no attempt that ended just before the certificate held a point")
        obj, xd = found[1]
        m = _fresh()
        flat = np.concatenate(
            [np.atleast_1d(np.asarray(xd[v.name], dtype=float)).ravel() for v in m._variables]
        )
        assert verify_point(m, flat).ok, (
            "a point that does NOT satisfy the pristine model was published as a "
            "recoverable incumbent -- this is the false-primal class (CLAUDE.md §1)"
        )
        assert obj >= REFERENCE_OPTIMUM - 1e-3, (
            f"published incumbent {obj!r} is BELOW the reference optimum {REFERENCE_OPTIMUM!r}"
        )

    @pytest.mark.slow
    def test_the_published_point_reaches_the_caller(self):
        """The fails-before assertion: publication is worthless if nothing adopts it.

        Measured before the fix, 3 reps at this budget: the attempt held
        47287.5613 every time and ``Model.solve`` returned ``objective=None`` every
        time. With the kernel off the solve reports an incumbent but a bound of
        -0.0 (a 100% gap), so neither configuration reported a usable pair.
        """
        found = _declined_with_an_incumbent(
            lambda tl: _fresh().solve(time_limit=tl, gap_tolerance=1e-4)
        )
        if found is None:
            pytest.skip("no attempt that ended just before the certificate held a point")
        r, published = found
        if r.gap_certified:
            pytest.skip("this machine certified within the budget; nothing was declined")
        assert r.objective is not None, (
            f"the declined attempt published a verified incumbent {published[0]!r} "
            f"and the solve still reported none -- the recovery is not wired up"
        )
        # The result's own repair moves the point onto its rows, and says what that costs.
        shift = (r.solver_stats or {}).get("certificate/repair_objective_shift", 0.0)
        assert r.objective == pytest.approx(published[0] + shift, rel=1e-9), (
            f"reported {r.objective!r} against the published {published[0]!r}"
        )
        assert r.x, "an objective was adopted without the point it came from"
        assert not r.gap_certified, "a recovered incumbent is never a certificate"
        assert r.objective >= REFERENCE_OPTIMUM - 1e-3


def _bilinear(sense: str):
    """A model the convex kernel REFUSES, so the adoption path is what is tested.

    ``x*y`` on a box is nonconvex, so ``build_convex_spec`` declines it and the
    solve goes through the default path -- which is the path the recovery block
    sits on. The test below asserts that refusal rather than assuming it
    (CLAUDE.md #6).
    """
    m = dm.Model("bilinear_1440")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    if sense == "min":
        m.minimize(x * y)
    else:
        m.maximize(x * y)
    m.subject_to(x + y <= 6.0)
    return m


#: The point published as the declined attempt's incumbent. Feasible in
#: ``_bilinear`` (1 + 2 <= 6, both inside [0, 4]) with objective 2.0, so the #772
#: false-primal screen that runs on whatever is adopted passes it on its merits.
POINT = {"x": np.array(1.0), "y": np.array(2.0)}


class TestTheAdoptionGuards:
    """Deterministic unit coverage of the adoption block itself.

    The end-to-end tests above need the kernel to reach convergence-adjacent work
    on a real instance, which is a machine-speed question. These drive the block
    directly by publishing a synthetic point and starving the default path -- the
    same technique ``test_1422_declined_kernel_bound.py`` uses for the bound -- so
    the guards are pinned on every runner regardless of speed.
    """

    @staticmethod
    def _stub(monkeypatch, published, *, fake):
        """Publish ``published`` as the declined attempt's incumbent and make the
        default path return ``fake``."""
        import discopt.solver as _solver

        # The #2469 pre-setup finders would install their own point over the block
        # under test.
        monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")
        monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")
        monkeypatch.setattr(ck, "last_attempt_seconds", lambda: 0.0)
        monkeypatch.setattr(ck, "last_attempt_rust_seconds", lambda: 0.0)
        monkeypatch.setattr(ck, "last_declined_bound", lambda: None)
        monkeypatch.setattr(ck, "last_declined_incumbent", lambda: published)
        monkeypatch.setattr(_solver, "solve_model", lambda model, **kw: fake)

    @staticmethod
    def _fake(objective=None, bound=None, status="time_limit", certified=False, x=None):
        from discopt.modeling.core import SolveResult

        # ``bound`` goes through the CONSTRUCTOR, not only ``_set_bound``:
        # ``__post_init__`` downgrades ``gap_certified`` on a result whose bound is
        # absent or non-finite, so a "certified" fake built without one arrives
        # UNcertified and the test silently exercises a different branch.
        r = SolveResult(
            status=status,
            objective=objective,
            bound=bound,
            x=x or {},
            gap_certified=certified,
        )
        if bound is not None:
            r._set_bound(bound, valid=True, source="bnb_tree")
        return r

    def test_the_fixture_model_is_refused_by_the_kernel(self):
        assert ck.build_convex_spec(_bilinear("min")) is None, (
            "the fixture is now kernel-eligible, so these tests would exercise the "
            "kernel's own accept path instead of the adoption block"
        )

    def test_a_point_is_adopted_when_the_default_path_found_none(self, monkeypatch):
        from discopt.solvers._gap import optimality_gap

        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(bound=-16.0))
        r = _bilinear("min").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective == pytest.approx(2.0)
        assert set(r.x) == {"x", "y"}
        assert r.x["x"] == pytest.approx(1.0)
        assert not r.gap_certified, "a recovered point must never certify"
        assert r.status == "time_limit", "a recovered point must not upgrade the status"
        assert r.gap == pytest.approx(optimality_gap(-16.0, 2.0)), (
            "the gap must be recomputed from the pair actually reported (#1386)"
        )

    def test_a_worse_point_is_ignored(self, monkeypatch):
        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(objective=0.5, bound=-16.0))
        r = _bilinear("min").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective == pytest.approx(0.5), (
            "adopting a WORSE incumbent than the solve already had is a regression, not a recovery"
        )

    def test_the_sense_is_respected(self, monkeypatch):
        """On a MAXIMIZE model, 'better' means LARGER -- the #860 lesson.

        A sign-blind comparison would adopt 2.0 over 6.0 here and report the worse
        of the two as the incumbent.
        """
        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(objective=6.0, bound=16.0))
        r = _bilinear("max").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective == pytest.approx(6.0)

        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(bound=16.0))
        r = _bilinear("max").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective == pytest.approx(2.0), (
            "a maximize model with no incumbent should still adopt the recovered point"
        )

    def test_a_point_past_a_certified_bound_withdraws_the_certificate(self, monkeypatch, caplog):
        """A certificate does not outlive a feasible point that refutes it (§1, §3)."""
        # The published CLAIM (2.9995) sits between the certified objective and its
        # bound, which since #2490 is a within-gap improvement and would be adopted.
        # But the point's objective in this model is 2.0, past the certified bound
        # 2.999: the adoption judges the point by that evaluated value, so this is a
        # bound crossing and must withdraw the certificate loudly. Before #2490 it was refused by
        # the blanket "improves on a certified optimum" rule; trusting the claim in
        # the #2490 change installed it under the certificate (caught by this test).
        self._stub(
            monkeypatch,
            (2.9995, POINT),
            fake=self._fake(
                objective=3.0,
                bound=2.999,
                status="optimal",
                certified=True,
                x={"x": np.array(3.0), "y": np.array(1.0)},
            ),
        )
        with caplog.at_level(logging.ERROR, logger="discopt.solver"):
            r = _bilinear("min").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective == pytest.approx(2.0) and r.status == "feasible"
        assert r.gap_certified is False and r.bound is None and not r.bound_valid
        assert any("contradicts this solve" in rec.getMessage() for rec in caplog.records), (
            "the contradiction was resolved SILENTLY -- CLAUDE.md §3 requires it to be loud"
        )

    def test_a_feasible_point_refutes_an_infeasibility_claim(self, monkeypatch, caplog):
        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(status="infeasible"))
        with caplog.at_level(logging.ERROR, logger="discopt.solver"):
            r = _bilinear("min").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.status == "feasible" and not r.gap_certified
        assert r.objective == pytest.approx(2.0)
        assert any("contradicts this solve" in rec.getMessage() for rec in caplog.records)

    def test_a_point_below_a_claimed_dual_bound_withdraws_the_bound(self, monkeypatch, caplog):
        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(bound=5.0))
        with caplog.at_level(logging.ERROR, logger="discopt.solver"):
            r = _bilinear("min").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective == pytest.approx(2.0) and r.status == "time_limit"
        assert r.bound is None and not r.bound_valid, "the refuted bound is still reported"
        assert any("contradicts this solve" in rec.getMessage() for rec in caplog.records)

    def test_the_opt_out_disables_adoption(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT", "0")
        self._stub(monkeypatch, (2.0, POINT), fake=self._fake(bound=-16.0))
        r = _bilinear("min").solve(time_limit=2.0, gap_tolerance=1e-4)
        assert r.objective is None, "=0 must restore the pre-#1440 behaviour exactly"


class TestTheBoundedReserve:
    """#1440: the attempt may be made to leave the default path a bounded slice.

    Default ``0.0`` -- the attempt is byte-identical until the knob is set. The
    measured reason it is not a default (cert-clean, but its benefit is confined to
    one instance at two of five budgets, with a counterexample at a third) is on
    ``convex_kernel_reserve_seconds``, together with the closure of every other
    candidate fix for the allocation.
    """

    def test_no_reserve_by_default(self, monkeypatch):
        monkeypatch.delenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", raising=False)
        for tl in (1.0, 8.0, 120.0, 3600.0):
            assert ck.convex_kernel_reserve_seconds(tl) == 0.0, (
                f"tl={tl}: a reserve appeared without the knob being set, so the "
                f"attempt is no longer byte-identical by default"
            )

    def test_the_reserve_is_a_fraction_under_a_cap(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "0.25")
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_CAP", "2.0")
        assert ck.convex_kernel_reserve_seconds(4.0) == pytest.approx(1.0)
        assert ck.convex_kernel_reserve_seconds(8.0) == pytest.approx(2.0), "cap binds"
        assert ck.convex_kernel_reserve_seconds(3600.0) == pytest.approx(2.0)

    def test_the_reserve_never_takes_more_than_half_the_budget(self, monkeypatch):
        """A mis-set knob must not silently turn the kernel off.

        Turning it off is what ``DISCOPT_CONVEX_KERNEL=0`` is for; a reserve that
        swallowed the budget would disable the kernel while still reporting it as
        enabled, which is the kind of silent divergence CLAUDE.md §3 refuses.
        """
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "5.0")
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_CAP", "1e9")
        assert ck.convex_kernel_reserve_seconds(2.0) == pytest.approx(1.0)

    def test_the_reserve_saturates_and_the_env_cap_cannot_raise_it(self, monkeypatch):
        """#1153: a role-2 carve must stop growing with the caller's budget.

        Regression on the real defect ``test_no_unsaturated_role2_carve`` caught:
        with only the env knobs bounding it, ``RESERVE_CAP=1e9`` left the reserve
        tracking ``0.5 * time_limit`` upward forever, so a bigger budget bought
        more preprocessing instead of more search. The ceiling is a module
        constant the environment can lower but never raise.
        """
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "5.0")
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_CAP", "1e9")
        wide = [ck.convex_kernel_reserve_seconds(t) for t in (100.0, 1_000.0, 3_600.0)]
        assert wide == [pytest.approx(ck._RESERVE_MAX_S)] * 3, (
            f"the reserve still grows with the budget ({wide}) -- it is an "
            f"unsaturated role-2 carve (#1153)"
        )
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_CAP", "0.5")
        assert ck.convex_kernel_reserve_seconds(3_600.0) == pytest.approx(0.5), (
            "the env cap must still be able to LOWER the reserve"
        )

    def test_a_non_finite_or_non_positive_budget_reserves_nothing(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "0.25")
        assert ck.convex_kernel_reserve_seconds(float("inf")) == 0.0
        assert ck.convex_kernel_reserve_seconds(0.0) == 0.0
        assert ck.convex_kernel_reserve_seconds(-1.0) == 0.0

    def test_an_unparseable_knob_reserves_nothing(self, monkeypatch):
        """Fail closed: a typo must not change the allocation."""
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "one quarter")
        assert ck.convex_kernel_reserve_seconds(8.0) == 0.0


@needs_nl
class TestTheReserveReachesTheAttempt:
    @pytest.mark.slow
    def test_the_attempt_is_shortened_by_the_reserve(self, monkeypatch):
        """The knob has to move the ATTEMPT, not just compute a number.

        On an instance that consumes 100% of the budget: without the reserve the attempt
        gets the whole of it, with it the attempt stops a reserve short and the default
        path gets that slice. The budget is read where the attempt receives it, and the
        attempt has to have used it.
        """
        handed = []
        real = ck.try_convex_solve

        def spy(model, *, time_limit, **kw):
            handed.append(time_limit)
            return real(model, time_limit=time_limit, **kw)

        monkeypatch.setattr(ck, "try_convex_solve", spy)
        monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "0.4")
        for cap in ("2.0", "0.0"):
            monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_CAP", cap)
            _decliner().solve(time_limit=1.0, gap_tolerance=1e-4)
            spent = ck.last_attempt_seconds()
            assert spent >= 0.5 * handed[-1], f"used {spent:.3f}s of {handed[-1]:.3f}s"
        # What the set-up took is off both.
        short, whole = handed
        assert short <= 0.6 < whole <= 1.0, (
            f"of a 1 s budget the attempt was handed {short:.3f}s with a reserve of 40% and "
            f"{whole:.3f}s without: the reserve is not reaching try_convex_solve"
        )


@pytest.fixture(autouse=True)
def _kernel_runs_first(monkeypatch):
    """#1624: this file exercises the kernel's OWN attempt on ``Model.solve``.

    ``clay0303hfsg`` is also a model the convex-MINLP route takes, and by default
    the kernel now defers to the route there, so no attempt would run. The
    ``=0`` opt-out keeps these tests on the kernel-first order they are about.
    """
    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_DEFER_TO_ROUTE", "0")
