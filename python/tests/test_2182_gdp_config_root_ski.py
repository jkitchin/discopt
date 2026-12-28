"""#2182: ``DISCOPT_GDP_CONFIG_ROOT_SKI`` applies the ski-rental rule to the root share.

Under ``DISCOPT_GDP_CONFIG_DEFER`` (default ON) the GDP-config constructor's root
call gets a fixed ``_GDP_CONFIG_DEFER_ROOT_S`` = 1.5 s and the rest of its grant is
held back. With this flag ON the root share is ``min(1.5 s, time the solve spent
before the constructor)``; the hold-back is unchanged, so a solve that runs long
enough still spends the whole grant. Default ON since its §5 panel
(``docs/dev/data/2182-root-ski/``); ``=0`` opts out (BC: it changes which
incumbents are found and when, never a bound).
"""

from __future__ import annotations

import time
import warnings

import discopt.modeling as dm
import discopt.solver as SV
import pytest
from discopt._relax import primal_heuristics as PH

pytestmark = [pytest.mark.smoke, pytest.mark.usefixtures("python_routes")]


def test_default_on_and_opt_out(monkeypatch):
    """Graduated on its §5 panel: unset is ON, ``=0`` (and its spellings) opt out,
    empty is not off."""
    monkeypatch.delenv("DISCOPT_GDP_CONFIG_ROOT_SKI", raising=False)
    assert SV._gdp_config_root_ski_enabled()
    for on in ("", "1", "true", "yes", "on"):
        monkeypatch.setenv("DISCOPT_GDP_CONFIG_ROOT_SKI", on)
        assert SV._gdp_config_root_ski_enabled(), on
    for off in ("0", "false", "no", "off", " OFF "):
        monkeypatch.setenv("DISCOPT_GDP_CONFIG_ROOT_SKI", off)
        assert not SV._gdp_config_root_ski_enabled(), off


def test_root_share_is_capped_by_the_time_already_spent(monkeypatch):
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_DEFER", "1")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_ROOT_SKI", "0")
    # OFF: the fixed 1.5 s share whatever ran before.
    assert SV._gdp_config_root_until(100.0, 50.0, 49.8) == 50.0 + SV._GDP_CONFIG_DEFER_ROOT_S
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_ROOT_SKI", "1")
    # ON: 0.2 s spent before the constructor -> a 0.2 s root share.
    assert SV._gdp_config_root_until(100.0, 50.0, 49.8) == pytest.approx(50.2)
    # More than the share spent before: the fixed share again (unchanged).
    assert SV._gdp_config_root_until(100.0, 50.0, 45.0) == 50.0 + SV._GDP_CONFIG_DEFER_ROOT_S
    # The long-root rule still buys the whole grant now.
    assert SV._gdp_config_root_until(108.6, 100.0, 91.4) == 108.6
    # Never past the full grant, never before ``now``.
    assert SV._gdp_config_root_until(50.1, 50.0, 49.0) == 50.1
    assert SV._gdp_config_root_until(100.0, 50.0, 50.0) == 50.0


def test_defer_off_or_deterministic_keeps_the_single_grant(monkeypatch):
    from discopt.solver_tuning import SolverTuning

    monkeypatch.setenv("DISCOPT_GDP_CONFIG_ROOT_SKI", "1")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_DEFER", "0")
    assert SV._gdp_config_root_until(100.0, 50.0, 49.8) == 100.0
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_DEFER", "1")
    monkeypatch.setattr(SV, "_tuning", lambda: SolverTuning(deterministic=True))
    assert SV._gdp_config_root_until(100.0, 50.0, 49.8) == 100.0


def test_a_short_root_share_keeps_the_rest_held_back():
    """The hold-back reads the shorter root deadline as any other: a root call
    stopped by it leaves the rest of the grant for the deferred call."""
    import numpy as np

    held = SV._gdp_config_hold_back(np.zeros(2), 115.0, 100.2, 100.2)
    assert held is not None and held["remaining"] == pytest.approx(14.8)


def _small_gdp():
    """Two two-way disjunctions over a convex-in-each-disjunct nonlinear row: four
    configurations, a root that is cheap next to the 1.5 s share."""
    m = dm.Model("root_ski")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.either_or([[x <= 1], [x >= 2.5]], name="dx")
    m.either_or([[y <= 1], [y >= 2.5]], name="dy")
    m.subject_to(x * y >= 1.5)
    m.minimize((x - 1.8) ** 2 + (y - 1.7) ** 2 + 0.1 * x * y)
    return m


# Root primal finders that run after the constructor, each with the value it returns
# when it finds nothing (``Optional[ndarray]``, ``Optional[tuple]``, ``list``).
_UNTESTED_FINDERS = {
    "round_and_fix": None,
    "integer_local_search": None,
    "enumerate_binary_seeds_subnlp": [],
}


def _root_grants(monkeypatch, on: bool) -> tuple[list[tuple[float, ...]], list[float], object]:
    """Solve the small GDP, recording each root-share decision the solve makes
    (``_gdp_config_root_until``'s arguments and result) and each grant the
    constructor received. The decision is checked against the rule exactly, so the
    test does not depend on how fast the machine runs the pre-constructor phase."""
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    monkeypatch.setenv("DISCOPT_GDP_LOA_PROPOSER", "0")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_DEFER", "1")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_ROOT_SKI", "1" if on else "0")
    decisions: list[tuple[float, ...]] = []
    grants: list[float] = []
    real_until = SV._gdp_config_root_until
    real_cfg = PH.one_hot_config_subnlp

    def until_spy(full_deadline, now, solve_start):
        out = real_until(full_deadline, now, solve_start)
        decisions.append((full_deadline, now, solve_start, out))
        return out

    def cfg_spy(*a, **k):
        # The #2399 pre-root wave (``dive=False``) has its own grant, not the root share.
        if k.get("dive", True) is not False:
            grants.append(k["deadline"] - time.perf_counter())
        return real_cfg(*a, **k)

    monkeypatch.setattr(SV, "_gdp_config_root_until", until_spy)
    monkeypatch.setattr(PH, "one_hot_config_subnlp", cfg_spy)
    # The later root finders are primal-only and not under test, but they were most
    # of each solve: measured 4.4 s per solve, of it round_and_fix 2.3 s,
    # integer_local_search 0.65 s, enumerate_binary_seeds_subnlp 0.56 s, the
    # constructor under test 0.19 s. Two solves then ran 16 s on a slow CI runner,
    # over the 15 s fast-lane budget. Each now returns its own "found nothing"; the
    # tree still certifies both arms (same status, nodes and optimum, measured).
    for name, nothing in _UNTESTED_FINDERS.items():
        monkeypatch.setattr(PH, name, lambda *a, _r=nothing, **k: _r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _small_gdp().solve(time_limit=40)
    return decisions, grants, r


def test_end_to_end_the_root_call_gets_the_shorter_share(monkeypatch):
    """Fails before #2182: the root call's grant was the fixed 1.5 s."""
    share = SV._GDP_CONFIG_DEFER_ROOT_S
    d_off, g_off, r_off = _root_grants(monkeypatch, on=False)
    d_on, g_on, r_on = _root_grants(monkeypatch, on=True)
    assert d_off and d_on and g_off and g_on, (d_off, d_on, g_off, g_on)
    for decisions, on in ((d_off, False), (d_on, True)):
        full, now, start, out = decisions[0]
        elapsed = now - start
        assert 0.0 <= elapsed < full - now, decisions  # the deferring branch, not "buy now"
        want = min(full, now + (min(share, elapsed) if on else share))
        assert out == pytest.approx(want, abs=1e-12), (on, decisions)
    # ON shortens the share exactly when the pre-constructor phase was shorter than
    # it; on a machine slow enough to spend >= 1.5 s there, ON and OFF coincide.
    _, now, start, out = d_on[0]
    if now - start < share:
        assert out < now + share
    # The constructor really ran on the decided deadline.
    assert g_on[0] <= (d_on[0][3] - d_on[0][1]) + 1e-6
    # Same certified answer: the schedule moves incumbents, never the bound.
    assert r_off.status == r_on.status == "optimal"
    assert r_on.objective == pytest.approx(r_off.objective, rel=1e-4, abs=1e-6)
