"""A raising GDP disjunct-configuration constructor is reported at WARNING, and the solve goes on.

Every call site of ``one_hot_config_subnlp`` catches its exceptions, which is right:
it is a primal heuristic, and a crash in it must not kill a solve whose bound is
still certifiable. But the catch logged at DEBUG, so a constructor that raised read
exactly like one that searched and found nothing (CLAUDE.md §7). It was found when an
instrument's own exception, raised from a hook at the NLP-B&B root call, was
swallowed and the solve silently ran on for its whole time limit.

Each test injects a raising constructor at one call site and asserts both halves:
the WARNING carries the traceback, and the solve still returns its certified optimum.
"""

from __future__ import annotations

import logging
import warnings

import discopt.modeling as dm
import discopt.solver as SV
import pytest
from discopt._relax import primal_heuristics as PH

pytestmark = pytest.mark.smoke


class _Injected(RuntimeError):
    pass


def _spatial_gdp():
    """Nonconvex: two disjuncts, a bilinear objective, needs branching."""
    m = dm.Model("raise_spatial")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.either_or([[x + y <= 2], [x + y >= 5, x <= 3.5]], name="d")
    m.subject_to(x * y >= 1)
    m.minimize(-x * y + 0.3 * x**2 - y)
    return m


def _convex_gdp():
    """Convex with a nonlinear row: routes to NLP-B&B, and the root is fractional."""
    m = dm.Model("raise_convex")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.either_or([[x + y <= 1], [x + y >= 3], [x - y >= 2]], name="d")
    m.subject_to(x**2 + y**2 <= 12)
    m.minimize((x - 1.6) ** 2 + (y - 0.4) ** 2)
    return m


def _solve(build, monkeypatch, caplog, raise_on_call: int, preroot: bool = False):
    """Solve with the constructor raising on its ``raise_on_call``-th call (1-based).

    The #2399 pre-root wave (``dive=False``) is a call site of its own: by default
    it passes through uncounted, so the other sites keep their call numbers;
    ``preroot=True`` counts only it."""
    calls = {"n": 0}
    real = PH.one_hot_config_subnlp

    def flaky(*a, **k):
        if (k.get("dive", True) is False) != preroot:
            return real(*a, **k)
        calls["n"] += 1
        if calls["n"] == raise_on_call:
            raise _Injected("injected constructor failure")
        return real(*a, **k)

    monkeypatch.setattr(PH, "one_hot_config_subnlp", flaky)
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # The NLP-BB tree is no longer picked for a convex model by itself; it is asked.
            r = build().solve(time_limit=40, **({"nlp_bb": True} if build is _convex_gdp else {}))
    assert calls["n"] >= raise_on_call, f"the injected failure never fired ({calls['n']} calls)"
    hits = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING
        and "GDP config subNLP" in rec.getMessage()
        and rec.exc_info is not None
        and rec.exc_info[0] is _Injected
    ]
    return r, hits


def _assert_reported_and_solved(r, hits, site):
    assert len(hits) == 1, f"expected one WARNING with the traceback, got {len(hits)}"
    assert site in hits[0].getMessage()
    assert r.status == "optimal" and r.gap_certified


@pytest.mark.parametrize(
    "build, site",
    [(_spatial_gdp, "spatial root"), (_convex_gdp, "nlp-bb root")],
)
def test_root_call_raise_is_a_warning(build, site, monkeypatch, caplog):
    # #2399: on this model the pre-root wave already finds the optimum and the root
    # proves it, so the root constructor (correctly) never runs; this test is about
    # the root/deferred call sites, so the pre-root wave is pinned off.
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_PREROOT", "0")
    # The Python trees are what own these two call sites (#2015 routes the spatial
    # model to the native kernel by default; that site is tested below).
    monkeypatch.setattr(SV, "_crate_declines", lambda options: "the Python tree")
    r, hits = _solve(build, monkeypatch, caplog, raise_on_call=1)
    _assert_reported_and_solved(r, hits, site)


@pytest.mark.parametrize(
    "build, site",
    [
        (_spatial_gdp, "spatial deferred"),
        pytest.param(
            _convex_gdp,
            "nlp-bb deferred",
            # The automatic NLP-BB pick for a convex model reached this site; it is
            # removed, and with ``nlp_bb=True`` the injected raise lands on the spatial
            # root site instead (measured 2026-12-27). Leaves the site untested.
            marks=pytest.mark.xfail(strict=True, reason="the nlp-bb deferred site is not reached"),
        ),
    ],
)
def test_deferred_call_raise_is_a_warning(build, site, monkeypatch, caplog):
    # #2399: on this model the pre-root wave already finds the optimum and the root
    # proves it, so the root constructor (correctly) never runs; this test is about
    # the root/deferred call sites, so the pre-root wave is pinned off.
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_PREROOT", "0")
    monkeypatch.setattr(SV, "_crate_declines", lambda options: "the Python tree")
    # #2143: with the root wave forced empty, the (default-ON) LOA proposer fires and
    # LOA's own subproblem solves run the wave too, adding calls this spy would count.
    # This test is about the deferral, so the proposer is pinned off.
    monkeypatch.setenv("DISCOPT_GDP_LOA_PROPOSER", "0")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_DEFER", "1")
    # A zero root share holds the whole grant back, and making it due at iteration
    # 1 reaches the deferred call without depending on wall-clock timing.
    monkeypatch.setattr(SV, "_GDP_CONFIG_DEFER_ROOT_S", 0.0)
    monkeypatch.setattr(SV, "_gdp_config_deferred_due", lambda h, it, now: h is not None and it > 0)
    r, hits = _solve(build, monkeypatch, caplog, raise_on_call=2)
    _assert_reported_and_solved(r, hits, site)


def test_preroot_call_raise_is_a_warning(monkeypatch, caplog):
    """#2399: the pre-root wave's own call site reports a raise the same way."""
    monkeypatch.setattr(SV, "_crate_declines", lambda options: "the Python tree")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_PREROOT", "1")
    r, hits = _solve(_spatial_gdp, monkeypatch, caplog, raise_on_call=1, preroot=True)
    _assert_reported_and_solved(r, hits, "spatial pre-root")
