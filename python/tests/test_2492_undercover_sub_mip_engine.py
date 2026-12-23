"""#2492: undercover's sub-MIP follows the LP/MILP engine switch.

``DISCOPT_UNDERCOVER_SUBMIP_ENGINE`` sends :func:`discopt._relax.undercover.solve_sub_mip`'s
MILP to the engine ``DISCOPT_LP_ENGINE`` names for a pure LP / MILP (HiGHS under
``auto``, through the point-only entry), with the Rust engine after a HiGHS ``error``
under ``auto``. Off, the Rust engine only. Measured on the DOF-deficient pooling ``stp``
models: the Rust simplex stopped at its iteration limit after 17.5 s on
pooling_sppb5stp's sub-LP, which HiGHS solves in 0.41 s.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import undercover as UC
from discopt.solvers import MILPResult, SolveStatus
from discopt.validation.feasibility import verify_point


def _toy():
    """x*y <= 4, x^2 + z >= 1, exp(w) + z <= 10, min -(x + y) + z + w (as in
    ``test_2441_undercover``): the sub-MIP has a free integer and continuous columns."""
    m = dm.Model("uc_engine_toy")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    z = m.continuous("z", lb=0, ub=10)
    w = m.integer("w", lb=0, ub=2)
    m.subject_to(x * y <= 4)
    m.subject_to(x**2 + z >= 1)
    m.subject_to(dm.exp(w) + z <= 10)
    m.minimize(-(x + y) + z + w)
    return m


def _pooling_like():
    """A continuous model whose sub-MIP is a pure LP: flows ``f`` times a pooled
    quality ``q`` define the outflow quality ``w``, with a duplicated definition row
    (the ``stp`` shape: more equality rows than the cover leaves columns)."""
    m = dm.Model("uc_engine_pool")
    q = m.continuous("q", lb=0.0, ub=1.0)
    f = [m.continuous(f"f{i}", lb=0.0, ub=10.0) for i in range(3)]
    w = [m.continuous(f"w{i}", lb=0.0, ub=10.0) for i in range(3)]
    for i in range(3):
        m.subject_to(w[i] == q * f[i])
        m.subject_to(w[i] - q * f[i] == 0)  # the same definition again
        m.subject_to(w[i] <= 0.5 * f[i])
    m.subject_to(f[0] + f[1] + f[2] >= 6.0)
    m.minimize(-(w[0] + w[1] + w[2]) + 0.1 * (f[0] + f[1] + f[2]))
    return m


def _engines(monkeypatch, **env):
    for k in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_UNDERCOVER_SUBMIP_ENGINE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return tuple(name for name, _ in UC._sub_mip_solvers())


def test_flag_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_UNDERCOVER_SUBMIP_ENGINE", raising=False)
    assert UC.undercover_sub_mip_engine_follows_switch()
    monkeypatch.setenv("DISCOPT_UNDERCOVER_SUBMIP_ENGINE", "0")
    assert not UC.undercover_sub_mip_engine_follows_switch()


def test_off_is_rust_only(monkeypatch):
    assert _engines(monkeypatch, DISCOPT_UNDERCOVER_SUBMIP_ENGINE="0") == ("rust",)


@pytest.mark.requires_highs
def test_on_follows_the_switch(monkeypatch):
    # auto: Rust, then HiGHS on a Rust error (the switch's fallback rule, #2868).
    assert _engines(monkeypatch, DISCOPT_UNDERCOVER_SUBMIP_ENGINE="1") == ("rust", "highs")
    # An explicit engine anywhere is honoured and never falls back.
    assert _engines(
        monkeypatch, DISCOPT_UNDERCOVER_SUBMIP_ENGINE="1", DISCOPT_LP_MILP_BACKEND="highs"
    ) == ("highs",)
    assert _engines(
        monkeypatch, DISCOPT_UNDERCOVER_SUBMIP_ENGINE="1", DISCOPT_LP_MILP_BACKEND="rust"
    ) == ("rust",)
    assert _engines(
        monkeypatch, DISCOPT_UNDERCOVER_SUBMIP_ENGINE="1", DISCOPT_LP_ENGINE="rust"
    ) == ("rust",)


def _sub_mip_status(m, monkeypatch, flag: str) -> tuple[H.HeuristicResult, str]:
    monkeypatch.setenv("DISCOPT_UNDERCOVER_SUBMIP_ENGINE", flag)
    r = H.undercover(m, time_limit=20, deterministic=True, post_nlp=False, lp_reference="off")
    subs = r.stats.get("sub_mips") or []
    assert subs, r.stats  # the probe reached a sub-MIP (CLAUDE.md section 6)
    return r, str(subs[-1]["status"])


@pytest.mark.requires_highs
@pytest.mark.parametrize("build", [_toy, _pooling_like])
def test_sub_mip_runs_on_highs_and_the_point_verifies(build, monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")  # the opt-in since #2868
    m = build()
    r_on, st_on = _sub_mip_status(m, monkeypatch, "1")
    assert st_on.endswith("[highs]"), st_on
    r_off, st_off = _sub_mip_status(m, monkeypatch, "0")
    assert st_off.endswith("[rust]"), st_off
    assert r_on.status == r_off.status == "found"
    assert verify_point(m, H._to_flat(m, r_on.x, "x")).ok
    # The sub-MIP optimum, whichever engine reached it.
    assert r_on.objective == pytest.approx(r_off.objective, rel=1e-6, abs=1e-6)


@pytest.mark.requires_highs
def test_a_rust_error_falls_back_to_highs(monkeypatch):
    import discopt.solvers.milp_simplex as MS

    calls = {"n": 0}

    def broken(c, **kw):
        calls["n"] += 1
        return MILPResult(status=SolveStatus.ERROR, x=None, objective=None)

    for k in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(MS, "solve_milp", broken)
    m = _toy()
    r, st = _sub_mip_status(m, monkeypatch, "1")
    assert calls["n"] >= 1
    assert st.endswith("[highs]"), st
    assert r.status == "found"
    assert verify_point(m, H._to_flat(m, r.x, "x")).ok


@pytest.mark.requires_highs
def test_an_explicit_highs_engine_reports_its_error(monkeypatch):
    """``DISCOPT_LP_MILP_BACKEND=highs`` means HiGHS and no fallback: the error is
    the sub-MIP's answer, and no point is made up."""
    import discopt.solvers.milp_highs as MH

    monkeypatch.setattr(
        MH,
        "solve_milp_point",
        lambda c, **kw: MILPResult(status=SolveStatus.ERROR, x=None, objective=None),
    )
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")
    r, st = _sub_mip_status(_toy(), monkeypatch, "1")
    assert "error" in st.lower() and st.endswith("[highs]"), st
    assert r.status != "found"


def test_no_time_left_solves_nothing(monkeypatch):
    called = {"n": 0}

    def never(c, **kw):
        called["n"] += 1
        raise AssertionError("no engine may run without time")

    monkeypatch.setattr(UC, "_sub_mip_solvers", lambda: (("rust", never),))
    m = _toy()
    ev = H._evaluator(m)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    is_int = np.array([False, False, False, True])
    out = UC.solve_sub_mip(
        ev, m, 0.5 * (lb + ub), frozenset({0}), lb=lb, ub=ub, is_int=is_int, time_limit=0.0
    )
    assert called["n"] == 0
    assert out.x is None and out.status == "no time left"
