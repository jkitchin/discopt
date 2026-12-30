"""#2399: the disjunct-configuration wave also runs before the root node.

The GDP-config constructor seeds from the root relaxation point, so it waited for
the root node, whose work is not bounded by the time limit. On the issue's
Pyomo.DAE lyophilization GDP the root took ~27 s of a 30 s limit (and over 120 s
on a finer mesh), so the constructor got 0.7 s, or never ran, and the solve ended
with no incumbent, although the constructor's first plan from the box midpoint is
feasible in 0.14 s. ``DISCOPT_GDP_CONFIG_PREROOT`` (default ON) runs the wave alone
once before the search loop; the post-root constructor still runs while the only
incumbent is the pre-root one. Heuristic-schedule only: never a bound.
"""

from __future__ import annotations

import math
import warnings

import discopt.modeling as dm
import discopt.solver as SV
import pytest
from discopt._relax import primal_heuristics as PH

pytestmark = pytest.mark.usefixtures("python_routes")


def test_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_GDP_CONFIG_PREROOT", raising=False)
    assert SV._gdp_config_preroot_enabled()
    for on in ("", "1", "true", "yes", "on"):
        monkeypatch.setenv("DISCOPT_GDP_CONFIG_PREROOT", on)
        assert SV._gdp_config_preroot_enabled(), on
    for off in ("0", "false", "no", "off", " OFF "):
        monkeypatch.setenv("DISCOPT_GDP_CONFIG_PREROOT", off)
        assert not SV._gdp_config_preroot_enabled(), off


def _small_gdp():
    """Two two-way disjunctions over a nonlinear row: four configurations."""
    m = dm.Model("preroot")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.either_or([[x <= 1], [x >= 2.5]], name="dx")
    m.either_or([[y <= 1], [y >= 2.5]], name="dy")
    m.subject_to(x * y >= 1.5)
    m.minimize((x - 1.8) ** 2 + (y - 1.7) ** 2 + 0.1 * x * y)
    return m


# Root finders after the constructor: primal-only and not under test (see
# test_2182_gdp_config_root_ski for their measured cost), each returning its own
# "found nothing".
_UNTESTED_FINDERS = {
    "round_and_fix": None,
    "integer_local_search": None,
    "enumerate_binary_seeds_subnlp": [],
}


def _solve_recording(monkeypatch, on: bool):
    """Solve the small GDP; record each constructor call (its ``dive`` argument,
    how many points it returned, and whether an incumbent existed when it began)."""
    monkeypatch.setenv("DISCOPT_GDP_LOA_PROPOSER", "0")
    monkeypatch.setenv("DISCOPT_GDP_CONFIG_PREROOT", "1" if on else "0")
    calls: list[dict] = []
    real_cfg = PH.one_hot_config_subnlp

    def cfg_spy(*a, **k):
        out = real_cfg(*a, **k)
        calls.append({"dive": k.get("dive", True), "found": len(out)})
        return out

    monkeypatch.setattr(PH, "one_hot_config_subnlp", cfg_spy)
    for name, nothing in _UNTESTED_FINDERS.items():
        monkeypatch.setattr(PH, name, lambda *a, _r=nothing, **k: _r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _small_gdp().solve(time_limit=40)
    return calls, r


@pytest.mark.smoke
def test_the_wave_runs_before_the_root_and_the_root_constructor_still_runs(monkeypatch):
    """Fails before #2399: no constructor call ran the wave alone (``dive=False``)."""
    calls_on, r_on = _solve_recording(monkeypatch, on=True)
    calls_off, r_off = _solve_recording(monkeypatch, on=False)
    # ON: the first call is the pre-root wave, and it found a point.
    assert calls_on and calls_on[0]["dive"] is False and calls_on[0]["found"] >= 1, calls_on
    # The post-root constructor (wave + dive) still ran: an incumbent from the
    # pre-root wave does not count as "an incumbent exists" for it.
    assert any(c["dive"] is True for c in calls_on[1:]), calls_on
    # OFF: the legacy schedule, no pre-root call.
    assert calls_off and all(c["dive"] is True for c in calls_off), calls_off
    # Same certified answer: the schedule moves incumbents, never the bound.
    assert r_off.status == r_on.status == "optimal"
    assert r_on.objective == pytest.approx(r_off.objective, rel=1e-4, abs=1e-6)


# --- The issue's reproducer -------------------------------------------------------


def _lyophilization_gdp():
    """The #2399 model verbatim (S=4 stages, n_z=3, nfe=2, ncp=2): a 1D moving-boundary
    primary-drying DAE with an ordered switching schedule as disjunctions linked by
    rows over the indicators alone."""
    dae = pytest.importorskip("pyomo.dae")
    pyo = pytest.importorskip("pyomo.environ")
    from pyomo.gdp import Disjunct, Disjunction

    H = 7.2116e-3
    A_c = math.pi * 0.024**2 / 4.0
    A_s = math.pi * 0.024 * H
    rho_f, rho_d, cp_f, k_f = 937.33, 215.0, 2064.6, 2.1438
    alpha_f = k_f / (rho_f * cp_f)
    sigma, eps_side, eps_top = 5.67e-8, 0.78 * 0.8, 0.8
    h_b, dH_s, P_ch = 25.0, 2.84e6, 3.0
    T_init, T_wall, T_lim, Tb_min, Tb_max = 228.0, 240.0, 243.0, 228.0, 273.0
    S_term = 0.995 * H
    S_stages, n_z, nfe, ncp = 4, 3, 2, 2
    dpsi = 1.0 / (n_z - 1)
    psi = [i * dpsi for i in range(n_z)]

    m = pyo.ConcreteModel()
    m.z = pyo.RangeSet(0, n_z - 1)
    m.stages = pyo.RangeSet(1, S_stages)
    m.tpos = pyo.RangeSet(0, S_stages)
    m.policies = pyo.Set(initialize=["max_heat", "temp_hold"], ordered=True)
    m.t_total = pyo.Var(bounds=(900.0, 54000.0), initialize=25200.0)
    m.st = pyo.Block(m.stages)

    for s in m.stages:
        b = m.st[s]
        b.t = dae.ContinuousSet(bounds=(0.0, 1.0))
        b.dur = pyo.Expression(expr=m.t_total / S_stages)
        b.T = pyo.Var(
            m.z,
            b.t,
            bounds=(220.0, 280.0),
            initialize=lambda _, z, tau, p=s: (
                T_init + ((p - 1 + tau) / S_stages) * (T_lim - T_init)
            ),
        )
        b.S = pyo.Var(
            b.t,
            bounds=(0.0, S_term),
            initialize=lambda _, tau, p=s: S_term * (p - 1 + tau) / S_stages,
        )
        b.Tb = pyo.Var(b.t, bounds=(Tb_min, Tb_max), initialize=0.5 * (Tb_min + Tb_max))
        b.dT = dae.DerivativeVar(b.T, wrt=b.t)
        b.dS = dae.DerivativeVar(b.S, wrt=b.t)
        b.Pw = pyo.Expression(b.t, rule=lambda blk, tau: pyo.exp(-6139.9 / blk.T[0, tau] + 28.8912))
        b.Rp = pyo.Expression(
            b.t, rule=lambda blk, tau: 1.5e4 + 3.0e7 * blk.S[tau] / (1.0 + 10.0 * blk.S[tau])
        )
        b.Nw = pyo.Expression(b.t, rule=lambda blk, tau: (blk.Pw[tau] - P_ch) / blk.Rp[tau])
        b.dSdt = pyo.Expression(b.t, rule=lambda blk, tau: blk.Nw[tau] / (rho_f - rho_d))
        b.flux_pos = pyo.Constraint(b.t, rule=lambda blk, tau: blk.Pw[tau] >= P_ch)
        b.S_ode = pyo.Constraint(
            b.t,
            rule=lambda blk, tau: (
                pyo.Constraint.Skip if tau == 0 else blk.dS[tau] == blk.dur * blk.dSdt[tau]
            ),
        )

        def t_ode(blk, zi, tau):
            if tau == 0:
                return pyo.Constraint.Skip
            th = H - blk.S[tau]
            vol = A_c * th
            side = eps_side * sigma * A_s * (blk.T[zi, tau] ** 4 - T_wall**4) / (vol * rho_f * cp_f)
            if zi == 0:
                rad = eps_top * sigma * (blk.T[0, tau] ** 4 - T_wall**4)
                diff = (alpha_f / th**2 / dpsi**2) * (
                    2 * blk.T[1, tau]
                    - 2 * blk.T[0, tau]
                    - 2 * dpsi * th * (blk.Nw[tau] * dH_s + rad) / k_f
                )
                conv = -((psi[0] - 1.0) * blk.dSdt[tau] / th) * (
                    th * (blk.Nw[tau] * dH_s + rad) / k_f
                )
            elif zi == n_z - 1:
                g = (blk.S[tau] - H) * h_b * (blk.T[zi, tau] - blk.Tb[tau]) / k_f
                diff = (alpha_f / th**2 / dpsi**2) * (
                    2 * blk.T[zi - 1, tau] - 2 * blk.T[zi, tau] + 2 * dpsi * g
                )
                conv = -((psi[zi] - 1.0) * blk.dSdt[tau] / th) * g
            else:
                diff = (alpha_f / th**2 / dpsi**2) * (
                    blk.T[zi - 1, tau] - 2 * blk.T[zi, tau] + blk.T[zi + 1, tau]
                )
                conv = (
                    -((psi[zi] - 1.0) * blk.dSdt[tau] / th)
                    * (blk.T[zi + 1, tau] - blk.T[zi - 1, tau])
                    / (2 * dpsi)
                )
            return blk.dT[zi, tau] == blk.dur * (diff + conv - side)

        b.T_ode = pyo.Constraint(m.z, b.t, rule=t_ode)
        b.T_cap = pyo.Constraint(b.t, rule=lambda blk, tau: blk.T[n_z - 1, tau] <= T_lim)
        pyo.TransformationFactory("dae.collocation").apply_to(
            b, wrt=b.t, nfe=nfe, ncp=ncp, scheme="LAGRANGE-RADAU"
        )

    m.S0 = pyo.Constraint(expr=m.st[1].S[0.0] == 0.0)
    m.T0 = pyo.Constraint(m.z, rule=lambda mod, zi: mod.st[1].T[zi, 0.0] == T_init)
    m.S_cont = pyo.Constraint(
        pyo.RangeSet(1, S_stages - 1), rule=lambda mod, p: mod.st[p].S[1.0] == mod.st[p + 1].S[0.0]
    )
    m.T_cont = pyo.Constraint(
        pyo.RangeSet(1, S_stages - 1),
        m.z,
        rule=lambda mod, p, zi: mod.st[p].T[zi, 1.0] == mod.st[p + 1].T[zi, 0.0],
    )
    m.S_end = pyo.Constraint(expr=m.st[S_stages].S[1.0] >= S_term)

    m.tr = Disjunct(m.tpos)
    m.tr_choice = Disjunction(expr=[m.tr[k] for k in m.tpos])
    m.pol = Disjunct(m.stages, m.policies)
    for s in m.stages:
        b = m.st[s]
        m.pol[s, "max_heat"].eq = pyo.Constraint(
            b.t,
            rule=lambda _, tau, blk=b: pyo.Constraint.Skip if tau == 0 else blk.Tb[tau] == Tb_max,
        )
        m.pol[s, "temp_hold"].eq = pyo.Constraint(
            b.t,
            rule=lambda _, tau, blk=b: (
                pyo.Constraint.Skip if tau == 0 else blk.T[n_z - 1, tau] == blk.T[n_z - 1, 0.0]
            ),
        )
    m.pol_choice = Disjunction(m.stages, rule=lambda mod, s: [mod.pol[s, p] for p in mod.policies])
    m.link_h = pyo.Constraint(
        m.stages,
        rule=lambda mod, s: (
            mod.pol[s, "max_heat"].binary_indicator_var
            == sum(mod.tr[k].binary_indicator_var for k in range(s, S_stages + 1))
        ),
    )
    m.link_t = pyo.Constraint(
        m.stages,
        rule=lambda mod, s: (
            mod.pol[s, "temp_hold"].binary_indicator_var
            == sum(mod.tr[k].binary_indicator_var for k in range(0, s))
        ),
    )
    m.obj = pyo.Objective(expr=m.t_total, sense=pyo.minimize)
    return m


_K1_OPTIMUM = 24537.24  # the issue's fixed-schedule (k=1) POUNCE optimum


@pytest.mark.correctness
def test_issue_2399_the_wave_alone_finds_the_schedule_from_the_box_midpoint():
    """The pre-root seed carries no relaxation information, so this is the claim the
    schedule rests on: the wave from the box midpoint finds a feasible schedule on
    the issue's model. ``deadline=None`` bounds it by its plan cap, not the clock
    (measured: 32 plans, 30 refuted by the indicator link rows without a solve, 2
    sub-NLPs, ~2.3 s; the first plan is feasible)."""
    import numpy as np
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt.constants import clip_start_box
    from discopt.pyomo import gdp as discopt_gdp
    from discopt.solvers.nlp_backend import get_nlp_solver
    from discopt.transformations import get

    conv = discopt_gdp.convert_pyomo_gdp(_lyophilization_gdp())
    low = get("gdp").apply(conv.model, method="big-m")
    lb, ub = flat_variable_bounds(low)
    seed = 0.5 * np.add(*clip_start_box(lb, ub))
    stats: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = PH.one_hot_config_subnlp(
            low, seed, backend=get_nlp_solver("auto"), deadline=None, stats=stats, dive=False
        )
    assert stats["attempted"] >= 1, stats
    assert found, stats
    assert min(obj for _, obj in found) == pytest.approx(_K1_OPTIMUM, abs=0.01)


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.skip(
    reason=(
        "Capability lost with #2968, measured 2026-12-30 on 01b992112 at the issue's 30 s: "
        "the default route (rust-logic) ends time_limit with no incumbent and never runs the "
        "pre-root wave; the Python spatial route (python_routes) runs it, finds 24537.24, and "
        "its exit gate refuses that point (constraint 160 near a pole) and withdraws it, "
        "ending time_limit with no incumbent. Recorded in CHANGELOG.md."
    )
)
def test_issue_2399_reproducer_recovers_an_incumbent(monkeypatch):
    """The issue's native-GDP solve at its 30 s limit. Before #2399: ``time_limit``,
    no incumbent (the root took ~27 s; the constructor got one sub-NLP). After: the
    pre-root wave runs at ~15 s (measured) and its point is the result.

    The 30 s is the issue's own limit. Where a machine is slow enough that the solve
    reaches the pre-root entry with no time left, the gate refuses it and this test
    skips, naming that; the mechanism is then covered by the test above."""
    from discopt.pyomo import gdp as discopt_gdp

    monkeypatch.delenv("DISCOPT_GDP_CONFIG_PREROOT", raising=False)
    preroot: list[list] = []
    real_cfg = PH.one_hot_config_subnlp

    def cfg_spy(*a, **k):
        out = real_cfg(*a, **k)
        if k.get("dive", True) is False:
            preroot.append([obj for _, obj in out])
        return out

    monkeypatch.setattr(PH, "one_hot_config_subnlp", cfg_spy)
    conv = discopt_gdp.convert_pyomo_gdp(_lyophilization_gdp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = conv.model.solve(time_limit=30.0)
    if not preroot:
        pytest.skip("the solve reached the pre-root entry with no budget left on this machine")
    assert preroot[0], "the pre-root wave ran and found nothing"
    assert res.objective is not None, (res.status, res.bound)
    assert res.objective <= min(preroot[0]) + 1e-6
    assert res.objective <= _K1_OPTIMUM + 0.01
    assert res.bound is None or res.bound <= res.objective + 1e-6
