"""#2303: the NLP-BB root-cut loop's relative tail-off exit
(``DISCOPT_NLPBB_ROOT_CUTS_TAILOFF``, default ON since the 2026-12-07 §5 panel).

The stall exit fires only after ``STALL_ROUNDS`` rounds that gain nothing, so a loop in
which every round gains a little runs on until it finds no cut, the budget or
``ROUNDS``. On #2303's GDP that is 102 rounds on the Rust root LP under OpenBLAS's
SkylakeX kernel (measured for the PR) and 162 in the issue's original report (53 on
HiGHS); the count is set by BLAS round-off at a dual-degenerate root LP (#2307).

The loop test scripts the root LP's bound sequence, so it does not depend on round-off:
with the exit opted out the loop runs to its round cap, by default it stops on the first
round whose window meets the tail-off condition, and at no earlier round.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import cmir_cuts, cover_cuts
from discopt._tape_nlp_evaluator import cached_tape_evaluator
from discopt.solvers import _root_cuts as RC

MAX_ROUNDS = 60


def _bound(k: int) -> float:
    # Minimization: round k's root LP bound. Every round gains 100/(k(k+1)), far above
    # the stall gate's 1e-6, so the stall exit never fires on this sequence.
    return 100.0 - 100.0 / (k + 1)


def _linear_milp():
    m = dm.Model("tailoff_2303")
    x = m.integer("x", shape=(2,), lb=0, ub=10)
    m.subject_to(x[0] + x[1] >= 1)
    m.minimize(x[0] + x[1])
    return m


def _run_scripted(monkeypatch, flag: str | None):
    if flag is None:
        monkeypatch.delenv("DISCOPT_NLPBB_ROOT_CUTS_TAILOFF", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_NLPBB_ROOT_CUTS_TAILOFF", flag)
    calls = {"lp": 0}
    x_fixed = np.array([0.5, 0.5])

    def scripted_lp(root, cuts_a, cuts_b, time_limit=None):
        k = calls["lp"]
        calls["lp"] += 1
        root.last_obj = _bound(k)
        return _bound(k), x_fixed.copy(), np.zeros(root.A_le.shape[0] + len(cuts_a)), None

    # One cut violated at ``x_fixed``: the pool keeps it, so every round CHOOSES a
    # cut and the ``no_cuts`` exit never fires either.
    def one_cut(*args, **kwargs):
        return [(np.array([-1.0, 0.0]), -1.0)]

    monkeypatch.setattr(RC, "_solve_lp", scripted_lp)
    # The published bound is the LP's dual value (#2788); a scripted LP has no dual.
    monkeypatch.setattr(RC, "_safe_lp_bound", lambda root, *_cuts: root.last_obj)
    monkeypatch.setattr(cmir_cuts, "separate_cmir", one_cut)
    monkeypatch.setattr(cover_cuts, "separate_cover_cuts", lambda *a, **k: [])
    m = _linear_milp()
    lb, ub = np.zeros(2), np.full(2, 10.0)
    is_int = np.ones(2, bool)
    res = RC.generate_root_cuts(
        m, cached_tape_evaluator(m), lb, ub, is_int, np.zeros(2, bool), time_budget_s=1e6,
        max_rounds=MAX_ROUNDS,
    )  # fmt: skip
    return res


def _first_tailoff_round() -> int:
    """The round the exit must stop on, from the stated rule alone."""
    trace = [_bound(0)]
    for r in range(1, MAX_ROUNDS + 1):
        trace.append(_bound(r))
        if len(trace) > RC.TAILOFF_WINDOW:
            recent = abs(trace[-1] - trace[-1 - RC.TAILOFF_WINDOW])
            if recent < RC.TAILOFF_FRAC * abs(trace[-1] - trace[0]):
                return r
    raise AssertionError("the scripted sequence never tails off: the test proves nothing")


@pytest.mark.smoke
def test_flag_is_default_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_NLPBB_ROOT_CUTS_TAILOFF", raising=False)
    assert RC.root_cuts_tailoff_enabled() is True


@pytest.mark.smoke
@pytest.mark.parametrize(
    "val,on", [("1", True), ("", True), ("0", False), ("off", False), ("false", False)]
)
def test_flag_values(monkeypatch, val, on):
    monkeypatch.setenv("DISCOPT_NLPBB_ROOT_CUTS_TAILOFF", val)
    assert RC.root_cuts_tailoff_enabled() is on


@pytest.mark.smoke
@pytest.mark.parametrize("flag", ["0", "no"])
def test_opted_out_a_slowly_gaining_loop_runs_to_its_round_cap(monkeypatch, flag):
    res = _run_scripted(monkeypatch, flag)
    assert res.stop_reason == "rounds", res.stop_reason
    assert res.rounds_run == MAX_ROUNDS
    assert res.improving_rounds == MAX_ROUNDS  # every round gained: stall never fired


@pytest.mark.smoke
@pytest.mark.parametrize("flag", [None, "1"])
def test_the_loop_stops_on_the_first_tailed_off_window(monkeypatch, flag):
    want = _first_tailoff_round()
    assert RC.TAILOFF_WINDOW < want < MAX_ROUNDS  # the exit is what stops it
    res = _run_scripted(monkeypatch, flag)
    assert res.stop_reason == "tailoff", res.stop_reason
    assert res.rounds_run == want, (res.rounds_run, want)
    assert res.bound_trace == [_bound(k) for k in range(want + 1)]
    # The returned bound is the one the LP proved at the stopping round.
    assert res.lp_bound == pytest.approx(_bound(want))


def _gdp_2303():
    R = [(22.0, 120.0, 2.0), (29.0, 260.0, 2.5), (32.0, 380.0, 2.4)]
    SEP = [(0.95, 150.0, 1.2), (0.90, 60.0, 1.6)]
    m = dm.Model("synthesis_nl")
    F, P = m.continuous("F", lb=0, ub=100), m.continuous("P", lb=0, ub=100)
    S = m.continuous("S", lb=0, ub=60)
    CR, CS = m.continuous("CR", lb=0, ub=600), m.continuous("CS", lb=0, ub=300)
    YR, YS = m.boolean("YR", shape=3), m.boolean("YS", shape=2)
    yr, ys = YR.variable, YS.variable
    m.either_or(
        [
            [P <= a * dm.log(1 + F / 10), CR >= f + v * F, yr[k] == 1]
            for k, (a, f, v) in enumerate(R)
        ],
        name="reactor",
    )
    m.either_or(
        [[S == rec * P, CS >= f + v * P, ys[k] == 1] for k, (rec, f, v) in enumerate(SEP)],
        name="separator",
    )
    m.exactly(1, [yr[k] for k in range(3)])
    m.exactly(1, [ys[k] for k in range(2)])
    m.logical(YR[1].implies(~YS[1]))
    m.maximize(30.0 * S - 9.0 * F - CR - CS)
    return m


@pytest.mark.correctness
def test_gdp_2303_certifies_the_same_optimum_with_the_exit_on(monkeypatch, python_routes):
    """The issue's model, flag ON: the stage runs, and the answer is unchanged.

    No round count or stop reason is asserted: those depend on the BLAS kernel (on
    Haswell-class kernels the loop already stops on ``stall`` at 49 rounds).
    """
    monkeypatch.setenv("DISCOPT_NLPBB_ROOT_CUTS_TAILOFF", "1")
    stages = []
    real = RC.generate_root_cuts

    def spy(*a, **k):
        r = real(*a, **k)
        stages.append(r)
        return r

    monkeypatch.setattr(RC, "generate_root_cuts", spy)
    # NLP-BB's root stage: the convex-MINLP auto-pick that sent this model there is gone.
    r = _gdp_2303().solve(gdp_method="big-m", nlp_bb=True, time_limit=60)
    assert len(stages) == 1  # rule 6: the stage fired
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(487.7362, abs=1e-3)
    # Maximization: the root-cut bound is an upper bound on the optimum.
    assert stages[0].lp_bound is None or stages[0].lp_bound >= r.objective - 1e-6
