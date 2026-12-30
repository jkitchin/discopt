"""#1940: the integer-bilinear lift must be adopted because it wins, not because it is possible.

The lift (``integer.bilinear``) turns an integer-bilinear MINLP into an exact pure
MILP. It wins on most of what it applies to and loses 5-30x on dense integer QPs,
and no structural separator survived measurement, so ``solve_model`` now RACES the
two exact formulations (``solver._ipx_lift_race``): a lifted slice, an un-lifted
slice, then the arm with the smaller gap, all merged. These tests pin:

* the control flow, against a stubbed ``solve_model`` (fast and clock-free);
* that the race is invisible where the lift certifies inside its first slice --
  the same tree and the same certificate as the legacy rule (CLAUDE.md §5,
  bound-neutral regime). Whether it does is read off the race's first arm: the
  slice is wall-clock, so on a slow enough machine it does not;
* that it declines the lift on an instance where the lift loses;
* the guards that keep the legacy rule (opt-out, ``deterministic``, short limits,
  callbacks / warm starts, cheap-first, nested arms).
"""

from __future__ import annotations

import math
import os
import types
import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import solver as S
from discopt.modeling.core import from_nl

DATA = os.path.join(os.path.dirname(__file__), "data")


def _nl(name):
    for d in ("minlplib", "minlplib_nl"):
        p = os.path.join(DATA, d, f"{name}.nl")
        if os.path.exists(p):
            return from_nl(p)
    raise AssertionError(f"{name}.nl not found")


# --------------------------------------------------------------------------
# Control flow, against a stub: which arms run, with what budget, and what is
# returned. No real solve, so no clock decides anything here.
# --------------------------------------------------------------------------


def _fake(obj, bound, certified, nodes=10):
    return S.SolveResult(
        status="optimal" if certified else "time_limit",
        objective=obj,
        bound=bound,
        gap_certified=certified,
        node_count=nodes,
        bound_valid=bound is not None,
    )


class _Stub:
    """Stands in for ``solve_model``; answers per arm from a script."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def __call__(self, **kw):
        arm = S._IPX_RACE_ARM.get()
        self.calls.append((arm, kw))
        return self.script[arm].pop(0)


def _entry(**extra):
    model = types.SimpleNamespace(name="m")
    args = dict(model=model, time_limit=60.0, max_nodes=1000, gap_tolerance=1e-4, kwargs={})
    args.update(extra)
    return args


def _race(monkeypatch, script, **entry):
    stub = _Stub(script)
    monkeypatch.setattr(S, "solve_model", stub)
    import time

    result = S._ipx_lift_race(_entry(**entry), time.perf_counter(), False)
    return result, stub


@pytest.mark.smoke
def test_a_lift_that_certifies_in_its_slice_is_the_answer(monkeypatch):
    lifted = _fake(5.0, 5.0, True)
    result, stub = _race(monkeypatch, {"lift": [lifted]})
    assert result is lifted
    assert [arm for arm, _ in stub.calls] == ["lift"], "no un-lifted slice may run"
    assert stub.calls[0][1]["time_limit"] == pytest.approx(S._IPX_RACE_SLICE_S)


@pytest.mark.smoke
def test_an_unlifted_slice_that_certifies_wins_and_keeps_its_certificate(monkeypatch):
    result, stub = _race(
        monkeypatch,
        {"lift": [_fake(7.0, 1.0, False, nodes=40)], "unlifted": [_fake(5.0, 5.0, True, 3)]},
    )
    assert [arm for arm, _ in stub.calls] == ["lift", "unlifted"]
    assert result.objective == 5.0 and result.gap_certified and result.status == "optimal"
    # Work is a statistic of the call, not of the winning arm.
    assert result.node_count == 43
    # The second slice is charged the first one's nodes.
    assert stub.calls[1][1]["max_nodes"] == 1000 - 40


@pytest.mark.smoke
@pytest.mark.parametrize(
    "lift_gap_pair,unlifted_gap_pair,expected",
    [
        ((10.0, 9.9), (10.0, 5.0), "lift"),  # lift has the smaller gap
        ((10.0, 5.0), (10.0, 9.9), "unlifted"),
        ((10.0, 5.0), (10.0, 5.0), "lift"),  # a tie keeps the legacy choice
        # Neither has an incumbent (#1944): the tighter dual bound continues.
        ((None, 5.0), (None, 4.0), "lift"),
        ((None, 5.7), (None, 15.2), "unlifted"),  # tln6's measured slice bounds
        ((None, 5.0), (None, 5.0), "lift"),  # equal bounds keep the legacy choice
        ((None, None), (None, 15.2), "lift"),  # no bound to compare keeps the lift
        ((None, 5.0), (10.0, 4.0), "unlifted"),  # only one has a gap at all
    ],
)
def test_neither_slice_certifies_so_the_smaller_gap_continues(
    monkeypatch, lift_gap_pair, unlifted_gap_pair, expected
):
    final = _fake(9.0, 9.0, True)
    result, stub = _race(
        monkeypatch,
        {
            "lift": [_fake(*lift_gap_pair, False)] + ([final] if expected == "lift" else []),
            "unlifted": [_fake(*unlifted_gap_pair, False)]
            + ([final] if expected == "unlifted" else []),
        },
    )
    arms = [arm for arm, _ in stub.calls]
    assert arms == ["lift", "unlifted", expected]
    # The continuation gets the rest of the caller's budget, not another slice.
    assert stub.calls[2][1]["time_limit"] > 60.0 - 2 * S._IPX_RACE_SLICE_S - 1.0
    assert result.objective == 9.0 and result.gap_certified


@pytest.mark.smoke
@pytest.mark.parametrize(
    "lifted_bound,unlifted_bound,maximize,expected",
    [
        (5.7, 15.2, False, "unlifted"),
        (15.2, 5.7, False, "lift"),
        (5.7, 15.2, True, "lift"),  # maximize: the LOWER bound is the tighter one
        (15.2, 5.7, True, "unlifted"),
        (float("inf"), 5.0, False, "lift"),
    ],
)
def test_without_incumbents_the_tighter_bound_continues(
    lifted_bound, unlifted_bound, maximize, expected
):
    lifted = _fake(None, lifted_bound, False)
    unlifted = _fake(None, unlifted_bound, False)
    assert S._ipx_continuation_arm(lifted, unlifted, maximize) == expected
    # With an incumbent on either side the gap still decides, bounds aside.
    assert S._ipx_continuation_arm(_fake(16.0, 5.7, False), unlifted, maximize) == "lift"


@pytest.mark.smoke
def test_the_merge_keeps_the_best_incumbent_and_the_tightest_bound(monkeypatch):
    """#1940's "mixed" rows: the lift has the tighter bound, the spatial route the
    better incumbent. Both are valid for the caller's model, so both are kept."""
    result, _ = _race(
        monkeypatch,
        {
            "lift": [_fake(-70.21, -81.12, False)],
            "unlifted": [_fake(-80.08, -97.05, False), _fake(-80.08, -90.0, False)],
        },
    )
    assert result.objective == pytest.approx(-80.08)
    assert result.bound == pytest.approx(-81.12)
    assert not result.gap_certified


@pytest.mark.smoke
def test_every_arm_receives_the_callers_options_verbatim(monkeypatch):
    lifted = _fake(5.0, 5.0, True)
    _, stub = _race(
        monkeypatch,
        {"lift": [lifted]},
        gap_tolerance=3e-3,
        kwargs={"pounce_scaling": "x"},
    )
    kw = stub.calls[0][1]
    assert kw["gap_tolerance"] == 3e-3
    assert kw["pounce_scaling"] == "x", "a **kwargs option was dropped"
    assert "kwargs" not in kw


@pytest.mark.smoke
def test_the_default_node_budget_is_not_charged_per_slice(monkeypatch):
    """#2010: the default ``max_nodes`` is not a cap the caller chose -- the MILP
    engine reads it as uncapped (#1874). Charged per slice, a lift slice that spent
    most of it handed the continuation ``default - spent``, which the engine then
    honoured as a caller's cap; tln4 stopped uncertified at 2.9 s of 120 s. Every
    arm must see the default itself, and a spent default must not end the race."""
    default = S._DEFAULT_MAX_NODES
    _, stub = _race(
        monkeypatch,
        {
            "lift": [_fake(10.0, 9.0, False, nodes=default - 100), _fake(10.0, 10.0, True)],
            "unlifted": [_fake(10.0, 5.0, False, nodes=500)],
        },
        max_nodes=default,
    )
    assert [arm for arm, _ in stub.calls] == ["lift", "unlifted", "lift"]
    assert [kw["max_nodes"] for _, kw in stub.calls] == [default, default, default]


@pytest.mark.smoke
def test_a_callers_node_cap_is_one_budget_over_the_slices(monkeypatch):
    """#2010 leaves an explicit ``max_nodes`` as one budget for the whole call."""
    _, stub = _race(
        monkeypatch,
        {
            "lift": [_fake(10.0, 9.0, False, nodes=300), _fake(10.0, 10.0, True)],
            "unlifted": [_fake(10.0, 5.0, False, nodes=200)],
        },
        max_nodes=1000,
    )
    assert [kw["max_nodes"] for _, kw in stub.calls] == [1000, 700, 500]
    _, stub = _race(
        monkeypatch,
        {
            "lift": [_fake(10.0, 9.0, False, nodes=800)],
            "unlifted": [_fake(10.0, 5.0, False, nodes=200)],
        },
        max_nodes=1000,
    )
    assert len(stub.calls) == 2, "a spent caller cap must end the race"


@pytest.mark.smoke
def test_only_the_continuation_may_take_the_incumbent_extension(monkeypatch):
    """``Model.solve`` grants the primary an extension past its limit while it
    holds an incumbent (#917). A slice that inherited it ran 15.5 s on a 5 s
    budget (``arrqp_n15``) and starved the continuation."""
    _, stub = _race(
        monkeypatch,
        {
            "lift": [_fake(10.0, 5.0, False)],
            "unlifted": [_fake(10.0, 9.0, False), _fake(10.0, 10.0, True)],
        },
        incumbent_time_extension=10.5,
    )
    ext = [kw["incumbent_time_extension"] for _, kw in stub.calls]
    assert ext == [0.0, 0.0, 10.5]


@pytest.mark.smoke
def test_the_entry_snapshot_holds_every_parameter():
    """The race re-enters with ``solve_model``'s arguments as received; the snapshot
    is taken from ``locals()`` on the first line of the body, so it must be the
    parameter set exactly (anything else would be forwarded as a bogus option)."""
    import inspect

    src = inspect.getsource(S.solve_model)
    body = src.split('"""', 2)[2]
    first = next(
        line.strip()
        for line in body.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    assert first == "_ipx_entry_args = dict(locals())", first


@pytest.mark.smoke
def test_default_on_with_an_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_IPX_RACE", raising=False)
    assert S._ipx_race_enabled() is True
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("DISCOPT_IPX_RACE", off)
        assert S._ipx_race_enabled() is False, off
    monkeypatch.setenv("DISCOPT_IPX_RACE", "1")
    assert S._ipx_race_enabled() is True


# --------------------------------------------------------------------------
# Guards: each keeps the legacy rule, i.e. the race never runs.
# --------------------------------------------------------------------------


def _spy_race(monkeypatch):
    calls = []
    real = S._ipx_lift_race

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(S, "_ipx_lift_race", spy)
    return calls


@pytest.mark.smoke
@pytest.mark.parametrize(
    "env,solve_kw",
    [
        ({"DISCOPT_IPX_RACE": "0"}, {}),
        ({}, {"deterministic": True}),
        ({}, {"time_limit": S._IPX_RACE_MIN_LIMIT_S - 1.0}),
        ({}, {"incumbent_callback": lambda *a, **k: None}),
        ({"DISCOPT_IPX_CHEAP_FIRST": "1"}, {}),
    ],
    ids=["opt-out", "deterministic", "short-limit", "callback", "cheap-first"],
)
def test_guards_keep_the_legacy_rule(monkeypatch, env, solve_kw):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    calls = _spy_race(monkeypatch)
    kw = {"time_limit": 60.0, **solve_kw}
    r = _nl("prob03").solve(**kw)
    assert r.status == "optimal" and r.objective == pytest.approx(10.0)
    assert not calls, "the race ran under a guard that must keep the legacy rule"


@pytest.mark.smoke
@pytest.mark.usefixtures("python_routes")
def test_the_race_runs_on_an_adopted_instance(monkeypatch):
    """§6: the guard test above must not pass because the race never runs at all."""
    monkeypatch.delenv("DISCOPT_IPX_RACE", raising=False)
    monkeypatch.delenv("DISCOPT_IPX_CHEAP_FIRST", raising=False)
    # #2387: prob02/prob03 have rotated-cone rows; with the generic cone
    # detector on they certify convex and are routed to the MIP-NLP family
    # (measured: both optimal and certified, prob02 0.020 s vs 0.115 s), so the
    # race never runs. The race is what is tested: keep the written form.
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "0")
    calls = _spy_race(monkeypatch)
    r = _nl("prob03").solve(time_limit=60.0)
    assert r.status == "optimal" and r.gap_certified
    assert calls == [1]


@pytest.mark.parametrize("name,opt", [("prob02", 112235.0), ("prob03", 10.0)])
def test_the_cone_rows_certify_on_the_default_path(name, opt, monkeypatch):
    """The default-path companion of the pinned tests (#2387 review): with the
    generic cone detector on, prob02/prob03 leave the race for the convex route,
    and must still certify their known optima (minlplib.solu)."""
    monkeypatch.delenv("DISCOPT_QUAD_CONE_DETECT", raising=False)
    r = _nl(name).solve(time_limit=60.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(opt, rel=1e-6)


# --------------------------------------------------------------------------
# Real solves.
# --------------------------------------------------------------------------


#: Instances whose lift certifies inside its first slice with a wide margin on
#: any machine the suite runs on (single core, current main: 0.01-0.61 s against
#: the ~2.65 s at which the engine's first stage ends inside a 5 s slice). For
#: them the premise is asserted, so the bound-neutral check is proven to fire.
_LIFT_WIDE_MARGIN = ("nvs02", "nvs14", "prob02", "prob03")
#: ex1264's lift needs ~2.6 s on one core, i.e. it sits ON that cliff: it
#: certifies inside the slice on a dev machine and misses it on a CI shard
#: (``-n 4`` on 4 cores), after which the race continues and the tree differs.
#: The premise is measured, not assumed, and the exact check runs when it held.
_LIFT_AT_THE_CLIFF = ("ex1264",)


def _race_arms(monkeypatch):
    """Record ``(arm, in_slice, status)`` for every ``solve_model`` call, and the
    status of every native-MILP driver run made inside the race's ``lift`` arm."""
    from discopt import _rust

    arms = []
    lift_runs: list[str] = []
    real = S.solve_model
    real_driver = _rust.solve_milp_csc_py

    def spy(*a, **k):
        r = real(*a, **k)
        arms.append((S._IPX_RACE_ARM.get(), S._IPX_RACE_IN_SLICE.get(), r.status))
        return r

    def driver_spy(*a, **k):
        out = real_driver(*a, **k)
        # Auxiliary sub-MILPs (max_nodes <= 1000) are not the engine's own runs.
        if S._IPX_RACE_ARM.get() == "lift" and int(a[12]) > 1000:
            lift_runs.append(out[0])
        return out

    monkeypatch.setattr(S, "solve_model", spy)
    monkeypatch.setattr(_rust, "solve_milp_csc_py", driver_spy)
    return arms, lift_runs


@pytest.mark.smoke
@pytest.mark.parametrize(
    "name,premise_required",
    [(n, True) for n in _LIFT_WIDE_MARGIN] + [(n, False) for n in _LIFT_AT_THE_CLIFF],
)
@pytest.mark.usefixtures("python_routes")
def test_bound_neutral_where_the_lift_certifies_in_its_slice(name, premise_required, monkeypatch):
    """Where the lift certifies inside its first slice, the race must return
    exactly the legacy answer: same certified objective, same tree.

    "Certifies inside its first slice" depends on the machine's speed (the slice
    is wall-clock), so it is read off the race's first arm rather than assumed.
    Where it did not hold, the race ran on into its other arms and only the
    certificate is owed, not the legacy tree.
    """
    # #2387: prob02/prob03 have rotated-cone rows; with the generic cone
    # detector on they certify convex and are routed to the MIP-NLP family
    # (measured: both optimal and certified, prob02 0.020 s vs 0.115 s), so the
    # race never runs. The race is what is tested: keep the written form.
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "0")
    monkeypatch.delenv("DISCOPT_IPX_CHEAP_FIRST", raising=False)
    monkeypatch.setenv("DISCOPT_IPX_RACE", "0")
    legacy = _nl(name).solve(time_limit=60.0)
    monkeypatch.setenv("DISCOPT_IPX_RACE", "1")
    arms, lift_runs = _race_arms(monkeypatch)
    raced = _nl(name).solve(time_limit=60.0)
    assert legacy.status == "optimal" and legacy.gap_certified
    assert raced.status == "optimal" and raced.gap_certified
    assert arms and arms[0][:2] == ("lift", True), f"the race did not run: {arms}"
    assert lift_runs, "no native-MILP run was observed in the lift arm"
    # The premise is that the lift's FIRST engine run certified inside the slice.
    # `solve_model`'s status alone is not that: since highs-parity P4.0 the native
    # engine re-enters on run 1's leftover (`DISCOPT_MILP_REENTRY_SPEND`), so a run 1
    # that stopped `feasible` can still certify inside the slice through a second run,
    # with a different tree. Measured under load on ex1264: run 1 feasible at 4411
    # nodes, re-entry optimal at 1705, legacy 10377.
    premise = arms[0][2] == "optimal" and lift_runs[0] == "optimal"
    if premise_required:
        assert premise, f"{name}: the lift no longer certifies inside its slice: {arms}"
    if premise:
        assert raced.objective == legacy.objective
        assert raced.node_count == legacy.node_count
    else:
        # Two certified solves, each within the default 1e-4 relative gap.
        assert raced.objective == pytest.approx(legacy.objective, rel=2e-4)
        warnings.warn(
            f"{name}: the lift did not certify inside its {S._IPX_RACE_SLICE_S} s slice "
            f"on this machine (arms {arms}); checked the certificate only, not the tree "
            f"({raced.node_count} vs legacy {legacy.node_count} nodes)",
            stacklevel=1,
        )


#: Certified by both the Python race and the Rust solver (2026-12-30).
DENSE_QP_18_1_OPT = -1774.4830794360828


def _dense_qp(n, seed):
    rng = np.random.default_rng(seed)
    m = dm.Model(f"dense_qp_n{n}_s{seed}")
    x = [m.integer(f"x{i}", lb=0, ub=10) for i in range(n)]
    m.minimize(
        sum(float(rng.normal()) * x[i] * x[j] for i in range(n) for j in range(i + 1, n)) + sum(x)
    )
    m.subject_to(sum(x) >= n)
    return m


@pytest.mark.slow
@pytest.mark.correctness
def test_the_race_declines_a_lift_that_loses(monkeypatch):
    """A dense integer QP on which the lift loses: the race must hand the answer to the
    un-lifted arm and certify the same optimum.

    The instance was n=15 seed 0 (spatial ~3 s, lift ~25 s) until the lift began
    certifying it inside its 5 s slice (~4 s; the PR #2968 body records this failing on
    main ``e17207edc`` before #2968). n=18 seed 1 has the premise again, measured
    2026-12-30 under load ~30: the lift alone (``DISCOPT_IPX_RACE=0``) certifies in
    54 s, the race in 22 s through the un-lifted arm; the Rust solver's optimum is the
    same, -1774.4830794360828.

    The race is the Python route's: by default the Rust solver takes the whole model,
    so the route is named here."""
    real_declines = S._crate_declines
    monkeypatch.setattr(S, "_crate_declines", lambda options: "a test of the Python routes")
    monkeypatch.delenv("DISCOPT_IPX_CHEAP_FIRST", raising=False)
    monkeypatch.delenv("DISCOPT_IPX_RACE", raising=False)
    arms = []
    real = S.solve_model

    def spy(*a, **k):
        arms.append(S._IPX_RACE_ARM.get())
        return real(*a, **k)

    monkeypatch.setattr(S, "solve_model", spy)
    # 120 s is a backstop over the 22 s measured, not the quality bar.
    r = _dense_qp(18, 1).solve(time_limit=120.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(DENSE_QP_18_1_OPT, rel=1e-6)
    assert r.bound <= r.objective + 1e-6 * abs(r.objective)
    assert "unlifted" in arms, f"the un-lifted arm never ran: {arms}"
    assert not math.isnan(r.wall_time)

    monkeypatch.setattr(S, "_crate_declines", real_declines)
    r = _dense_qp(18, 1).solve(time_limit=120.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(DENSE_QP_18_1_OPT, rel=1e-6)
    assert "discopt-solver" in r.algorithm_route
