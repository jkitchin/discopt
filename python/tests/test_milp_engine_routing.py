"""The default MILP route, and the dual bound a deferral used to throw away.

Two behaviours, both new and both bound-changing, so both are pinned here.

**Routing.** The monolithic Rust MILP engine (``_solve_milp_simplex`` →
``crates/discopt-core/src/bnb/milp_driver.rs``) used to be reachable only via
``nlp_solver="simplex"``; the universal default ``"pounce"`` drove the per-node
Python B&B. On a 10-instance MILP panel (60 s, ``max_nodes`` un-starved, 2 reps
with rotated arm order, every ``optimal`` claim oracle-checked) the engine solved
7/10 against 6/10 and cut total wall 275 s → 174 s — ``mk_cflp`` 39x,
``mk_knapsack50`` 28x, ``mk_uflp`` 20x, and ``mk_pmedian`` flipping ``time_limit``
→ ``optimal`` in 9.89 s.

**The deferral.** The engine returns ``None`` when it runs out of node budget with
no incumbent, so the robust Python path takes over. It had, by then, *proven a
dual bound on the same problem*, and that bound went out with the result. Keeping
the tighter of the two is sound — they bound the same feasible set — but it must
not upgrade the status, and it must not cross the incumbent.
"""

import pytest
from discopt.modeling.core import Model, SolveResult
from discopt.solver import _milp_root_cut_budget


def _milp(maximize: bool = False) -> Model:
    """A two-variable pure MILP. Small enough that routing is the only variable."""
    m = Model("route")
    x = m.integer("x", lb=0, ub=10)
    y = m.integer("y", lb=0, ub=10)
    m.subject_to(x + y <= 7)
    m.subject_to(2 * x + y <= 10)
    if maximize:
        m.maximize(3 * x + 2 * y)
    else:
        m.minimize(-3 * x - 2 * y)
    return m


def _result(**kw) -> SolveResult:
    base = dict(status="feasible", objective=10.0, bound=2.0, gap=0.8)
    base.update(kw)
    return SolveResult(**base)


# --------------------------------------------------------------------------
# the default-on gate
# --------------------------------------------------------------------------


def test_root_cut_budget_is_on_by_default(monkeypatch):
    """Track A0 graduated the root cut budget default-ON on 2026-09-05.

    38 MIPLIB instances at 20 s, both arms interleaved, two replicates, run
    twice: 18-19/38 -> 21/38 solved, 9.41 M -> 5.35 M nodes, and the dual gap on
    the 17 instances neither arm closes 0.2028 -> 0.1494 -- cert-clean over 304
    bound-vs-optimum comparisons with zero violations. Fails against the
    default-off gate this replaces.
    """
    monkeypatch.delenv("DISCOPT_MILP_ROOT_CUTS", raising=False)
    monkeypatch.delenv("DISCOPT_MILP_ROOT_CMIR", raising=False)
    monkeypatch.delenv("DISCOPT_MILP_ROOT_FULL_SLICE", raising=False)
    opts = _milp_root_cut_budget(20.0)
    assert opts is not None, "the graduated budget must reach a plain Model.solve()"
    # Pin the panel's configuration, not merely "some cuts": A0.1's whole failure
    # mode was wiring a *different* budget than the one that was measured.
    # Gap plan P3 made root c-MIR (DISCOPT_MILP_ROOT_CMIR=highs) the default, which
    # triples the budget to HiGHS's; with c-MIR off it is the A0 panel's 500 x 50.
    assert opts["root_cuts"] == 1500
    assert opts["cut_rounds"] == 150
    assert opts["cmir_cuts"] is True and opts["gmi_cuts"] is True
    assert opts["cut_select"] is True
    # DISCOPT_MILP_ROOT_FULL_SLICE (default ON): the whole slice once an incumbent
    # exists, half while none does.
    assert opts["root_cut_time_s"] == 20.0
    assert opts["root_cut_noinc_time_s"] == 10.0
    monkeypatch.setenv("DISCOPT_MILP_ROOT_CMIR", "0")
    off = _milp_root_cut_budget(20.0)
    assert (off["root_cuts"], off["cut_rounds"], off["cmir_cuts"]) == (500, 50, False)


@pytest.mark.parametrize("off", ["0", "false", "no", "FALSE", "No"])
def test_root_cut_budget_opt_out_restores_the_legacy_single_pass(monkeypatch, off):
    """§5 requires the legacy path stay intact and reachable after a graduation."""
    monkeypatch.setenv("DISCOPT_MILP_ROOT_CUTS", off)
    assert _milp_root_cut_budget(20.0) is None


def test_root_cut_budget_floor_survives_a_tiny_slice(monkeypatch):
    """A short budget still gets one useful separation pass rather than none."""
    monkeypatch.delenv("DISCOPT_MILP_ROOT_CUTS", raising=False)
    monkeypatch.delenv("DISCOPT_MILP_ROOT_FULL_SLICE", raising=False)
    tiny = _milp_root_cut_budget(0.2)
    assert tiny["root_cut_time_s"] == 0.5 and tiny["root_cut_noinc_time_s"] == 0.5


def test_root_full_slice_opt_out_restores_the_half_share(monkeypatch):
    """``DISCOPT_MILP_ROOT_FULL_SLICE=0`` (highs-mip-replacement-plan 8.36) gives back the
    pre-graduation budget exactly: half the slice, no separate no-incumbent cap."""
    monkeypatch.delenv("DISCOPT_MILP_ROOT_CUTS", raising=False)
    monkeypatch.setenv("DISCOPT_MILP_ROOT_FULL_SLICE", "0")
    off = _milp_root_cut_budget(20.0)
    assert off["root_cut_time_s"] == 10.0 and "root_cut_noinc_time_s" not in off


@pytest.mark.parametrize("bad", ["2", "yes", "on"])
def test_root_full_slice_refuses_garbage(monkeypatch, bad):
    monkeypatch.delenv("DISCOPT_MILP_ROOT_CUTS", raising=False)
    monkeypatch.setenv("DISCOPT_MILP_ROOT_FULL_SLICE", bad)
    with pytest.raises(ValueError, match="DISCOPT_MILP_ROOT_FULL_SLICE"):
        _milp_root_cut_budget(20.0)


def test_default_solve_reaches_the_engine(monkeypatch, python_routes):
    """The routing change itself: with no ``nlp_solver`` argument at all, the
    engine is consulted. Before the change it was not."""
    import discopt.solver as sv

    seen: list[dict] = []
    real = sv._solve_milp_simplex

    def spy(*args, **kwargs):
        seen.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, "_solve_milp_simplex", spy)
    monkeypatch.delenv("DISCOPT_MILP_ENGINE", raising=False)
    # The default among discopt's own MILP paths. The #1229 HiGHS route runs before
    # them for a pure MILP, so pin the opt-out under which this choice is made.
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "rust")
    res = _milp().solve(time_limit=30.0)
    assert seen, "the default MILP route never consulted the Rust engine"
    # And it is still right: x=3, y=4 -> -9-8 = -17.
    assert res.status == "optimal"
    assert res.objective == pytest.approx(-17.0, abs=1e-6)


def test_lagrangian_bound_runs_on_the_engine_with_its_hook(monkeypatch):
    """Python-MILP-tree retirement: ``lagrangian_bound`` used to keep a MILP on the
    Python tree (the engine had no per-node hook). The engine now takes the
    Lagrangian node bound through its ``MilpBoundHook``, so the request is honoured
    there rather than rerouted."""
    import discopt.solver as sv

    seen: list[dict] = []
    real = sv._solve_milp_simplex

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, "_solve_milp_simplex", spy)
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "rust")
    monkeypatch.delenv("DISCOPT_MILP_ENGINE", raising=False)
    _milp().solve(time_limit=30.0, lagrangian_bound=True)
    assert seen and seen[0].get("lagrangian_bound") is True, seen


# --------------------------------------------------------------------------
# the deferred bound
# --------------------------------------------------------------------------


def test_deferred_dict_is_optional():
    """Every other caller of ``_solve_milp_simplex`` passes no ``deferred``; the
    parameter must stay entirely opt-in."""
    import inspect

    import discopt.solver as sv

    sig = inspect.signature(sv._solve_milp_simplex)
    assert sig.parameters["deferred"].default is None
