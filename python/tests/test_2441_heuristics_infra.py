"""#2441 step 0: the public ``discopt.heuristics`` API, its shared verification gate,
the ``heuristics=`` solve switches and ``solver_stats["heuristics"]`` attribution.

Before this change none of it existed: ``import discopt.heuristics`` raised, the
solve took no ``heuristics=`` key, and no result said which heuristic ran.
"""

from __future__ import annotations

import os
import subprocess
import sys

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _heuristic_ledger as ledger
from discopt import _rust, heuristics
from discopt.solver_tuning import HEURISTIC_KEYS, SolverTuning

pytestmark = pytest.mark.usefixtures("python_routes")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NL = os.path.join(REPO, "python", "tests", "data", "minlplib_nl")


def _nl(name):
    from discopt.modeling import from_nl

    return from_nl(os.path.join(NL, f"{name}.nl"))


def _minlp():
    """min (x - 1.3)^2 + (y - 2.6)^2 + x*y over integer y, x in [0, 4]."""
    m = dm.Model("small_minlp")
    x = m.continuous("x", lb=0, ub=4)
    y = m.integer("y", lb=0, ub=5)
    m.subject_to(x + y >= 2.5)
    m.subject_to(x * y <= 6)
    m.minimize((x - 1.3) ** 2 + (y - 2.6) ** 2 + 0.1 * x * y)
    return m


def _cover(seed=0, n=30, k=20):
    rng = np.random.default_rng(seed)
    A = (rng.random((k, n)) < 0.15).astype(float)
    A[np.arange(k), rng.integers(0, n, k)] = 1
    cost = rng.integers(1, 20, n).astype(float)
    m = dm.Model("cover")
    x = m.binary("x", shape=(n,))
    for i in range(k):
        m.subject_to(sum(A[i, j] * x[j] for j in range(n) if A[i, j]) >= 1)
    m.minimize(sum(cost[j] * x[j] for j in range(n)))
    return m


def _knapsack_max():
    k = dm.Model("kn")
    y = k.integer("y", shape=(5,), lb=0, ub=3)
    w = [3, 4, 5, 6, 7]
    k.subject_to(sum(w[i] * y[i] for i in range(5)) <= 20)
    k.maximize(sum((i + 2) * y[i] for i in range(5)))
    return k


def _bounds(m):
    from discopt._relax.primal_heuristics import _get_variable_bounds

    lb, ub = _get_variable_bounds(m)
    return np.array(lb, copy=True), np.array(ub, copy=True)


# --------------------------------------------------------------- public API shape
class TestPublicApi:
    def test_every_heuristic_returns_a_verified_point_or_a_reason(self):
        from discopt.validation.feasibility import verify_point

        m = _minlp()
        lb0, ub0 = _bounds(m)
        executed = 0
        for name, fn in heuristics.available().items():
            r = fn(m, time_limit=20, deterministic=True)
            executed += 1
            assert r.heuristic == name
            assert r.status in heuristics.STATUSES
            assert "wall" in r.stats
            if r.status == "found":
                assert r.verified and bool(r)
                assert verify_point(m, r.x_flat).ok
                assert set(r.x) == set(m._variables)
                assert np.isfinite(r.objective)
            else:
                assert not r.verified and r.x is None and r.reason
            # No heuristic leaves the model's box changed (they tighten and restore).
            lb, ub = _bounds(m)
            assert np.array_equal(lb, lb0) and np.array_equal(ub, ub0), name
        assert executed == len(heuristics.available())

    def test_results_compose_and_seed_a_solve(self):
        m = _minlp()
        d = heuristics.fractional_diving(m, time_limit=20)
        assert d.status == "found"
        # RINS from the diving point, local branching around it.
        r = heuristics.rins(m, incumbent=d, time_limit=20)
        assert r.status in ("found", "not_found")
        lb = heuristics.local_branching(m, incumbent=d.x_by_name, time_limit=20)
        assert lb.status in ("found", "not_found")
        s = m.solve(initial_solution=d.x, time_limit=30)
        assert s.status == "optimal"
        assert s.objective <= d.objective + 1e-6

    def test_improvement_heuristics_decline_without_incumbent(self):
        m = _minlp()
        for fn in (heuristics.rins, heuristics.local_branching):
            r = fn(m, time_limit=5)
            assert r.status == "declined" and "incumbent" in r.reason

    def test_inputs_are_checked(self):
        m = _minlp()
        with pytest.raises(ValueError, match="entries"):
            heuristics.subnlp(m, start=np.zeros(5))
        with pytest.raises(ValueError, match="no value for variable"):
            heuristics.subnlp(m, start={"x": 1.0})
        with pytest.raises(ValueError, match="time_limit"):
            heuristics.subnlp(m, time_limit=-1)

    def test_objective_is_in_model_units_for_maximize(self):
        k = _knapsack_max()
        r = heuristics.feasibility_jump(k)
        assert r.status == "found"
        y = r.x_flat
        assert r.objective == pytest.approx(sum((i + 2) * y[i] for i in range(5)))
        # Feasibility Jump optimises the posed sense: a maximisation is not driven to 0.
        assert r.objective > 0


# --------------------------------------------------- layer 1: the verification gate
class TestVerificationGate:
    """A heuristic whose internals return a bad point must never report ``found``."""

    @pytest.mark.parametrize(
        "bad",
        [
            "infeasible",  # violates x + y >= 2.5
            "nan",
            "inf",
            "half_integer",  # y = 2.5: integrality
            "out_of_box",  # x = 7 > ub
            "wrong_length",
        ],
    )
    def test_bad_subnlp_point_is_not_found(self, monkeypatch, bad):
        from discopt._relax import primal_heuristics as ph

        points = {
            "infeasible": np.array([0.0, 0.0]),
            "nan": np.array([np.nan, 2.0]),
            "inf": np.array([np.inf, 2.0]),
            "half_integer": np.array([1.0, 2.5]),
            "out_of_box": np.array([7.0, 2.0]),
            "wrong_length": np.array([1.0, 2.0, 3.0]),
        }
        calls = []

        def broken(model, x_relax, **kw):
            calls.append(1)
            return points[bad], 0.0

        monkeypatch.setattr(ph, "subnlp", broken)
        r = heuristics.subnlp(_minlp(), start=np.array([1.0, 2.0]))
        assert calls, "the monkeypatched sub-NLP was not reached"
        assert r.status == "not_found"
        assert not r.verified and r.x is None and r.objective is None
        assert r.reason

    def test_good_point_passes_the_same_gate(self, monkeypatch):
        """The gate is not vacuous: the same path accepts a feasible point."""
        from discopt._relax import primal_heuristics as ph

        monkeypatch.setattr(ph, "subnlp", lambda model, x, **kw: (np.array([1.3, 3.0]), 0.0))
        r = heuristics.subnlp(_minlp(), start=np.array([1.0, 2.0]))
        assert r.status == "found" and r.verified
        assert r.objective == pytest.approx(0.0 + 0.16 + 0.39)

    def test_rust_binding_refuses_inconsistent_rows(self):
        ok = dict(
            row_ptr=np.array([0, 2]),
            row_idx=np.array([0, 1]),
            row_val=np.array([1.0, 1.0]),
            lo=np.array([1.0]),
            up=np.array([np.inf]),
            l=np.zeros(2),
            u=np.ones(2),
            c=np.array([1.0, 2.0]),
            is_int=np.array([True, True]),
        )
        assert _rust.feasibility_jump_rows(**ok) is not None
        for key, val in [
            ("row_idx", np.array([0, 5])),
            ("row_ptr", np.array([0, 3])),
            ("c", np.array([1.0])),
            ("row_val", np.array([1.0, np.nan])),
        ]:
            with pytest.raises(ValueError):
                _rust.feasibility_jump_rows(**{**ok, key: val})
        with pytest.raises(ValueError, match="start"):
            _rust.feasibility_jump_rows(**ok, start=np.zeros(3))


# ------------------------------------------------------------ the MILP heuristics
class TestMilpHeuristics:
    def test_feasibility_jump_and_trivial_points_on_a_cover(self):
        m = _cover()
        fj = heuristics.feasibility_jump(m)
        tp = heuristics.trivial_points(m)
        assert fj.status == "found" and fj.stats["effort"] > 0
        assert tp.status == "found" and tp.stats["candidates"] >= 1

    def test_decline_on_nonlinear_and_on_mixed(self):
        assert heuristics.feasibility_jump(_minlp()).status == "declined"
        m = dm.Model("mixed")
        x = m.continuous("x", lb=0, ub=3)
        z = m.binary("z")
        m.subject_to(x + z >= 1)
        m.minimize(x + 2 * z)
        assert heuristics.trivial_points(m).status == "declined"
        assert heuristics.feasibility_jump(m).status == "found"


# ----------------------------------------------------------- the solve switches
class TestSolveSwitches:
    def test_unknown_key_and_value_raise(self):
        m = _minlp()
        with pytest.raises(ValueError, match="unknown heuristic 'nope'"):
            m.solve(heuristics={"nope": False}, time_limit=5)
        with pytest.raises(ValueError, match="must be True, False"):
            m.solve(heuristics={"rins": "sometimes"}, time_limit=5)
        with pytest.raises(TypeError):
            SolverTuning().with_heuristics(["rins"])

    def test_stream_refuses_the_per_thread_milp_switches(self):
        with pytest.raises(ValueError, match="stream=True"):
            _cover().solve(stream=True, heuristics={"milp_feasibility_jump": False})

    def test_tuning_fields_and_env(self, monkeypatch):
        t = SolverTuning()
        assert all(t.heuristic_mode(k) == "auto" for k in HEURISTIC_KEYS)
        assert t.heuristic_mode("tree") == "auto"  # attribution-only source
        monkeypatch.setenv("DISCOPT_HEUR_RINS", "0")
        monkeypatch.setenv("DISCOPT_HEUR_SUBNLP", "on")
        t = SolverTuning()
        assert t.heur_rins == "off" and t.heur_subnlp == "on"
        monkeypatch.setenv("DISCOPT_HEUR_RINS", "maybe")
        with pytest.raises(ValueError, match="DISCOPT_HEUR_RINS"):
            SolverTuning()
        with pytest.raises(ValueError):
            SolverTuning(heur_rins="sometimes")

    @pytest.mark.usefixtures("python_routes")  # the switch reaches the Python heuristics
    def test_switch_off_stops_the_heuristic_in_a_solve(self):
        """gkocis runs ``subnlp`` in its solve; switched off it does not run, and
        the solve's certified answer is unchanged (a heuristic only offers points)."""
        on = _nl("gkocis").solve(time_limit=60, deterministic=True)
        off = _nl("gkocis").solve(time_limit=60, deterministic=True, heuristics={"subnlp": False})
        h_on, h_off = on.solver_stats["heuristics"], off.solver_stats["heuristics"]
        assert h_on["subnlp"]["calls"] > 0
        assert "subnlp" not in h_off
        assert on.status == off.status == "optimal"
        assert off.objective == pytest.approx(on.objective, abs=1e-6)
        # Switching a heuristic does not move the solve off its route (an explicit
        # ``tuning=`` would route it off the native kernel).
        assert off.algorithm_route == on.algorithm_route

    def test_env_switch_matches_the_option(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_HEUR_SUBNLP", "0")
        r = _nl("gkocis").solve(time_limit=60, deterministic=True)
        assert "subnlp" not in r.solver_stats["heuristics"]
        # ... and the option overrides the env default back on.
        r = _nl("gkocis").solve(time_limit=60, deterministic=True, heuristics={"subnlp": "auto"})
        assert r.solver_stats["heuristics"]["subnlp"]["calls"] > 0

    def test_standalone_api_ignores_the_solve_switch(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_HEUR_SUBNLP", "0")
        assert heuristics.subnlp(_minlp(), time_limit=20).status == "found"

    def test_milp_pre_root_switches_and_counters(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
        m = _cover()
        assert _rust.set_milp_pre_root_heuristics() == (None, None)
        r = m.solve(time_limit=30)
        h = r.solver_stats["heuristics"]
        assert h["milp_feasibility_jump"]["calls"] > 0
        assert h["milp_feasibility_jump"]["found"] > 0
        off = m.solve(
            time_limit=30, heuristics={"milp_feasibility_jump": False, "milp_trivial": False}
        )
        hoff = off.solver_stats["heuristics"]
        assert "milp_feasibility_jump" not in hoff and "milp_trivial" not in hoff
        assert off.objective == pytest.approx(r.objective)
        # The per-thread switch is restored after the solve.
        assert _rust.set_milp_pre_root_heuristics() == (None, None)

    @pytest.mark.requires_highs
    def test_milp_switches_on_the_highs_route(self, monkeypatch):
        """Review of #2443: on the HiGHS route (the default for pure MILP until #2868,
        now ``DISCOPT_LP_ENGINE=highs``) the switches used to be accepted and ignored.
        ``milp_feasibility_jump`` now reaches HiGHS as
        ``mip_heuristic_run_feasibility_jump``; ``milp_trivial=False``, which HiGHS
        cannot honour, is refused before solving."""
        pytest.importorskip("highspy")
        from discopt.solvers import lp_milp_highs as lpmh

        monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
        monkeypatch.delenv("DISCOPT_LP_MILP_BACKEND", raising=False)
        seen = []
        real = lpmh._new_highs

        def spy(highspy, opts):
            h = real(highspy, opts)
            seen.append(h.getOptionValue("mip_heuristic_run_feasibility_jump")[1])
            return h

        monkeypatch.setattr(lpmh, "_new_highs", spy)
        base = _cover().solve(time_limit=30)
        assert base.algorithm_route.startswith("highs-milp")
        assert seen and all(v is True for v in seen)
        seen.clear()
        off = _cover().solve(time_limit=30, heuristics={"milp_feasibility_jump": False})
        assert off.algorithm_route.startswith("highs-milp")
        assert seen and all(v is False for v in seen)
        assert off.objective == pytest.approx(base.objective)
        h = off.solver_stats["heuristics"]
        assert "switches_not_applied" not in h
        # HiGHS's search is opaque to the ledger: named, not claimed as "tree".
        assert h["incumbent_source"] == "highs"
        with pytest.raises(ValueError, match="milp_trivial"):
            _cover().solve(time_limit=30, heuristics={"milp_trivial": False})

    def test_milp_switch_no_engine_read_is_reported(self):
        """A MILP-engine switch on a model no pure-MILP engine solves is named in
        the stats and warned about, not silently dropped. The nonconvex pump
        (#2441 item 3) solves MILP projections on the Rust engine, where the switch
        does apply, so it is off here to keep the premise."""
        with pytest.warns(UserWarning, match="not applied"):
            r = _minlp().solve(
                time_limit=30,
                heuristics={"milp_feasibility_jump": False, "nonconvex_pump": False},
            )
        assert r.solver_stats["heuristics"]["switches_not_applied"] == ["milp_feasibility_jump"]


# ----------------------------------------------------------------- attribution
class TestLedger:
    def test_offer_accounting_and_incumbent_source(self):
        led = ledger.HeuristicLedger()
        led.record_offer("rins", accepted=False, improved=False, obj=3.0)
        led.record_offer("rins", accepted=True, improved=True, obj=2.0)
        led.record_offer("tree", accepted=True, improved=False, obj=2.5)
        s = led.as_stats(2.0)
        assert s["rins"]["offered"] == 2 and s["rins"]["rejected"] == 1
        assert s["rins"]["improvements"] == 1
        assert s["incumbent_source"] == "rins"
        assert s["time_to_first_feasible"] is not None
        # A final objective the ledger never saw accepted came from the search.
        assert led.as_stats(1.5)["incumbent_source"] == "tree"
        assert led.as_stats(None)["incumbent_source"] is None
        with pytest.raises(KeyError):
            led.record_counts("rins", bogus=1)

    def test_nested_heuristic_is_charged_to_the_outer_one(self):
        calls = []

        @ledger.attributed("inner")
        def inner():
            calls.append("inner")
            return None

        @ledger.attributed("outer")
        def outer():
            inner()
            return (np.zeros(1), 0.0)

        with ledger.scope() as led:
            outer()
            inner()
        assert calls == ["inner", "inner"]
        assert led.per["outer"]["calls"] == 1 and led.per["outer"]["found"] == 1
        assert led.per["inner"]["calls"] == 1  # only the top-level call

    def test_off_switch_returns_the_declined_value_only_inside_a_solve(self):
        ran = []

        @ledger.attributed("rins", declined=list)
        def h():
            ran.append(1)
            return [(np.zeros(1), 0.0)]

        from discopt import solver_tuning

        tok = solver_tuning.set_current(SolverTuning(heur_rins="off"))
        try:
            assert h() == [(np.zeros(1), 0.0)]  # no ledger: runs
            with ledger.scope() as led:
                assert h() == []  # in a solve: switched off, not run
            assert ran == [1] and "rins" not in led.per
        finally:
            solver_tuning.reset_current(tok)

    def test_python_bnb_route_attributes_offers(self):
        """prolog runs the Python spatial B&B, whose injection funnel records offers.

        ``max_nodes=5`` (was 50): the funnel records its first offers within the
        first nodes (5 offers at 5 nodes, 1.2 s locally), and 50 nodes ran 15.4 s on
        CI, over the fast lane's 15 s budget."""
        r = _nl("prolog").solve(time_limit=30, deterministic=True, max_nodes=5)
        h = r.solver_stats["heuristics"]
        offered = sum(v.get("offered", 0) for v in h.values() if isinstance(v, dict))
        assert offered > 0
        assert h["incumbent_source"] is not None
        assert h["time_to_first_feasible"] is not None


# ----------------------------------------------- layer 1: the independent oracle
class TestPanelOracle:
    def test_scip_oracle_accepts_a_good_point_and_rejects_a_bad_one(self):
        pytest.importorskip("pyscipopt")
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        try:
            import heuristic_panel as hp
        finally:
            sys.path.pop(0)
        nl = os.path.join(NL, "ex1222.nl")
        m = _nl("ex1222")
        r = heuristics.fractional_diving(m, time_limit=20)
        assert r.status == "found"
        x = dict(zip([v.name for v in m._variables], r.x_flat.tolist()))
        ok, why = hp.scip_check(nl, x, r.objective)
        assert ok, why
        # A wrong objective fails SCIP's own evaluation of the objective row ...
        assert not hp.scip_check(nl, x, r.objective - 0.5)[0]
        # ... and a point outside a row fails its row.
        bad = {**x, "x0": 1e3}
        assert not hp.scip_check(nl, bad, r.objective)[0]

    def test_panel_script_runs_and_counts(self, tmp_path):
        pytest.importorskip("pyscipopt")
        names = tmp_path / "names.txt"
        names.write_text("ex1222\nst_e13\n")
        out = tmp_path / "out.jsonl"
        p = subprocess.run(
            [
                sys.executable,
                os.path.join(REPO, "scripts", "heuristic_panel.py"),
                "subnlp",
                str(names),
                str(out),
                "--time-limit",
                "20",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert p.returncode == 0, p.stdout + p.stderr
        assert "EXECUTED 2" in p.stdout and "DISAGREEMENTS 0" in p.stdout
        assert len(out.read_text().splitlines()) == 2
