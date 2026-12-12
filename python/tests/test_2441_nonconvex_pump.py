"""#2441 item 3: the nonconvex feasibility pump (D'Ambrosio et al. 2010).

Layer 1 (soundness), layer 2 (the method's invariants) and layer 3 (adversarial
models) of ``docs/dev/minlp-primal-heuristics-plan.md``, plus the rename of the old
``feasibility_pump`` to ``round_and_fix``. Before this change
``discopt._relax.nonconvex_pump`` and ``discopt.heuristics.nonconvex_pump`` did not
exist, and ``round_and_fix`` was called ``feasibility_pump``.

The invariants are read off the pump's own trace (``PumpStats``) and checked
against instruments that do not share its code path: ``verify_point`` for every
point, finite differences for the distance objective, and direct enumeration of
the L1 objective over a binary's two values.
"""

from __future__ import annotations

import os
import time
import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import nonconvex_pump as ncp
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling import from_nl
from discopt.validation.feasibility import verify_point

CORPUS = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _corpus(name):
    return from_nl(os.path.join(CORPUS, f"{name}.nl"))


def _ring():
    """Three binaries, pairwise ``y_i + y_j >= 1``, and a nonconvex row in ``x``.

    The NLP relaxation's integer columns sit at 1/2, so the pump has to move.
    """
    m = dm.Model("ncp_ring")
    y = [m.binary(f"y{i}") for i in range(3)]
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(y[0] + y[1] >= 1)
    m.subject_to(y[1] + y[2] >= 1)
    m.subject_to(y[0] + y[2] >= 1)
    m.subject_to(x * x + y[0] + y[1] + y[2] <= 3.5)
    m.subject_to(x * x >= 0.25)
    m.minimize(y[0] + y[1] + y[2] + x)
    return m


def _general_int():
    """General integers with a nonconvex row: ``n*m >= 7``, ``n + m <= 6``."""
    m = dm.Model("ncp_gen")
    a = m.integer("a", lb=0, ub=5)
    b = m.integer("b", lb=0, ub=5)
    z = m.continuous("z", lb=0, ub=10)
    m.subject_to(a * b >= 7)
    m.subject_to(a + b <= 6)
    m.subject_to(z >= a - b)
    m.minimize(z + 0.1 * a)
    return m


def _infeasible():
    """``y0 + y1 >= 1.5`` with ``y0*y1 <= 0.5`` and binaries: no point exists."""
    m = dm.Model("ncp_infeasible")
    y0 = m.binary("y0")
    y1 = m.binary("y1")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(y0 + y1 >= 1.5)
    m.subject_to(y0 * y1 + x * x <= 0.5)
    m.minimize(x)
    return m


SMALL = [_ring, _general_int]
#: Corpus instances on which the pump runs several iterations (cycles included),
#: chosen from the item-3 panel by property: the pump needed more than one
#: iteration and finishes in well under a second.
MULTI_ITERATION = ["nvs03"]


def _run(model, **kw):
    st = ncp.PumpStats()
    pts = list(ncp.nonconvex_pump(model, time.perf_counter() + 60.0, stats=st, **kw))
    return pts, st


# --------------------------------------------------------------------------- layer 1


@pytest.mark.parametrize("build", SMALL + [_infeasible])
def test_every_point_the_heuristic_reports_is_verified(build):
    m = build()
    r = heuristics.nonconvex_pump(m, time_limit=60)
    if r.status == "found":
        assert r.verified
        assert verify_point(m, r.x_flat).ok
    else:
        assert r.x_flat is None


def test_the_infeasible_model_yields_no_verified_point():
    m = _infeasible()
    pts, st = _run(m)
    assert st.built
    assert not any(verify_point(m, p).ok for p in pts)
    r = heuristics.nonconvex_pump(m, time_limit=60)
    assert r.status != "found"


@pytest.mark.parametrize("name", MULTI_ITERATION + ["syn05hfsg", "ex1224"])
def test_corpus_points_verify(name):
    m = _corpus(name)
    r = heuristics.nonconvex_pump(m, time_limit=60)
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok


# --------------------------------------------------------------------------- layer 2


def test_distance_objective_matches_finite_differences():
    m = _ring()
    ev = make_evaluator(m)
    idx = np.array([0, 1, 2])
    t = np.array([0.0, 1.0, 1.0])
    d = ncp._DistanceEvaluator(ev, idx, t)
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(5):
        x = rng.uniform(-1, 1, ev.n_variables)
        f = d.evaluate_objective(x)
        assert f == pytest.approx(0.5 * np.sum((x[idx] - t) ** 2))
        g = d.evaluate_gradient(x)
        h = 1e-6
        for j in range(ev.n_variables):
            e = np.zeros_like(x)
            e[j] = h
            fd = (d.evaluate_objective(x + e) - d.evaluate_objective(x - e)) / (2 * h)
            assert g[j] == pytest.approx(fd, abs=1e-6)
            checked += 1
        # Rows and Jacobians are the wrapped evaluator's.
        np.testing.assert_array_equal(d.evaluate_constraints(x), ev.evaluate_constraints(x))
        # Lagrangian Hessian, sparse values against the dense form.
        lam = rng.uniform(-1, 1, len(ev.evaluate_constraints(x)))
        rows, cols = d.hessian_structure()
        vals = d.evaluate_hessian_values(x, 0.7, lam)
        dense = np.zeros((ev.n_variables, ev.n_variables))
        np.add.at(dense, (rows, cols), vals)
        dense = dense + np.tril(dense, -1).T
        ref = np.asarray(d.evaluate_lagrangian_hessian(x, 0.7, lam))
        np.testing.assert_allclose(np.tril(dense), np.tril(ref), atol=1e-9)
        checked += 1
    assert checked > 0


def test_l1_objective_is_exact_on_a_binarys_two_values():
    lo = np.array([0.0, 3.0, 0.0])
    hi = np.array([1.0, 4.0, 5.0])
    idx = np.array([0, 1, 2])
    target = np.array([0.3, 3.8, 2.4])
    c, aux, aux_t = ncp._l1_objective(3, idx, target, lo, hi)
    # The general integer (box 0..5) needs an auxiliary column; binaries do not.
    assert aux == [2] and aux_t == [2.4]
    checked = 0
    for k in (0, 1):
        a = target[k]
        const = a - lo[k]
        for v in (lo[k], lo[k] + 1):
            assert const + c[k] * (v - lo[k]) == pytest.approx(abs(v - a))
            checked += 1
    assert checked == 4


@pytest.mark.parametrize("build", SMALL + [lambda: _corpus(n) for n in MULTI_ITERATION])
def test_distance_decreases_between_restarts(build):
    """The plan's invariant: the NLP point's distance to the integer set (to its
    MILP projection) strictly decreases between restarts; any iteration where it
    does not is itself a restart (``stall``)."""
    m = build()
    _pts, st = _run(m)
    compared = 0
    for k in range(1, len(st.trace)):
        d_prev, d_k, ev_k = st.trace[k - 1][1], st.trace[k][1], st.trace[k][2]
        if ev_k or not np.isfinite(d_prev):
            continue
        assert d_k < d_prev, st.trace
        compared += 1
    # Every stall is a restart, and each restart is counted.
    assert st.restarts == sum(1 for t in st.trace if t[2]), st.trace
    assert st.iterations >= 1 and compared >= 0


@pytest.mark.parametrize("build", SMALL + [lambda: _corpus(n) for n in MULTI_ITERATION])
def test_cycles_are_detected_and_perturbed(build):
    m = build()
    _pts, st = _run(m)
    # A cycle: the MILP point equals a point the pump visited before, i.e. an
    # earlier MILP point or the perturbed point that replaced an earlier cycle's.
    seen = set()
    cycles = 0
    perturbed = iter(st.perturbed)
    for k, a in enumerate(st.assignments):
        repeat = a in seen
        cycles += repeat
        if k < len(st.trace):
            assert (st.trace[k][2] == "cycle") == repeat, (k, st.trace)
        seen.add(next(perturbed) if repeat else a)
    assert st.cycles == cycles == len(st.perturbed)
    assert st.perturbations == st.cycles


def test_nvs03_cycles():
    """The probe fired: on nvs03 (general integers) the pump does cycle."""
    _pts, st = _run(_corpus("nvs03"))
    assert st.cycles >= 1 and st.perturbations == st.cycles


@pytest.mark.parametrize("build", [_ring] + [lambda: _corpus("syn05hfsg")])
def test_no_good_cut_excludes_its_binary_assignment(build):
    """An assignment a no-good cut excluded never comes back from the MILP."""
    m = build()
    _pts, st = _run(m, max_iterations=ncp.MAX_ITERATIONS)
    assert st.excluded or st.iterations <= 1
    for k, cut in st.excluded:
        assert cut not in st.assignments[k:], (k, cut, st.assignments)


def test_an_integral_feasible_start_converges_at_once():
    m = _ring()
    x0 = np.array([1.0, 1.0, 0.0, -1.0])
    pts, st = _run(m, x_start=x0)
    assert st.stop == "converged" and st.iterations == 1
    assert len(pts) == 1 and verify_point(m, pts[0]).ok


def test_a_model_without_integers_is_declined():
    m = dm.Model("ncp_cont")
    x = m.continuous("x", lb=-1, ub=1)
    m.subject_to(x * x >= 0.25)
    m.minimize(x)
    r = heuristics.nonconvex_pump(m, time_limit=10)
    assert r.status == "declined"


#: Instances of the in-repo corpus listed in Table 1 of D'Ambrosio et al. (2010):
#: their pump found a feasible point (243 MINLPLib instances, 2 h limit). 39 of the
#: corpus are there. On the item-3 panel this pump found 38 of them at 30 s; the
#: one it missed, tls2, ends at the iteration cap, and the two slower ones
#: (st_e36 2.6 s, contvar 3.3 s) are left to the panel. The rest, under 0.3 s
#: each, are pinned here: the paper's reported behaviour, reproduced.
PAPER_TABLE_1 = [
    "alan", "ex1221", "ex1222", "ex1224", "ex1225", "ex1226", "fac2", "gbd", "gkocis",
    "m3", "nvs01", "nvs02", "nvs03", "nvs04", "nvs06", "nvs07", "nvs08", "nvs09",
    "nvs10", "nvs11", "nvs12", "nvs13", "nvs14", "nvs15", "nvs21", "oaer", "st_e13",
    "st_e29", "st_e38", "st_miqp1", "st_miqp2", "st_miqp3", "st_miqp4", "st_miqp5",
    "st_test1", "st_testgr3",
]  # fmt: skip


@pytest.mark.parametrize("name", PAPER_TABLE_1)
def test_reproduces_the_papers_table_1(name):
    m = _corpus(name)
    r = heuristics.nonconvex_pump(m, time_limit=60)
    assert r.status == "found", (name, r.reason, r.stats.get("stop"))
    assert verify_point(m, r.x_flat).ok


# --------------------------------------------------------------------------- layer 3


def test_unbounded_integer_box():
    m = dm.Model("ncp_unbounded")
    a = m.integer("a", lb=-(10**6), ub=10**6)
    b = m.integer("b", lb=-(10**6), ub=10**6)
    m.subject_to(a * a + b * b <= 13.5)
    m.subject_to(a + b >= 4.5)
    m.minimize(a - b)
    r = heuristics.nonconvex_pump(m, time_limit=30)
    if r.status == "found":
        assert verify_point(m, r.x_flat).ok


def test_infeasible_general_integers_cycle_and_report_nothing():
    """No two integer squares sum to 11 or 12, so this has no point: a pure
    general-integer model where the pump cycles to its iteration cap and must
    report nothing rather than an unverified point."""
    m = dm.Model("ncp_no_lattice_point")
    a = m.integer("a", lb=-5, ub=5)
    b = m.integer("b", lb=-5, ub=5)
    m.subject_to(a * a + b * b >= 3.3**2)
    m.subject_to(a * a + b * b <= 3.3**2 + 1.5)
    m.subject_to(a + 2 * b >= 1.3)
    m.minimize(a + b)
    pts, st = _run(m, max_iterations=20)
    assert not any(verify_point(m, p).ok for p in pts)
    assert st.cycles >= 1 and st.perturbations == st.cycles
    assert heuristics.nonconvex_pump(m, time_limit=30, max_iterations=20).status == "not_found"


def test_the_deadline_is_honoured():
    m = _corpus("casctanks")
    t0 = time.perf_counter()
    st = ncp.PumpStats()
    list(ncp.nonconvex_pump(m, time.perf_counter() + 1.0, stats=st))
    # One NLP or MILP call may run to its own cap past the check; each is capped
    # at the time left, so the overrun is bounded by one solve's overhead.
    assert time.perf_counter() - t0 < 6.0, st


def test_iteration_cap_bounds_work_without_a_deadline():
    m = _corpus("nvs03")
    st = ncp.PumpStats()
    list(ncp.nonconvex_pump(m, float("inf"), stats=st, max_iterations=2))
    assert st.iterations <= 2


def test_unknown_option_raises():
    with pytest.raises(TypeError, match="unknown options"):
        heuristics.nonconvex_pump(_ring(), time_limit=5, bogus=1)


# --------------------------------------------------------------------------- solve


def test_default_on():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, SolverTuning

    assert "nonconvex_pump" not in DEFAULT_OFF_HEURISTICS
    assert SolverTuning().heuristic_runs("nonconvex_pump")


def test_off_opts_out():
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"nonconvex_pump": False})
    assert "nonconvex_pump" not in (r.solver_stats or {}).get("heuristics", {})


def test_on_runs_inside_the_solve_and_is_attributed():
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"nonconvex_pump": True})
    h = (r.solver_stats or {}).get("heuristics", {}).get("nonconvex_pump")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
    assert r.status == "optimal"


def test_registered():
    assert "nonconvex_pump" in heuristics.available()
    assert "nonconvex_pump" in heuristics.SOLVE_KEYS


# --------------------------------------------------------------------------- rename


def test_round_and_fix_is_the_old_feasibility_pump():
    assert "round_and_fix" in heuristics.available()
    assert "round_and_fix" in heuristics.SOLVE_KEYS
    assert "feasibility_pump" not in heuristics.SOLVE_KEYS


def test_deprecated_public_alias_warns_and_delegates():
    m = _ring()
    with pytest.warns(DeprecationWarning, match="round_and_fix"):
        r = heuristics.feasibility_pump(m, time_limit=10)
    assert r.heuristic == "round_and_fix"


def test_deprecated_internal_alias_warns():
    from discopt._relax import primal_heuristics as ph

    m = _ring()
    ev = make_evaluator(m)
    x0 = np.array([0.5, 0.5, 0.5, 1.0])
    with pytest.warns(DeprecationWarning, match="round_and_fix"):
        ph.feasibility_pump(m, x0, evaluator=ev)


def test_deprecated_solve_key_maps_to_round_and_fix():
    from discopt.solver_tuning import SolverTuning

    with pytest.warns(DeprecationWarning, match="round_and_fix"):
        t = SolverTuning().with_heuristics({"feasibility_pump": False})
    assert t.heur_round_and_fix == "off"
    assert not t.heuristic_runs("feasibility_pump")
    assert not t.heuristic_runs("round_and_fix")


def test_deprecated_env_var_still_read(monkeypatch):
    from discopt.solver_tuning import SolverTuning

    monkeypatch.delenv("DISCOPT_HEUR_ROUND_AND_FIX", raising=False)
    monkeypatch.setenv("DISCOPT_HEUR_FEASIBILITY_PUMP", "0")
    with pytest.warns(DeprecationWarning, match="DISCOPT_HEUR_ROUND_AND_FIX"):
        t = SolverTuning()
    assert t.heur_round_and_fix == "off"
    monkeypatch.setenv("DISCOPT_HEUR_ROUND_AND_FIX", "1")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert SolverTuning().heur_round_and_fix == "on"


def test_a_nested_solves_heuristic_record_survives_the_outer_milp_totals(monkeypatch):
    """#2441 item 3: on a model the solver re-solves through a nested ``Model.solve``
    (the #1537 recentring), the native seed's heuristics are recorded by the nested
    solve's ledger. The outer ledger added the Rust MILP engine's totals before
    deciding whether it had a record of its own, so the totals the nested solve
    itself caused (the pump's MILP projections) made the outer ledger non-empty and
    the nested record -- pump included -- was discarded (kport40 at 30 s:
    ``nonconvex_pump`` ran and supplied the incumbent, and ``solver_stats`` named
    neither). Before the fix the outer stats had only the MILP engine rows."""
    from discopt import _heuristic_ledger as led_mod
    from discopt import _rust

    # The defect needs the pump's projections on the Rust MILP engine, whose totals
    # the outer ledger adds; since #2491 they follow ``DISCOPT_LP_ENGINE`` (HiGHS
    # under ``auto``), so the Rust projection is selected here.
    monkeypatch.setenv("DISCOPT_NCPUMP_PROJECTION_ENGINE", "0")
    # nvs13 runs the pump in the native seed stage with 3 MILP projections (0.4 s).
    inner = _corpus("nvs13")

    class _Outer:
        _objective = None

        @led_mod.publishes_heuristic_stats
        def solve(self, **kw):
            return inner.solve(**kw)

    before = _rust.milp_driver_top_level_solves()
    r = _Outer().solve(time_limit=30, heuristics={"nonconvex_pump": True})
    h = r.solver_stats["heuristics"]
    pump = h.get("nonconvex_pump")
    # The probe fired: the nested solve ran the pump, and the pump drove the Rust
    # MILP engine, which is what used to discard the record (CLAUDE.md §6).
    assert pump is not None and pump["calls"] >= 1, h
    assert _rust.milp_driver_top_level_solves() > before
    assert any(k in h for k in ("milp_feasibility_jump", "milp_trivial")), h


def test_the_pumps_points_do_not_close_the_seeds_fallback_gates(monkeypatch):
    # Measured on supplychainr1_022020 (30 s, 4/4 runs per arm): the pump's 4.25e6
    # point counted as a seed yield and closed the ``_seed_yielded == 0`` gate of the
    # LP pump, whose point (3.66e6) was the OFF arm's incumbent, so ON ended worse.
    # The pump is an extra source: with it yielding, the LP pump must still run.
    import discopt._relax.primal_heuristics as ph_mod
    import discopt._relax.undercover as uc
    import discopt.solver as S

    # Scalar variables: the native kernel covers the scalar subset (flat index ==
    # variable index), and the LP pump runs only past 10 free integers.
    m = dm.Model("gate")
    y = [m.binary(f"y{i}") for i in range(12)]
    x = m.continuous("x", lb=0.0, ub=4.0)
    m.subject_to(x * x + sum(y) >= 2.5)
    m.minimize(x + sum(y))
    n = 13
    pump_yields = []
    lp_pump_calls = []

    def fake_pump(*a, **k):
        pump_yields.append(1)
        return [np.zeros(n)]

    def fake_lp_pump(*a, **k):
        lp_pump_calls.append(1)
        return None

    monkeypatch.setattr(ncp, "nonconvex_pump_candidates", fake_pump)
    # The other sources that count as seed yields are stubbed empty, so only the
    # pump's point can close the gate.
    monkeypatch.setattr(uc, "undercover_candidates", lambda *a, **k: [])
    monkeypatch.setattr(ph_mod, "linear_shift_candidate", lambda *a, **k: None)
    monkeypatch.setattr(S, "_lp_pump_first_point", fake_lp_pump)
    lb = np.zeros(n)
    ub = np.array([1.0] * 12 + [4.0])
    cands = list(
        S._native_kernel_seed_candidates(m, lb, ub, n, time.perf_counter() + 30.0, origin=[])
    )
    assert pump_yields == [1], "the pump never ran: the probe measured nothing"
    assert any(np.array_equal(c[:n], np.zeros(n)) for c in cands)
    assert lp_pump_calls == [1]


@pytest.mark.parametrize("n_bin", [0, 4, 12])
def test_every_seed_candidate_carries_its_source(n_bin):
    # #2456: the consumer records an offer only for a candidate whose source is on
    # ``origin``. The LP pump's seed point had none, so supplychainr1_022020's
    # incumbent read as "tree" and hid the gate that suppressed the LP pump. 0, 4
    # and 12 integers reach the continuous multistart, the enumeration, and the
    # path past the enumeration cap (GDP config, rounding sub-NLP, LP pump, ILS).
    import discopt.solver as S
    from discopt._relax.primal_heuristics import _get_variable_bounds

    m = dm.Model("origin")
    y = [m.binary(f"y{i}") for i in range(n_bin)]
    x = [m.continuous(f"x{i}", lb=0, ub=2) for i in range(max(n_bin, 2))]
    if n_bin:
        m.subject_to(sum(y) == n_bin // 2)
        for i in range(n_bin):
            m.subject_to(x[i] <= 2 * y[i])
    m.subject_to(sum(xi * xi for xi in x) >= 1.5 * len(x))
    m.minimize(sum(x) + sum(dm.exp(xi) * 0.01 for xi in x))
    lb, ub = _get_variable_bounds(m)
    origin: list = []
    seen = []
    gen = S._native_kernel_seed_candidates(
        m, lb, ub, lb.shape[0], time.perf_counter() + 20.0, origin=origin
    )
    for _c in gen:
        seen.append(origin[-1] if origin else None)
    assert seen, "no seed candidate: the probe measured nothing"
    assert None not in seen, seen
    assert origin == []
