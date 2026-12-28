"""#2469: the heuristics-first phase and the heuristic bugs its probe turned up.

On the 181 MINLPLib instances where the 30 s solve found no point and SCIP does,
discopt's standalone heuristics found a verified point on 93 when run on the model as
stated. ``DISCOPT_HEUR_FIRST`` runs them before presolve. The probe also hit three
bugs, each pinned here: a recursive term flattener that overflowed on long sums, the
term classifier and the nonconvex pump reading ``.body`` off SOS constraints, and
standalone heuristics running past their ``time_limit``.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt.modeling.core import BinaryOp

pytestmark = pytest.mark.usefixtures("python_routes")


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    """The #2471 pass runs first and, when it finds a point, this mechanism does not
    run; these tests exercise the mechanism, so the pass is off."""
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


def _deep_sum(n: int):
    m = dm.Model("deep")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=1.0)
    e = x[0]
    for i in range(1, n):
        e = e + x[i] if i % 3 else e - x[i]
    return m, x, e


def _recursive_flatten(expr, scale, out):
    """The pre-#2469 recursive walk, for the order check on a shallow sum."""
    from discopt.modeling.core import SumOverExpression, UnaryOp

    if isinstance(expr, BinaryOp) and expr.op == "+":
        _recursive_flatten(expr.left, scale, out)
        _recursive_flatten(expr.right, scale, out)
    elif isinstance(expr, BinaryOp) and expr.op == "-":
        _recursive_flatten(expr.left, scale, out)
        _recursive_flatten(expr.right, -scale, out)
    elif isinstance(expr, UnaryOp) and expr.op == "neg":
        _recursive_flatten(expr.operand, -scale, out)
    elif isinstance(expr, SumOverExpression):
        for t in expr.terms:
            _recursive_flatten(t, scale, out)
    else:
        out.append((scale, expr))


def test_flatten_additive_terms_matches_recursion_and_handles_deep_sums():
    from discopt._relax.milp_relaxation import _flatten_additive_terms

    _, _, shallow = _deep_sum(40)
    shallow = -(shallow - 2.0 * shallow)
    want: list = []
    _recursive_flatten(shallow, 1.0, want)
    got: list = []
    _flatten_additive_terms(shallow, 1.0, got)
    assert [(s, id(e)) for s, e in got] == [(s, id(e)) for s, e in want]

    _, _, deep = _deep_sum(5000)
    out: list = []
    _flatten_additive_terms(deep, 1.0, out)  # raised RecursionError before #2469
    assert len(out) == 5000
    assert sum(1 for s, _ in out if s < 0) == sum(1 for i in range(1, 5000) if i % 3 == 0)


def test_flatten_product_factors_order_and_depth():
    from discopt._relax.milp_relaxation import _flatten_product_factors

    m = dm.Model("p")
    x = m.continuous("x", shape=(3000,), lb=1.0, ub=2.0)
    e = x[0]
    for i in range(1, 3000):
        e = e * x[i]
    out: list = []
    _flatten_product_factors(e, out)
    assert len(out) == 3000
    assert [o.index for o in out[:3]] == [x[0].index, x[1].index, x[2].index]


def _sos_model():
    m = dm.Model("sos")
    x = m.continuous("x", shape=(4,), lb=0.0, ub=3.0)
    y = m.binary("y", shape=(2,))
    m.subject_to(x[0] * x[1] + y[0] >= 1.0)
    m.subject_to(dm.sum(x) <= 5.0)
    m.sos1([x[0], x[1], x[2]])
    m.minimize(x[0] * x[1] + x[3] + y[1])
    return m


def test_term_classifier_skips_sos_rows():
    from discopt._relax.term_classifier import classify_nonlinear_terms

    terms = classify_nonlinear_terms(_sos_model())  # AttributeError before #2469
    assert terms.bilinear, "the x0*x1 product is still catalogued"


def test_nonconvex_pump_declines_sos_with_reason():
    r = H.nonconvex_pump(_sos_model(), time_limit=10)
    assert r.status == "declined"
    assert "_SOSConstraint" in r.reason


def test_subnlp_with_no_time_left_returns_time_limit_at_once():
    m = dm.Model("s")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * y >= 1.5)
    m.minimize(x + y)
    t = time.perf_counter()
    r = H.subnlp(m, start=np.array([1.0, 1.0]), time_limit=1e-9)
    assert r.status == "time_limit"
    # Generous for a cold CI build; the failure it guards ran unbounded (93 s).
    assert time.perf_counter() - t < 5.0


def _small_minlp():
    m = dm.Model("hf")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=4.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x[0] * x[1] + y >= 2.0)
    m.subject_to(x[2] ** 2 + x[0] <= 6.0)
    m.minimize((x[0] - 1.0) ** 2 + x[1] * x[2] + y)
    return m


def _settled_heur_first_count() -> int:
    """``HEUR_FIRST_STATS``'s total once no earlier solve's LP dive is still running.

    ``_ConcurrentLpDive.cancel`` does not wait for the dive (#2595/#2668): its daemon
    thread finishes on its own and then counts ``lp_dive:<status>``. A dive an earlier
    test in this worker cancelled can therefore land inside a later test's
    before/after window and read as a phase that ran. Seen on CI as
    ``assert 5 == 4`` in ``test_callers_start_or_callback_runs_no_phase``.
    """
    import threading

    import discopt.solver as S

    for t in threading.enumerate():
        if t.name == "discopt-lp-dive":
            t.join(timeout=60.0)
            assert not t.is_alive(), "an earlier solve's LP dive did not stop within 60 s"
    return sum(S.HEUR_FIRST_STATS.values())


def test_heur_first_point_is_verified():
    from discopt.solver import _heur_first_point
    from discopt.validation.feasibility import verify_point

    m = _small_minlp()
    out = _heur_first_point(m, 30.0)
    assert out is not None
    x, obj, name = out
    vr = verify_point(m, x, with_objective=True)
    assert vr.ok and vr.objective == pytest.approx(obj)
    assert name in (
        "nl_dive",
        "subnlp",
        "linear_rounding",
        "nonconvex_pump",
        "undercover",
        "round_and_fix",
    )


def test_default_on_and_opt_out(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST", raising=False)
    assert S._heur_first_enabled()
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")
    assert not S._heur_first_enabled()


def test_opt_out_runs_no_phase(monkeypatch):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")
    before = _settled_heur_first_count()
    _small_minlp().solve(time_limit=30)
    assert sum(S.HEUR_FIRST_STATS.values()) == before


def test_flag_on_certifies_same_optimum_on_the_kernel(monkeypatch):
    """The point reaches the native kernel as a seed candidate and does not move the
    solve onto the Python tree (passing it as ``initial_point`` did)."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")
    off = _small_minlp().solve(time_limit=60)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    checked = S.HEUR_FIRST_STATS["kernel_seed_checked"]
    on = _small_minlp().solve(time_limit=60)
    assert off.status == on.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)
    assert on.algorithm_route == off.algorithm_route
    assert "Python tree" not in (on.algorithm_route or "")
    assert S.HEUR_FIRST_STATS["kernel_seed_checked"] == checked + 1
    assert S._HEUR_FIRST_SEED.get() is None, "the seed is scoped to the solve"


def test_flag_on_reports_point_when_solve_has_none(monkeypatch):
    """A limit exit with no point takes the phase's verified point; the bound stays."""
    import discopt.solver as S

    real = S.solve_model

    def no_point(*a, **k):
        r = real(*a, **k)
        r.x, r.objective, r.status, r.gap_certified = None, None, "time_limit", False
        r.bound -= 1.0
        return r

    monkeypatch.setattr(S, "solve_model", no_point)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    m = _small_minlp()
    r = m.solve(time_limit=60)
    # #1440's adoption: the point is installed; the bound is 1 away, so the status stays
    # (a closed gap is certified, test_2896_adopted_point_certificate.py).
    assert r.status == "time_limit" and r.x and r.objective is not None
    assert not r.gap_certified
    assert "#2469 heuristics-first" in (r.algorithm_route or "")
    from discopt.validation.feasibility import verify_point

    flat = np.concatenate([np.atleast_1d(np.asarray(r.x[v.name])).ravel() for v in m._variables])
    assert verify_point(m, flat).ok
    if r.bound is not None:
        assert r.bound <= r.objective + 1e-6


def test_phase_fires_no_debugger_checkpoint():
    """The phase's sub-NLPs are kept out of an attached debugger (``debug.silenced``).
    On the debug suite's infeasible model they paused it at ``iter_start`` and
    ``terminated``; the same call outside the scope still does, so the check is not
    vacuous."""
    from discopt import debug
    from discopt.debug import DebugSession
    from discopt.solver import _heur_first_point
    from test_debug_adversarial import TraceFrontend, _infeasible_bilinear

    loud = TraceFrontend()
    debug.attach(DebugSession(loud))
    try:
        _heur_first_point(_infeasible_bilinear(), 20.0)
    finally:
        debug.detach()
    assert loud.trace, "the probe must see checkpoints when not silenced"

    quiet = TraceFrontend()
    debug.attach(DebugSession(quiet))
    try:
        with debug.silenced():
            _heur_first_point(_infeasible_bilinear(), 20.0)
    finally:
        debug.detach()
    assert quiet.trace == []


def test_skip_convex_check_runs_no_phase(monkeypatch):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    before = _settled_heur_first_count()
    _small_minlp().solve(time_limit=30, skip_convex_check=True)
    assert sum(S.HEUR_FIRST_STATS.values()) == before


def test_phase_respects_heuristic_switches(monkeypatch):
    """``heuristics={...}`` holds in the phase as in the tree: a switched-off
    heuristic does not run there."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    S.HEUR_FIRST_STATS.clear()
    _small_minlp().solve(time_limit=30, heuristics={"subnlp": False, "linear_rounding": False})
    assert not any(k.startswith(("subnlp:", "linear_rounding:")) for k in S.HEUR_FIRST_STATS)
    S.HEUR_FIRST_STATS.clear()
    # nl_dive, undercover and oa_rounding (#2491) run first and find this model's
    # point; they are switched off so the phase reaches linear_rounding, whose
    # default is checked.
    off = {"subnlp": False, "nl_dive": False, "undercover": False, "oa_rounding": False}
    _small_minlp().solve(time_limit=30, heuristics=off)
    assert any(k.startswith("linear_rounding:") for k in S.HEUR_FIRST_STATS), (
        "linear_rounding runs by default"
    )


def _assignment_minlp():
    """Rounding the NLP relaxation column by column breaks the assignment rows; the
    linear-row MILP keeps them."""
    m = dm.Model("assign")
    n = 6
    y = m.binary("y", shape=(n, n))
    x = m.continuous("x", shape=(n,), lb=0.0, ub=3.0)
    for i in range(n):
        m.subject_to(dm.sum(y[i, j] for j in range(n)) == 1)
        m.subject_to(dm.sum(y[j, i] for j in range(n)) == 1)
    for i in range(n):
        m.subject_to(x[i] * x[(i + 1) % n] >= 0.5 * dm.sum(y[i, j] * j for j in range(n)) / n)
    m.minimize(
        dm.sum(x[i] ** 2 for i in range(n))
        + dm.sum((i + j) % 3 * y[i, j] for i in range(n) for j in range(n))
    )
    return m


def test_linear_rounding_keeps_assignment_rows():
    from discopt.validation.feasibility import verify_point

    m = _assignment_minlp()
    half = np.full(H._n_vars(m), 0.5)
    # The failure it fixes: rounding 0.5 column by column breaks the rows.
    assert H.subnlp(m, start=half, time_limit=30).status != "found"
    r = H.linear_rounding(m, start=half, time_limit=30)
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok
    assert r.stats["start"] in ("ref_continuous", "milp")
    y = r.x_flat[:36].reshape(6, 6)
    assert np.allclose(y.sum(axis=0), 1) and np.allclose(y.sum(axis=1), 1)


def test_linear_rounding_declines_without_integers():
    m = dm.Model("c")
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.minimize(x**2)
    r = H.linear_rounding(m, time_limit=5)
    assert r.status == "declined"


# ----------------------------------------------------------- #2489 review fixes
def test_deterministic_solve_runs_no_phase_and_repeats_exactly(monkeypatch):
    """The phase's budgets are wall-clock and its point seeds the kernel's cutoff, so
    under ``deterministic=True`` it does not run, and two solves agree exactly."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    before = _settled_heur_first_count()
    a = _small_minlp().solve(time_limit=60, deterministic=True)
    b = _small_minlp().solve(time_limit=60, deterministic=True)
    assert sum(S.HEUR_FIRST_STATS.values()) == before
    assert a.status == b.status == "optimal"
    assert a.node_count == b.node_count
    assert a.objective == b.objective


@pytest.mark.parametrize("case", ["initial_solution", "cut_callback"])
def test_callers_start_or_callback_runs_no_phase(monkeypatch, case):
    """#2471's exclusions: a caller's start keeps its behaviour, and a cut callback may
    reject a point ``verify_point`` accepts, which the phase could report."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    m = _small_minlp()
    kw: dict = {}
    if case == "initial_solution":
        x, y = m._variables
        kw["initial_solution"] = {x: np.array([1.0, 1.0, 1.0]), y: 1}
    else:
        kw["cut_callback"] = lambda *a, **k: []
    before = _settled_heur_first_count()
    m.solve(time_limit=30, **kw)
    assert sum(S.HEUR_FIRST_STATS.values()) == before


def test_phase_publishes_its_deadline_to_nested_passes(monkeypatch):
    """Nested passes (node FBBT reads ``model._solve_deadline``, the NLP hard stop
    ``_ROLE1_DEADLINE``) run to the solve's deadline, of which the phase had none:
    undercover's polishing sub-NLP could carry it past ``time_limit``. The phase
    publishes its own for its duration and restores the model after."""
    import discopt.solver as S
    from discopt import heuristics as Hmod

    seen: list = []
    real = Hmod.subnlp

    def spy(model, **kw):
        seen.append((getattr(model, "_solve_deadline", None), S._ROLE1_DEADLINE.get()))
        return real(model, **kw)

    monkeypatch.setattr(Hmod, "subnlp", spy)
    # nl_dive (#2491) runs first and finds this model's point before subnlp runs.
    monkeypatch.setenv("DISCOPT_HEUR_NL_DIVE", "off")
    m = _small_minlp()
    t0 = time.perf_counter()
    S._heur_first_point(m, 3.0)
    wall = time.perf_counter() - t0
    assert seen, "the probe never ran subnlp"
    budget = min(S._HEUR_FIRST_FRAC * 3.0, S._HEUR_FIRST_CAP_S)
    for sd, r1 in seen:
        assert sd is not None and r1 == sd
        assert t0 < sd <= t0 + budget + 0.05  # the phase reads its clock after t0
    assert "_solve_deadline" not in m.__dict__
    assert S._ROLE1_DEADLINE.get() is None
    assert wall < budget + 3.0


def test_sign_lp_useless_count_is_per_solve(monkeypatch):
    """The cached sign-LP rows and memo persist; the useless count restarts at the
    solve's start and again before ``solve_model``."""
    from discopt._relax import nonlinear_bound_tightening as nbt

    m = _small_minlp()
    rows = nbt._lp_rows_for_sign(m)
    rows.n_useless = 99
    nbt.reset_lp_sign_counter(m)
    assert rows.n_useless == 0
    calls: list = []
    real = nbt.reset_lp_sign_counter
    monkeypatch.setattr(nbt, "reset_lp_sign_counter", lambda mm: (calls.append(1), real(mm)))
    m.solve(time_limit=30)
    assert len(calls) == 2


def test_infeasible_claim_against_a_verified_point_is_withdrawn(monkeypatch, caplog):
    import logging

    import discopt.solver as S

    def infeasible(*a, **k):
        return dm.SolveResult(status="infeasible")

    monkeypatch.setattr(S, "solve_model", infeasible)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        r = _small_minlp().solve(time_limit=30)
    assert r.status == "feasible" and r.x and not r.gap_certified
    assert any(
        "#2469 heuristics-first" in rec.getMessage() and "status='infeasible'" in rec.getMessage()
        for rec in caplog.records
        if rec.levelno >= logging.ERROR
    )


def test_a_raising_heuristic_leaks_no_tuning_scope(monkeypatch):
    """A deterministic heuristic call publishes ``deterministic=True`` and resets it in
    ``finish``; one that raised in between left it set for the rest of the process,
    and the heuristics-first phase, which catches a heuristic's exception and goes on,
    turned every later solve deterministic (CI on #2489)."""
    import discopt.solver as S
    from discopt import solver_tuning as st
    from discopt._relax import primal_heuristics as ph

    def boom(*a, **k):
        raise RuntimeError("injected")

    monkeypatch.setattr(ph, "subnlp", boom)
    m = _small_minlp()
    before = st._current.get()
    with pytest.raises(RuntimeError, match="injected"):
        H.subnlp(m, start=np.array([1.0, 1.0, 1.0, 1.0]), time_limit=5.0, deterministic=True)
    assert st._current.get() is before
    S._heur_first_point(m, 3.0)
    assert st._current.get() is before


def test_phase_nlps_take_the_callers_numerical_options_but_not_output(monkeypatch):
    """Every NLP of a ``Model.solve`` takes the caller's options (the kernel route's
    contract, #2421); the phase's are internal sub-solves, so a caller's
    ``print_level`` does not print their tables ahead of the solve's own."""
    import discopt.solver as S
    from discopt.solvers import nlp_backend

    seen: list = []

    def fake_inner(evaluator, x0, *a, options=None, **k):
        seen.append(dict(options or {}))

    monkeypatch.setattr(nlp_backend, "get_nlp_solver", lambda name: fake_inner)
    assert S._heur_first_backend({"print_level": 5, "output_file": "x"}) is None
    be = S._heur_first_backend({"tol": 1e-9, "print_level": 5, "max_wall_time": 0.5})
    assert be is not None
    be(None, None, options={"print_level": 0, "max_wall_time": 2.0, "max_iter": 30})
    assert seen == [{"print_level": 0, "max_wall_time": 0.5, "max_iter": 30, "tol": 1e-9}]


def test_undercover_post_nlp_bounds_its_refutation(monkeypatch):
    """Undercover's polishing sub-NLP passes ``bound_refutation`` with its budget, so
    the node-FBBT refutation inside ``ph.subnlp`` stops at the budget too. Without it
    that pass runs with no deadline (the densitymod overrun mechanism, 93 s on 8 s)."""
    from discopt import heuristics as Hmod
    from discopt._relax import primal_heuristics as ph

    calls: list = []
    real = ph.subnlp

    def spy(model, x0, **kw):
        calls.append(kw)
        return real(model, x0, **kw)

    monkeypatch.setattr(ph, "subnlp", spy)
    m = _small_minlp()
    Hmod.undercover(m, time_limit=5.0)
    post = [kw for kw in calls if kw.get("time_budget") is not None]
    assert post, "undercover never reached its post-NLP on the probe model"
    for kw in post:
        assert kw.get("bound_refutation") is True
