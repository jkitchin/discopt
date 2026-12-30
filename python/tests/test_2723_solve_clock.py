"""#2723: work done before a solve's budget clock started ran past ``time_limit``.

Two gaps, each measured on watercontamination0202 (10^5 columns):

* ``solve_model`` anchored ``_solve_t0`` some 700 lines into its body, so its
  set-up before that line (0.11 s there) was charged to nobody;
* ``Model.solve`` sized the primary's budget when it read ``_prework_s``, and the
  work after it (the caller seed's ``verify_point``, 0.3 s there) was charged to
  nobody either.

Each test injects a delay into the uncharged stretch and checks the budget sees it.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.solver as S
import pytest

# The deadline tests inject ``_DELAY_S`` into the stretch they guard and allow half of
# it. The slack covers a runner pausing the process between the budget's clock read and
# the call: 1 ms was too little for that on CI (1.07 ms on PR #2785, 1.53 ms on main).
_DELAY_S = 0.5
_SLACK_S = _DELAY_S / 2


def _model() -> dm.Model:
    m = dm.Model("clock")
    x = m.continuous("x", lb=0, ub=4)
    y = m.integer("y", lb=0, ub=3)
    m.minimize((x - 1.3) ** 2 + (y - 1.6) ** 2)
    return m


def test_solve_model_charges_setup_before_its_clock_anchor(monkeypatch):
    """A delay in ``solve_model``'s early set-up spends the budget it ran in.

    ``_validate_solve_budgets`` runs before the old anchor. With a 0.4 s delay
    there and a 0.3 s limit, the budget is gone when the search starts; before the
    fix the solve ran to ``feasible`` as if no time had passed."""
    orig = S._validate_solve_budgets
    calls = []

    def slow(*a, **k):
        calls.append(1)
        time.sleep(0.4)
        return orig(*a, **k)

    monkeypatch.setattr(S, "_validate_solve_budgets", slow)
    r = S.solve_model(_model(), time_limit=0.3)
    assert calls, "the injected delay never ran"
    assert r.status == "time_limit"
    assert r.wall_time >= 0.4


def test_solve_model_clock_is_unset_outside_a_call():
    """The entry clock is scoped to one call; nothing leaks to the next."""
    S.solve_model(_model(), time_limit=10)
    assert S._SOLVE_MODEL_ENTRY_T0.get() is None


@pytest.mark.usefixtures("python_routes")
def test_model_solve_charges_work_after_prework_to_the_primary(monkeypatch):
    """The primary's limit ends no later than ``Model.solve``'s own deadline.

    The second ``reset_lp_sign_counter`` call is after ``_prework_s`` is read and
    before ``solve_model``; a delay there used to be handed to the primary in full.
    """
    import discopt._relax.nonlinear_bound_tightening as NBT

    orig_reset = NBT.reset_lp_sign_counter
    n_reset = []

    def slow_reset(model):
        n_reset.append(1)
        if len(n_reset) == 2:
            time.sleep(_DELAY_S)
        return orig_reset(model)

    seen = []
    orig_sm = S.solve_model

    def spy(*a, **k):
        seen.append((time.perf_counter(), k["time_limit"]))
        return orig_sm(*a, **k)

    monkeypatch.setattr(NBT, "reset_lp_sign_counter", slow_reset)
    monkeypatch.setattr(S, "solve_model", spy)
    tl = 5.0
    t0 = time.perf_counter()
    _model().solve(time_limit=tl)
    assert len(n_reset) >= 2, "the injected delay never ran"
    assert seen, "solve_model was never called"
    t_call, primary_tl = seen[0]
    # The primary's deadline, as handed to it, does not pass the caller's.
    assert t_call + primary_tl <= t0 + tl + _SLACK_S


@pytest.mark.usefixtures("python_routes")
def test_work_before_the_primary_starts_is_charged_to_it(monkeypatch):
    """The scopes ``Model.solve`` enters between sizing the primary's limit and calling
    it are charged too (about 1.5 ms there on PR #2782's CI).
    A delay on entering the deadline scope makes it deterministic."""
    import discopt._relax.deadline as DL

    orig_scope = DL.deadline_scope
    entered = []

    def slow_scope(*a, **k):
        entered.append(1)
        time.sleep(_DELAY_S)
        return orig_scope(*a, **k)

    seen = []
    orig_sm = S.solve_model

    def spy(*a, **k):
        seen.append((time.perf_counter(), k["time_limit"]))
        return orig_sm(*a, **k)

    monkeypatch.setattr(DL, "deadline_scope", slow_scope)
    monkeypatch.setattr(S, "solve_model", spy)
    tl = 5.0
    t0 = time.perf_counter()
    _model().solve(time_limit=tl)
    assert entered, "the injected delay never ran"
    assert seen, "solve_model was never called"
    t_call, primary_tl = seen[0]
    assert t_call + primary_tl <= t0 + tl + _SLACK_S


def _dependent_model() -> dm.Model:
    m = dm.Model("dep")
    x = m.continuous("x", lb=0.1, ub=4)
    y = m.continuous("y", lb=0.1, ub=4)
    z = m.continuous("z", lb=-100, ub=100)
    m.subject_to(z == x * y + dm.exp(x))
    m.minimize(z + y)
    return m


def test_dependent_variable_scans_abstain_past_the_solve_deadline():
    """Both detectors find ``z`` with time to spare and abstain once the solve's
    deadline has passed: they used to run their whole work allowance past it
    (2.6 s past a 30 s limit on watercontamination0202)."""
    from discopt._relax.dependent_vars import (
        find_defined_variables,
        find_functionally_dependent_names,
    )

    expired = time.perf_counter()
    later = time.perf_counter() + 600.0
    for find in (find_defined_variables, find_functionally_dependent_names):
        full = find(_dependent_model())
        assert full, f"{find.__name__} found nothing: the control is vacuous"
        assert find(_dependent_model(), deadline=later) == full
        assert find(_dependent_model(), deadline=expired) == set()


@pytest.mark.usefixtures("python_routes")
def test_solve_raises_the_gc_threshold_once_and_restores_it(monkeypatch):
    """The outermost solve holds gen-0 at ``_BULK_GC_MULTIPLIER`` x; a nested
    solve does not multiply it again; the caller's thresholds come back, also
    when the solve raises."""
    import gc

    from discopt.modeling import core

    before = gc.get_threshold()
    seen = []
    orig = S.solve_model

    def spy(*a, **k):
        seen.append(gc.get_threshold())
        if len(seen) == 1:  # a nested solve of another model, inside the first
            inner = _model()
            inner.solve(time_limit=10)
            seen.append(gc.get_threshold())
        return orig(*a, **k)

    monkeypatch.setattr(S, "solve_model", spy)
    _model().solve(time_limit=10)
    assert gc.get_threshold() == before
    raised = (before[0] * core._BULK_GC_MULTIPLIER, *before[1:])
    assert seen and all(t == raised for t in seen), (seen, raised)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(S, "solve_model", boom)
    import pytest

    with pytest.raises(RuntimeError):
        _model().solve(time_limit=10)
    assert gc.get_threshold() == before


@pytest.mark.usefixtures("python_routes")
def test_the_primary_keeps_back_time_for_the_work_after_the_search(monkeypatch):
    """The primary's limit ends ``_EPILOGUE_RESERVE_PASSES`` declared passes before
    the caller's deadline; the pass is timed on the model (here made
    ``_DELAY_S``), so losing even one pass of the reserve overshoots the slack."""
    import discopt.validation.feasibility as F
    from discopt.modeling import core

    orig_dv = F.declared_variables
    n_dv = []

    def slow_dv(model):
        n_dv.append(1)
        if len(n_dv) == 1:
            time.sleep(_DELAY_S)
        return orig_dv(model)

    seen = []
    orig_sm = S.solve_model

    def spy(*a, **k):
        seen.append((time.perf_counter(), k["time_limit"]))
        return orig_sm(*a, **k)

    monkeypatch.setattr(F, "declared_variables", slow_dv)
    monkeypatch.setattr(S, "solve_model", spy)
    tl = 60.0  # the reserve is capped at a twentieth of the limit: keep it under that
    t0 = time.perf_counter()
    _model().solve(time_limit=tl)
    assert n_dv and seen
    t_call, primary_tl = seen[0]
    reserve = core._EPILOGUE_RESERVE_PASSES * _DELAY_S
    assert reserve < 0.05 * tl, "the cap decides, not the passes"
    assert t_call + primary_tl <= t0 + tl - reserve + _SLACK_S


def test_linear_context_is_unchanged_with_time_left_and_absent_past_its_deadline():
    from discopt._relax.convexity.linear_context import build_linear_context

    m = dm.Model("ctx")
    x = m.continuous("x", shape=(3,), lb=[0, -1, 2], ub=[1, 5, 7])
    m.subject_to(x[0] + 2 * x[1] <= 4)
    m.subject_to(x[1] - x[2] == -1)
    m.subject_to(dm.exp(x[0]) <= 2)
    full = build_linear_context(m)
    later = build_linear_context(m, deadline=time.perf_counter() + 600.0)
    assert full is not None and later is not None
    assert full.lb.tobytes() == later.lb.tobytes() and full.ub.tobytes() == later.ub.tobytes()
    assert (full.A_ub != later.A_ub).nnz == 0 and (full.A_eq != later.A_eq).nnz == 0
    assert full.A_ub.shape == (1, 3) and full.A_eq.shape == (1, 3)
    assert full.lb.tolist() == [0, -1, 2]
    assert build_linear_context(m, deadline=time.perf_counter()) is None
