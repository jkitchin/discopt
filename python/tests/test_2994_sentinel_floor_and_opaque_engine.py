"""#2994 review: the sentinel-fathom enclosure floor, and the opaque-column decline.

Two fixes requested in review of the even-sum-power lift (#2994).

**The floor** (``DISCOPT_SENTINEL_FATHOM_ENCLOSURE``, default ON). A node whose
relaxation and NLP both fail on a box with nothing left to branch is fathomed
without a proof (C-1), and its pop-time bound is kept as a floor of the reported
global bound. On ``p10_case1`` with the lift ON, the root fixpoint collapses the
child boxes onto the optimum (width <= 4e-8), the node LPs are infeasible by
5e-8, and the floor was the parent's -663.68 against an optimum of -644.616: the
solve ended ``feasible`` instead of certifying. The floor now also takes the
interval enclosure of the objective over the node's own box (#1510's rule for
tight fathoms). The enclosure must be a valid lower bound on the box, and it must
not be computed past the deadline (#2071).

**The stale-bound decline.** ``IncrementalMcCormickLP._patch`` re-bounds per node
only the aux columns of its bilinear, monomial and affine-square maps. Any other
aux column with a finite bound keeps the probe box's bounds at every node. Before
the fix this was caught only if a sampled validation box happened to disagree
with the probe box; an engine whose sampled boxes agreed was admitted with stale
bounds. ``_validate`` now refuses such a column after its sampled boxes pass. The
square form of Rosenbrock, which the lift leaves unreformulated, exposed it.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax.incremental_mccormick import IncrementalMcCormickLP
from discopt._relax.term_classifier import classify_nonlinear_terms
from test_batch_sentinel_soundness import _all_sentinel_batch

_STALE_REASON = "ValueError: unpatched aux column(s)"


def _square_form_rosenbrock() -> dm.Model:
    m = dm.Model("rosenbrock_square_form")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-1, ub=3)
    m.minimize(100 * (y - x**2) ** 2 + (1 - x) ** 2)
    return m


def test_square_form_rosenbrock_engine_declines_on_its_unpatched_column(monkeypatch):
    """The incremental engine loses the square form; the loss must be explicit.

    With the lift ON (default) the model is not reformulated, and the even power
    of the sum ``(y - x**2)**2`` is aux column 2, which no patch rule covers. Every
    engine the solve builds must decline, and must name that column as stale.
    """
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "1")
    built: list[IncrementalMcCormickLP] = []
    init = IncrementalMcCormickLP.__init__

    def spy(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(IncrementalMcCormickLP, "__init__", spy)
    r = _square_form_rosenbrock().solve(solver="bb", max_nodes=50, deterministic=True)
    assert r.status == "optimal" and r.gap_certified
    assert abs(r.objective) <= 1e-6
    assert built, "the solve never built an incremental engine; the test lost its target"
    for eng in built:
        assert not eng.ok
        assert eng.decline_reason is not None
        assert eng._stale_bound_cols == [2], eng._stale_bound_cols
        assert eng.col_identities[2] == ("opaque", 2)


def test_unpatched_column_declines_even_when_sampled_boxes_agree(monkeypatch):
    """Regression: validate only on the probe box itself, so every sampled box
    agrees with the stale bounds. Before the fix the engine was admitted
    (``ok`` True, no reason) and ``_patch`` returned the probe box's bounds for
    column 2 at every node; now it declines with the stale-bound reason."""
    monkeypatch.setattr(
        IncrementalMcCormickLP, "_validation_boxes", lambda self: [self._probe_box()]
    )
    m = _square_form_rosenbrock()
    eng = IncrementalMcCormickLP(m, classify_nonlinear_terms(m), deadline=None)
    assert not eng.ok
    assert eng.decline_reason.startswith(_STALE_REASON), eng.decline_reason


def test_a_validation_divergence_keeps_its_own_reason():
    """With the real sampled boxes the square form diverges inside ``_validate``
    first, and that reason is kept (the #861 negative controls depend on a
    divergence being reported as itself, not masked by the stale-bound check)."""
    m = _square_form_rosenbrock()
    eng = IncrementalMcCormickLP(m, classify_nonlinear_terms(m), deadline=None)
    assert not eng.ok
    assert eng.decline_reason.startswith("ValueError: bounds mismatch"), eng.decline_reason


def _p10_case1() -> dm.Model:
    m = dm.Model("p10_case1")
    x0 = m.continuous("x0", lb=-1, ub=0)
    x1 = m.continuous("x1", lb=0, ub=2)
    x2 = m.continuous("x2", lb=0, ub=2)
    g0 = -2 * x2 + x1 + 3 * x0
    g1 = x2 + x0 + 2 * x1
    m.minimize(-1.0 * g0**2 - 0.5 * g1**4 + 2 * x0)
    m.subject_to(x0**2 * x1 + x0 * x1 <= -0.034875)
    return m


# Both arms of the lift certify this value (lift OFF: 3 nodes, bound -644.61620).
_P10_OPT = -644.6161956


def test_p10_case1_certifies_with_the_lift(monkeypatch):
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "1")
    r = _p10_case1().solve(solver="bb", max_nodes=400, deterministic=True, time_limit=120)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.objective)
    assert abs(r.objective - _P10_OPT) <= 1e-4
    assert r.bound <= _P10_OPT + 1e-6


def test_p10_case1_without_the_enclosure_is_honestly_uncertified(monkeypatch):
    """The opt-out restores the pop-time floor: the same incumbent, a sound but
    loose bound, and no certificate. This is the arm the fix changes."""
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "1")
    monkeypatch.setenv("DISCOPT_SENTINEL_FATHOM_ENCLOSURE", "0")
    r = _p10_case1().solve(solver="bb", max_nodes=400, deterministic=True, time_limit=120)
    assert not r.gap_certified
    assert r.bound <= _P10_OPT + 1e-6
    assert r.bound < _P10_OPT - 1.0  # the -663.68 pop-time floor


def _trig_model(seed: int):
    """``min a*x + sin(b*y) + c*cos(y + d)``, integer ``x``, ``2x + y <= 5``.

    Univariate trig terms keep the NLP relaxation the only node bound once
    ``mccormick_bounds="none"``, so forcing every batch NLP to fail drives nodes
    into the C-1 sweep. Returns the model, a warm start and a vectorised
    objective for the oracle.
    """
    rng = np.random.default_rng(seed)
    a, b, c, d = rng.uniform(-2, 2), rng.uniform(1, 4), rng.uniform(0, 1), rng.uniform(0, 5)
    m = dm.Model(f"trig_{seed}")
    x = m.integer("x", lb=0, ub=8)
    y = m.continuous("y", lb=0, ub=5)
    m.minimize(a * x + dm.sin(b * y) + c * dm.cos(y + d))
    m.subject_to(2 * x + y <= 5)

    def f(X, Y):
        return a * X + np.sin(b * Y) + c * np.cos(Y + d)

    return m, {x: 0, y: 0.0}, f


def _record_sweep_enclosures(monkeypatch, past_deadline: bool = False):
    """Record each enclosure the C-1 sweep computes, as ``(lo, hi, value)``.

    The sweep calls ``_sentinel_fathom_enclosure_enabled()``, then the deadline
    check, then ``_compute_interval_bound``; the spies follow that sequence so a
    call from any other site is not recorded. ``past_deadline`` makes the sweep's
    deadline check report the deadline as passed.
    """
    state = {"armed": False, "sweeps": 0, "skipped": 0}
    recs: list[tuple[np.ndarray, np.ndarray, float]] = []
    enabled, deadline, enclose = (
        S._sentinel_fathom_enclosure_enabled,
        S._interval_bound_past_deadline,
        S._compute_interval_bound,
    )

    def enabled_spy():
        on = enabled()
        state["armed"] = on
        state["sweeps"] += 1
        return on

    def deadline_spy(iteration, dl):
        if state["armed"] and past_deadline:
            state["armed"] = False
            state["skipped"] += 1
            return True
        return deadline(iteration, dl)

    def enclose_spy(model, lo, hi, negate):
        v = enclose(model, lo, hi, negate)
        if state["armed"]:
            state["armed"] = False
            recs.append((np.array(lo, dtype=float), np.array(hi, dtype=float), float(v)))
        return v

    monkeypatch.setattr(S, "_sentinel_fathom_enclosure_enabled", enabled_spy)
    monkeypatch.setattr(S, "_interval_bound_past_deadline", deadline_spy)
    monkeypatch.setattr(S, "_compute_interval_bound", enclose_spy)
    monkeypatch.setattr(S, "_POUNCE_BATCH_MIN_VARS", 1)
    monkeypatch.setattr(S, "_solve_batch_pounce", _all_sentinel_batch)
    return state, recs


def _box_min(f, lo, hi) -> float:
    """Grid oracle: enumerate the integer column, 4001 points on the continuous one.
    A grid minimum is >= the true minimum, so ``floor > grid min`` proves a floor
    unsound."""
    X = np.arange(np.ceil(lo[0] - 1e-9), np.floor(hi[0] + 1e-9) + 1)
    Y = np.linspace(lo[1], hi[1], 4001)
    return float(f(X[:, None], Y[None, :]).min())


def _solve_forced(m, warm):
    return m.solve(
        nlp_solver="pounce",
        mccormick_bounds="none",
        batch_size=8,
        time_limit=60.0,
        max_nodes=300,
        initial_solution=warm,
    )


@pytest.mark.parametrize("seed", [0, 2, 4])
def test_forced_sentinel_fathom_floor_never_exceeds_the_box_minimum(monkeypatch, seed):
    m, warm, f = _trig_model(seed)
    state, recs = _record_sweep_enclosures(monkeypatch)
    r = _solve_forced(m, warm)
    assert recs, f"no non-rigorous fathom was forced ({state['sweeps']} sweeps)"
    checks = 0
    for lo, hi, v in recs:
        assert v <= _box_min(f, lo, hi) + 1e-9, (lo, hi, v)
        checks += 1
    assert checks == len(recs) > 0
    # Feasible set: x in {0, 1, 2}, y in [0, 5 - 2x]. The grid value is >= the
    # true optimum, so the bound check below can only miss a violation, never
    # invent one.
    true_opt = min(_box_min(f, np.array([k, 0.0]), np.array([k, 5.0 - 2.0 * k])) for k in range(3))
    assert r.bound is None or r.bound <= true_opt + 1e-6, (r.bound, true_opt)
    if r.gap_certified:
        assert abs(r.objective - true_opt) <= 1e-4


def test_the_sweep_enclosure_is_not_computed_past_the_deadline(monkeypatch):
    m, warm, _ = _trig_model(0)
    state, recs = _record_sweep_enclosures(monkeypatch, past_deadline=True)
    _solve_forced(m, warm)
    assert state["skipped"] > 0, "the sweep never reached its deadline check"
    assert state["skipped"] == state["sweeps"]
    assert not recs, f"{len(recs)} enclosures computed past the deadline"
