"""#2595: the LP dive's time budget -- ranged equality rows, greedy OBBT order, a
lazier spec build, a stop event, and the dive started beside the heuristics-first
phase on a clone of the model."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from discopt import Model, heuristics
from discopt import _lp_dive as LD

pytestmark = pytest.mark.requires_highs


def _model() -> Model:
    """``x * x == y`` with ``y`` integer, plus two linear equalities, so the kernel's
    fixed rows hold ``<=`` pairs that state one equality each."""
    m = Model("lp_dive_2595")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    w = m.continuous("w", lb=-5.0, ub=5.0)
    u = m.continuous("u", lb=-5.0, ub=5.0)
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.subject_to(w - x == 0.5)
    m.subject_to(u + w + z == 1.0)
    m.minimize((x - 2.2) ** 2 + z + 0.1 * u)
    return m


def _engine(m: Model) -> LD._KernelNodeLP:
    from discopt._optional_highs import require_highspy
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box

    hs = require_highspy("test")
    lb, ub = (np.asarray(v, float) for v in _box(m))
    fl, fu = readonly_model_repr(m).propagate_box(lb, ub, 10_000)
    eng = LD.make_node_lp(m, hs, np.asarray(fl, float), np.asarray(fu, float), {})
    assert isinstance(eng, LD._KernelNodeLP), "the kernel producer must take the test model"
    return eng


def test_equality_pairs_are_exact_negations_only():
    """Rows ``r`` and ``r'`` pair only when ``r'`` has the same columns and every
    coefficient negated bit for bit; the later row is dropped, the earlier gets the
    partner. A row one ulp away, or over other columns, stays."""
    rows = [
        ([0, 1], [1.0, -2.0], 3.0),  # 0
        ([1, 0], [2.0, -1.0], -1.0),  # 1: negation of 0, columns in another order
        ([0, 1], [-1.0, np.nextafter(2.0, 3.0)], 0.0),  # 2: one ulp off 0's negation
        ([0, 2], [-1.0, 2.0], 0.0),  # 3: other columns
        ([0], [1.0], 5.0),  # 4
        ([0], [-1.0], 1.0),  # 5: negation of 4
        ([0], [-1.0], 2.0),  # 6: negation of 4 again; 4 is already paired
    ]
    ptr, cols, coeffs = [0], [], []
    for c, v, _ in rows:
        cols += c
        coeffs += v
        ptr.append(len(cols))
    spec = dict(
        fixed_row_ptr=np.array(ptr), fixed_cols=np.array(cols), fixed_coeffs=np.array(coeffs)
    )
    keep, partner = LD._equality_pairs(spec)
    np.testing.assert_array_equal(keep, [True, False, True, True, True, False, True])
    np.testing.assert_array_equal(partner, [1, -1, -1, -1, 5, -1, -1])


def test_kernel_lp_states_each_equality_once_with_the_same_bounds():
    """The node LP has fewer rows than the kernel assembles, and minimizing and
    maximizing every column over it gives what the unmerged ``<=`` rows give."""
    import scipy.sparse as sp

    m = _model()
    eng = _engine(m)
    hs = eng.highspy
    lo, hi = eng.lo0.copy(), eng.hi0.copy()
    lp, n = eng.lp(lo, hi)
    cp, ri, vv, b, col_lo, col_hi, _keys = eng.k.assemble(lo, hi)
    assert (~eng._fixed_keep).sum() >= 2, "the two equalities must each be one ranged row"
    assert lp.num_row_ == b.size - int((~eng._fixed_keep).sum())

    raw = hs.HighsLp()
    raw.num_col_, raw.num_row_ = n, int(b.size)
    raw.col_cost_ = np.zeros(n)
    raw.col_lower_ = np.where(col_lo <= -LD._INF, -hs.kHighsInf, col_lo)
    raw.col_upper_ = np.where(col_hi >= LD._INF, hs.kHighsInf, col_hi)
    raw.row_lower_ = np.full(b.size, -hs.kHighsInf)
    raw.row_upper_ = np.asarray(b, float)
    A = sp.csc_matrix((vv, ri, cp), shape=(b.size, n))
    raw.a_matrix_.format_ = hs.MatrixFormat.kColwise
    raw.a_matrix_.start_ = A.indptr.astype(np.int32)
    raw.a_matrix_.index_ = A.indices.astype(np.int32)
    raw.a_matrix_.value_ = A.data

    compared = 0
    for j in range(n):
        for sense in (1.0, -1.0):
            vals = []
            for model_lp in (lp, raw):
                h = LD._new_highs(hs)
                h.passModel(model_lp)
                cost = np.zeros(n)
                cost[j] = sense
                h.changeColsCost(n, np.arange(n, dtype=np.int32), cost)
                h.run()
                assert h.getModelStatus() == hs.HighsModelStatus.kOptimal
                vals.append(h.getInfo().objective_function_value)
            assert abs(vals[0] - vals[1]) <= 1e-7 * (1 + abs(vals[1])), (j, sense, vals)
            compared += 1
    assert compared == 2 * n


def test_obbt_round_matches_the_lp_bounds_and_stops_on_its_event():
    """Every OBBT bound is the LP's own min/max (up to the steering margin), whatever
    order the greedy rule takes; with the stop event set no LP is solved."""
    m = _model()
    eng = _engine(m)
    lo, hi = eng.propagate(eng.lo0.copy(), eng.hi0.copy(), None)
    n0 = sum(int(np.size(v.lb)) for v in m._variables)
    cols = np.arange(n0)
    cols = cols[hi[:n0] - lo[:n0] > 1e-6]
    st: dict = {}
    nl, nu = LD.obbt_round(eng, lo, hi, cols, time.perf_counter() + 30, 2, st)
    assert st["obbt_lps"] >= 1 and st["obbt_unsolved"] == 0
    hs = eng.highspy
    lp, n = eng.lp(lo, hi)
    checked = 0
    for j in cols:
        for sense in (1.0, -1.0):
            h = LD._new_highs(hs)
            h.passModel(lp)
            cost = np.zeros(n)
            cost[j] = sense
            h.changeColsCost(n, np.arange(n, dtype=np.int32), cost)
            h.run()
            v = sense * h.getInfo().objective_function_value
            got = nl[j] if sense > 0 else nu[j]
            # Filtering may leave a bound where the LP point already sat (no LP
            # for it), so a bound is never tighter than the LP value, and when it
            # moved it moved to it.
            pad = 2 * LD._OBBT_MARGIN * (1 + abs(v))
            if sense > 0:
                assert got <= v + pad
            else:
                assert got >= v - pad
            checked += 1
    assert checked == 2 * cols.size

    stop = threading.Event()
    stop.set()
    st2: dict = {}
    sl, su = LD.obbt_round(eng, lo, hi, cols, time.perf_counter() + 30, 2, st2, stop)
    assert st2["obbt_lps"] == 0
    np.testing.assert_array_equal(sl, lo)
    np.testing.assert_array_equal(su, hi)


def test_search_stops_on_its_event():
    stop = threading.Event()
    stop.set()
    calls = []
    stats: dict = {}
    out = LD.search(
        _model(),
        time.perf_counter() + 30,
        lambda lo, hi, x: calls.append(1),
        stats=stats,
        stop=stop,
    )
    assert out is None and not calls
    assert stats["reason"] == "stopped" and stats.get("nodes", 0) == 0


def test_lift_certificate_is_asked_only_after_a_single_aux_relaxation(monkeypatch):
    """The spec build asks ``_lift_certificate`` only for a node already relaxed to
    one aux column; it used to ask first, of every node (8171 calls, 6.9 s of a
    12.1 s profiled build on gastrans582_cool12)."""
    from discopt._relax import uniform_relax as U
    from discopt._relax.spatial_producer import build_spatial_kernel_spec

    owner = next(
        c
        for c in vars(U).values()
        if isinstance(c, type) and "_lift_certificate" in vars(c) and "_rep_impl" in vars(c)
    )
    real_cert, real_impl = owner._lift_certificate, owner._rep_impl
    relaxed: dict = {}
    asked: list = []

    def spy_impl(self, node):
        out = real_impl(self, node)
        relaxed[id(node)] = out
        return out

    def spy_cert(self, node):
        out = relaxed.get(id(node))
        asked.append(
            out is not None
            and out.const == 0.0
            and len(out.coeffs) == 1
            and next(iter(out.coeffs.values())) == 1.0
        )
        return real_cert(self, node)

    monkeypatch.setattr(owner, "_rep_impl", spy_impl)
    monkeypatch.setattr(owner, "_lift_certificate", spy_cert)
    m = Model("lift_ask")
    x = m.continuous("x", lb=1.0, ub=3.0)
    y = m.continuous("y", lb=1.0, ub=3.0)
    k = m.integer("k", lb=0, ub=3)
    m.subject_to(x * y + (x + y) ** 2 >= k)
    m.subject_to((x**2 + y**2) ** 0.5 <= 4.0)
    m.minimize(x + y + k)
    build_spatial_kernel_spec(m)
    assert relaxed, "the build relaxed no node"
    assert asked, "the build asked for no lift certificate (record_lift_cols off?)"
    assert all(asked), asked


def test_concurrent_dive_runs_on_a_clone_and_its_point_is_verified(monkeypatch, python_routes):
    """With the dive on, ``Model.solve`` starts it beside the phase on a clone; when
    the phase finds nothing, the dive's point is re-verified on the model and the
    model's own bounds are untouched."""
    import discopt.solver as S

    seen = []
    real = heuristics.lp_dive

    def spy(model, **k):
        seen.append((model, k.get("stop"), threading.current_thread().name))
        return real(model, **k)

    monkeypatch.setattr(heuristics, "lp_dive", spy)
    monkeypatch.setattr(S, "_heur_first_point", lambda *a, **k: None)
    # The spy sees only an in-process dive (#2595: the default runs it in a child).
    monkeypatch.setenv("DISCOPT_LP_DIVE_PROCESS", "0")
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    m = _model()
    before = [(np.array(v.lb, copy=True), np.array(v.ub, copy=True)) for v in m._variables]
    r = m.solve(time_limit=20.0)
    assert len(seen) == 1
    model, stop, thread = seen[0]
    assert model is not m and thread == "discopt-lp-dive" and stop is not None
    assert r.objective is not None
    for (lb0, ub0), v in zip(before, m._variables):
        np.testing.assert_array_equal(lb0, np.asarray(v.lb))
        np.testing.assert_array_equal(ub0, np.asarray(v.ub))


def test_concurrent_dive_is_cancelled_when_the_phase_finds_a_point(monkeypatch, python_routes):
    import discopt.solver as S

    cancelled = []
    real_cancel = S._ConcurrentLpDive.cancel

    def spy(self):
        cancelled.append(1)
        real_cancel(self)

    monkeypatch.setattr(S._ConcurrentLpDive, "cancel", spy)
    # The thread dive's cancel; the process dive's is tested in test_2595_lp_dive_process.
    monkeypatch.setenv("DISCOPT_LP_DIVE_PROCESS", "0")
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    m = _model()
    real_phase = S._heur_first_point

    def phase(model, *a, **k):
        # The phase's own point: the dive must be told to stop.
        out = real_phase(model, *a, **k)
        assert out is not None
        return out

    monkeypatch.setattr(S, "_heur_first_point", phase)
    r = m.solve(time_limit=20.0)
    assert cancelled == [1]
    assert r.objective is not None


def test_concurrent_gate_is_off_without_the_dive(monkeypatch):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "off")
    assert S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter()) is None
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    monkeypatch.setenv("DISCOPT_LP_DIVE_CONCURRENT", "0")
    assert S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter()) is None
