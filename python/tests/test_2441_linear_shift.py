"""#2441 item 1: linear-shift repair and the sub-NLP start-point slot.

Layer 1 (soundness) and layer 2 (the method's invariants) of
``docs/dev/minlp-primal-heuristics-plan.md``. Before this change none of it existed:
``discopt.heuristics.linear_shift_repair``, ``primal_heuristics.linear_shift`` and
``StartpointSlot`` raised ``AttributeError``, and ``_rust.linear_shift_repair`` did
not exist.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _rust, heuristics
from discopt._relax import primal_heuristics as ph
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import verify_point


def _slack_model():
    """x^2 + 2 s >= 5 and x*y <= 4: s enters one row linearly; x and y do not."""
    m = dm.Model("slack")
    x = m.continuous("x", lb=0, ub=10)
    s = m.continuous("s", lb=0, ub=10)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x**2 + 2 * s >= 5)
    m.subject_to(x * y <= 4)
    m.minimize(x + s + y)
    return m


def _objvar_model():
    """The MINLPLib shape: ``objvar`` defined by an equality row it enters linearly."""
    m = dm.Model("objvar")
    x = m.continuous("x", lb=-3, ub=3)
    z = m.continuous("z", lb=-100, ub=100)
    m.subject_to(z - (x**2 - 2 * x) == 0)
    m.subject_to(x >= -1)
    m.minimize(z)
    return m


# ------------------------------------------------------------------ layer 2
class TestInvariants:
    def test_a_linear_repairable_point_is_repaired_exactly(self):
        m = _slack_model()
        r = heuristics.linear_shift_repair(m, start={"x": 1.0, "s": 0.0, "y": 1.0})
        assert r.status == "found" and r.verified
        assert r.x_by_name["s"] == pytest.approx(2.0)  # 1 + 2 s == 5, on the bound
        assert r.stats["rows_violated"] == 1 and r.stats["rows_repaired"] == 1
        assert r.stats["max_violation_after"] == 0.0

    def test_only_columns_linear_in_every_row_move(self):
        """An implementation that shifts any column with a nonzero Jacobian entry
        would move x (``x**2`` row) or y (``x*y`` row); only s may move."""
        m = _slack_model()
        ev = make_evaluator(m)
        eligible = ph.linear_shift_eligible(m, ev)
        assert eligible.tolist() == [False, True, False]
        x0 = np.array([1.0, 0.0, 1.0])
        sh = ph.linear_shift(ev, x0, model=m)
        assert sh is not None
        moved = np.flatnonzero(sh.x != x0)
        assert set(moved.tolist()) <= set(np.flatnonzero(eligible).tolist())

    def test_identity_power_counts_as_nonlinear(self):
        """``x**1`` is over-approximated as nonlinear (the safe direction): such a
        column never moves."""
        m = dm.Model("pow1")
        x = m.continuous("x", lb=0, ub=10)
        m.subject_to(x**1 >= 3)
        m.minimize(x)
        assert not ph.linear_shift_eligible(m, make_evaluator(m)).any()

    def test_objvar_row_is_repaired(self):
        m = _objvar_model()
        r = heuristics.linear_shift_repair(m, start={"x": 2.0, "z": 50.0})
        assert r.status == "found"
        assert r.x_by_name["x"] == pytest.approx(2.0)
        assert r.x_by_name["z"] == pytest.approx(0.0)  # 2^2 - 2*2
        assert r.objective == pytest.approx(0.0)

    def test_lock_rule_refuses_a_shift_toward_another_rows_bound(self):
        """s would close row 0 by increasing, but it also enters ``s <= 1`` with a
        positive coefficient. An implementation that ignores other rows returns
        s = 2 and violates that row."""
        m = dm.Model("lock")
        x = m.continuous("x", lb=0, ub=10)
        s = m.continuous("s", lb=0, ub=10)
        m.subject_to(x**2 + 2 * s >= 5)
        m.subject_to(s <= 1)
        m.minimize(x + s)
        r = heuristics.linear_shift_repair(m, start={"x": 1.0, "s": 0.0})
        assert r.status == "not_found"
        assert r.stats["shifts"] == 0

    def test_shift_never_worsens_a_row_it_was_not_repairing(self):
        """Property over random linear-slack models: every row that was satisfied
        before ends no more violated (the lock rule), and every repaired row is
        satisfied. Fails for an implementation without the lock rule."""
        rng = np.random.default_rng(7)
        checked = 0
        for trial in range(30):
            m = dm.Model(f"rand{trial}")
            k = 4
            x = m.continuous("x", shape=(k,), lb=-2, ub=2)
            s = m.continuous("s", shape=(k,), lb=-5, ub=5)
            for i in range(k):
                a = rng.normal(size=k)
                c = rng.normal(size=k)
                body = x[i] * x[(i + 1) % k] + sum(float(c[j]) * s[j] for j in range(k))
                if rng.random() < 0.5:
                    m.subject_to(body <= float(a[0]))
                else:
                    m.subject_to(body >= float(a[0]))
            m.minimize(sum(x[i] ** 2 for i in range(k)))
            ev = make_evaluator(m)
            x0 = rng.uniform(-2, 2, size=2 * k)
            g0 = ev.evaluate_constraints(x0)
            from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

            cl, cu = (np.asarray(v, dtype=float) for v in _infer_constraint_bounds(ev))
            sh = ph.linear_shift(ev, x0, model=m)
            assert sh is not None
            g1 = ev.evaluate_constraints(sh.x)

            def viol(g):
                return np.maximum(np.maximum(cl - g, g - cu), 0.0)

            v0, v1 = viol(g0), viol(g1)
            for i in range(len(g0)):
                if v0[i] <= 1e-9:
                    assert v1[i] <= 1e-7, (trial, i, v0[i], v1[i])
                    checked += 1
        assert checked > 0  # CLAUDE.md §6: the property was exercised

    def test_integer_column_rounds_outward_and_equality_needs_exactness(self):
        m = dm.Model("int")
        x = m.continuous("x", lb=0, ub=3)
        y = m.integer("y", lb=0, ub=10)
        m.subject_to(x**2 + 2 * y >= 3)
        m.minimize(y)
        r = heuristics.linear_shift_repair(m, start={"x": 0.0, "y": 0.0})
        assert r.status == "found" and r.x_by_name["y"] == pytest.approx(2.0)
        # 2 y == 3 has no integer shift.
        m2 = dm.Model("int_eq")
        x2 = m2.continuous("x", lb=0, ub=3)
        y2 = m2.integer("y", lb=0, ub=10)
        m2.subject_to(x2**2 + 2 * y2 == 3)
        m2.minimize(y2)
        r2 = heuristics.linear_shift_repair(m2, start={"x": 0.0, "y": 0.0})
        assert r2.status == "not_found"

    def test_integer_start_at_half_is_snapped_before_the_shift(self):
        m = _slack_model()
        r = heuristics.linear_shift_repair(m, start={"x": 1.0, "s": 0.0, "y": 1.5})
        # y snaps (to 2): x*y = 2 <= 4 holds; s still repairs row 0.
        assert r.status == "found"
        assert float(r.x_by_name["y"]) in (1.0, 2.0)

    def test_dense_jacobian_from_the_evaluator_is_accepted(self):
        """The evaluator contract lets ``evaluate_sparse_jacobian`` return a dense
        array (the JAX evaluator's fallback, the no-POUNCE solve path). Before the
        fix ``linear_shift`` called ``.tocsc()`` on it and the solve crashed."""
        m = _slack_model()
        ev = make_evaluator(m)

        class Dense:
            def __init__(self, base):
                self._base = base

            def __getattr__(self, name):
                return getattr(self._base, name)

            def evaluate_sparse_jacobian(self, x):
                return self._base.evaluate_sparse_jacobian(x).toarray()

        x0 = np.array([1.0, 0.0, 1.0])
        sh = ph.linear_shift(Dense(ev), x0, model=m)
        assert sh is not None and sh.complete
        assert sh.x[1] == pytest.approx(2.0)


class TestStartpointSlot:
    def test_keeps_the_lower_violation_then_the_better_objective(self):
        """SCIP's rule. An implementation that keeps the latest offer fails the
        second assertion; one that ignores the objective fails the third."""
        slot = ph.StartpointSlot()
        assert slot.offer(np.array([1.0]), 2.0, 5.0)
        assert not slot.offer(np.array([2.0]), 3.0, -100.0)
        assert slot.x is not None and slot.x[0] == 1.0
        assert not slot.offer(np.array([3.0]), 2.0, 6.0)
        assert slot.offer(np.array([4.0]), 2.0, 4.0)
        assert slot.x[0] == 4.0
        assert slot.offer(np.array([5.0]), 1.0, 100.0)
        assert (slot.offers, slot.kept) == (5, 3)

    def test_take_empties_and_bad_points_are_refused(self):
        slot = ph.StartpointSlot()
        assert not slot.offer(np.array([math.nan]), 1.0, 0.0)
        assert not slot.offer(np.array([1.0]), math.inf, 0.0)
        assert slot.take() is None
        slot.offer(np.array([1.0, 2.0]), 0.5, math.nan)
        got = slot.take()
        assert got is not None and got.tolist() == [1.0, 2.0]
        assert slot.take() is None
        # The slot copies: mutating the offered array does not change it.
        a = np.array([7.0])
        slot.offer(a, 0.1, 0.0)
        a[0] = -1.0
        assert slot.take()[0] == 7.0


# ------------------------------------------------------------------ layer 1
class TestSoundness:
    def test_a_wrong_kernel_answer_is_never_found(self, monkeypatch):
        """The kernel claims every row repaired but returns a point that is not:
        the public function must report ``not_found`` (``verify_point`` is the
        gate), never ``found``."""
        real = _rust.linear_shift_repair

        def lying(*args):
            out = real(*args)
            x = np.asarray(out["x"], dtype=float).copy()
            x[1] = 0.5  # s too small: 1 + 1 < 5
            out["x"] = x
            return out

        monkeypatch.setattr(_rust, "linear_shift_repair", lying)
        r = heuristics.linear_shift_repair(_slack_model(), start={"x": 1.0, "s": 0.0, "y": 1.0})
        assert r.status == "not_found" and not r.verified
        assert "verify_point" in r.reason

    def test_non_finite_start_is_declined(self):
        r = heuristics.linear_shift_repair(
            _slack_model(), start={"x": math.nan, "s": 0.0, "y": 1.0}
        )
        assert r.status == "declined"

    def test_a_tolerance_edge_point_is_judged_by_verify_point(self):
        """A start whose row is short by 1e-12 is within the kernel's tolerance and
        is not shifted; the verifier, not the kernel, decides it is feasible."""
        m = _slack_model()
        start = np.array([1.0, 2.0 - 5e-13, 1.0])
        r = heuristics.linear_shift_repair(m, start=start)
        assert r.status == "found"
        assert r.stats["shifts"] == 0
        assert verify_point(m, r.x_flat).ok

    def test_binding_rejects_malformed_input(self):
        ok = dict(
            col_ptr=np.array([0, 1], dtype=np.int64),
            row_idx=np.array([0], dtype=np.int64),
            val=np.array([1.0]),
        )
        args = [
            ok["col_ptr"],
            ok["row_idx"],
            ok["val"],
            np.array([True]),
            np.array([False]),
            np.array([0.0]),
            np.array([5.0]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([np.inf]),
            np.array([0.0]),
            np.array([0.0]),
            1e-9,
        ]
        assert _rust.linear_shift_repair(*args)["x"].tolist() == [1.0]
        bad = list(args)
        bad[1] = np.array([3], dtype=np.int64)  # row out of range
        with pytest.raises(ValueError):
            _rust.linear_shift_repair(*bad)
        bad = list(args)
        bad[0] = np.array([0, 2], dtype=np.int64)  # col_ptr past the entries
        with pytest.raises(ValueError):
            _rust.linear_shift_repair(*bad)

    def test_unknown_option_raises(self):
        with pytest.raises(TypeError):
            heuristics.linear_shift_repair(_slack_model(), start=np.zeros(3), bogus=1)

    def test_registered(self):
        assert heuristics.available()["linear_shift_repair"] is heuristics.linear_shift_repair


# ------------------------------------------------------------------ in-solve
def _rounding_model():
    """Each row ``x_i x_{i+1} + z_i + t_i >= c_i`` has a fractional-``z`` relaxation
    point; rounding ``z_i`` down leaves the row short, and the slack ``t_i`` (linear
    in that row only, no bound on the side it moves to) closes it."""
    m = dm.Model("rounding")
    x = m.continuous("x", shape=(4,), lb=0.1, ub=4)
    z = m.integer("z", shape=(4,), lb=0, ub=5)
    t = m.continuous("t", shape=(4,), lb=0, ub=10)
    for i in range(4):
        m.subject_to(x[i] * x[(i + 1) % 4] + z[i] + t[i] >= 2.6 + 0.3 * i)
    m.minimize(dm.sum([x[i] ** 2 + 0.7 * z[i] + 5 * t[i] for i in range(4)]))
    return m


def _only(key_on: bool) -> dict:
    from discopt.solver_tuning import HEURISTIC_KEYS

    out = {k: False for k in HEURISTIC_KEYS}
    out["linear_shift_repair"] = key_on
    return out


class TestInSolve:
    def test_root_seed_comes_from_the_shift(self):
        """Regression fixture (deterministic, no tree nodes): with every other
        switchable heuristic off, the native kernel's seed stage has no point
        without the shift and one with it, attributed to ``linear_shift_repair``.
        Before #2441 item 1 the key did not exist (``ValueError``)."""
        off = _rounding_model().solve(max_nodes=0, deterministic=True, heuristics=_only(False))
        on = _rounding_model().solve(max_nodes=0, deterministic=True, heuristics=_only(True))
        assert off.objective is None
        assert on.objective is not None
        fresh = _rounding_model()
        flat = np.concatenate([np.ravel(on.x[v.name]) for v in fresh._variables])
        assert verify_point(fresh, flat).ok
        h = on.solver_stats["heuristics"]
        assert h["incumbent_source"] == "linear_shift_repair"
        assert h["linear_shift_repair"]["calls"] == 1
        assert h["linear_shift_repair"]["improvements"] == 1
        # The certificate invariant: a node-limited bound never passes the
        # incumbent (the certified optimum is 9.38238, both arms).
        assert on.bound <= on.objective + 1e-9

    def test_auto_runs_it_and_off_opts_out(self):
        """Graduated default ON (CLAUDE.md §5 panel, #2441 item 1): an ``"auto"``
        solve runs it once at the seed; ``False`` and the env opt-out never do."""
        r = _rounding_model().solve(max_nodes=0, deterministic=True)
        assert r.solver_stats["heuristics"]["linear_shift_repair"]["calls"] == 1
        r = _rounding_model().solve(
            max_nodes=0, deterministic=True, heuristics={"linear_shift_repair": False}
        )
        assert "linear_shift_repair" not in r.solver_stats["heuristics"]

    def test_default_off_mechanism(self, monkeypatch):
        """``DEFAULT_OFF_HEURISTICS`` ships empty (items 1 and 2 graduated); a
        member's ``"auto"`` declines and ``"on"`` runs, so the next new heuristic
        can start off."""
        from discopt import solver_tuning

        monkeypatch.setattr(
            solver_tuning, "DEFAULT_OFF_HEURISTICS", frozenset({"linear_shift_repair"})
        )
        r = _rounding_model().solve(max_nodes=0, deterministic=True)
        assert "linear_shift_repair" not in r.solver_stats["heuristics"]
        r = _rounding_model().solve(
            max_nodes=0, deterministic=True, heuristics={"linear_shift_repair": True}
        )
        assert r.solver_stats["heuristics"]["linear_shift_repair"]["calls"] == 1


class TestCompleteDependentColumns:
    def test_fills_the_lift_auxes_of_a_source_point(self):
        """The lift's aux columns are recomputed from their defining rows; the
        completed point verifies on the lift. Before item 1 the native seed handed
        the shift the lift itself, where every aux row a rounded integer moved was
        violated and none could be shifted (autocorr_bern35-26: 6426 of 8279)."""
        from discopt._relax.factorable_reform import factorable_reformulate

        m = dm.Model("lift")
        x = m.continuous("x", lb=0.5, ub=3)
        y = m.continuous("y", lb=0.5, ub=3)
        z = m.integer("z", lb=0, ub=4)
        m.subject_to(x * y * z + x**2 * y >= 3)
        m.subject_to(x / (y + 1) <= 2)
        m.minimize(x + y + z)
        lift = factorable_reformulate(m)
        n_src, n_lift = 3, len(lift._variables)
        assert n_lift > n_src  # the fixture lifts something
        ev = make_evaluator(lift)
        full = np.concatenate([[1.2, 2.0, 1.0], np.zeros(n_lift - n_src)])
        out = ph.complete_dependent_columns(ev, full, np.arange(n_lift) >= n_src)
        assert out is not None
        assert out[:n_src].tolist() == [1.2, 2.0, 1.0]
        assert verify_point(lift, out).ok

    def test_an_undetermined_column_returns_none(self):
        """A column no equality row pins is not invented."""
        m = dm.Model("free")
        x = m.continuous("x", lb=0, ub=3)
        w = m.continuous("w", lb=0, ub=3)
        m.subject_to(x + w <= 4)
        m.minimize(x)
        ev = make_evaluator(m)
        assert (
            ph.complete_dependent_columns(ev, np.array([1.0, 0.0]), np.array([False, True])) is None
        )


def test_a_shifted_row_lands_inside_its_bound_not_on_it():
    """The kernel closes a row exactly at its bound; rounding then leaves it a few
    ulp outside, above ``repair_point``'s noise floor, and the post-solve repair
    rewrote the published incumbent (``ex14_1_9`` rows x1e-3: +1.8e-14). The polish
    pass lands it inside, so the shift's seed is published as found."""
    import os

    from _invariance import rescale_rows

    nl = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl", "ex14_1_9.nl")
    r = rescale_rows(dm.from_nl(nl), 1e-3).solve(
        # Undercover off: it is a later seed candidate that can win the incumbent;
        # this test isolates the shift's point.
        time_limit=20,
        heuristics={"linear_shift_repair": True, "undercover": False},
    )
    stats = r.solver_stats or {}
    assert stats["heuristics"]["incumbent_source"] == "linear_shift_repair"
    assert "certificate/incumbent_repaired" not in stats
