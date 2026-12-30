"""#2600: a classification that runs out of budget must not demote a global solve
to a single local NLP.

Two defects, both on the default path of a pure-continuous model:

* The pure-continuous dispatch sent a convexity-*unknown* model (classifier timed
  out or failed) to ``local-nlp: single ... local NLP solve``: no relaxation, no
  dual bound, most of ``time_limit`` unused. ``_classify_model_convexity``
  documents the opposite (unknown "routes to the sound spatial Branch and Bound"),
  and a model the classifier *refutes* already gets the spatial B&B. So a smaller
  ``time_limit`` returned *less* than a larger one: QPLIB_1507 (30 vars, 33
  quadratic rows, nonconvex) got no bound at T=20 and bound -11.33 at T=40.
* The classifier reported "unknown" even when it had already found an unproven
  part before the deadline. ``is_convex`` is the conjunction over the objective
  and every row, so that verdict (``False``) was settled; QPLIB_1507's row 3 is
  unproven, and the timeout came after row 21.

Now the classifier returns the settled verdict (rows not walked reported "not
proven", the conservative mask entry), and an unknown verdict takes the spatial
B&B. ``skip_convex_check=True`` keeps its deliberate local route
(``test_issue1753_local_nlp_route.py``).
"""

from __future__ import annotations

import time

import discopt._relax.convexity as cvx
import discopt._relax.convexity.rules as rules
import discopt.modeling as dm
import pytest
from discopt._relax.convexity.rules import (
    ConvexityBudgetExceeded,
    classify_model,
    classify_model_parts,
)

pytestmark = pytest.mark.smoke

_PAST = -1.0  # added to perf_counter(): a deadline that has already passed


def _nonconvex_objective_model(n_rows: int = 4) -> dm.Model:
    """Concave objective under min (unproven), then convex linear rows."""
    m = dm.Model("noncvx_obj")
    x = m.continuous("x", shape=(n_rows + 1,), lb=0, ub=1)
    m.minimize(-dm.sum([x[i] * x[i] for i in range(n_rows + 1)]))
    for i in range(n_rows):
        m.subject_to(x[i] + x[i + 1] <= 1.5, name=f"c{i}")
    return m


def _rows_model(first_row_bilinear: bool) -> dm.Model:
    """Convex objective; row 0 bilinear (unproven) or linear (proven), then convex rows.

    The later rows are curved, so their verdict needs the walk: with only affine rows
    the model is a QP, settled once its objective is (#2893, below)."""
    m = dm.Model("rows")
    x = m.continuous("x", shape=(4,), lb=0, ub=1)
    m.minimize(dm.sum([x[i] * x[i] for i in range(4)]))
    if first_row_bilinear:
        m.subject_to(x[0] * x[1] <= 0.5, name="bilinear")
    else:
        m.subject_to(x[0] + x[1] <= 1.5, name="linear0")
    m.subject_to(dm.exp(x[1]) + x[2] <= 3.0, name="c1")
    m.subject_to(dm.exp(x[2]) + x[3] <= 3.0, name="c2")
    return m


class TestClassifierSettlesOnDeadline:
    def test_unproven_objective_then_deadline_returns_not_convex(self):
        m = _nonconvex_objective_model(4)
        is_convex, mask = classify_model(
            m, use_certificate=True, deadline=time.perf_counter() + _PAST
        )
        assert is_convex is False
        assert mask == [False] * 4  # rows never walked: "not proven"

    def test_all_proven_then_deadline_still_raises(self):
        """Nothing settled yet: the verdict really is unknown."""
        m = _rows_model(first_row_bilinear=False)
        with pytest.raises(ConvexityBudgetExceeded):
            classify_model(m, use_certificate=True, deadline=time.perf_counter() + _PAST)

    def test_a_proven_objective_settles_a_model_with_affine_rows(self, monkeypatch):
        """#2893 (watercontamination0202r): every row of a QP is affine, so a deadline
        met while walking them must not throw the proved objective away."""
        from discopt._relax.convexity import rules

        m = dm.Model("qp")
        x = m.continuous("x", shape=(4,), lb=0, ub=1)
        m.minimize(dm.sum([x[i] * x[i] for i in range(4)]))
        for i in range(3):
            m.subject_to(x[i] + x[i + 1] <= 1.5)
        deadline = time.perf_counter() + 1.0
        real = rules._objective_is_convex

        def slow(*args, **kwargs):
            verdict = real(*args, **kwargs)
            time.sleep(max(0.0, deadline - time.perf_counter()) + 0.01)
            return verdict

        monkeypatch.setattr(rules, "_objective_is_convex", slow)
        assert classify_model(m, use_certificate=True, deadline=deadline) == (True, [True] * 3)

    def test_parts_report_does_not_settle_by_default(self):
        """``Model.convexity()`` reads per-row verdicts; it must not name rows it
        never walked, so ``classify_model_parts`` keeps raising."""
        m = _nonconvex_objective_model(4)
        with pytest.raises(ConvexityBudgetExceeded):
            classify_model_parts(m, use_certificate=True, deadline=time.perf_counter() + _PAST)

    @pytest.mark.parametrize("first_row_bilinear", [True, False])
    def test_mid_row_abort(self, monkeypatch, first_row_bilinear):
        """The in-walk abort (``_tick_deadline``) inside row 1: settled only when an
        earlier part (row 0, bilinear) is unproven."""
        real = rules.classify_constraint
        calls = {"n": 0}

        def aborting(c, model, cache, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ConvexityBudgetExceeded("simulated mid-row abort")
            return real(c, model, cache, **kw)

        monkeypatch.setattr(rules, "classify_constraint", aborting)
        m = _rows_model(first_row_bilinear)
        deadline = time.perf_counter() + 3600.0
        if first_row_bilinear:
            is_convex, mask = classify_model(m, use_certificate=True, deadline=deadline)
            assert calls["n"] == 2
            assert is_convex is False
            assert mask == [False, False, False]
        else:
            with pytest.raises(ConvexityBudgetExceeded):
                classify_model(m, use_certificate=True, deadline=deadline)
            assert calls["n"] == 2

    def test_no_deadline_unchanged(self):
        m = _rows_model(first_row_bilinear=True)
        is_convex, mask = classify_model(m, use_certificate=True)
        assert is_convex is False
        assert mask == [False, True, True]


def _force_unknown(monkeypatch):
    """Make every dispatch classification time out before settling anything."""
    calls = {"n": 0}

    def timed_out(model, **kw):
        calls["n"] += 1
        raise ConvexityBudgetExceeded("simulated: budget spent before any verdict")

    monkeypatch.setattr(cvx, "classify_model", timed_out)
    return calls


def _double_well() -> dm.Model:
    """Nonconvex, pure continuous: min x^4 - 3x^2 + x + y^2 on [-2, 2]^2.

    Global minimum at x ~ -1.3008 (f ~ -3.5139); a local minimum at x ~ 1.1309
    (f ~ -1.0702) is what a local NLP started from the right finds."""
    m = dm.Model("double_well")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    m.minimize(x**4 - 3 * x**2 + x + y**2)
    return m


_DOUBLE_WELL_OPT = -3.513905038934


@pytest.mark.usefixtures("python_routes")
def test_unknown_convexity_routes_to_spatial_bb(monkeypatch):
    calls = _force_unknown(monkeypatch)
    r = _double_well().solve(time_limit=30)
    assert calls["n"] >= 1, "the forced timeout never fired"
    assert not (r.algorithm_route or "").startswith("local-nlp"), r.algorithm_route
    assert r.bound is not None, f"no dual bound on route {r.algorithm_route!r}"
    assert r.bound <= _DOUBLE_WELL_OPT + 1e-6
    assert r.objective == pytest.approx(_DOUBLE_WELL_OPT, abs=1e-4)
    assert r.status == "optimal" and r.gap_certified


@pytest.mark.usefixtures("python_routes")
def test_unknown_convexity_on_convex_model_still_sound(monkeypatch):
    """A convex model whose classification timed out: the spatial B&B, not the
    convex fast path, but the answer and its certificate are unchanged."""
    calls = _force_unknown(monkeypatch)
    # Not a QP (``exp``): a convex QP leaves through the QP dispatch, which never
    # reaches the branch under test.
    m = dm.Model("cvx")
    x = m.continuous("x", shape=(3,), lb=-2, ub=2)
    m.minimize(dm.exp(x[0] - 1) - x[0] + (x[1] + 0.5) ** 2 + x[2] ** 2)
    m.subject_to(x[0] + x[1] + x[2] >= 1.0)
    r = m.solve(time_limit=30)
    assert calls["n"] >= 1
    assert not (r.algorithm_route or "").startswith("local-nlp"), r.algorithm_route
    opt = 0.065021266895  # SLSQP at tol 1e-14: x = (1.23504, -0.36752, 0.13248)
    assert r.bound is not None and r.bound <= opt + 1e-6
    assert r.objective == pytest.approx(opt, abs=1e-5)


def test_skip_convex_check_keeps_local_route():
    r = _double_well().solve(skip_convex_check=True, time_limit=30)
    assert (r.algorithm_route or "").startswith("local-nlp:")
    assert "skip_convex_check=True" in r.algorithm_route
    assert r.bound is None and not r.gap_certified
