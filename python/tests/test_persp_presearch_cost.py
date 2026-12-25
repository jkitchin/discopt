"""Pre-search cost on the perspective (``*persp``) class: two exact shortcuts.

1. ``classify_fractional_epigraph_constraint`` applies only to a model with
   exactly two scalar variable objects. It used to list every scalar variable for
   every row it was asked about, which made classifying a model with thousands of
   them quadratic (squfl030-100persp: 3,000 calls, about 1.1 s of a 2.5 s
   classification). It now stops at the third.
2. The squared-SOC pass ran the generic detector's pre-gate, a classification of
   the whole caller's model, even when every cone row is one the structural pass
   rewrites, so the generic detector had no row it could act on (squfl040-080persp:
   3.8 s of a 5.5 s pass, 3,200 structural rows, 0 generic). ``_generic_has_a_row``
   now decides that first, exactly.

Both are cost-only: the verdict and the rewritten model are unchanged, which is
what these tests assert.
"""

from __future__ import annotations

import discopt._relax.convexity.patterns as pat
import discopt._relax.soc_rewrite as sr
import discopt.modeling as dm
import pytest
from discopt._relax import quadratic_cone as qc

# --------------------------------------------------------------------------- #
# 1. The fractional-epigraph recognizer stops at the third scalar variable.
# --------------------------------------------------------------------------- #


class _Unreadable:
    """A variable stand-in whose size must never be read."""

    @property
    def size(self):
        raise AssertionError("read a variable past the third scalar one")


def _epigraph(extra_scalars: int):
    m = dm.Model("epi")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=-10.0, ub=10.0)
    for k in range(extra_scalars):
        m.continuous(f"z{k}", lb=0.0, ub=1.0)
    # -(x+2) y + x^2 + 1 <= 0: a convex quadratic-over-affine epigraph.
    m.subject_to(-1.0 * (x + 2.0) * y + x * x + 1.0 <= 0.0)
    return m, m._constraints[-1]


def test_two_scalar_variables_still_recognized():
    m, c = _epigraph(0)
    assert pat.classify_fractional_epigraph_constraint(c, m) is True


def test_scan_stops_at_the_third_scalar_variable():
    m, c = _epigraph(1)
    assert pat.classify_fractional_epigraph_constraint(c, m) is None
    # Past the third scalar the list is never read: the scan is O(1), not O(n).
    m._variables = list(m._variables) + [_Unreadable() for _ in range(50)]
    assert pat.classify_fractional_epigraph_constraint(c, m) is None


def test_array_variables_do_not_count_as_scalars():
    m, c = _epigraph(0)
    m.continuous("w", shape=(3,), lb=0.0, ub=1.0)
    assert pat.classify_fractional_epigraph_constraint(c, m) is True


# --------------------------------------------------------------------------- #
# 2. The generic pre-gate runs only when the generic detector has a row.
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _detector_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_QUAD_CONE_DETECT", raising=False)


def _structural_only():
    """Two squared cones the structural pass rewrites, a nonconvex non-quadratic
    row, and linear rows: no row is left for the generic detector."""
    m = dm.Model("structural")
    x = m.continuous("x", shape=(3,), lb=-3, ub=3)
    t = m.continuous("t", shape=(2,), lb=0, ub=10)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= t[0] ** 2, name="c0")
    m.subject_to(x[1] ** 2 + x[2] ** 2 <= t[1] ** 2, name="c1")
    m.subject_to(dm.sin(x[0]) + x[2] <= 1.0, name="nl")
    m.subject_to(t[0] + t[1] <= 15.0, name="lin")
    m.minimize(t[0] + t[1] - x[0] - x[2])
    return m


def _generic_cone():
    """``x0**2 + x1**2 <= u v`` with ``u`` negative on the box: only the linear
    row ``u >= v`` proves the sheet, so the structural pass leaves it to the
    generic detector (as in test_2387_quadratic_cone)."""
    m = dm.Model("generic")
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)
    u = m.continuous("u", lb=-1, ub=5)
    v = m.continuous("v", lb=0, ub=5)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= u * v, name="cone")
    m.subject_to(u - v >= 0, name="link")
    m.minimize(u + v - x[0] - 2 * x[1])
    return m


def _signature(model, new, rows):
    return (
        [(r.index, r.form, r.generic, r.sign, r.dual_scale) for r in rows],
        [i for i, (a, b) in enumerate(zip(model._constraints, new._constraints)) if a is not b],
        [str(new._constraints[r.index].body) for r in rows],
    )


def _rewrite(model, *, force_pregate: bool, monkeypatch):
    seen = []
    real = sr._generic_can_make_model_convex
    monkeypatch.setattr(
        sr, "_generic_can_make_model_convex", lambda m, *a, **k: seen.append(m) or real(m, *a, **k)
    )
    if force_pregate:
        monkeypatch.setattr(sr, "_generic_has_a_row", lambda *a, **k: True)
    new, rows = sr.rewrite_squared_soc_rows(model, generic=True)
    monkeypatch.undo()
    monkeypatch.delenv("DISCOPT_QUAD_CONE_DETECT", raising=False)
    return _signature(model, new, rows), bool(seen)


def test_structural_only_model_skips_the_pregate_with_the_same_rewrite(monkeypatch):
    assert sr._generic_has_a_row(_structural_only(), qc) is False
    new_sig, new_ran = _rewrite(_structural_only(), force_pregate=False, monkeypatch=monkeypatch)
    old_sig, old_ran = _rewrite(_structural_only(), force_pregate=True, monkeypatch=monkeypatch)
    assert old_ran and not new_ran  # the probe fired, and the shortcut skipped it
    assert [r[1] for r in new_sig[0]] == ["squared", "squared"]
    assert new_sig == old_sig


def test_a_generic_row_still_runs_the_pregate(monkeypatch):
    assert sr._generic_has_a_row(_generic_cone(), qc) is True
    sig, ran = _rewrite(_generic_cone(), force_pregate=False, monkeypatch=monkeypatch)
    assert ran
    assert [(form, generic) for _, form, generic, _, _ in sig[0]] == [("squared", True)]


def test_an_exhausted_scan_answers_true(monkeypatch):
    monkeypatch.setattr(sr, "_SOC_SCAN_WORK_BUDGET", 1)
    assert sr._generic_has_a_row(_structural_only(), qc) is True


def test_a_spent_deadline_stops_the_candidate_tests(monkeypatch):
    # The pre-gate polls the solve deadline before each candidate test (#2462: a
    # test can cost about 1 s); the pre-check must too, and answer as it does.
    m = _generic_cone()
    m._solve_deadline = 0.0  # long past on the perf_counter clock
    calls = []
    monkeypatch.setattr(qc, "cone_candidate", lambda *a, **k: calls.append(a) or None)
    assert sr._generic_has_a_row(m, qc) is False
    assert calls == []
