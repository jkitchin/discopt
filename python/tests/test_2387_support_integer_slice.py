"""#2387: the OA support-point probe runs only on rows whose integer column is linear.

The support rows (``DISCOPT_OA_SUPPORT_CUTS``, #2013) pay for themselves through
the master's propagation of a fixed integer column: the probe's slice of a big-M
row ``g(x) + M y <= M + 1`` is ``y = 1``. A perspective row holds its binary inside
the nonlinear part, so it has no such slice and its tangents only restate the box.
On squfl*persp every row is of that kind, and the probe's rows cost the route its
certificate on squfl030-100persp. ``DISCOPT_OA_SUPPORT_INTEGER_SLICE`` probes only
the rows that have the slice.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

pytest.importorskip("highspy", reason="the HiGHS master is a core dependency")

from discopt._work_budget import WorkBudget  # noqa: E402
from discopt.solvers.oa import (  # noqa: E402
    _OA_SUPPORT_MAX_EVALUATIONS,
    _SUPPORT_EVAL,
    _decompose_model,
    _oa_support_integer_slice_enabled,
    _support_points_for_rows,
    _SupportPointReport,
    solve_lp_nlp_bb,
)


def _models():
    """A big-M ball row (binary ``y`` linear: it has the ``y = 1`` slice) and a row
    whose binary ``z`` is only inside the nonlinear part (no slice)."""
    m = dm.Model("slice_mix")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=10.0)
    y = m.binary("y")
    w = m.continuous("w", lb=-5.0, ub=5.0)
    z = m.binary("z")
    # big-M row: binary y enters linearly -> has the y = 1 slice
    m.subject_to((x[0] - 3.0) ** 2 + (x[1] - 3.0) ** 2 + 50.0 * y <= 51.0)
    m.subject_to(y >= 1)
    # binary z only inside the nonlinear part: no integer linear column
    m.subject_to(w**2 + (w - z) ** 2 <= 2.0)
    m.minimize(x[0] + x[1] - w + z)
    return m


def _probe(model, mask):
    decomp = _decompose_model(model)
    report = _SupportPointReport()
    points = _support_points_for_rows(
        decomp.evaluator,
        decomp.lb,
        decomp.ub,
        decomp.constraint_senses,
        decomp.oa_cut_mask,
        np.full(decomp.n_vars, 0.5),
        work=WorkBudget({_SUPPORT_EVAL: _OA_SUPPORT_MAX_EVALUATIONS}),
        report=report,
        integer_slice_mask=(
            np.isin(np.arange(decomp.n_vars), decomp.int_indices) if mask else None
        ),
    )
    return decomp, report, points


def test_flag_default_reads_on_with_an_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_OA_SUPPORT_INTEGER_SLICE", raising=False)
    assert _oa_support_integer_slice_enabled() is True
    monkeypatch.setenv("DISCOPT_OA_SUPPORT_INTEGER_SLICE", "0")
    assert _oa_support_integer_slice_enabled() is False


def test_mask_skips_exactly_the_rows_without_an_integer_linear_column():
    model = _models()
    _, rep_all, pts_all = _probe(model, mask=False)
    decomp, rep, pts = _probe(model, mask=True)
    assert rep_all.rows_probed == 2 and rep_all.rows_skipped_no_integer_slice == 0
    assert rep.rows_probed == 1 and rep.rows_skipped_no_integer_slice == 1
    rows_all = {k for k, _ in pts_all}
    rows = {k for k, _ in pts}
    assert len(rows_all) == 2 and len(rows) == 1 and rows < rows_all
    # the kept row is the big-M one: its probe point sits on the y = 1 slice
    y_col = decomp.int_indices[0]
    for _, z in pts:
        assert z[y_col] == 1.0
    # and the points kept are exactly the unmasked probe's points for that row
    kept = [z for k, z in pts_all if k in rows]
    assert len(kept) == len(pts)
    for a, (_, b) in zip(kept, pts, strict=True):
        np.testing.assert_array_equal(a, b)


def _continuous_curve_model():
    """m6's row shape: a continuous hyperbola ``c / a <= b`` with no integer column.
    Its support tangents outer-approximate a curve the master has no other row for,
    so the rule must leave it probed (skipping m6's 12 such rows: 2232 -> 6090 nodes)."""
    m = dm.Model("curve")
    a = m.continuous("a", lb=1.0, ub=20.0)
    b = m.continuous("b", lb=1.0, ub=20.0)
    y = m.binary("y")
    m.subject_to(14.0 / a <= b)
    m.subject_to(a + b <= 30.0 - 5.0 * y)
    m.minimize(a + b - y)
    return m


def test_a_row_without_an_integer_column_is_still_probed():
    _, rep_all, pts_all = _probe(_continuous_curve_model(), mask=False)
    _, rep, pts = _probe(_continuous_curve_model(), mask=True)
    assert rep_all.rows_probed == 1
    assert rep.rows_probed == 1 and rep.rows_skipped_no_integer_slice == 0
    assert len(pts) == len(pts_all) > 0


@pytest.mark.parametrize("flag", ["0", "1"])
def test_solve_is_unchanged_and_reports_the_skip(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_OA_SUPPORT_INTEGER_SLICE", flag)
    r = solve_lp_nlp_bb(_models(), time_limit=60.0, milp_solver="highs")
    assert r.status == "optimal"
    ref = 2 * (3.0 - 1.0 / np.sqrt(2.0))
    # w - z term: w^2 + (w - z)^2 <= 2, maximise w - z: z = 0 gives w = 1, z = 1
    # gives w <= (1 + sqrt(3))/2 ~ 1.366 -> w - z = 0.366; so z = 0, w = 1.
    assert r.objective == pytest.approx(ref - 1.0, abs=1e-4)
    rep = r.mip_nlp_trace["summary"]["support_cuts"]
    assert rep["rows_skipped_no_integer_slice"] == (1 if flag == "1" else 0)
    assert rep["rows_probed"] == (1 if flag == "1" else 2)
