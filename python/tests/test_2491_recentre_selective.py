"""Selective recentring (#2491): an affine subtree with no moved variable keeps
its structure in the twin; one with a moved variable is still folded (#1542)."""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt.modeling._recentre import recentre
from discopt.modeling.core import BinaryOp, SumOverExpression


def _model():
    m = dm.Model("sel2491")
    y = m.continuous("y", lb=1e6, ub=1e6 + 3)  # moved
    a = m.continuous("a", lb=0, ub=5)
    b = m.continuous("b", lb=0, ub=5)
    m.subject_to(a - 2 * b <= 1)  # no moved variable
    m.subject_to((y - 1e6) + a <= 4)  # holds the moved variable
    m.minimize((y - 1e6 - 0.3) ** 2 + a * b)
    return m


def _bodies(rc):
    return [c.body for c in rc.model._constraints]


def _has_scaled_product(e) -> bool:
    # The fold writes ``-1 * x`` / ``2 * x`` products inside a SumOverExpression.
    return isinstance(e, SumOverExpression)


def test_unmoved_row_keeps_its_structure(monkeypatch):
    monkeypatch.setenv("DISCOPT_RECENTRE_SELECTIVE", "1")
    m = _model()
    rc = recentre(m)
    assert rc is not None and set(rc.shifts) == {"y"}
    unmoved, moved = _bodies(rc)
    # Kept: the user's ``a - 2*b`` (a BinaryOp "-"), not a folded sum.
    assert isinstance(unmoved, BinaryOp) and unmoved.op == "-", type(unmoved)
    assert repr(unmoved) == repr(m._constraints[0].body)
    # The moved row is still folded: ``(z + 1e6) - 1e6`` is gone.
    assert _has_scaled_product(moved)
    assert "1000000" not in repr(moved)


def test_default_is_off(monkeypatch):
    """v0.16.0: default OFF after it broke #1153's monotonicity gate on heatexch_gen2."""
    from discopt.modeling._recentre import selective_enabled

    monkeypatch.delenv("DISCOPT_RECENTRE_SELECTIVE", raising=False)
    assert not selective_enabled()
    rc = recentre(_model())
    unmoved, _ = _bodies(rc)
    assert not (isinstance(unmoved, BinaryOp) and unmoved.op == "-")


def test_off_folds_every_row(monkeypatch):
    monkeypatch.setenv("DISCOPT_RECENTRE_SELECTIVE", "0")
    rc = recentre(_model())
    unmoved, _ = _bodies(rc)
    assert not (isinstance(unmoved, BinaryOp) and unmoved.op == "-")


@pytest.mark.parametrize("flag", ["0", "1"])
def test_both_forms_solve_to_the_same_optimum(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_RECENTRE", "1")
    monkeypatch.setenv("DISCOPT_RECENTRE_SELECTIVE", flag)
    r = _model().solve(time_limit=30)
    assert r.status == "optimal"
    assert (r.solver_stats or {}).get("recentre/variables_moved") == 1
    # min (y-1e6-0.3)^2 + a*b, a,b >= 0: the optimum is 0 at y = 1e6 + 0.3.
    assert abs(r.objective) <= 1e-6
