"""The connected-components route (``DISCOPT_COMPONENTS``), SCIP's ``components``
presolver ported: ``discopt/modeling/_components.py``.

The fixture models split only because of the two rules the port adds over a plain
variable-constraint graph: a product annihilated by a variable fixed at zero, and a
row redundant over the box. Without the route (or with either rule wrong) they are
one block.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling import _components as C
from discopt.validation.feasibility import verify_point

N = 12  # per block: above ``_components._TINY``, so neither block is folded


def _two_blocks(sense: str = "min") -> dm.Model:
    """Two nonconvex blocks {x, b1} and {y, b0}, joined only by ``x0*z`` with ``z``
    fixed at 0 and by a row that holds everywhere in the box."""
    m = dm.Model("two_blocks")
    x = m.continuous("x", shape=(N,), lb=-2.0, ub=2.0)
    y = m.continuous("y", shape=(N,), lb=-2.0, ub=2.0)
    b = m.binary("b", shape=(2,))
    z = m.continuous("z", lb=0.0, ub=0.0)
    for i in range(N - 1):
        m.subject_to(x[i] - x[i + 1] <= 0.5)
        m.subject_to(y[i] - y[i + 1] >= -0.5)
    m.subject_to(x[0] * x[1] + x[0] * z >= -1.0)
    m.subject_to(y[0] * y[1] <= 1.5 + b[0])
    m.subject_to(x[0] + x[1] - b[1] <= 3.0)
    # Redundant over the box (|x0 + y0| <= 4 < 10) and the only other link.
    m.subject_to(x[0] + y[0] <= 10.0)
    obj = (x[0] - 0.5) ** 2 - x[0] * x[1] + y[0] * y[1] - 0.3 * y[1] + b[0] - 0.1 * b[1]
    for i in range(2, N):
        obj = obj + (x[i] - 0.1 * i) ** 2 + (y[i] + 0.1 * i) ** 2
    if sense == "min":
        m.minimize(obj)
    else:
        m.maximize(-obj)
    return m


def _flat(m, x):
    return np.concatenate([np.ravel(np.asarray(x[v.name], float)) for v in m._variables])


def test_split_uses_annihilation_and_redundancy():
    m = _two_blocks()
    split = C.find_split(C.presolved_copy(m, 5.0))
    assert split is not None
    assert len(split.groups) == 2
    assert split.n_redundant >= 1
    # flat layout: x (0..N-1), y (N..2N-1), b0, b1, z; z is fixed and in no group.
    groups = sorted(sorted(g.variables) for g in split.groups)
    assert groups == [list(range(N)) + [2 * N + 1], list(range(N, 2 * N)) + [2 * N]]


def test_tiny_blocks_stay_in_the_main_group():
    """A side block of at most ``_TINY`` variables is not worth a nested solve."""
    m = dm.Model("tiny")
    x = m.continuous("x", shape=(N,), lb=-2.0, ub=2.0)
    y = m.continuous("y", shape=(2,), lb=-2.0, ub=2.0)
    for i in range(N - 1):
        m.subject_to(x[i] * x[i + 1] >= -1.0)
    m.subject_to(y[0] * y[1] >= -1.0)
    m.minimize(dm.sum(x) + y[0] + y[1])
    assert C.find_split(C.presolved_copy(m, 5.0)) is None


def test_partial_factor_is_not_annihilated():
    """``0 * log(x)`` is undefined where ``log`` is: the link must stay."""
    m = dm.Model("partial")
    x = m.continuous("x", lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=0.5, ub=2.0)
    z = m.continuous("z", lb=0.0, ub=0.0)
    w = m.continuous("w", lb=0.0, ub=3.0)
    m.subject_to(z * dm.log(x) + y * w >= 1.0)
    m.subject_to(x * x <= 1.0 + w)
    m.minimize(x + y + w)
    assert C.find_split(C.presolved_copy(m, 5.0)) is None


@pytest.mark.parametrize("sense", ["min", "max"])
def test_route_matches_whole_solve(monkeypatch, sense):
    monkeypatch.setenv(C.FLAG, "0")
    whole = _two_blocks(sense).solve(time_limit=60)
    monkeypatch.setenv(C.FLAG, "1")
    m = _two_blocks(sense)
    r = m.solve(time_limit=60)
    assert r.solver_stats is not None and r.solver_stats.get("components/groups") == 2.0
    assert whole.status == "optimal" and r.status == "optimal"
    assert r.gap_certified
    assert r.objective == pytest.approx(whole.objective, abs=1e-5, rel=1e-5)
    # The summed bound is a bound: on the right side of the known optimum.
    if sense == "min":
        assert r.bound <= whole.objective + 1e-6
    else:
        assert r.bound >= whole.objective - 1e-6
    check = verify_point(m, _flat(m, r.x), with_objective=True)
    assert check.ok, check.reason
    assert check.objective == pytest.approx(r.objective, abs=1e-6)


def test_infeasible_block_makes_the_model_infeasible(monkeypatch):
    m = _two_blocks()
    y = m._variables[1]
    # With ``y0*y1 <= 1.5 + b0 <= 2.5`` the block {y0, y1, b0} has no point; the
    # product spans 0 over the box, so interval propagation does not see it.
    m.subject_to(y[0] * y[1] >= 3.9)
    monkeypatch.setenv(C.FLAG, "0")
    whole = m.clone().solve(time_limit=60)
    monkeypatch.setenv(C.FLAG, "1")
    r = m.solve(time_limit=60)
    assert whole.status == "infeasible"
    assert r.status == "infeasible"
    assert r.x is None
    assert r.solver_stats is not None and r.solver_stats.get("components/groups") == 2.0


def test_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv(C.FLAG, raising=False)
    assert C.components_enabled()
    monkeypatch.setenv(C.FLAG, "0")
    r = _two_blocks().solve(time_limit=60)
    assert "components/groups" not in (r.solver_stats or {})


def test_pure_milp_is_left_to_highs(monkeypatch):
    """Two independent linear blocks: the route declines, HiGHS decomposes."""
    monkeypatch.setenv(C.FLAG, "1")
    m = dm.Model("milp")
    x = m.integer("x", shape=(N,), lb=0, ub=5)
    y = m.integer("y", shape=(N,), lb=0, ub=5)
    m.subject_to(dm.sum(x) >= 7)
    m.subject_to(dm.sum(y) >= 9)
    m.minimize(dm.sum(x) + 2 * dm.sum(y))
    r = m.solve(time_limit=60)
    assert "components/groups" not in (r.solver_stats or {})
    assert r.status == "optimal" and r.objective == pytest.approx(25.0)


def test_side_group_that_does_not_close_folds_back(monkeypatch):
    """SCIP's rule: a side component that is not solved returns to the main problem."""
    monkeypatch.setenv(C.FLAG, "0")
    whole = _two_blocks().solve(time_limit=60)
    monkeypatch.setenv(C.FLAG, "1")
    monkeypatch.setattr(C, "_SIDE_POOL", 0.0)  # the side group gets no time
    r = _two_blocks().solve(time_limit=60)
    assert r.solver_stats is not None
    assert r.solver_stats.get("components/side_groups_folded_back") == 1.0
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(whole.objective, abs=1e-5, rel=1e-5)


def test_declines_when_presolve_proves_infeasibility(monkeypatch):
    """An empty presolved box is not a split: the whole-model solve reports it."""
    monkeypatch.setenv(C.FLAG, "1")
    m = dm.Model("infeasible_box")
    x = m.continuous("x", shape=(N,), lb=0.0, ub=1.0)
    b = m.binary("b")
    m.subject_to(x[0] + x[1] >= 3.0 + b)
    m.minimize(x[0] * x[1] + b)
    with pytest.raises(C._Unsupported, match="infeasible"):
        C.presolved_copy(m, 5.0)
    r = m.solve(time_limit=60)
    assert r.status == "infeasible"
    assert "components/groups" not in (r.solver_stats or {})
