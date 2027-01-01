"""Tests for Irreducible Infeasible Subsystem (IIS) computation.

An IIS must be (a) infeasible on its own and (b) irreducible — removing any one
member restores feasibility. These tests pin both properties plus the API
contract (raises on feasible models, finds bound- and integer-driven conflicts).
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt.infeasibility import IISResult, _is_a_solution, compute_iis


def _names(iis: IISResult) -> set[str]:
    return {c.name for c in iis.constraints}


def _is_infeasible(build) -> bool:
    return build().solve(time_limit=30).status == "infeasible"


# ───────────────────────── constraint conflicts ─────────────────────────


def test_isolates_two_constraint_conflict_from_red_herrings():
    m = dm.Model("c")
    x = m.continuous("x", lb=-10, ub=10)
    y = m.continuous("y", lb=-10, ub=10)
    m.subject_to(x >= 5, name="x_big")
    m.subject_to(x <= 2, name="x_small")
    m.subject_to(y <= 3, name="rh1")
    m.subject_to(x + y <= 8, name="rh2")
    m.minimize(x + y)

    iis = m.compute_iis()
    assert _names(iis) == {"x_big", "x_small"}
    assert iis.proven_irreducible


def test_iis_is_infeasible_and_irreducible():
    """Property test: the IIS is infeasible, and dropping any member feasibilizes."""
    m = dm.Model("c")
    x = m.continuous("x", lb=-10, ub=10)
    m.subject_to(x >= 5, name="a")
    m.subject_to(x <= 2, name="b")
    m.subject_to(x <= 9, name="loose")  # redundant red herring
    m.minimize(x)

    iis = compute_iis(m, include_bounds=False)
    members = list(iis.constraints)
    assert len(members) >= 2

    # (a) The IIS alone is infeasible.
    def _with(cons):
        mm = dm.Model("sub")
        xx = mm.continuous("x", lb=-10, ub=10)
        mm.minimize(xx)
        # rebuild the member constraints against the fresh variable
        mapping = {"a": xx >= 5, "b": xx <= 2, "loose": xx <= 9}
        for c in cons:
            mm.subject_to(mapping[c.name])
        return mm

    assert _is_infeasible(lambda: _with(members))
    # (b) Dropping any single member restores feasibility.
    for drop in members:
        rest = [c for c in members if c is not drop]
        assert not _is_infeasible(lambda: _with(rest)), f"dropping {drop.name} stayed infeasible"


# ───────────────────────── bound-driven conflicts ─────────────────────────


def test_finds_bound_vs_constraint_conflict():
    m = dm.Model("b")
    x = m.continuous("x", lb=5, ub=10)  # lower bound 5 is the culprit
    z = m.continuous("z", lb=-1, ub=1)
    m.subject_to(x <= 2, name="cap")
    m.subject_to(z >= -0.5, name="unrelated")
    m.minimize(x)

    iis = m.compute_iis()
    assert _names(iis) == {"cap"}
    assert [(v.name, side) for v, side in iis.variable_bounds] == [("x", "lower")]


def test_include_bounds_false_skips_bound_members():
    m = dm.Model("b")
    x = m.continuous("x", lb=5, ub=10)
    m.subject_to(x <= 2, name="cap")
    m.minimize(x)

    # Without bounds, the single constraint cannot explain the infeasibility, so
    # the (constraint-only) reduction keeps the constraint but is not minimal.
    iis = compute_iis(m, include_bounds=False)
    assert iis.variable_bounds == []
    assert _names(iis) == {"cap"}


# ───────────────────────── integer-driven conflict ─────────────────────────


def test_integer_domain_conflict():
    # 3 < y < 4 with y integer is infeasible; the two constraints form the IIS.
    m = dm.Model("i")
    y = m.integer("y", lb=0, ub=10)
    m.subject_to(y >= 3.2, name="lo")
    m.subject_to(y <= 3.8, name="hi")
    m.minimize(y)
    assert m.solve(time_limit=30).status == "infeasible"

    iis = m.compute_iis(include_bounds=False)
    assert _names(iis) == {"lo", "hi"}


# ───────────────────── points of a trial solve (#3046) ─────────────────────


def _blend() -> dm.Model:
    """Quality allows half as much crude as light oil: 37.5 of both, where 50 are needed."""
    m = dm.Model("blend")
    crude = m.continuous("crude", lb=0, ub=40)
    light = m.continuous("light", lb=0, ub=25)
    sulfur = m.continuous("sulfur", lb=0, ub=3)
    m.subject_to(crude + light >= 50, name="demand")
    m.subject_to((crude + light) * sulfur == 2.8 * crude + 0.4 * light, name="balance")
    m.subject_to(sulfur <= 1.2, name="quality")
    m.subject_to(crude + 2 * light <= 90, name="storage")
    m.minimize(30 * crude + 55 * light)
    return m


@pytest.mark.requires_rust_solver
def test_a_bound_that_is_not_needed_is_not_in_a_minimal_set():
    """``crude <= 40`` was called essential: without it a point of size 1e17 was accepted, or the
    search for one took the whole limit."""
    iis = _blend().compute_iis(total_time_limit=20)
    assert _names(iis) == {"demand", "balance", "quality"}
    assert [(v.name, side) for v, side in iis.variable_bounds] == [("light", "upper")]
    assert iis.proven_irreducible and iis.complete


@pytest.mark.parametrize(
    ("crude", "light", "sulfur", "holds"),
    [
        (20.0, 40.0, 1.2, True),
        (20.0, 40.0, 1.3, False),
        # The sum is 0 and not 50, which a row of terms of this size does not notice.
        (3.545742881005725e17, -3.545742881005725e17, -3.54606961973512e17, False),
        # It holds to the last digit, and with other digits it would as well.
        (-4e17, 4e17, 1.0, False),
        (float("nan"), 40.0, 1.2, False),
    ],
)
def test_a_point_shows_a_solution_only_by_what_the_rows_ask_for(crude, light, sulfur, holds):
    m = _blend()
    m._constraints = [c for c in m._constraints if c.name != "storage"]
    assert _is_a_solution(m, {"crude": crude, "light": light, "sulfur": sulfur}) is holds


def test_a_point_without_a_variable_shows_nothing():
    assert not _is_a_solution(_blend(), None)
    assert not _is_a_solution(_blend(), {"crude": 20.0, "light": 40.0})


# ───────────────────────── API contract ─────────────────────────


def test_raises_on_feasible_model():
    m = dm.Model("f")
    a = m.continuous("a", lb=0, ub=5)
    m.subject_to(a <= 3)
    m.minimize(a)
    with pytest.raises(ValueError, match="feasible"):
        m.compute_iis()


def test_result_len_and_bool_and_summary():
    m = dm.Model("c")
    x = m.continuous("x", lb=-10, ub=10)
    m.subject_to(x >= 5, name="a")
    m.subject_to(x <= 2, name="b")
    m.minimize(x)
    iis = m.compute_iis(include_bounds=False)
    assert len(iis) == 2
    assert bool(iis) is True
    text = iis.summary()
    assert "Irreducible Infeasible Subsystem" in text
    assert "a" in text and "b" in text
