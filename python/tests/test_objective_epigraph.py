"""Tests for the objective-defining-equality relaxation.

The transform (``discopt._relax.objective_epigraph``) rewrites the SUSPECT
"objective constraint" pattern ``min z  s.t.  z = g(x)`` into the binding
inequality ``z >= g(x)``. The rewrite is exact at the optimum and unlocks
the convex solve path when ``g`` is convex. The objective may use several such
columns (#2921).

These tests pin both directions of the soundness gate: the transform fires
only on the proven pattern, abstains conservatively otherwise, never
mutates the caller's model, and never changes the optimum.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.convexity import classify_model
from discopt._relax.objective_epigraph import (
    _affine_split,
    relax_objective_defining_equality,
)


def _min_sumsq_model(z_lb=-1e20, z_ub=1e20):
    """``min z  s.t.  z = x^2 + y^2`` — convex defining equality."""
    m = dm.Model("sumsq")
    x = m.continuous("x", lb=-5, ub=5)
    y = m.continuous("y", lb=-5, ub=5)
    z = m.continuous("z", lb=z_lb, ub=z_ub)
    m.subject_to(z == x * x + y * y)
    m.minimize(z)
    return m


class TestFires:
    def test_relaxes_convex_defining_equality(self):
        m = _min_sumsq_model()
        assert classify_model(m, use_certificate=True)[0] is False
        m2, changed = relax_objective_defining_equality(m)
        assert changed is True
        # original is untouched; the copy carries the relaxed inequality.
        assert m._constraints[0].sense == "=="
        assert m2._constraints[0].sense == ">="
        assert classify_model(m2, use_certificate=True)[0] is True

    def test_exact_optimum_preserved(self):
        m = _min_sumsq_model()
        m2, changed = relax_objective_defining_equality(m)
        assert changed
        r = m2.solve(time_limit=30)
        assert r.status == "optimal"
        assert getattr(r, "gap_certified", False) is True
        # true minimum of x^2 + y^2 is 0 at x=y=0.
        assert r.objective == pytest.approx(0.0, abs=1e-5)

    def test_maximize_concave_defining_equality(self):
        # max z s.t. z = -(x^2) -> concave body -> relax to <=, convex.
        m = dm.Model("maxconcave")
        x = m.continuous("x", lb=-3, ub=3)
        z = m.continuous("z", lb=-1e20, ub=1e20)
        m.subject_to(z == -(x * x))
        m.maximize(z)
        m2, changed = relax_objective_defining_equality(m)
        assert changed is True
        assert m2._constraints[0].sense == "<="
        assert classify_model(m2, use_certificate=True)[0] is True


def _two_columns(link=None):
    """``min p - q + s`` with ``p = |x|^2``, ``q = -(y^2)`` and ``s = 2 x0``, optimum -1/2.

    ``p`` is pushed down and ``q`` up; ``s`` has an affine row, which stays."""
    m = dm.Model("two")
    x = m.continuous("x", lb=-1.0, ub=1.0, shape=(2,))
    y = m.continuous("y", lb=0.5, ub=1.0)
    p, q, s = (m.continuous(k, lb=-1e20, ub=1e20) for k in "pqs")
    m.subject_to(p == 2 * x[0] ** 2 + x[1] ** 2)
    m.subject_to(-3 * q == 3 * y**2)
    m.subject_to(s == 2 * x[0])
    m.minimize(p - 0.5 * q * 2 + s)
    return m, (x, y, p, q, s)


class TestSeveralColumns:
    def test_each_equality_gets_the_side_the_objective_pushes_against(self):
        m, _ = _two_columns()
        assert classify_model(m, use_certificate=True)[0] is False
        m2, changed = relax_objective_defining_equality(m)
        assert changed is True
        # Only the curved rows change; -3 q - 3 y^2 >= 0 bounds q from above.
        assert [c.sense for c in m._constraints] == ["==", "==", "=="]
        senses = [c.sense for c in m2._constraints]
        assert senses[0] == ">=" and senses[1] == ">=" and senses[2] == "=="
        assert classify_model(m2, use_certificate=True)[0] is True
        assert m.convexity().is_convex is True

    @pytest.mark.parametrize("maximize", [False, True])
    def test_solved_as_a_convex_model(self, maximize):
        m, (_x, _y, p, q, s) = _two_columns()
        if maximize:
            m.maximize(-p + q - s)
        r = m.solve(time_limit=30)
        assert r.status == "optimal" and r.gap_certified
        assert r.node_count == 0 and "convex" in r.algorithm_route
        want = -0.5 + 0.25  # 2 x0^2 + 2 x0 at -1/2, and y^2 at 1/2
        assert r.objective == pytest.approx(-want if maximize else want, abs=1e-5)
        # The declared equalities hold at the point.
        x, y = r.value(_x), r.value(_y)
        assert r.value(p) == pytest.approx(2 * x[0] ** 2 + x[1] ** 2, abs=1e-5)
        assert r.value(q) == pytest.approx(-(y**2), abs=1e-5)

    def test_a_curved_equality_left_over_stops_a_partial_rewrite(self):
        m, (x, _y, _p, _q, _s) = _two_columns()
        m.subject_to(x[0] * x[1] == 0.1)
        assert relax_objective_defining_equality(m)[1] is False
        # For a bare ``min z`` it does not: that rewrite is as old as the module.
        m = _min_sumsq_model()
        m.subject_to(m._variables[0] * m._variables[1] == 0.1)
        assert relax_objective_defining_equality(m)[1] is True


class TestBounds:
    """A bound on the side the objective pushes to may hold the column off its row."""

    @pytest.mark.parametrize(
        "z_lb, fires",
        [
            (-1.0, True),  # x^2 + y^2 >= 0 already
            (0.0, True),
            (1e-12, True),  # rounding
            (1e-3, False),
            (1.0, False),
        ],
    )
    def test_only_an_implied_bound_is_ignored(self, z_lb, fires):
        assert relax_objective_defining_equality(_min_sumsq_model(z_lb=z_lb))[1] is fires

    def test_the_other_side_does_not_matter(self):
        assert relax_objective_defining_equality(_min_sumsq_model(z_ub=1.0))[1] is True

    def test_a_binding_bound_keeps_the_equality(self):
        # z = x^2 + y^2 >= 1: relaxed, x = y = 0 with z = 1 would pass for a solution.
        m = _min_sumsq_model(z_lb=1.0)
        r = m.solve(time_limit=30)
        assert r.objective == pytest.approx(1.0, abs=1e-4)
        x, y = r.value(m._variables[0]), r.value(m._variables[1])
        assert x**2 + y**2 == pytest.approx(1.0, abs=1e-4)


class TestSwitch:
    """``DISCOPT_WIDE_OBJECTIVE_EPIGRAPH=0`` goes back to a bare, unbounded ``z``."""

    @pytest.fixture(autouse=True)
    def _off(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_WIDE_OBJECTIVE_EPIGRAPH", "0")

    def test_off_keeps_only_the_first_rewrite(self):
        assert relax_objective_defining_equality(_min_sumsq_model())[1] is True
        assert relax_objective_defining_equality(_min_sumsq_model(z_lb=-1.0))[1] is False
        assert relax_objective_defining_equality(_two_columns()[0])[1] is False
        m = _min_sumsq_model()
        m.minimize(2.0 * m._variables[2])
        assert relax_objective_defining_equality(m)[1] is False

    def test_off_keeps_the_conditions_of_soundness(self):
        m = _min_sumsq_model()
        m.add_linear_constraints(np.array([[1.0]]), m._variables[2], ">=", np.array([1.0]))
        assert relax_objective_defining_equality(m)[1] is False

    def test_both_settings_agree_on_the_optimum(self, monkeypatch):
        """The bound may only get better, and stays below the optimum of -1/4.

        On the default path (the crate). On the Python spatial tree the rewritten model
        ends ``feasible`` with bound -44409 (measured 2026-12-27): on main it went to
        the automatic convex-NLP route, which is removed."""
        monkeypatch.setenv("DISCOPT_SHOR_CERTIFICATE", "0")  # it would solve either
        off = _two_columns()[0].solve(time_limit=30)
        monkeypatch.setenv("DISCOPT_WIDE_OBJECTIVE_EPIGRAPH", "1")
        on = _two_columns()[0].solve(time_limit=30)
        for r in (on, off):
            assert r.status == "optimal" and r.gap_certified
            assert r.objective == pytest.approx(-0.25, abs=1e-4)
            assert r.bound <= -0.25 + 1e-6
        assert on.bound >= off.bound - 1e-6


class TestAbstains:
    def test_bounded_below_does_not_fire_for_min(self):
        # z not free below -> the binding direction is blocked -> abstain.
        m = _min_sumsq_model(z_lb=1.0)
        _, changed = relax_objective_defining_equality(m)
        assert changed is False

    def test_affine_defining_equality_left_for_substitution(self):
        # z = 2x + 3y is affine -> presolve substitution is better; abstain.
        m = dm.Model("affine")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=5)
        z = m.continuous("z", lb=-1e20, ub=1e20)
        m.subject_to(z == 2 * x + 3 * y)
        m.minimize(z)
        _, changed = relax_objective_defining_equality(m)
        assert changed is False

    def test_z_in_two_constraints_abstains(self):
        m = _min_sumsq_model()
        x = m._variables[0]
        z = m._variables[2]
        m.subject_to(z >= x)  # second occurrence of z
        _, changed = relax_objective_defining_equality(m)
        assert changed is False

    def test_concave_g_for_min_abstains(self):
        # min z s.t. z = -(x^2): relaxing to z >= -(x^2) is convex BUT the
        # body z - (-(x^2)) = z + x^2 is convex, not concave -> not convex
        # as a >= constraint -> abstain (genuinely nonconvex problem).
        m = dm.Model("minconcave")
        x = m.continuous("x", lb=-3, ub=3)
        z = m.continuous("z", lb=-1e20, ub=1e20)
        m.subject_to(z == -(x * x))
        m.minimize(z)
        _, changed = relax_objective_defining_equality(m)
        assert changed is False

    def test_nonlinear_in_z_abstains(self):
        # z appears nonlinearly (z^2) in the defining constraint.
        m = dm.Model("nonlinz")
        x = m.continuous("x", lb=-3, ub=3)
        z = m.continuous("z", lb=-1e20, ub=1e20)
        m.subject_to(z * z == x * x)
        m.minimize(z)
        _, changed = relax_objective_defining_equality(m)
        assert changed is False

    def test_integer_column_abstains(self):
        # Relaxed, z would stop at ceil(x^2) rather than on the row.
        m = dm.Model("integer")
        x = m.continuous("x", lb=0.5, ub=3)
        z = m.integer("z", lb=-9, ub=9)
        m.subject_to(z == x * x)
        m.minimize(z)
        assert relax_objective_defining_equality(m)[1] is False
        z.lb, z.ub = np.array(-1e16), np.array(1e16)  # no bound to blame
        assert relax_objective_defining_equality(m)[1] is False
        z.lb, z.ub = np.array(-9.0), np.array(9.0)
        r = m.solve(time_limit=30)
        assert r.objective == pytest.approx(1.0) and r.value(x) == pytest.approx(1.0, abs=1e-5)

    def test_column_inside_another_objective_term_abstains(self):
        m = _min_sumsq_model()
        z = m._variables[2]
        m.minimize(z + (z - 4) ** 2)
        assert relax_objective_defining_equality(m)[1] is False

    def test_cancelled_column_abstains(self):
        m = _min_sumsq_model()
        x, _y, z = m._variables
        m.minimize(z - z + x)
        assert relax_objective_defining_equality(m)[1] is False

    def test_row_added_in_bulk_counts(self):
        # The row is not in ``_constraints`` before the solve moves it there.
        m = _min_sumsq_model()
        x, _y, z = m._variables
        assert relax_objective_defining_equality(m)[1] is True
        m.add_linear_constraints(np.array([[1.0, 1.0]]), [x, z], ">=", np.array([3.0]))
        assert relax_objective_defining_equality(m)[1] is False

    @pytest.mark.parametrize("kind", ["indicator", "disjunction", "sos1"])
    def test_a_constraint_it_does_not_read_abstains(self, kind):
        m = _min_sumsq_model(z_lb=-50.0, z_ub=50.0)
        x, y, z = m._variables
        if kind == "indicator":
            m.if_then(m.binary("b"), [z >= 1.0])
        elif kind == "disjunction":
            m.either_or([[z >= 1.0], [x >= 1.0]])
        else:
            w = m.continuous("w", lb=0.0, ub=1.0, shape=(2,))
            m.sos1(w)
        assert relax_objective_defining_equality(m)[1] is False


class TestAffineSplit:
    def _vars(self):
        m = dm.Model("c")
        return m.continuous("x", lb=-1, ub=1), m.continuous("z", lb=-1, ub=1)

    def test_coefficients_and_the_rest(self):
        x, z = self._vars()
        assert _affine_split(z + 2.0 * x) == ({"z": 1.0, "x": 2.0}, set())
        assert _affine_split(x - z / 4.0) == ({"z": -0.25, "x": 1.0}, set())
        assert _affine_split(-(3.0 * (z - 2.0 * x)) + 7.0) == ({"z": -3.0, "x": 6.0}, set())
        coefficients, nonlinear = _affine_split(z + x * x)
        assert coefficients == {"z": 1.0} and nonlinear == {"x"}
        assert _affine_split(z * z) == ({}, {"z"})
        # Affine and nonlinear at once: both are reported.
        assert _affine_split(z + dm.exp(z)) == ({"z": 1.0}, {"z"})

    def test_an_element_of_an_array_is_not_the_whole_variable(self):
        v = dm.Model("c").continuous("v", lb=-1, ub=1, shape=(2,))
        assert _affine_split(v[0] + 1.0) == ({}, {"v"})

    def test_shared_nodes_count_once_per_path(self):
        x, z = self._vars()
        node = z + x
        for _ in range(60):  # 2**60 paths, 61 nodes
            node = node + node
        coefficients, nonlinear = _affine_split(node)
        assert coefficients == {"z": 2.0**60, "x": 2.0**60} and not nonlinear

    def test_a_deep_chain(self):
        x, z = self._vars()
        node = z
        for _ in range(20_000):
            node = node + x
        assert _affine_split(node) == ({"z": 1.0, "x": 20_000.0}, set())

    def test_an_unknown_node_gives_no_answer(self):
        x, z = self._vars()
        assert _affine_split(z + dm.custom(lambda v: v)(x)) is None
