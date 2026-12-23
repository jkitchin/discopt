"""Round-8 regressions: integer cuts from rounding, explicit Euler with algebraics,
and a method-of-lines grid of one interior point."""

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.dae import BoundaryCondition, ContinuousSet, FDBuilder, MOLBuilder, SpatialSet
from discopt.tightening import fbbt_box, probe_box

# a + b read as decimals equals c, but the doubles add up to a hair less than c, so
# y = z = 1, x = 0 misses `x**k + a*y + b*z >= c` by about 1e-16.
DECIMALS = [(0.1, 0.3, 0.4), (0.1, 0.7, 0.8), (0.2, 0.6, 0.8), (0.3, 0.7, 1.0)]


def _tight_row(power, a, b, c):
    m = dm.Model()
    x = m.integer("x", lb=0, ub=5)
    y, z = m.binary("y"), m.binary("z")
    m.subject_to(x**power + a * y + b * z >= c)
    m.minimize(x)
    return m


@pytest.mark.parametrize("power", [3, 4])
def test_rounding_in_a_row_does_not_cut_an_integer(power):
    for a, b, c in DECIMALS:
        r = _tight_row(power, a, b, c).solve(time_limit=30)
        assert r.status == "optimal" and r.gap_certified
        assert r.objective == pytest.approx(0.0, abs=1e-6), (a, b, c)


def test_bound_tightening_keeps_points_feasible_within_tolerance():
    checked = 0
    for power, (a, b, c) in itertools.product((3, 4, 5, 6), DECIMALS):
        m = _tight_row(power, a, b, c)
        for box in (fbbt_box(m), probe_box(m)):
            assert not box.infeasible
            assert box.lb[0] <= 0.0, (power, a, b, c)
            checked += 1
    assert checked == 32


def test_saturated_tanh_does_not_cut_an_integer():
    # 3*tanh(16) is 3 to 8e-14, so x = 4 satisfies the row; the exact inverse is infinite.
    m = dm.Model()
    x = m.integer("x", lb=0, ub=5)
    m.subject_to(3 * dm.tanh(x * x) >= 3)
    m.minimize(x)
    box = fbbt_box(m)
    assert not box.infeasible and box.lb[0] <= 4.0


def test_a_real_integer_cut_is_still_made():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=5)
    y = m.binary("y")
    m.subject_to(x**3 + 0.1 * y >= 1.2)
    m.minimize(x)
    assert fbbt_box(m).lb[0] == 2.0
    assert m.solve(time_limit=30).objective == pytest.approx(2.0)


def _fd_decay(method, boundaries=None):
    """``s' = a`` with ``a = -s + t``, ``s(0) = 1``."""
    m = dm.Model()
    cs = ContinuousSet("t", (0, 1), 4, element_boundaries=boundaries)
    fd = FDBuilder(m, cs, method=method)
    fd.add_state("s", initial=1.0)
    fd.add_algebraic("a", bounds=(-10, 10))
    fd.set_ode(lambda t, s, a, u: {"s": a["a"]})
    fd.set_algebraic(lambda t, s, a, u: {"a": a["a"] + s["s"] - t})
    v = fd.discretize()
    m.minimize(0 * v["s"][0])
    r = m.solve()
    assert r.status == "optimal"
    return fd.extract_solution(r, "s")


@pytest.mark.parametrize("boundaries", [None, np.array([0.0, 0.1, 0.4, 0.6, 1.0])])
@pytest.mark.parametrize("method", ["forward", "backward"])
def test_fd_algebraic_variable_belongs_to_the_point_of_the_ode_residual(method, boundaries):
    t, s = _fd_decay(method, boundaries)
    want = [1.0]
    for t0, t1 in zip(t[:-1], t[1:]):
        h, old = t1 - t0, want[-1]
        want.append(old + h * (t0 - old) if method == "forward" else (old + h * t1) / (1 + h))
    np.testing.assert_allclose(s, want, atol=1e-6)


@pytest.mark.parametrize("time_method", ["collocation", "finite_difference"])
@pytest.mark.parametrize("initial", [0.7, lambda z: 1.4 * z, np.array([0.7])])
def test_mol_with_one_interior_point(time_method, initial):
    """``c_t = c_zz`` with ``c = 0`` left and ``dc/dn = 0`` right.

    One point at ``z = 1/2``: ``c' = (0 - 2c + c) / dz**2 = -4c``.
    """
    m = dm.Model()
    mol = MOLBuilder(
        m,
        ContinuousSet("t", (0, 0.5), 5, ncp=3),
        SpatialSet("z", (0, 1), 1),
        time_method=time_method,
    )
    mol.add_field("c", initial=initial, bc_right=BoundaryCondition("neumann", 0.0))
    mol.set_pde(lambda t, z, f, fz, fzz, u: {"c": fzz["c"]})
    mol.discretize()
    m.minimize(0 * dm.sum(mol.get_field("c")))
    r = m.solve()
    assert r.status == "optimal"
    t, z, c = mol.extract_solution(r, "c")
    assert z.shape == (1,) and c.shape == (len(t), 1)
    want = 0.7 * np.exp(-2.0) if time_method == "collocation" else 0.7 / 1.4**5
    assert c[-1, 0] == pytest.approx(want, rel=1e-3)
