"""Regression tests for #2387: a rotated second-order cone ``q <= k * y * z``.

Perspective reformulations write ``x**2 <= s * b`` (``b`` binary, ``s >= 0``):
MINLPLib's 14 ``squfl*persp`` instances consist of such rows. The function
``x**2 - s*b`` is indefinite, so before #2387 the classifier could not prove the
row and every instance fell to spatial branch and bound (squfl010-040persp: bound
136.8 against the optimum 240.5985 after 60 s). The set is a rotated Lorentz
cone, ``sqrt(4 x**2 + (s - b)**2) <= s + b``, which the walker proves convex.

Covered here:

1. which spellings are rewritten, and that non-cones (a factor that may be
   negative, a parameter, a positive product, two negative terms, a constant
   factor) are left alone;
2. the rewrite is set-exact on the box (sampled);
3. constraint duals are reported for the row the caller wrote;
4. a perspective facility-location MIQCP takes the convex route and matches its
   closed-form optimum, including when it arrives through ``.nl``.
"""

from __future__ import annotations

import itertools
import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.soc_rewrite import rewrite_squared_soc_rows

# These look inside the convex route that the Rust crate stands in for (#2914).
pytestmark = pytest.mark.usefixtures("other_routes")

pounce = pytest.importorskip("pounce")


def _rows(m: dm.Model) -> list:
    return rewrite_squared_soc_rows(m)[1]


def _box(lb_s: float = 0.0):
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=-1, ub=1)
    s = m.continuous("s", lb=lb_s, ub=3)
    b = m.binary("b")
    return m, x, s, b


# --------------------------------------------------------------------------- #
# 1. Scope.
# --------------------------------------------------------------------------- #


def _persp():
    m, x, s, b = _box()
    m.subject_to(x[0] ** 2 <= s * b)
    return m


def _persp_ge_weighted():
    m, x, s, b = _box()
    m.subject_to(3 * s * b >= 2 * x[0] ** 2 + (x[1] - 0.5) ** 2 + 0.1)
    return m


def _persp_affine_factor():
    m, x, s, b = _box()
    m.subject_to(x[0] * x[0] + x[1] * x[1] <= (s + 1) * (0.5 * b))
    return m


def _persp_nl_spelling():
    # The ``.nl`` reader's shape: ``((x * x) - (s * b)) - 0 <= 0``.
    m, x, s, b = _box()
    m.subject_to(x[0] * x[0] - s * b - 0 <= 0)
    return m


@pytest.mark.parametrize(
    "build", [_persp, _persp_ge_weighted, _persp_affine_factor, _persp_nl_spelling]
)
def test_rotated_cone_spellings_are_rewritten(build):
    rows = _rows(build())
    assert len(rows) == 1 and rows[0].form == "rotated"
    r = build().convexity()
    assert r.is_convex is True and "squared_soc" in r.rewrites


def _factor_may_be_negative():
    # s in [-1, 3]: x^2 <= s*b is not the rotated cone (s*b < 0 is allowed by the
    # factor, and {x^2 <= y z} without y, z >= 0 is not convex).
    m, x, s, b = _box(lb_s=-1.0)
    m.subject_to(x[0] ** 2 <= s * b)
    return m


def _parameter_factor():
    m, x, s, b = _box()
    p = m.parameter("p", value=2.0)
    m.subject_to(x[0] ** 2 <= (p * s) * b)
    return m


def _positive_product():
    m, x, s, b = _box()
    m.subject_to(x[0] * x[1] <= s**2)
    return m


def _two_negative_terms():
    m, x, s, b = _box()
    m.subject_to(x[0] ** 2 <= s * b + x[1] ** 2)
    return m


def _constant_factor():
    # x^2 <= (0*s + 2) * b is a convex quadratic as written; left to the
    # quadratic routes.
    m, x, s, b = _box()
    m.subject_to(x[0] ** 2 <= (0 * s + 2) * b)
    return m


def _trilinear():
    m, x, s, b = _box()
    m.subject_to(x[0] ** 2 <= s * b * s)
    return m


def _no_square_on_the_left():
    m, x, s, b = _box()
    m.subject_to(0.5 <= s * b)
    return m


@pytest.mark.parametrize(
    "build",
    [
        _factor_may_be_negative,
        _parameter_factor,
        _positive_product,
        _two_negative_terms,
        _constant_factor,
        _trilinear,
    ],
)
def test_non_rotated_cones_are_left_alone(build):
    assert _rows(build()) == []


def test_hyperbolic_row_is_left_to_the_generic_detector(monkeypatch):
    """``0.5 <= s*b`` has no square on the left, so the rotated recogniser declines
    it. With ``s, b >= 0`` it is the hyperbolic set ``sqrt((s - b)^2 + 2) <= s + b``,
    which the generic detector (``DISCOPT_QUAD_CONE_DETECT``) proves from the box."""
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "0")
    assert _rows(_no_square_on_the_left()) == []
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "1")
    from discopt._point_eval import evaluate_at

    m, rows = rewrite_squared_soc_rows(_no_square_on_the_left())
    assert len(rows) == 1 and rows[0].form == "squared"
    body = m._constraints[rows[0].index].body
    checked = 0
    for s_ in np.linspace(0.0, 3.0, 13):
        for b_ in (0.0, 1.0):
            x = np.array([0.0, 0.0, s_, b_])
            new = float(np.ravel(evaluate_at(body, m, x))[0])
            assert (new <= 1e-12) == (s_ * b_ >= 0.5 - 1e-12), (s_, b_, new)
            checked += 1
    assert checked == 26


def test_factor_that_may_be_negative_is_not_proven_convex():
    """The decline is what keeps the classifier honest: the row is nonconvex."""
    assert _factor_may_be_negative().convexity().is_convex is not True


# --------------------------------------------------------------------------- #
# 2. Set exactness on the box.
# --------------------------------------------------------------------------- #


def test_rotated_rewrite_is_set_exact_on_sampled_points():
    """q <= k y z and sqrt((4/k) q + (y-z)^2) <= y + z agree at every box point."""
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=-2, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    z = m.continuous("z", lb=0, ub=2)
    m.subject_to(0.5 * (x[0] - 0.2) ** 2 + 3 * x[1] ** 2 + 0.1 <= 2.5 * (y + 0.1) * z)
    new, rows = rewrite_squared_soc_rows(m)
    assert len(rows) == 1 and rows[0].form == "rotated"
    m.minimize(y)
    new.minimize(y)
    ev_old = cached_tape_evaluator(m)
    ev_new = cached_tape_evaluator(new)
    rng = np.random.default_rng(2387)
    n = 4000
    pts = np.column_stack(
        [rng.uniform(-2, 2, n), rng.uniform(-2, 2, n), rng.uniform(0, 2, n), rng.uniform(0, 2, n)]
    )
    compared = inside = 0
    for p in pts:
        g_old = float(ev_old.evaluate_constraints(p)[0])
        g_new = float(ev_new.evaluate_constraints(p)[0])
        if abs(g_old) < 1e-9:
            continue  # on the boundary the two may round differently
        assert (g_old <= 0.0) == (g_new <= 0.0), (p, g_old, g_new)
        compared += 1
        inside += g_old <= 0.0
    assert compared > 3000
    # Both sides are well populated, so the comparison is not vacuous.
    assert 400 < inside < compared - 400


# --------------------------------------------------------------------------- #
# 3. Duals refer to the row the caller wrote.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("sense", ["<=", ">="])
def test_duals_satisfy_stationarity_of_the_rotated_row(sense):
    from discopt.validation.examiner import examine

    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=-1, ub=1)
    y = m.continuous("y", lb=0, ub=10)
    z = m.continuous("z", lb=0, ub=10)
    if sense == "<=":
        m.subject_to(x[0] ** 2 + x[1] ** 2 <= 2 * y * z, name="cone")
    else:
        m.subject_to(2 * y * z >= x[0] ** 2 + x[1] ** 2, name="cone")
    m.subject_to(x[0] + x[1] >= 1, name="lin")
    m.minimize(y + z)
    r = m.solve(time_limit=30)
    # x = (1/2, 1/2), q = 1/2, so y z >= 1/4 and y = z = 1/2: objective 1.
    assert r.status == "optimal"
    assert r.objective == pytest.approx(1.0, abs=1e-6)
    assert r.constraint_duals is not None
    # Stationarity in y of the caller's row: 1 = lambda * 2 z, so lambda = 1.
    assert float(r.constraint_duals["cone"]) == pytest.approx(1.0, rel=1e-5)
    checks = {c.name: c for c in examine(r, m).checks}
    stat = checks["stationarity (solver duals)"]
    assert stat.passed, stat


# --------------------------------------------------------------------------- #
# 4. Perspective facility location takes the convex route.
# --------------------------------------------------------------------------- #

_F = np.array([3.0, 2.0, 4.0])  # opening costs
_C = np.array([[1.0, 4.0, 2.0, 3.0], [2.0, 1.0, 5.0, 2.0], [4.0, 3.0, 1.0, 1.0]])


def _ufl_optimum() -> float:
    """Closed form: with open set O, customer j's cost min sum_i c_ij x_ij^2 over
    sum_i x_ij = 1 is 1 / sum_{i in O} 1/c_ij."""
    best = math.inf
    for mask in itertools.product([0, 1], repeat=len(_F)):
        if not any(mask):
            continue
        open_ = [i for i in range(len(_F)) if mask[i]]
        cost = sum(_F[i] for i in open_)
        cost += sum(1.0 / sum(1.0 / _C[i, j] for i in open_) for j in range(_C.shape[1]))
        best = min(best, cost)
    return best


def _ufl() -> dm.Model:
    nf, nc = _C.shape
    m = dm.Model("persp_ufl")
    b = m.binary("b", shape=(nf,))
    x = m.continuous("x", shape=(nf, nc), lb=0, ub=1)
    s = m.continuous("s", shape=(nf, nc), lb=0, ub=1)
    for j in range(nc):
        m.subject_to(sum(x[i, j] for i in range(nf)) == 1)
    for i in range(nf):
        for j in range(nc):
            m.subject_to(x[i, j] <= b[i])
            m.subject_to(x[i, j] * x[i, j] <= s[i, j] * b[i])
    m.minimize(
        sum(_F[i] * b[i] for i in range(nf))
        + sum(_C[i, j] * s[i, j] for i in range(nf) for j in range(nc))
    )
    return m


def test_perspective_ufl_takes_the_convex_route():
    m = _ufl()
    assert len(_rows(m)) == _C.size
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(_ufl_optimum(), abs=1e-5)
    assert r.algorithm_route is not None and "mip-nlp" in r.algorithm_route


def test_perspective_ufl_through_nl(tmp_path):
    pyo = pytest.importorskip("pyomo.environ")

    nf, nc = _C.shape
    pm = pyo.ConcreteModel()
    pm.b = pyo.Var(range(nf), within=pyo.Binary)
    pm.x = pyo.Var(range(nf), range(nc), bounds=(0, 1))
    pm.s = pyo.Var(range(nf), range(nc), bounds=(0, 1))
    pm.dem = pyo.Constraint(range(nc), rule=lambda p, j: sum(p.x[i, j] for i in range(nf)) == 1)
    pm.vub = pyo.Constraint(range(nf), range(nc), rule=lambda p, i, j: p.x[i, j] <= p.b[i])
    pm.cone = pyo.Constraint(
        range(nf), range(nc), rule=lambda p, i, j: p.x[i, j] ** 2 <= p.s[i, j] * p.b[i]
    )
    pm.obj = pyo.Objective(
        expr=sum(_F[i] * pm.b[i] for i in range(nf))
        + sum(_C[i, j] * pm.s[i, j] for i in range(nf) for j in range(nc))
    )
    path = tmp_path / "persp_ufl.nl"
    pm.write(str(path))

    m = dm.from_nl(str(path))
    report = m.convexity()
    assert report.is_convex is True and "squared_soc" in report.rewrites
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert r.algorithm_route is not None and "mip-nlp" in r.algorithm_route
    assert r.objective == pytest.approx(_ufl_optimum(), abs=1e-5)


def test_many_rotated_cones_over_many_variables_are_all_rewritten():
    """The scan's work is charged per affine term, not per model variable.

    With a dense extraction charged ``n_total`` per factor, 1000 cones over 3000
    variables cost ~9e6 units and the 5e6 budget stopped the scan part-way
    (squfl010-080persp: 617 of 800 rows, so the model stayed nonconvex).
    """
    n = 1000
    m = dm.Model()
    x = m.continuous("x", shape=(n,), lb=-1, ub=1)
    s = m.continuous("s", shape=(n,), lb=0, ub=1)
    b = m.binary("b", shape=(n,))
    for i in range(n):
        m.subject_to(x[i] * x[i] - s[i] * b[i] <= 0)
    assert len(_rows(m)) == n
    assert m.convexity().is_convex is True


def test_factor_sign_is_proved_exactly_not_in_float():
    """#2387 review: a factor's box minimum was a float dot product. For
    ``y = 0.1 x1 + 0.2 x2 - c`` with ``c = 0.1 + 0.2`` (the float,
    ``0.30000000000000004``) on ``x in [1, 2]^2``, the float minimum is exactly
    ``0.0``, so ``y >= 0`` was "proved"; the exact minimum is ``-2.8e-17``: ``y`` is
    negative at ``x = (1, 1)`` and the rotated rewrite would not be equivalent."""
    from fractions import Fraction

    from discopt._relax.soc_rewrite import _affine_box_lower_bound, _nonneg_scalar_affine

    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=1, ub=2)
    m.minimize(x.sum())
    c = 0.1 + 0.2
    assert 0.1 * 1.0 + 0.2 * 1.0 - c == 0.0  # the float test passes
    aff = (np.array([0, 1]), np.array([0.1, 0.2]), -c)
    got = _affine_box_lower_bound(aff, m)
    assert got == Fraction(0.1) + Fraction(0.2) - Fraction(c) < 0
    assert _nonneg_scalar_affine(0.1 * x[0] + 0.2 * x[1] - c, m, None) is None
    # An unbounded contributing end (the 1e20 sentinel) is refused.
    m2 = dm.Model()
    z = m2.continuous("z", shape=(2,), lb=-1e20, ub=2)
    m2.minimize(z.sum())
    assert _affine_box_lower_bound(aff, m2) is None
