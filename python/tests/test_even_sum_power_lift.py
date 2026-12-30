"""The Python spatial tree on small smooth nonconvex models (Rosenbrock).

Since #2968 ``solver="bb"`` runs the Python spatial tree, where the 2-variable
Rosenbrock ``(1-x)**2 + 100*(y-x**2)**2`` stopped certifying (``feasible``, bound
about -0.1 after ~15k nodes). The factorable pass distributed the convex square
``(y-x**2)**2`` into ``y**2 - 2*y*x**2 + x**4`` and relaxed ``y*x**2`` as a bilinear
term, losing the convexity of the square. ``DISCOPT_LIFT_EVEN_SUM_POWERS`` (default
ON) keeps an additive even power of a polynomial sum of two or more variables as
``t**(2k)`` over an exact aux ``t == g``.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._point_eval import evaluate_at
from discopt._relax.factorable_reform import (
    _split_even_sum_powers,
    factorable_reformulate,
    has_factorable_work,
)
from discopt.modeling.core import BinaryOp, Variable

pytestmark = [pytest.mark.claim_boundary]


def _rosenbrock(lo=-5.0, hi=5.0):
    m = dm.Model("rosenbrock")
    x = m.continuous("x", lb=lo, ub=hi)
    y = m.continuous("y", lb=lo, ub=hi)
    m.minimize((1 - x) ** 2 + 100 * (y - x**2) ** 2)
    return m


def _rosenbrock_with_row(box=((-2.0, 2.0), (-2.0, 2.0))):
    """Rosenbrock plus ``x`` with a repeated-factor row, so the factorable pass runs
    whatever the flag says and the lift itself is exercised."""
    m = dm.Model("rosenbrock_row")
    (xl, xu), (yl, yu) = box
    x = m.continuous("x", lb=xl, ub=xu)
    y = m.continuous("y", lb=yl, ub=yu)
    m.subject_to(x**2 * y + x * y >= 0.5)
    m.minimize((1 - x) ** 2 + 100 * (y - x**2) ** 2 + x)
    return m


def _f(x, y):
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2 + x


def _row_ok(x, y):
    return x * x * y + x * y >= 0.5


def test_split_finds_only_additive_even_sum_powers():
    m = dm.Model()
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    assert len(_split_even_sum_powers(3 * (y - x**2) ** 2 - (x + y) ** 4)[1]) == 2
    # Not reached: an odd power, a base of one variable, a power under a product
    # with a variable, and a non-polynomial base.
    assert _split_even_sum_powers((y - x**2) ** 3)[1] == []
    assert _split_even_sum_powers((1 - x) ** 2)[1] == []
    assert _split_even_sum_powers((x**2 + x + 1) ** 2)[1] == []
    assert _split_even_sum_powers(x * (y - x**2) ** 2)[1] == []
    assert _split_even_sum_powers((y - dm.exp(x)) ** 2)[1] == []


def test_long_sum_does_not_recurse_per_term():
    """A from_nl objective is a left-folded ``+`` chain thousands of terms deep."""
    m = dm.Model()
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    expr = (y - x**2) ** 2
    for _ in range(5000):
        expr = expr + x
    rest, bases = _split_even_sum_powers(expr)
    assert len(bases) == 1 and rest is not expr


def test_scan_counts_the_square_as_an_atom(monkeypatch):
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "0")
    assert has_factorable_work(_rosenbrock())
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "1")
    assert not has_factorable_work(_rosenbrock())
    # Work elsewhere in the model still opens the pass.
    assert has_factorable_work(_rosenbrock_with_row())


def test_lift_keeps_the_square_and_is_an_exact_identity(monkeypatch):
    """With the flag on the objective holds ``t**2`` over an aux ``t``, and at
    ``t = y - x**2`` the lifted objective equals the original and the aux row
    holds (feasible-point sampling: the substitution cuts no point)."""
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "1")
    m = _rosenbrock_with_row()
    m2 = factorable_reformulate(m)
    assert m2 is not m
    names = [v.name for v in m2._variables]
    auxes = [n for n in names if n.startswith("_fr_aux")]
    assert auxes

    squares = []
    stack = [m2._objective.expression]
    while stack:
        node = stack.pop()
        if isinstance(node, BinaryOp):
            if node.op == "**" and isinstance(node.left, Variable):
                if node.left.name in auxes:
                    squares.append(node.left.name)
            stack.extend((node.left, node.right))
    assert len(squares) == 1, "the objective should hold one aux square"
    t_name = squares[0]

    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(200):
        xv, yv = rng.uniform(-2, 2, 2)
        values = {"x": xv, "y": yv, t_name: yv - xv * xv}
        point = np.zeros(len(names))
        for i, n in enumerate(names):
            point[i] = values.get(n, 0.0)
        # Other auxes come from the row's lift; the objective does not read them.
        lifted = float(evaluate_at(m2._objective.expression, m2, point))
        assert lifted == pytest.approx(_f(xv, yv), rel=1e-10, abs=1e-9)
        checked += 1
    assert checked == 200


@pytest.mark.usefixtures("python_routes")
def test_rosenbrock_certifies_on_the_python_tree(monkeypatch):
    """The regression: ``solver="bb"`` closes Rosenbrock within a node budget with
    the default settings (with ``DISCOPT_LIFT_EVEN_SUM_POWERS=0`` it stops at the
    budget, uncertified)."""
    monkeypatch.delenv("DISCOPT_LIFT_EVEN_SUM_POWERS", raising=False)
    r = _rosenbrock().solve(solver="bb", max_nodes=200, deterministic=True, time_limit=60)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.node_count)
    assert r.objective == pytest.approx(0.0, abs=1e-6)
    assert r.node_count <= 200


@pytest.mark.usefixtures("python_routes")
def test_differential_root_bound_on_fixed_boxes(monkeypatch):
    """Bound-changing check on fixed boxes: the root bound with the lift is at
    least the bound without it, and neither exceeds the best feasible grid point
    of the box (a necessary condition for not exceeding the box optimum)."""
    boxes = [
        ((-0.5, 1.5), (0.2, 2.0)),
        ((0.3, 1.8), (-0.5, 1.5)),
        ((-1.8, -0.4), (-0.2, 0.9)),
    ]
    g = np.linspace(0.0, 1.0, 201)
    compared = 0
    for box in boxes:
        (xl, xu), (yl, yu) = box
        xs, ys = np.meshgrid(xl + (xu - xl) * g, yl + (yu - yl) * g)
        ok = _row_ok(xs, ys)
        assert ok.any()
        grid_min = float(np.min(_f(xs, ys)[ok]))
        bounds = {}
        for arm in ("0", "1"):
            monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", arm)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = _rosenbrock_with_row(box).solve(
                    solver="bb", max_nodes=1, deterministic=True, time_limit=60
                )
            assert r.bound is not None
            bounds[arm] = r.bound
        tol = 1e-6 + 1e-6 * abs(grid_min)
        assert bounds["1"] <= grid_min + tol, (box, bounds, grid_min)
        assert bounds["0"] <= grid_min + tol, (box, bounds, grid_min)
        assert bounds["1"] >= bounds["0"] - tol, (box, bounds)
        compared += 1
    assert compared == len(boxes)


def _shared_base_model(box):
    """``g = x*y + z - y`` inside a fourth power (``k = 2``) and also, linearly, in
    the objective and in a row; plus a repeated-factor row so the pass runs."""
    m = dm.Model("shared_base")
    x = m.continuous("x", lb=box[0][0], ub=box[0][1])
    y = m.continuous("y", lb=box[1][0], ub=box[1][1])
    z = m.continuous("z", lb=box[2][0], ub=box[2][1])
    base = x * y + z - y
    m.subject_to(base + x >= -3.0)
    m.subject_to(x**2 * z + x * z <= 4.0)
    m.minimize(base**4 + 2 * base + (x - z) ** 2)
    return m


def _has_aux_fourth_power(expr) -> bool:
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, BinaryOp):
            if (
                node.op == "**"
                and isinstance(node.left, Variable)
                and node.left.name.startswith("_fr_aux")
                and float(getattr(node.right, "value", 0)) == 4.0
            ):
                return True
            stack.extend((node.left, node.right))
    return False


def test_shared_base_lift_cuts_no_point(monkeypatch):
    """Feasible-point sampling for ``k = 2`` with the base used elsewhere: on tiny
    boxes around sampled points, the lifted model's certified optimum equals the
    original's (the substitution neither cuts a point nor moves the objective)."""
    monkeypatch.setenv("DISCOPT_LIFT_EVEN_SUM_POWERS", "1")
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(6):
        c = rng.uniform(-1.5, 1.5, 3)
        box = [(float(v) - 1e-3, float(v) + 1e-3) for v in c]
        m = _shared_base_model(box)
        m2 = factorable_reformulate(m)
        assert m2 is not m
        assert _has_aux_fourth_power(m2._objective.expression)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r1 = _shared_base_model(box).solve(time_limit=60)
            r2 = m2.solve(time_limit=60)
        assert r1.status == r2.status, (box, r1.status, r2.status)
        if r1.status != "optimal":
            continue
        assert r2.objective == pytest.approx(r1.objective, rel=1e-5, abs=1e-6), box
        checked += 1
    assert checked >= 3
