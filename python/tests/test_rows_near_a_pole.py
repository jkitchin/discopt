"""Rows that hold one by one and not together, where a value is near its pole.

``t == x + y + z`` holds within the tolerance at ``z = 2e-15, t = 1e-15``, and there
``z / t`` is 2. No point of the model has ``z > t``, yet every route certified such a point as
the optimum of a model without a solution (performance-plan section 288). The same goes for a row
inside a disjunction and for a model with a Python function in it (section 294), and the default
route now proves that there is no solution.
"""

from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import FunctionCall
from discopt.validation.feasibility import DeclaredLogic, declared_variables, verify_point
from discopt.validation.poles import (
    _UNKNOWN_FUNCTIONS,
    JointRows,
    NotJudged,
    _not_judged,
    joint_rows,
    pole_check,
    undecided_near_a_pole,
)


def _unit(m, names):
    return tuple(m.continuous(n, lb=0, ub=1) for n in names)


def _sum_with_weights():
    m = dm.Model("covered")
    x, y, z, t = _unit(m, "xyzt")
    m.subject_to(t == x + y + z)
    m.subject_to(z / t >= 2)
    m.minimize(x + y + z)
    return m, [0.0, 0.0, 2e-15, 1e-15]


def _numerator_with_a_minus():
    m = dm.Model("minus")
    x, y, z = _unit(m, "xyz")
    t = m.continuous("t", lb=0, ub=3)
    m.subject_to(t == x + y + z)
    m.subject_to(x >= y)
    m.subject_to((z - 0.5 * y) / t >= 2)
    m.minimize(x + y + z)
    return m, [0.0, 0.0, 2e-15, 1e-15]


def _inequality():
    m = dm.Model("inequality")
    x, t = _unit(m, "xt")
    m.subject_to(x / t == 2)
    m.subject_to(x <= t)
    m.minimize(t)
    return m, [2e-15, 1e-15]


def _logarithms():
    m = dm.Model("logarithms")
    z, t = _unit(m, "zt")
    m.subject_to(dm.log(z) - dm.log(t) >= 1)
    m.subject_to(z <= t)
    m.minimize(t + z)
    return m, [3e-15, 1e-15]


def _pole_at_another_place():
    m = dm.Model("shifted")
    z = m.continuous("z", lb=0, ub=1)
    y = m.continuous("y", lb=0.6, ub=1)
    m.subject_to(z / (y - 0.6) >= 2)
    m.subject_to(z <= y - 0.6)
    m.minimize(y + z)
    return m, [2 * ((0.6 + 1e-12) - 0.6), 0.6 + 1e-12]


def _logarithms_at_another_place():
    m = dm.Model("shifted logarithms")
    z = m.continuous("z", lb=0, ub=1)
    y = m.continuous("y", lb=3, ub=9)
    m.subject_to(dm.log(z) - dm.log(y - 3) >= 1)
    m.subject_to(z <= y - 3)
    m.minimize(y + z)
    return m, [(3 + 1e-9) - 3, 3 + 1e-9]  # the second row holds, and the first misses by 1


def _vectors():
    m = dm.Model("vectors")
    x = m.continuous("x", shape=(3,), lb=0, ub=1)
    t = m.continuous("t", shape=(3,), lb=0, ub=1)
    m.subject_to(x / t == 2)
    m.subject_to(x <= t)
    m.minimize(dm.sum(t))
    return m, [2e-15] * 3 + [1e-15] * 3


NO_SOLUTION = [
    _sum_with_weights,
    _numerator_with_a_minus,
    _inequality,
    _logarithms,
    _pole_at_another_place,
    _logarithms_at_another_place,
    _vectors,
]


@pytest.mark.parametrize("build", NO_SOLUTION)
def test_verify_point_judges_the_rows_together(build):
    m, near = build()
    verdict = verify_point(m, near, with_objective=True)
    assert not verdict.ok
    assert "near a pole" in verdict.reason


@pytest.mark.parametrize("options", [{}, {"solver": "bb"}], ids=["default", "bb"])
@pytest.mark.parametrize("build", NO_SOLUTION[:-1])
def test_no_point_of_a_model_without_a_solution(build, options):
    m, _near = build()
    r = m.solve(time_limit=2, **options)
    assert r.x is None and r.objective is None
    assert r.status not in ("optimal", "feasible", "error")
    assert r.status == "infeasible" or not r.gap_certified
    if not options:
        # Over ``z / t`` nothing is left of the pole (``crates/discopt-solver/src/through.rs``).
        assert r.status == "infeasible" and r.gap_certified


def test_the_least_value_at_a_pole_is_proved():
    """``max z / t`` with ``z <= t`` is 1, at any ``t``."""
    m = dm.Model("objective")
    z, t = _unit(m, "zt")
    m.subject_to(z <= t)
    m.minimize(-z / t)
    r = m.solve(time_limit=10)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1.0, abs=1e-6)


def _either_way(m, z, t):
    m.either_or([[z <= t], [2 * z <= t]])


def _if_chosen(m, z, t):
    b = m.binary("b")
    m.if_then(b, [z <= t])
    m.subject_to(b >= 1)


def _in_a_block(m, z, t):
    blocks = [m.make_disjunct("one"), m.make_disjunct("two")]
    blocks[0].subject_to(z <= t)
    blocks[1].subject_to(2 * z <= t)
    m.add_disjunction(blocks)


def _with_logic(declare, body):
    m = dm.Model("logic")
    z, t = _unit(m, "zt")
    declare(m, z, t)
    m.subject_to(body(z, t))
    m.minimize(z + t)
    return m


BODIES = {
    "quotient": lambda z, t: z / t >= 2,
    "logarithms": lambda z, t: dm.log(z) - dm.log(t) >= 0.5,
}


@pytest.mark.parametrize("body", BODIES.values(), ids=BODIES)
@pytest.mark.parametrize("declare", [_either_way, _if_chosen, _in_a_block])
def test_a_row_of_the_logic_is_judged_with_the_others(declare, body):
    m = _with_logic(declare, body)
    evaluator, logic = make_evaluator(m), DeclaredLogic(m)
    n = sum(v.size for v in m._variables)
    refused = 0
    for chosen in ([1.0, 0.0], [0.0, 1.0]):
        near = np.array([2e-12, 1e-12, *chosen][:n])
        verdict = verify_point(m, near, evaluator=evaluator, logic=logic)
        assert not verdict.ok
        refused += "near a pole" in verdict.reason
    assert refused, verdict.reason


@pytest.mark.parametrize(
    "options",
    [{}, {"solver": "bb"}, {"gdp_method": "hull"}],
    ids=["default", "bb", "hull"],
)
@pytest.mark.parametrize("declare", [_either_way, _if_chosen, _in_a_block])
def test_no_point_of_a_model_with_logic_and_no_solution(declare, options):
    r = _with_logic(declare, BODIES["quotient"]).solve(time_limit=2, **options)
    assert r.x is None and r.objective is None
    assert r.status not in ("optimal", "feasible", "error")
    assert r.status == "infeasible" or not r.gap_certified


def test_a_disjunct_that_leaves_the_point_alone_is_enough():
    """Both disjuncts hold at the point, and only by the first is it no point of the model."""
    m = dm.Model("two ways")
    z, t = _unit(m, "zt")
    m.either_or([[z <= t], [z + t <= 1]])
    m.subject_to(z / t >= 2)
    m.minimize(z + t)
    near = np.array([2e-12, 1e-12])
    assert verify_point(m, near).ok
    logic = DeclaredLogic(m)
    joint, why = logic.undecided(m, near, np.zeros(2), np.ones(2))
    assert joint and why is None
    # Without the second one it is refused.
    logic._nodes = [("any", logic._nodes[0][1][:1], None)]
    joint, why = logic.undecided(m, near, np.zeros(2), np.ones(2))
    assert joint and "near a pole" in why


def _square(m, z, t):
    f = dm.external(
        lambda v: np.asarray(v[0] ** 2 + v[0]),
        jac=lambda v: np.array([2 * v[0] + 1.0]),
        hess=lambda v: np.array([[2.0]]),
    )
    w = m.continuous("w", shape=(1,), lb=0, ub=2)
    m.subject_to(f(w) >= 0.75)
    m.subject_to(z <= t)
    return [0.5]


def _identity_in_the_row(m, z, t):
    f = dm.external(
        lambda v: np.asarray(1.0 * v[0]),
        jac=lambda v: np.array([1.0]),
        hess=lambda v: np.array([[0.0]]),
    )
    w = m.continuous("w", shape=(1,), lb=0, ub=1)
    m.subject_to(z + f(w) <= t)
    return [0.0]


def _spectral_norm(m, z, t):
    w = m.continuous("w", shape=(2, 2), lb=0, ub=2)
    m.subject_to(dm.norm(w, 2) >= 0.75)
    m.subject_to(z <= t)
    return [1.0, 0.0, 0.0, 1.0]


def _angle(m, z, t):
    w = m.continuous("w", lb=1, ub=2)
    m.subject_to(dm.atan2(w, w + 1) >= 0.25)
    m.subject_to(z <= t)
    return [1.0]


@pytest.mark.parametrize("declare", [_square, _identity_in_the_row, _spectral_norm, _angle])
def test_a_function_that_the_crate_does_not_know_stands_at_its_value(declare):
    m = dm.Model("function")
    z, t = _unit(m, "zt")
    rest = declare(m, z, t)
    m.subject_to(z / t >= 2)
    m.minimize(z + t)
    verdict = verify_point(m, np.array([2e-12, 1e-12, *rest]))
    assert not verdict.ok and "near a pole" in verdict.reason
    r = m.solve(time_limit=2)
    assert r.x is None and r.objective is None
    assert r.status not in ("optimal", "feasible", "error")


def _itself_in_the_row(m, z, t):
    w = m.continuous("w", lb=0, ub=1)
    m.subject_to(z + w <= t)


#: Points that local solves returned, in CI and here. ``w`` is below its bound of 0 by a rounding.
OFF_THE_BOUND = [
    (7.59538022e-17, 5.39850853e-18, -1.05730112e-16),
    (2.7962713667752632e-18, 1.1052719545620442e-18, -1.7545376887495686e-18),
    (8.282815671000893e-14, 4.1414054263395556e-14, -6.214379109545615e-14),
    (2e-12, 1e-12, -1e-12),
    (2e-9, 1e-9, -1e-9),
]


@pytest.mark.parametrize("declare", [_itself_in_the_row, _identity_in_the_row])
def test_a_bound_missed_by_a_rounding_is_no_room_near_a_pole(declare):
    """``z + w <= t`` held by ``w`` below 0 alone, and with it ``z / t >= 2``."""
    m = dm.Model("bound")
    z, t = _unit(m, "zt")
    declare(m, z, t)
    m.subject_to(z / t >= 2)
    m.minimize(z + t)
    for point in OFF_THE_BOUND:
        verdict = verify_point(m, np.array(point))
        assert not verdict.ok and "near a pole" in verdict.reason, point


@pytest.mark.parametrize("declare", [_itself_in_the_row, _identity_in_the_row])
def test_a_bound_missed_by_a_rounding_is_no_fault_away_from_a_pole(declare):
    m = dm.Model("bound")
    z, t = _unit(m, "zt")
    declare(m, z, t)
    m.subject_to(z / t >= 0.5)
    m.minimize(z + t)
    assert verify_point(m, np.array([0.5, 0.5, -1e-12])).ok


@pytest.mark.parametrize("point", OFF_THE_BOUND[:3])
def test_a_solve_does_not_return_a_point_off_its_bounds_near_a_pole(monkeypatch, point):
    """The local solve returned such a point where its clock had cut off the one before it, in a
    few solves of a thousand. Here it always does."""
    import dataclasses

    from discopt.solvers import nlp_pounce

    solve_nlp, returned = nlp_pounce.solve_nlp, []

    def to_the_point(evaluator, x0, *args, **kwargs):
        res = solve_nlp(evaluator, x0, *args, **kwargs)
        if res.x is None or np.size(res.x) != len(point):
            return res
        returned.append(res)
        return dataclasses.replace(res, x=np.array(point), objective=point[0] + point[1])

    monkeypatch.setattr(nlp_pounce, "solve_nlp", to_the_point)
    m = dm.Model("function")
    z, t = _unit(m, "zt")
    _identity_in_the_row(m, z, t)
    m.subject_to(z / t >= 2)
    m.minimize(z + t)
    r = m.solve(time_limit=1)
    assert returned, "no local solve: nothing was tested"
    assert r.x is None and r.objective is None


@pytest.mark.requires_jax
def test_a_traced_function_gives_no_certificate_at_a_pole():
    """``a - 2 b >= 0`` in a ``dm.custom``, with ``z <= t``: this was ``optimal``."""
    m = dm.Model("custom")
    z, t = _unit(m, "zt")
    m.subject_to(dm.custom(lambda a, b: a - 2 * b)(z, t) >= 0)
    m.subject_to(z <= t)
    m.subject_to(z / t >= 1.5)
    m.minimize(z + t)
    r = m.solve(time_limit=3)
    assert r.x is None and not r.gap_certified


def _away_from_the_pole():
    m = dm.Model("no pole in the box")
    x, y = _unit(m, "xy")
    m.subject_to(x / (y + 0.5) >= 0.5)
    m.minimize(x + y**2)
    return m


def _no_crate_form(monkeypatch):
    def of(_repr):
        raise ValueError("no form")

    monkeypatch.setattr("discopt._rust.PoleCheck", SimpleNamespace(of=of))


def _old_extension(monkeypatch):
    monkeypatch.delattr("discopt._rust.PoleCheck")


without_the_check = pytest.mark.parametrize("without", [_old_extension, _no_crate_form])


@without_the_check
@pytest.mark.filterwarnings("ignore:The discopt extension is older")
@pytest.mark.parametrize("logic", [False, True])
def test_no_certificate_where_the_rows_cannot_be_judged_together(monkeypatch, without, logic):
    """That the check is missing is not that there is nothing to check: the tree reports a point
    of this model without a solution, and it was certified."""
    without(monkeypatch)
    m = dm.Model("covered")
    x, y, z = _unit(m, "xyz")
    t = m.continuous("t", lb=0, ub=3)
    m.subject_to(t == x + y + z)
    m.subject_to(z / t >= 2)
    if logic:
        m.if_then(m.binary("b"), [z <= t])
        # The root's LOA proposer (#2143) solves its NLP relaxation with its own options, not
        # `pounce_options`: here it ran to POUNCE's 3,000-iteration default, 3.3-4.3 s of one
        # solve, and the arm took 15.3 s of the 15 s budget on CI (#2996's run 52803758137).
        # The point and its missing certificate come from the tree either way. Measured
        # 2026-12-30 at load 85-100, 3 interleaved reps: CPU 7.1-9.6 s with the proposer,
        # 4.2-4.9 s without; 3 nodes, a point, uncertified, the check unavailable in all six.
        monkeypatch.setenv("DISCOPT_GDP_LOA_PROPOSER", "0")
    else:
        m.subject_to(z <= t)
    m.minimize(x + y)
    # Since #2968 solver="bb" is the Python tree, and a 10 s wall clock decided whether it had
    # a point: on a loaded CI runner the logic arm stopped at 29-31 nodes with none. Its time
    # went to local solves of this infeasible model near its pole: three of 15 ran to POUNCE's
    # 3,000-iteration default (1.7-2.0 s each), and the node NLP's alternative starts. A work
    # budget instead: a 300-iteration cap on each local solve of the tree, a node budget, and a
    # deterministic search. Measured 2026-12-30 (load 8): every arm ends on its own at 3
    # nodes with a point, uncertified, the check unavailable; logic 3.0-3.3 s, without 0.9-1.1
    # s, 3 of 3 reps each way of missing the check. Unbudgeted it took 9-12.6 s (load 18-39).
    # The time limit is a backstop.
    r = m.solve(
        time_limit=120,
        solver="bb",
        max_nodes=50,
        deterministic=True,
        pounce_options={"max_iter": 300},
    )
    assert r.algorithm_route.startswith("spatial-bb"), r.algorithm_route
    assert r.x is not None, "no point: this says nothing about its certificate"
    assert r.status != "optimal" and not r.gap_certified
    assert r.solver_stats["certificate/pole_check_unavailable"] == 1.0


@without_the_check
@pytest.mark.parametrize("options", [{}, {"solver": "bb"}])
def test_a_model_that_stays_off_its_poles_needs_no_such_check(
    monkeypatch, without, options, recwarn
):
    """New Python on an old build, as in the browser check: the import error once took every
    other check of the point with it, and no certificate stood."""
    without(monkeypatch)
    m = _away_from_the_pole()
    r = m.solve(time_limit=10, **options)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.25, abs=1e-5)
    assert verify_point(m, np.array([0.25, 0.0])).ok
    assert not verify_point(m, np.array([0.2, 0.0])).ok
    assert not [w for w in recwarn if "older than this package" in str(w.message)]


def test_rows_outside_the_logic_are_judged_where_no_disjunct_holds():
    m, bad = _sum_with_weights()
    x, y = m._variables[:2]
    m.either_or([[x >= 0.5], [y >= 0.5]])
    why = undecided_near_a_pole(
        m, make_evaluator(m), np.array(bad), np.zeros(4), np.ones(4), DeclaredLogic(m)
    )
    assert why is not None and "near a pole" in why


def test_verify_point_judges_with_the_columns_as_declared():
    """They are frozen records and not the ones in the expressions. The crate had no form of that
    model, and a check that was not built before the solve judged nothing."""
    m, bad = _sum_with_weights()
    v = verify_point(m, np.array(bad), evaluator=make_evaluator(m), variables=declared_variables(m))
    assert not v.ok and "near a pole" in v.reason


def test_columns_of_a_copy_are_those_at_the_same_place():
    m, bad = _sum_with_weights()
    other, _ = _sum_with_weights()
    m._variables = list(other._variables)
    m._constraints[0] = other._constraints[0]
    check = joint_rows(m)
    assert isinstance(check, JointRows)
    assert "near a pole" in check.undecided(bad, np.zeros(4), np.ones(4))
    assert check.undecided([0.0, 0.0, 0.5, 0.25], np.zeros(4), np.ones(4)) is None
    m._variables = m._variables[:-1]
    assert isinstance(joint_rows(m), NotJudged)


def test_a_model_without_rows_keeps_its_certificate():
    """There is no check from before the solve for it."""
    m = dm.Model("no rows")
    x = m.continuous("x", lb=-3, ub=3)
    m.minimize(x + dm.log(x) ** 0)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1.0, abs=1e-5)


def test_an_older_extension_is_told_of_where_it_matters(monkeypatch):
    _old_extension(monkeypatch)
    with pytest.warns(RuntimeWarning, match="older than this package: rows near a pole"):
        known = joint_rows(_sum_with_weights()[0])
    assert isinstance(known, NotJudged)


@pytest.mark.parametrize(
    "body, near",
    [
        (lambda x, y: x / y, True),
        (lambda x, y: x / (y + 1), False),
        (lambda x, y: x / (y - 2), False),
        (lambda x, y: x / (y - 0.5), True),
        (lambda x, y: x / (y + 1e-3), True),
        # A column that moves by 1e-9 doubles this one.
        (lambda x, y: x / (1e9 * y + 0.5), True),
        (lambda x, y: x * y**-2, True),
        (lambda x, y: (x + 1) ** y, False),
        (lambda x, y: x**y, True),
        (lambda x, y: x * y**2, False),
        (lambda x, y: dm.log(x) + y, True),
        (lambda x, y: dm.log(x + 1) + y, False),
        (lambda x, y: dm.log1p(x) + y, False),
        (lambda x, y: dm.log1p(-x) + y, True),
        (lambda x, y: dm.atanh(x) + y, True),
        (lambda x, y: dm.atanh(0.5 * x) + y, False),
        (lambda x, y: dm.exp(x) + dm.sqrt(y), False),
    ],
)
@pytest.mark.parametrize("place", ["row", "objective"])
def test_which_models_can_come_near_a_pole(body, near, place):
    m = dm.Model("range")
    x, y = _unit(m, "xy")
    m.minimize(body(x, y) if place == "objective" else x)
    if place == "row":
        m.subject_to(body(x, y) <= 5)
    assert _not_judged(m, (), "why") == (NotJudged("why") if near else None)
    if near:  # the crate looks at each value that can be infinite, wherever its operand is
        assert joint_rows(m) is not None


def test_each_function_has_a_form_in_the_crate_or_stands_at_its_value():
    """Else a model with it is judged row by row, and nobody is told."""
    import inspect
    import re

    from discopt import _nl_expr_compiler
    from discopt._rust import PoleCheck, model_to_repr

    words = set(re.findall(r'"([a-z][a-z0-9_]*)"', inspect.getsource(_nl_expr_compiler)))
    known, unknown = set(), set()
    for name in sorted(words):
        for n in (1, 2):
            m = dm.Model("one")
            x = [m.continuous(f"x{i}", lb=0.1, ub=0.9) for i in range(n)]
            m.subject_to(FunctionCall(name, *x) <= 1)
            m.minimize(x[0])
            try:
                make_evaluator(m).evaluate_constraints(np.full(n, 0.5))
            except Exception:  # noqa: BLE001 - no function of ``n`` arguments
                continue
            try:
                PoleCheck.of(model_to_repr(m, None))
                known.add(name)
            except ValueError:
                unknown.add(name)
    assert {"exp", "log", "sqrt"} <= known and len(known) > 20
    assert unknown == _UNKNOWN_FUNCTIONS


def test_a_small_divisor_is_no_fault():
    """The points of the model next to the pole pass, and one of them is its optimum."""
    m = dm.Model("small")
    z, t = _unit(m, "zt")
    m.subject_to(z <= t)
    m.subject_to(z / t >= 0.5)
    m.minimize(t + z)
    passed = [verify_point(m, [0.75 * 0.5**k, 0.5**k]).ok for k in range(1, 60)]
    assert len(passed) == 59 and all(passed)

    m = dm.Model("optimum")
    z, t = _unit(m, "zt")
    m.subject_to(t >= 1e-7)
    m.subject_to(z / t >= 0.5)
    m.minimize(1e6 * (t + z))
    r = m.solve(time_limit=10)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.15, rel=1e-3)

    # Before #2968, solver="bb" reached the native spatial kernel, which certified this
    # model (main e17207edc: "native-spatial", optimal, bound 0.15). With the kernel
    # removed it is the Python tree, whose incumbent sits next to the pole; the #2977
    # check rightly refuses to certify it. What the tree promises here is soundness.
    r = m.solve(time_limit=10, solver="bb")
    checks = 0
    assert r.status != "optimal" and not r.gap_certified, (r.status, r.gap_certified)
    checks += 1
    assert r.bound is not None and r.bound <= 0.15 + 1e-6 * (1.0 + 0.15), r.bound
    checks += 1
    assert r.x is not None, "no point: nothing to verify"
    assert verify_point(m, [float(r.x["z"]), float(r.x["t"])]).ok, r.x
    checks += 1
    assert checks == 3


def test_the_check_is_built_only_where_a_value_can_be_infinite():
    m = dm.Model("polynomial")
    x, y = _unit(m, "xy")
    m.subject_to(x * y + x**2 / 4 >= 0.1)
    m.minimize(dm.exp(x) + y)
    assert pole_check(m, make_evaluator(m)) is None

    m, near = _vectors()
    evaluator = make_evaluator(m)
    check = pole_check(m, evaluator)
    assert check.n_rows == 6
    assert pole_check(m, evaluator) is check
    x = np.array(near)
    why = undecided_near_a_pole(m, evaluator, x, np.zeros(6), np.ones(6))
    assert "near a pole" in why
    assert undecided_near_a_pole(m, evaluator, x + 0.25, np.zeros(6), np.ones(6)) is None
