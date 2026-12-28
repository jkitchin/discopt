"""Round 7 of adversarial testing: numbers a one-shot transformation read from the
box or a Parameter, IIS probes on guarded rewrites, and failed nodes with integers left.

Each refusal test first solves the untouched transformed model, so a guard that
refused everything could not pass."""

import discopt.modeling as dm
import discopt.serialize as ser
import discopt.transformations as dt
import numpy as np
import pytest
from discopt import Model
from discopt.gdp.bound_pretransform import bound_pretransform
from discopt.infeasibility import compute_iis

WIDER = "now has bounds .* wider than"


def _gdp() -> Model:
    m = Model()
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=3)
    m.either_or([[x + y <= 2], [x - y >= 1]])
    m.maximize(x + y)
    return m


def _pretransformable() -> Model:
    m = Model()
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=3)
    m.either_or([[x <= 1], [x >= 1.5, y <= 1]])
    m.maximize(x + y)
    return m


def _product() -> Model:
    m = Model()
    x = m.integer("x", lb=0, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * y <= 20)
    m.maximize(x * y + x)
    return m


CASES = [
    ("gdp.bigm", _gdp, 3.0, 9.0),
    ("gdp.mbigm", _gdp, 3.0, 9.0),
    ("gdp.hull", _gdp, 3.0, 9.0),
    ("gdp.bound_pretransformation", _pretransformable, 4.0, 7.0),
    ("integer.bilinear", _product, 8.0, 24.0),
    ("integer.multilinear", _product, 8.0, 24.0),
]


@pytest.mark.parametrize("name, build, before, after", CASES, ids=[c[0] for c in CASES])
def test_widening_a_bound_after_a_transformation_is_refused(name, build, before, after):
    out = dt.create_using(name, build())
    r = out.solve(time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(before, abs=1e-4)
    out._variables[0].ub = np.asarray(6.0)
    with pytest.raises(ValueError, match=WIDER):
        out.solve(time_limit=30)
    # The original model is not pinned: it is transformed again on every solve.
    m = build()
    m.solve(time_limit=30)
    m._variables[0].ub = np.asarray(6.0)
    assert m.solve(time_limit=30).objective == pytest.approx(after, abs=1e-4)


def test_narrowing_a_bound_after_a_transformation_still_solves():
    out = dt.create_using("gdp.bigm", _gdp())
    out._variables[1].ub = np.asarray(0.5)
    r = out.solve(time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(2.5, abs=1e-4)


def test_box_record_survives_apply_to_and_serialization():
    m = _gdp()
    dt.apply_to("gdp.bigm", m)
    back = ser.loads(ser.dumps(m))
    for model in (m, back):
        model._variables[0].ub = np.asarray(6.0)
        with pytest.raises(ValueError, match=WIDER):
            model.solve(time_limit=30)


def test_box_record_is_per_element_for_mixed_bounds():
    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=np.array([2.0, 5.0]))
    m.either_or([[x[0] + x[1] <= 2], [x[0] - x[1] >= 1]])
    m.maximize(dm.sum(x))
    out = dt.create_using("gdp.bigm", m)
    out._variables[0].ub = np.array([3.0, 5.0])  # still inside the largest old bound
    with pytest.raises(ValueError, match=r"'x\[0\]' " + WIDER):
        out.solve(time_limit=30)


def test_a_pass_with_nothing_to_do_records_nothing():
    m = Model()
    x = m.continuous("x", lb=0, ub=2)
    m.maximize(x)
    out = dt.create_using("gdp.bigm", m)
    out._variables[0].ub = np.asarray(6.0)
    assert out.solve(time_limit=30).objective == pytest.approx(6.0, abs=1e-6)


def test_pretransform_pins_only_the_bounds_its_rows_contain():
    m = _pretransformable()  # rows bound x (upper missing in disjunct 2) and y
    z = m.continuous("z", lb=0, ub=1)
    m.maximize(m._variables[0] + m._variables[1] + z)
    bound_pretransform(m)
    z.ub = np.asarray(2.0)
    assert m.solve(time_limit=30).objective == pytest.approx(6.0, abs=1e-4)


@pytest.mark.parametrize("value, build_sense", [(3.0, "max"), (5.0, "min")])
def test_epigraph_lift_refuses_a_changed_parameter(value, build_sense):
    # Certified 2 (true 6) and ``infeasible`` (true optimum 5) before.
    m = Model()
    x = m.continuous("x", lb=0, ub=2)
    p = m.parameter("p", value=1.0)
    if build_sense == "max":
        m.maximize(dm.minimum(p * x, 3 * x))
    else:
        m.subject_to(x >= 1)
        m.minimize(dm.maximum(p * x, 0.5 * x))
    out = dt.create_using("nonsmooth.epigraph", m)
    assert out.solve(time_limit=30).gap_certified
    out._parameters[0].value = value
    with pytest.raises(ValueError, match="'p' has changed since"):
        out.solve(time_limit=30)
    p.value = value
    assert m.solve(time_limit=30).objective == pytest.approx(6.0 if value == 3.0 else 5.0, abs=1e-4)


def test_iis_on_atan2_and_piecewise_models():
    m = Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=1, ub=2)
    m.subject_to(dm.atan2(y, x) <= 1.5)
    m.subject_to(x + y >= 9)
    r = compute_iis(m, time_limit=10)
    assert r.constraints == [m._constraints[1]] or r.constraints[0] is m._constraints[1]
    assert {(v.name, s) for v, s in r.variable_bounds} == {("x", "upper"), ("y", "upper")}
    assert len(m._atan2_preconditions) == 1  # restored

    m = Model()
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(m.piecewise(x, [0, 1, 2], [0, 3, 1]) <= 5)
    m.subject_to(x >= 9)
    r = compute_iis(m, time_limit=10)
    assert len(r) == 2 and [(v.name, s) for v, s in r.variable_bounds] == [("x", "upper")]
    assert len(m._piecewise_domains) == 1


def test_iis_keeps_a_bound_an_atan2_row_needs():
    # atan2(y, x) <= -2 needs x < 0; on x in [1, 3] it is infeasible. The bound that
    # fixed the rewrite's sign must stay in the IIS, and minimality is not claimed.
    m = Model()
    x = m.continuous("x", lb=1, ub=3)
    y = m.continuous("y", lb=-2, ub=2)
    m.subject_to(dm.atan2(y, x) <= -2)
    r = compute_iis(m, time_limit=10)
    assert ("x", "lower") in {(v.name, s) for v, s in r.variable_bounds}
    assert len(r.constraints) == 1 and not r.proven_irreducible


def _eight_points() -> Model:
    m = Model()
    a = m.integer("a", lb=-2, ub=1)
    b = m.integer("b", lb=0, ub=1)
    m.subject_to(dm.maximum(a - 2 * b - 0.7947, a + 0.5 * b - 1) >= -1.5733)
    m.subject_to(dm.minimum(1.5006 * a + 2 * b, -a - b + 1.7354) <= -0.3997)
    m.minimize(a)
    return m


@pytest.mark.usefixtures("python_routes")
def test_a_failed_node_with_integers_left_is_split_not_dropped(monkeypatch):
    assert _eight_points().solve(time_limit=30).status == "infeasible"
    # The LP relaxation proves this model by itself, with or without the split. Nodes
    # fail, and the split is what decides, on the route without it.
    monkeypatch.setenv("DISCOPT_INTRINSIC_INT_LP", "0")
    assert _eight_points().solve(time_limit=30).status == "infeasible"
    monkeypatch.setenv("DISCOPT_FAILED_NODE_INT_SPLIT", "0")
    assert _eight_points().solve(time_limit=30).status == "unknown"
