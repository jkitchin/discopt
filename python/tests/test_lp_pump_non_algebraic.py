"""The LP feasibility pump declines on a model with a non-algebraic constraint.

The pump projects onto the McCormick relaxation, whose build reads every
constraint's algebraic ``body``. An indicator (``if_then``), disjunctive
(``either_or``) or SOS row has none, so the build raised ``AttributeError``.
Called through ``discopt.heuristics`` that crashed the caller; inside
``Model.solve``'s heuristics-first phase it was logged as ``raised``. It now
declines with the reason, as ``nonconvex_pump`` does (#2469).
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax.lp_feasibility_pump import lp_feasibility_pump as pump_gen


def _if_then_model():
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=0.0, ub=10.0)
    y = m.binary("y", shape=(2,))
    m.minimize((x[0] - 3.0) ** 2 + (x[1] - 4.0) ** 2 + y[0] + y[1])
    m.subject_to(x[0] * x[1] >= 2.0)
    m.if_then(y[0], [x[0] <= 1.0])
    m.if_then(y[1], [x[1] <= 1.0])
    m.subject_to(y[0] + y[1] >= 1)
    return m


def _either_or_model():
    m = dm.Model()
    x = m.continuous("x", lb=0.0, ub=10.0)
    z = m.integer("z", lb=0, ub=5)
    m.minimize((x - 2.5) ** 2 + z)
    m.either_or([[x <= 1.0], [x >= 4.0]])
    m.subject_to(x * z >= 1.0)
    return m


@pytest.mark.smoke
@pytest.mark.parametrize(
    "build, kind",
    [(_if_then_model, "_IndicatorConstraint"), (_either_or_model, "_DisjunctiveConstraint")],
)
def test_public_pump_declines_with_reason(build, kind):
    r = heuristics.lp_feasibility_pump(build(), time_limit=5.0, deterministic=True)
    assert r.status == "declined", (r.status, r.reason)
    assert "non-algebraic" in r.reason and kind in r.reason, r.reason
    assert r.x is None


@pytest.mark.smoke
def test_generator_yields_nothing_and_records_why():
    m = _if_then_model()
    n = 4
    im = np.array([False, False, True, True])
    st: dict = {}
    got = list(
        pump_gen(m, np.zeros(n), np.array([10.0, 10.0, 1.0, 1.0]), im, float("inf"), stats=st)
    )
    assert got == []
    assert "_IndicatorConstraint" in st["stop"]
    assert not st.get("built"), "the relaxation must not be built over dropped rows"
