"""Reading affine rows must not run a ``dm.external`` callback outside its box.

``exact_affine_rows`` (#2788) reads each affine row's constant and coefficients at the
origin. On a tape with holes, evaluating the constraints there also called every
external function at ``x = 0``, which can lie outside every variable's box. Measured on
``docs/notebooks/external_greybox_pipeline.ipynb`` at ``422e1e913``: a Colebrook
friction factor with ``D`` in ``[0.08, 0.5]`` divided by ``D = 0`` and the
``solver="mip-nlp"`` solve raised ``ZeroDivisionError`` from inside
``oa._decompose_model``. v0.17.0 returned ``unknown`` on the same cell. The evaluator now
gives the probe its values with every hole output NaN, so no callback runs, and a row
that does read a hole comes back non-finite and stays nonlinear.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.tangent_rounding import exact_affine_objective, exact_affine_rows
from discopt._tape_nlp_evaluator import make_evaluator

LB, UB = 0.5, 2.0


def _model(calls):
    def f(x):
        x = np.asarray(x, dtype=float)
        calls.append(x.copy())
        if np.any(x <= 0.0):
            raise ZeroDivisionError(f"log called outside its domain at {x}")
        return np.log(x)

    def hess(x):
        h = np.zeros((2, 2, 2))
        h[0, 0, 0], h[1, 1, 1] = -1.0 / np.asarray(x, dtype=float) ** 2
        return h

    ext = dm.external(
        f, jac=lambda x: np.diag(1.0 / np.asarray(x)), hess=hess, shape=(2,), name="lg"
    )
    m = dm.Model("hole_affine")
    x = m.continuous("x", shape=(2,), lb=LB, ub=UB)
    y = m.continuous("y", lb=-3.0, ub=3.0)
    m.subject_to(dm.sum(x) + 2.0 * y <= 3.5, name="affine_sum")  # the #2788 reader's row
    m.subject_to(ext(x)[0] + y >= -1.0, name="reads_the_hole")
    m.minimize(x[0] + 3.0 * y - 1.0)
    return m, x


def test_affine_rows_are_read_without_calling_the_external():
    calls: list = []
    m, _ = _model(calls)
    ev = make_evaluator(m)
    assert getattr(ev, "_holes", None), "the model must put a hole on the tape"
    calls.clear()
    rows = exact_affine_rows(ev)
    obj = exact_affine_objective(ev, m._objective.expression)
    assert calls == [], f"external called at {calls}"
    # Exactly the affine row, with its exact data; the hole row stays nonlinear.
    assert sorted(rows) == [0]
    cols, vals, const = rows[0]
    dense = np.zeros(3)
    dense[cols] = vals
    np.testing.assert_array_equal(dense, [1.0, 1.0, 2.0])
    assert const == -3.5
    assert obj is not None
    np.testing.assert_array_equal(obj[0], [1.0, 0.0, 3.0])
    assert obj[1] == -1.0


def test_the_mip_nlp_route_never_calls_the_external_outside_its_box():
    calls: list = []
    m, x = _model(calls)
    z = m.binary("z")
    m.subject_to(x[0] <= UB - (UB - LB) * 0.5 * z)
    res = m.solve(solver="mip-nlp", time_limit=30)
    # An interior-point NLP may step a hair past a bound (Ipopt's bound_relax_factor);
    # the defect was a call at the origin, far outside it.
    tol = 1e-6 * (1.0 + UB)
    outside = [c for c in calls if np.any(c < LB - tol) or np.any(c > UB + tol)]
    assert calls, "the solve must have evaluated the external"
    assert outside == [], outside
    assert res.status in ("optimal", "feasible", "unknown", "time_limit")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
