"""The native kernel must verify its incumbent against the pre-reform model (#1522).

MINLPLib ``prob09`` (``min t`` s.t. ``100*(y - x**2)**2 + (1 - x)**2 - t == 0``) is
factorably lifted before the native spatial kernel sees it: the square is
distributed into ``100*y*y - 200*_fr_aux*y + 100*x**4`` with ``_fr_aux = x**2``. The
kernel's #789 check ran ``verify_point`` on that LIFT only. On the lifted row the
term magnitudes are ~450, where the source row's are ~2, and ``verify_point``'s
allowance ``ABS_TOL * max(1, term scale)`` grows with them. So a point with a
1.6e-4 residual on the source row was allowed 4.5e-4 on the lifted row. The kernel
reported it (``node_limit``, 100k nodes), and ``warm_start.check_feasibility``
rejected it at its default ``tol=1e-4``.

Before the fix, :func:`test_node_limit_incumbent_passes_check_feasibility` returned
the kernel's incumbent at obj ~0.011 with ``|e1| > 1e-4``.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import warm_start
from discopt._relax.factorable_reform import factorable_reformulate
from discopt.modeling.core import Model
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.unit

# The incumbent the issue reported: obj 0.0033565, |e1| = 1.5976e-4.
_X, _Y = 1.03088, 1.05765
_E1_RESIDUAL = 1.5976e-4


def _prob09() -> Model:
    m = Model("prob09")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    t = m.continuous("t", lb=-100, ub=100)
    m.subject_to(100 * (y - x**2) ** 2 + (1 - x) ** 2 - t == 0, name="e1")
    m.minimize(t)
    return m


def _prob09_multiplied_out() -> Model:
    """``_prob09`` with ``e1``'s square multiplied out, for the lift's own test.

    ``DISCOPT_LIFT_EVEN_SUM_POWERS`` (#2994) keeps ``(y - x**2) ** 2`` whole, and
    with nothing else to lift the pass leaves ``_prob09`` at its 3 columns. This
    is the body the pass built from the square before #2994, so the ``x**2``
    column whose allowance the test is about is still appended.
    """
    m = Model("prob09")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    t = m.continuous("t", lb=-100, ub=100)
    m.subject_to(100 * y**2 - 200 * y * x**2 + 100 * x**4 + (1 - x) ** 2 - t == 0, name="e1")
    m.minimize(t)
    return m


def _issue_point() -> tuple[np.ndarray, np.ndarray]:
    """``(source point, lifted point)``: the issue's point, with the aux exact."""
    f = 100 * (_Y - _X**2) ** 2 + (1 - _X) ** 2
    src = np.array([_X, _Y, f - _E1_RESIDUAL])
    return src, np.append(src, _X**2)


def _flat(result, names=("x", "y", "t")) -> np.ndarray:
    return np.array([float(result.x[n]) for n in names])


def test_lift_alone_accepts_a_point_the_source_rejects():
    """The mechanism itself: the lift's scale-keyed allowance covers the residual."""
    src_model = _prob09()
    lifted = factorable_reformulate(_prob09_multiplied_out())
    assert [v.name for v in lifted._variables] == ["x", "y", "t", "_fr_aux_0"]
    src, lift = _issue_point()

    assert verify_point(lifted, lift).ok
    assert not verify_point(src_model, src).ok
    ok, viols = warm_start.check_feasibility(src_model, src)
    assert not ok and any("e1" in v for v in viols)


def test_time_limited_exit_never_reports_a_source_infeasible_point():
    """A clock-limited exit is sound whether or not the kernel reached its root.

    This used to assert ``r.bound is not None`` at ``time_limit=0.5``, which holds
    only if the kernel processes its root inside half a second. Since #2091 made
    role-2 deadlines absolute, the pre-kernel stages spend that same budget, and the
    kernel reaches its root or not by machine speed: measured on ``main`` 4a8a57e,
    one process, 10 solves -- 3 ``optimal`` with bound -1e-12 at 1 node, 7
    ``time_limit`` with no bound at 0 nodes. Both answers are honest. What must hold
    on every exit is that nothing reported is false: no source-infeasible point and
    no bound above the optimum (0). The keep-the-bound rule itself is pinned
    deterministically by the next test.
    """
    r = _prob09().solve(deterministic=True, time_limit=0.5)
    assert r.status in ("optimal", "feasible", "time_limit"), r.status
    if r.bound is not None:
        assert r.bound <= 1e-9, f"bound {r.bound} above the optimum 0"
    if r.x:
        ok, viols = warm_start.check_feasibility(_prob09(), _flat(r))
        assert ok, viols
    else:
        assert r.objective is None


# --------------------------------------------------------------------------- #
# Item 4: why 100k nodes did not close, and the in-tree primal step
# --------------------------------------------------------------------------- #
# The dual side was never the problem: FBBT on the sum of squares gives ``t >= 0``,
# so the kernel's root bound is already the optimum. The kernel's only internal
# incumbents are LP vertices whose lifted terms are McCormick-tight, and on the
# curved valley ``y = x**2`` those appear only on tiny boxes, far from (1, 1): with
# no NLP seed, 100k nodes ended 2.3e-3 above the optimum. ``native_nlp_primal``
# lets the kernel run one verified local NLP from a node's LP point.

FLAG = "DISCOPT_NATIVE_NLP_PRIMAL"

#: The node budget the legacy and the scored spatial rules are compared at (#1970):
#: one budget for both, so "the scored rule closes, the legacy rule does not" is a
#: claim at equal effort. Measured 2026-12-02 at 4,000 nodes: the legacy rule ends at
#: the node limit 7.4e-4 above the optimum on both Devex and DSE dual pricing; the
#: scored rule certifies at 1,977 nodes on Devex and 2,330 on DSE (the default since
#: then; 1,133 when #1970 landed).
RULE_BUDGET = 4000
