"""An explicit Ipopt request on an install without cyipopt is refused, not served.

Found re-executing ``tutorial_solver_selection.ipynb`` in a container without
cyipopt (#2651 follow-up). ``Model.solve(nlp_solver="ipopt")`` returned answers
anyway: on a small convex MIQP the convex MINLP route's fixed-NLP subsolves raised
``ImportError: cyipopt is required``, were logged at DEBUG and reported
``no_feasible_point``; the solve fell back to the default path, logged "Using Ipopt
(via cyipopt)" and finished on POUNCE in 5 nodes. The notebook's backend table then
labelled POUNCE's numbers "ipopt". The #2205 entry preflight refused only an OpenMP
clash; it now also refuses a missing cyipopt, once and loudly, naming the extra.

cyipopt is blocked with ``sys.modules["cyipopt"] = None`` so the test means the same
thing on machines that have it installed.
"""

from __future__ import annotations

import sys

import discopt.modeling as dm
import pytest


def _small_convex_miqp() -> dm.Model:
    m = dm.Model("small_minlp")
    y = m.binary("y", shape=(2,))
    x = m.continuous("x", shape=(3,), lb=0.0, ub=5.0)
    m.minimize((x[0] - 1) ** 2 + (x[1] - 2) ** 2 + x[2] + 3 * y[0] + 2 * y[1])
    m.subject_to(x[0] + x[1] + y[0] >= 2.0)
    m.subject_to(x[1] + x[2] + y[1] >= 1.5)
    m.subject_to(x[0] + y[0] + y[1] <= 4.0)
    return m


@pytest.fixture
def no_cyipopt(monkeypatch):
    monkeypatch.setitem(sys.modules, "cyipopt", None)


@pytest.mark.smoke
@pytest.mark.parametrize("backend", ["ipopt", "cyipopt"])
def test_explicit_ipopt_without_cyipopt_is_refused(no_cyipopt, backend):
    m = _small_convex_miqp()
    result = None
    with pytest.raises(ModuleNotFoundError, match=r"discopt\[ipopt\]") as exc:
        result = m.solve(nlp_solver=backend, time_limit=30)
    assert exc.value.name == "cyipopt"
    assert f"nlp_solver={backend!r}" in str(exc.value)
    assert result is None


@pytest.mark.smoke
@pytest.mark.usefixtures("python_routes")
def test_default_backend_is_unaffected_without_cyipopt(no_cyipopt):
    """The default (POUNCE) never needs cyipopt: the same model certifies on the
    convex MINLP route in one node."""
    r = _small_convex_miqp().solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.algorithm_route)
    assert r.objective == pytest.approx(0.0, abs=1e-6)
    assert r.algorithm_route.startswith("mip-nlp"), r.algorithm_route
    assert "fell back" not in r.algorithm_route, r.algorithm_route
