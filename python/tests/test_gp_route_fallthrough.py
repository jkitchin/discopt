"""The automatic GP route ends the solve only when it certifies (performance-plan 173).

#2589 sent models whose positivity the rows imply to the log-space GP route, which
returned whatever it got. On nemhaus (MINLPLib), a posynomial objective with every
variable fixed by an equality row, the log-space NLP finds the optimum but cannot
assess its KKT residuals, so it withholds the certificate and reports
``iteration_limit``; the convex-QP route certifies it in 0.5 s, and never ran.
"""

import discopt.gp as gp_mod
import discopt.modeling as dm
import pytest
from discopt.modeling.core import SolveResult


def _nemhaus():
    m = dm.Model("nemhaus")
    x = [m.continuous(f"x{i}", lb=0) for i in range(5)]
    for v in x:
        m.subject_to(v - 1 == 0)
    c = {(0, 2): 2, (0, 3): 4, (0, 4): 3, (1, 2): 6, (1, 3): 2, (1, 4): 3}
    c.update({(2, 3): 5, (2, 4): 3, (3, 4): 3})
    terms = [k * x[i] * x[j] for (i, j), k in c.items()]
    obj = terms[0]
    for t in terms[1:]:
        obj = obj + t  # not sum(): its leading ``0 +`` is not a posynomial term
    m.minimize(obj)
    return m


def test_uncertified_gp_result_falls_through_and_certifies():
    r = _nemhaus().solve(time_limit=30)
    assert r.status == "optimal"
    assert r.gap_certified
    assert r.objective == pytest.approx(31.0, abs=1e-6)
    assert not r.algorithm_route.startswith("gp:")


def _stub(status, monkeypatch, calls):
    real = gp_mod.solve_gp

    def fake(model, **kw):
        calls.append(status)
        r = real(model, **kw)
        return SolveResult(
            status=status,
            objective=r.objective,
            bound=None,
            x=r.x,
            wall_time=r.wall_time,
            gap_certified=False,
            algorithm_route="gp: stubbed",
        )

    monkeypatch.setattr(gp_mod, "solve_gp", fake)


def _declared_gp():
    # A GP by declared bounds: min x + y s.t. x * y >= 1 (as 1/(x y) <= 1).
    m = dm.Model("gp")
    x = m.continuous("x", lb=0.1, ub=10)
    y = m.continuous("y", lb=0.1, ub=10)
    m.subject_to(x ** (-1) * y ** (-1) <= 1)
    m.minimize(x + y)
    return m


@pytest.mark.usefixtures("python_routes")
def test_time_limited_gp_result_is_returned(monkeypatch):
    calls = []
    _stub("time_limit", monkeypatch, calls)
    r = _declared_gp().solve(time_limit=30)
    assert calls == ["time_limit"]
    assert r.algorithm_route == "gp: stubbed"
    assert r.status == "time_limit"


@pytest.mark.usefixtures("python_routes")
def test_iteration_limited_gp_result_falls_through(monkeypatch):
    calls = []
    _stub("iteration_limit", monkeypatch, calls)
    r = _declared_gp().solve(time_limit=30)
    assert calls == ["iteration_limit"]
    assert r.algorithm_route != "gp: stubbed"
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(2.0, abs=1e-4)


@pytest.mark.usefixtures("python_routes")
def test_sum_built_posynomial_is_recognised():
    # ``sum()`` prepends ``0 +``; an exactly-zero term must not make it a signomial.
    from discopt._relax.convexity.posynomial import is_posynomial
    from discopt.gp import classify_gp

    m = dm.Model("sum_gp")
    x = m.continuous("x", lb=0.1, ub=10)
    y = m.continuous("y", lb=0.1, ub=10)
    m.subject_to(x ** (-1) * y ** (-1) <= 1)
    m.minimize(sum([x, y]))
    form = is_posynomial(m._objective.expression, m)
    assert form is not None and len(form.monomials) == 2
    assert classify_gp(m) is not None
    # A nonzero negative term is still a signomial.
    assert is_posynomial(x - 0.5 * y, m) is None
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.algorithm_route.startswith("gp:")
    assert r.objective == pytest.approx(2.0, abs=1e-4)
