"""Functional coverage of solve_model dispatch branches (#87).

Each test solves a 1-4 variable model end-to-end through a specific
``solve_model`` option path (non-smooth routing, warm starts, spatial-B&B
callbacks, heuristic toggles) and asserts the mathematically known optimum,
so the branch is verified — not merely executed. Every solve is seconds or
less.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.callbacks import CutResult
from discopt.modeling.core import Model
from discopt.solver import FeasibilityCallbackError

pytestmark = pytest.mark.smoke


def _bilinear_binary_model():
    """Nonconvex bilinear MINLP routed through the spatial batch B&B."""
    m = Model("spatial_mi")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    b = m.binary("b")
    m.subject_to(x * y >= 1.0)
    m.subject_to(x + y <= 4.0 + b)
    m.minimize(x + y + 2.0 * b)
    return m, x, y, b


@pytest.mark.xfail(
    strict=True,
    reason="regression of the route removal: the Rust convex route's one local solve "
    "bounds -2.0 against 0 ('feasible'); main certified it on the Python convex-NLP route",
)
def test_nonsmooth_abs_objective_routes_and_certifies():
    # Regression probe for #739 (fixed on main): the sampled linearity check
    # must not misroute abs() models to the LP fast path.
    # min |x| over a box straddling 0: a smooth NLP oscillates at the kink;
    # the non-smooth router must send this to the spatial B&B and certify 0.
    m = Model("absmin")
    x = m.continuous("x", lb=-1.0, ub=2.0)
    m.minimize(abs(x))
    res = m.solve(time_limit=60.0)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(0.0, abs=1e-6)


def test_nonsmooth_abs_constraint_certifies():
    # Regression probe for #739 (fixed on main): the abs() constraint must
    # not be silently linearized/dropped.
    # min x s.t. |x| <= 0.5 -> optimum -0.5.
    m = Model("abscon")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    m.subject_to(abs(x) <= 0.5)
    m.minimize(x)
    res = m.solve(time_limit=60.0)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(-0.5, abs=1e-5)


def test_warm_start_initial_solution_on_minlp():
    m, x, y, b = _bilinear_binary_model()
    # Feasible warm start: x=1, y=1, b=0 (x*y=1 >= 1, x+y=2 <= 4).
    res = m.solve(initial_solution={x: 1.0, y: 1.0, b: 0.0}, time_limit=60.0)
    assert res.status in ("optimal", "feasible")
    # Optimum: b=0 and x*y=1 with min x+y -> x=y=1, objective 2.
    assert res.objective == pytest.approx(2.0, abs=1e-4)


def test_warm_start_used_as_incumbent():
    m, x, y, b = _bilinear_binary_model()
    res = m.solve(
        initial_solution={x: 1.0, y: 1.0, b: 0.0},
        use_start_as_incumbent=True,
        time_limit=60.0,
    )
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(2.0, abs=1e-4)


def test_lazy_constraints_on_spatial_batch_loop():
    # Regression probe for #740 (fixed on main): heuristic incumbents must be
    # screened against user lazy constraints.
    # Reject b=0 solutions via a lazy cut b >= 1: the certified optimum then
    # moves to the b=1 branch (x=y=1, objective 4).
    m, x, y, b = _bilinear_binary_model()
    calls = []

    def lazy(ctx, model):
        calls.append(ctx.node_bound)
        xs = ctx.x_relaxation
        if xs is not None and xs[2] < 0.5:
            return [CutResult(terms=[(b, 1.0)], sense=">=", rhs=1.0)]
        return None

    res = m.solve(lazy_constraints=lazy, time_limit=120.0)
    assert calls, "lazy constraint callback must run at integer-feasible nodes"
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(4.0, abs=1e-4)
    assert res.x["b"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("cone_detect", [None, "0"], ids=["default", "written_form"])
def test_incumbent_callback_veto_on_spatial_batch_loop(monkeypatch, cone_detect):
    # Regression probe for #740 (fixed on main): a vetoed incumbent must never
    # be returned, whatever path found it.
    # Vetoing every b=0 incumbent forces the accepted optimum to b=1.
    # ``written_form`` keeps the nonconvex spatial loop, which branches past a
    # vetoed point. ``default``: since #2387 ``x * y >= 1`` on this nonnegative
    # box is a proven rotated cone, so the model is certified convex and its
    # root point is integral. Vetoing it used to fathom the whole tree (status
    # ``unknown``); a vetoed node with an unfixed integer is now split on it.
    if cone_detect is None:
        monkeypatch.delenv("DISCOPT_QUAD_CONE_DETECT", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", cone_detect)
    m, x, y, b = _bilinear_binary_model()
    vetoed = []

    def incumbent_cb(ctx, model, sol):
        if sol["b"] < 0.5:
            vetoed.append(dict(sol))
            return False
        return True

    res = m.solve(incumbent_callback=incumbent_cb, time_limit=120.0)
    assert vetoed, "incumbent callback must be consulted"
    assert res.status in ("optimal", "feasible")
    assert res.x["b"] == pytest.approx(1.0, abs=1e-5)
    assert res.objective == pytest.approx(4.0, abs=1e-4)


def test_veto_of_an_integral_convex_root_branches_instead_of_fathoming():
    # #2387 review. Convex as written, so B&B fathoms an integral NLP point: the
    # root's point has b=0 and is vetoed. The bare veto used to sentinel the
    # root, the tree drained and the solve reported ``unknown`` with no point,
    # although b=1 holds acceptable points. A vetoed node with an unfixed
    # integer is now split on it: the b=0 child is vetoed again (non-rigorously
    # fathomed, so no certificate), and the b=1 child yields 4 - sqrt(2) + 2.
    m = dm.Model("veto_convex_root")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    b = m.binary("b")
    m.subject_to((x - 2) ** 2 + (y - 2) ** 2 <= 1.0)
    m.subject_to(x + y <= 3.5 + b)
    m.minimize(x + y + 2 * b)
    vetoed = []

    def incumbent_cb(ctx, model, sol):
        if sol["b"] < 0.5:
            vetoed.append(dict(sol))
            return False
        return True

    res = m.solve(incumbent_callback=incumbent_cb, time_limit=120.0)
    assert vetoed, "incumbent callback must be consulted"
    assert res.status == "feasible"  # the b=0 region was vetoed, never proved empty
    assert not res.gap_certified
    assert res.x["b"] == pytest.approx(1.0, abs=1e-5)
    assert res.objective == pytest.approx(6.0 - 2.0**0.5, abs=1e-4)


def test_veto_split_column_picks_an_unfixed_integer_and_covers_the_box():
    from discopt.solver import _veto_split_column

    # Columns 1 (fixed) and 2 (free) are integers; 0 is continuous.
    sol = np.array([0.3, 2.0, 3.0])
    lb = np.array([0.0, 2.0, 0.0])
    ub = np.array([1.0, 2.0, 3.0])
    # v = 3 is the top of the box, so the hint goes below it: x <= 2 / x >= 3.
    assert _veto_split_column(sol, lb, ub, [1], [2]) == (2, 2.5)
    lb2 = lb.copy()
    lb2[2] = 3.0
    assert _veto_split_column(sol, lb2, ub, [1], [2]) is None  # every integer fixed
    inf = np.array([0.0, -np.inf, 0.0])
    got = _veto_split_column(np.array([0.0, -4.0, 0.0]), inf, ub, [1], [1])
    assert got == (1, -3.5)


def test_incumbent_callback_exception_refuses_the_result():
    # #1436. This previously asserted the soft-fail contract (INT-1/#413) --
    # "logged and ignored; the solve still certifies the true optimum". It does
    # certify 2.0 here, but only because nothing in THIS model depends on the
    # callback: an incumbent callback exists to veto points, so a failed veto
    # means the incumbent was accepted unvetted. On a model where the callback is
    # the only thing excluding a point, the same soft-fail certified the excluded
    # point as a global optimum (measured: -6.0 at x=y=3 where the enforced
    # optimum is -2.0, gap_certified=True).
    #
    # The dispatch-path coverage this test exists for is kept below, on the same
    # model with no callback.
    m, x, y, b = _bilinear_binary_model()

    def boom(ctx, model, sol):
        raise RuntimeError("user bug")

    with pytest.raises(FeasibilityCallbackError) as exc:
        m.solve(incumbent_callback=boom, time_limit=120.0)
    assert isinstance(exc.value.__cause__, RuntimeError)

    m2, _x, _y, _b = _bilinear_binary_model()
    res = m2.solve(time_limit=120.0)
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(2.0, abs=1e-4)


def test_rens_heuristic_path():
    m, x, y, b = _bilinear_binary_model()
    res = m.solve(rens=True, time_limit=120.0)
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(2.0, abs=1e-4)


def test_subnlp_heuristic_path():
    m, x, y, b = _bilinear_binary_model()
    res = m.solve(subnlp_enabled=True, subnlp_frequency=1, time_limit=120.0)
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(2.0, abs=1e-4)


def test_maximize_bilinear_with_pounce_backend():
    # max x*y s.t. x + y == 1 -> 0.25 at x=y=0.5 (nonconvex, spatial B&B).
    m = Model("maxbil")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(x + y == 1.0)
    m.maximize(x * y)
    res = m.solve(nlp_solver="pounce", time_limit=60.0)
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(0.25, abs=1e-4)


def test_pure_integer_nonconvex_box_search():
    # max x^2 over integer x in [-3, 3]: the integer box-search / rounding
    # machinery must find |x| = 3 (objective 9), not the stationary x = 0.
    m = Model("intbox")
    x = m.integer("x", lb=-3, ub=3)
    m.maximize(x**2)
    res = m.solve(time_limit=60.0)
    assert res.status in ("optimal", "feasible")
    assert res.objective == pytest.approx(9.0, abs=1e-6)


def test_node_callback_receives_progress():
    m, x, y, b = _bilinear_binary_model()
    seen = []

    def node_cb(ctx, model):
        seen.append(ctx.node_count)

    res = m.solve(node_callback=node_cb, time_limit=120.0)
    assert res.status in ("optimal", "feasible")
    assert seen, "node callback must fire during the solve"
