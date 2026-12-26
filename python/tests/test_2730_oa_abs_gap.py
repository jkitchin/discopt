"""#2730: ``abs_gap_tolerance`` is honoured by OA / LP-NLP-BB, not a route veto.

#1323 protected callers with a blanket exclusion: any explicit value, even the
1e-6 the family already used, sent a convex MINLP away from ``mip-nlp`` to the
convex kernel. The family now reads the request in every stopping test
(``_gap.requested_abs_gap``), so the route is chosen as without the option.
"""

import math
import warnings

import pytest
from discopt.modeling import Model
from discopt.solvers import _gap
from discopt.solvers.milp_simplex import _lazy_gap_kwargs
from discopt.solvers.oa import _compute_gap

# These look inside the convex route that the Rust crate stands in for (#2914).
pytestmark = pytest.mark.usefixtures("other_routes")


@pytest.mark.parametrize(
    "atol, closed",
    [(None, True), (1e-6, True), (1e-5, True), (1e-8, False), (0.0, False)],
)
def test_near_zero_pair_closes_only_on_the_requested_absolute_arm(atol, closed):
    # incumbent 0, valid bound -5e-7 (minimisation): relative gap 1.
    with _gap.requested_abs_gap_scope(atol):
        g = _compute_gap(-5e-7, 0.0)
    assert (g <= 1e-4) is closed, g


def test_shifted_pair_closes_on_the_relative_arm_whatever_the_request():
    with _gap.requested_abs_gap_scope(0.0):
        assert _compute_gap(1e6 - 5e-7, 1e6) <= 1e-4


def test_a_loose_request_does_not_widen_the_crossed_bound_allowance():
    # Bound 1.0 above incumbent 0.0 is materially crossed: never "closed".
    with _gap.requested_abs_gap_scope(1e4):
        assert _compute_gap(1.0, 0.0) == 1.0
    # ... while an ordered pair 1.0 apart closes under that request.
    with _gap.requested_abs_gap_scope(1e4):
        assert _compute_gap(0.0, 1.0) == 0.0


def test_scope_is_restored_and_none_inherits():
    assert _gap.requested_abs_gap() == _gap.GAP_ABS_TOL
    with _gap.requested_abs_gap_scope(1e-9):
        with _gap.requested_abs_gap_scope(None):
            assert _gap.requested_abs_gap() == 1e-9
    assert _gap.requested_abs_gap() == _gap.GAP_ABS_TOL


@pytest.mark.parametrize("bad", [-1e-6, math.nan, math.inf])
def test_invalid_requests_are_refused(bad):
    with pytest.raises(ValueError):
        with _gap.requested_abs_gap_scope(bad):
            pass


def test_master_tolerances_follow_the_request(monkeypatch):
    monkeypatch.delenv("DISCOPT_OA_MASTER_GAP_SCALED", raising=False)
    # Below unit scale the OA master's window is the loop's absolute arm.
    assert _gap.master_gap_tolerance(1e-4, 1e-3) == pytest.approx(1e-6 / 1.0)
    with _gap.requested_abs_gap_scope(0.0):
        assert _gap.master_gap_tolerance(1e-4, 1e-3) == pytest.approx(1e-7)
        assert _lazy_gap_kwargs()["abs_gap_tol"] == 0.0
    with _gap.requested_abs_gap_scope(1e-5):
        assert _lazy_gap_kwargs()["abs_gap_tol"] == 1e-5
    assert _lazy_gap_kwargs()["abs_gap_tol"] == _gap.GAP_ABS_TOL


def test_master_gap_scaled_opt_out_is_unchanged(monkeypatch):
    monkeypatch.setenv("DISCOPT_OA_MASTER_GAP_SCALED", "0")
    with _gap.requested_abs_gap_scope(0.0):
        assert _gap.master_gap_tolerance(1e-4, 1e-3) == 1e-4
        assert _lazy_gap_kwargs() == {}


def _issue_model():
    m = Model()
    t = m.continuous("t", lb=0, ub=2)
    b = m.binary("b")
    d = 0.25
    m.subject_to(t - d * (1 - b) <= 1 + d / 4)
    m.subject_to(t + 4 * d * (1 - b) <= 1 + 4 * d)
    m.subject_to(t**2 <= 2)
    m.maximize(t)
    return m


@pytest.mark.smoke
@pytest.mark.parametrize("atol", [0.0, 1e-8, 1e-6, 1e-3])
def test_an_explicit_value_selects_the_same_route_as_none(atol):
    base = _issue_model().solve(threads=1, time_limit=15, gap_tolerance=1e-4)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*abs_gap_tolerance.*")
        r = _issue_model().solve(
            threads=1, time_limit=15, gap_tolerance=1e-4, abs_gap_tolerance=atol
        )
    route = (base.algorithm_route or "").split(":")[0]
    assert route.startswith("mip-nlp"), base.algorithm_route
    assert (r.algorithm_route or "").split(":")[0] == route
    assert r.status == "optimal" and r.objective == pytest.approx(1.0625, abs=1e-6)


@pytest.mark.parametrize(
    "atol, method, kw, dropped",
    [
        (None, "fp", {}, False),
        (1e-3, "oa", {}, False),
        (1e-3, "ecp", {}, False),
        (1e-3, "lp_nlp_bb", {"milp_solver": "highs"}, False),
        (0.0, "lp_nlp_bb", {}, False),
        (1e-3, "fp", {}, True),
        (1e-3, "goa", {}, False),  # honoured since #2734
        (1e-3, "oa", {"milp_solver": "gurobi"}, True),
        (1e-3, "oa", {"mip_nlp_profile": "shot"}, True),
    ],
)
def test_unhonoured_combinations(atol, method, kw, dropped):
    from discopt.solver import _mip_nlp_abs_gap_unhonoured

    assert _mip_nlp_abs_gap_unhonoured(atol, method, kw) is dropped


@pytest.mark.parametrize("entry", ["solve_oa", "solve_lp_nlp_bb"])
def test_each_entry_point_puts_the_request_in_force(monkeypatch, entry):
    """The request reaches the method itself: a helper once took the wrapper's place."""
    from discopt.solvers import oa

    class Reached(Exception):
        pass

    def decompose(*args, **kwargs):
        assert _gap.requested_abs_gap() == 1e-9
        raise Reached

    monkeypatch.setattr(oa, "_decompose_model", decompose)
    m = Model("m")
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.5) ** 2)
    with pytest.raises(Reached):
        getattr(oa, entry)(m, abs_gap_tolerance=1e-9)
