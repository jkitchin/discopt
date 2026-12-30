"""An algorithm that the caller names says which of the caller's options it ignores.

Each ``solver=`` route had its own list of the options to warn about, written by hand, and
all of them had fallen behind the signature: ``solver="rust"`` dropped ``rlt`` and
``heuristics`` without a word, ``solver="scip"`` forty options, ``solver="sgo"`` all of
them. The names now come from the signature of ``solve_model`` and one table of what each
route acts on (``solver._ROUTE_HONOURS``).

The second half is about ``nlp_solver``: a name that is no NLP backend must not send a
model to the optional cyipopt, and an accepted name must reach the backend it names.
"""

from __future__ import annotations

import inspect
import math
import warnings

import discopt.modeling as dm
import discopt.solver as solver_mod
import pytest
from discopt import SolverTuning
from discopt.solver import _ROUTE_HONOURS, _SETTLED_BEFORE_ROUTES, solve_model

#: One value other than the default for each option that no route refuses. An option of
#: ``solve_model`` that is missing here fails ``test_the_options_below_cover_the_signature``.
OPTIONS = {
    "gap_tolerance": 1e-3,
    "abs_gap_tolerance": 1e-5,
    "threads": 2,
    "deterministic": True,
    "batch_size": 8,
    "strategy": "depth_first",
    "max_nodes": 5000,
    "ipopt_options": {"tol": 1e-7},
    # Not "ipm": that is an alias of the default "pounce", resolved at entry.
    "nlp_solver": "simplex",
    "sparse": True,
    "cutting_planes": True,
    "psd_cuts": True,
    "rlt_cuts": True,
    "rlt": False,
    "cuts": "none",
    "mccormick_bounds": "lp",
    "decomposition_structure": object(),
    "record_decomposition": True,
    "lagrangian_bound": True,
    "lagrangian_frequency": 2,
    "lagrangian_method": "bundle",
    "dantzig_wolfe_options": {"a": 1},
    "skip_convex_check": True,
    "nlp_bb": False,
    "presolve": False,
    "presolve_polynomial": True,
    "presolve_reverse_ad": True,
    "in_tree_presolve_stride": 4,
    "eigenvalue_root_bound": True,
    "subnlp_enabled": False,
    "subnlp_backend": "pounce",
    "subnlp_frequency": 5,
    "subnlp_max_calls": 3,
    "subnlp_options": {"max_iter": 10},
    "root_cut_rounds": 1,
    "root_cut_max": 5,
    "_lns_enabled": False,
    "rens": False,
}
#: Refused by some routes, or in another spelling above; the reason stands beside each.
NOT_IN_OPTIONS = {
    "pounce_options",  # the other name of ``ipopt_options``
    "initial_point",  # ``Model.solve(initial_solution=)``, below
    "warm_start",
    "gdp_method",  # with a model that has a disjunction, in the routes' own tests
    "decomposition",  # a route of its own
    "node_callback",
    "cut_callback",
    "lazy_constraints",
    "incumbent_callback",
    "partitions",  # retired: refused everywhere
    "use_learned_relaxations",
    "relaxation_arithmetic",
    "milp_backend",  # for an LP or MILP only
    "milp_cuts",
    "branching_rule",
    "pounce_scaling",
}


def _two(m, integer):
    x = m.continuous("x", lb=0.5, ub=4)
    y = m.integer("y", lb=1, ub=4) if integer else m.continuous("y", lb=0.5, ub=4)
    return x, y


def _nonconvex():
    m = dm.Model("nonconvex")
    x = m.continuous("x", lb=-2, ub=3)
    y = m.integer("y", lb=0, ub=3)
    m.minimize(x**4 - 3 * x**2 + x * y)
    m.subject_to(x + y <= 2)
    return m


def _geometric(integer=False):
    m = dm.Model("geometric")
    x, y = _two(m, integer)
    m.minimize(x / y + y)
    m.subject_to(1 / x <= 1)
    return m


def _signomial():
    m = dm.Model("signomial")
    x, y = _two(m, False)
    m.minimize(x / y + y - x * y**0.5)
    m.subject_to(1 / x <= 1)
    return m


def _continuous():
    m = dm.Model("continuous")
    x, y = _two(m, False)
    m.minimize((x - 1) ** 2 + dm.exp(y))
    m.subject_to(x + y >= 2)
    return m


ROUTES = {
    "rust": pytest.param("rust", _nonconvex, marks=pytest.mark.requires_rust_solver),
    "direct": pytest.param("direct", _nonconvex),
    "surrogate": pytest.param("surrogate", _nonconvex),
    "amp": pytest.param("amp", _nonconvex),
    "gp": pytest.param("gp", _geometric),
    "gp-minlp": pytest.param("gp-minlp", lambda: _geometric(integer=True)),
    "sgo": pytest.param("sgo", _signomial),
    "mip-nlp": pytest.param("mip-nlp", _nonconvex),
    "pounce": pytest.param("pounce", _continuous),
}
#: What keeps a search without a bound short.
SHORT = {"direct": {"max_evals": 60}, "surrogate": {"max_evals": 6, "n_initial": 4}}


def _messages(solve):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        solve()
    return [str(w.message) for w in rec if " ignores " in str(w.message)]


def _named(message):
    """The option names in ``... ignores a, b, c: why`` (or ``... options: a, b, c``)."""
    head, _, rest = message.partition(" ignores ")
    assert head
    if rest.startswith("solve_model options: "):
        rest = rest[len("solve_model options: ") :]
    return set(rest.split(":")[0].split(", "))


def test_the_options_below_cover_the_signature():
    params = set(inspect.signature(solve_model).parameters)
    assert set(OPTIONS) | NOT_IN_OPTIONS | _SETTLED_BEFORE_ROUTES == params


@pytest.mark.parametrize("route", sorted(_ROUTE_HONOURS))
def test_what_a_route_honours_exists(route):
    params = set(inspect.signature(solve_model).parameters)
    assert _ROUTE_HONOURS[route] - params <= {"gauss_newton", "heuristics", "tuning"}


@pytest.mark.parametrize("route, build", ROUTES.values(), ids=ROUTES)
def test_every_ignored_option_is_named_once(route, build):
    honours = _ROUTE_HONOURS[route]
    ignored = {k: v for k, v in OPTIONS.items() if k not in honours}
    assert len(ignored) >= 25
    found = _messages(
        lambda: build().solve(
            solver=route, time_limit=20, gauss_newton=True, **ignored, **SHORT.get(route, {})
        )
    )
    assert len(found) == 1, found
    also = set() if "gauss_newton" in honours else {"gauss_newton"}
    assert _named(found[0]) == set(ignored) | also


@pytest.mark.parametrize("route, build", ROUTES.values(), ids=ROUTES)
def test_a_plain_call_names_nothing(route, build):
    how = SHORT.get(route, {})
    assert _messages(lambda: build().solve(solver=route, time_limit=20, **how)) == []


@pytest.mark.requires_rust_solver
@pytest.mark.parametrize(
    "how, named",
    [
        ({"heuristics": {"rins": False}}, {"heuristics"}),
        ({"tuning": SolverTuning(heur_rins="off")}, {"heuristics"}),
        ({"tuning": SolverTuning(rlt_quad=False)}, {"tuning"}),
        ({"obbt_at_root": False}, {"obbt_at_root"}),
        ({"ipopt_options": {}, "highs_options": {}, "subnlp_options": {}}, None),
        ({"rlt": "auto", "threads": 2, "max_nodes": 500, "presolve": True}, None),
    ],
)
def test_the_rust_route(how, named):
    found = _messages(lambda: _nonconvex().solve(solver="rust", time_limit=20, **how))
    assert [_named(f) for f in found] == ([] if named is None else [named])


def test_the_scip_route_names_what_it_drops():
    pytest.importorskip("pyscipopt")
    found = _messages(
        lambda: _nonconvex().solve(solver="scip", time_limit=20, rlt=False, subnlp_enabled=False)
    )
    assert [_named(f) for f in found] == [{"rlt", "subnlp_enabled"}]


def test_a_point_that_no_one_starts_from_is_named():
    m = _geometric()
    start = {v: 1.0 for v in m._variables}
    found = _messages(lambda: m.solve(solver="gp", time_limit=20, initial_solution=start))
    assert [_named(f) for f in found] == [{"initial_solution"}]


def test_a_decomposition_names_what_it_ignores():
    m = dm.Model("two_stage")
    y = m.binary("y")
    x = m.continuous("x", 2, lb=0, ub=10)
    m.minimize(2 * y + x[0] + x[1])
    m.subject_to(x[0] + x[1] >= 3)
    m.subject_to(x[0] <= 5 * y)
    m.subject_to(x[1] <= 5 * y)
    found = _messages(lambda: m.solve(decomposition="benders", rlt=False, max_nodes=50))
    assert [_named(f) for f in found] == [{"rlt"}]


def test_a_native_gdp_method_names_what_it_ignores():
    m = dm.Model("either_or")
    x = m.continuous("x", lb=0, ub=10)
    m.minimize((x - 5) ** 2)
    m.either_or([[x <= 2], [x >= 9]], name="d")
    found = _messages(lambda: m.solve(gdp_method="loa", time_limit=20, rlt=False, max_nodes=50))
    assert [_named(f) for f in found] == [{"rlt"}]


@pytest.mark.parametrize("how", [{"nlp_bb": True}, {"decomposition": "benders"}])
def test_gurobi_does_not_give_way_to_another_algorithm(how):
    # Both ran the other algorithm, and nothing said that Gurobi had not.
    with pytest.raises(ValueError, match="name different algorithms"):
        _nonconvex().solve(solver="gurobi", **how)


# --- nlp_solver ------------------------------------------------------------------------


@pytest.fixture
def no_cyipopt(monkeypatch):
    """An install without the optional cyipopt, whether or not this one has it."""
    import discopt.solvers.nlp_ipopt as nlp_ipopt

    def refuse(*args, **kwargs):
        raise AssertionError("cyipopt was asked for")

    monkeypatch.setattr(nlp_ipopt, "solve_nlp", refuse)


@pytest.mark.parametrize("nlp_solver", ["simplex", "sparse_ipm", "ipm"])
@pytest.mark.parametrize(
    "build, solver, optimum",
    [
        (_continuous, None, 0.25 + math.exp(0.5)),
        (_continuous, "bb", 0.25 + math.exp(0.5)),
        (_geometric, None, 2.0),
        (_geometric, "gp", 2.0),
        (lambda: _geometric(integer=True), "gp-minlp", 2.0),
    ],
)
def test_a_name_that_is_no_nlp_backend_runs_pounce(no_cyipopt, build, solver, optimum, nlp_solver):
    res = build().solve(solver=solver, nlp_solver=nlp_solver, time_limit=20)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(optimum, abs=1e-5)


def test_direct_refines_with_pounce_under_simplex(no_cyipopt, caplog):
    _continuous().solve(solver="direct", nlp_solver="simplex", max_evals=60, time_limit=20)
    assert "local refinement raised" not in caplog.text


@pytest.mark.requires_cyipopt
def test_cyipopt_is_ipopt_at_the_nodes_too(monkeypatch):
    calls = []
    real = solver_mod._solve_node_nlp_ipopt
    monkeypatch.setattr(
        solver_mod, "_solve_node_nlp_ipopt", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    m = dm.Model("convex")
    x, y = m.integer("x", lb=-2, ub=3), m.continuous("y", lb=-2, ub=3)
    m.minimize(dm.exp(x) + y**2 - y + (x - 1.3) ** 2)
    m.subject_to(x + y >= 1)
    res = m.solve(nlp_solver="cyipopt", nlp_bb=True, time_limit=20)
    assert res.status == "optimal"
    assert calls
