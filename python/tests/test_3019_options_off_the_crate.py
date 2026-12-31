"""#3015, #3019: which options move a solve off the Rust solver, and that this is said.

``obbt_at_root=True`` is the documented default and moved the solve to the Python tree, and
``False`` did nothing. Every option that moves a solve did so in silence: only
``algorithm_route`` showed another engine with other node counts and bounds.
"""

import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters
from discopt.solver_tuning import SolverTuning

pytestmark = pytest.mark.requires_rust_solver


def _nonconvex():
    m = dm.Model("nonconvex")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.subject_to(x * y >= 0.5)
    m.minimize(x**4 - 3 * x**2 + y**2 + x)
    return m


def _knapsack():
    m = dm.Model("knapsack")
    x = m.binary("x", shape=(5,))
    m.subject_to(3 * x[0] + 4 * x[1] + 2 * x[2] + 5 * x[3] + x[4] <= 8)
    m.maximize(5 * x[0] + 6 * x[1] + 3 * x[2] + 7 * x[3] + x[4])
    return m


def _convex_minlp():
    m = dm.Model("convex_minlp")
    x = m.continuous("x", lb=0, ub=4)
    y = m.binary("y")
    m.minimize((x - 2.5) ** 2 + 3 * y)
    m.subject_to(x <= 1 + 3 * y)
    return m


def _custom():
    """A model that the Rust solver cannot represent."""
    m = dm.Model("custom")
    x = m.continuous("x", lb=0, ub=4)
    m.minimize(dm.custom(lambda v: (v - 1.0) ** 2)(x))
    return m


def _solved(model, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = model.solve(time_limit=60, **options)
    return r, [w for w in caught if "Rust solver" in str(w.message)]


def test_the_default_of_an_option_is_the_same_as_leaving_it_out():
    plain, said = _solved(_nonconvex())
    assert not said and plain.algorithm_route.startswith("rust-")
    for options in ({"obbt_at_root": True}, {"milp_solver": "auto"}, {"add_slack": False}):
        r, said = _solved(_nonconvex(), **options)
        assert not said
        assert r.algorithm_route == plain.algorithm_route
        assert (r.node_count, r.objective, r.bound) == (
            plain.node_count,
            plain.objective,
            plain.bound,
        )


def test_obbt_at_the_root_can_be_switched_off(monkeypatch):
    """The Python tree does what ``False`` asks for; the Rust solver has no such option."""
    import discopt._relax.obbt as obbt

    asked = []
    real = obbt.obbt_tighten_root
    monkeypatch.setattr(
        obbt, "obbt_tighten_root", lambda *a, **k: (asked.append(1), real(*a, **k))[1]
    )
    r, said = _solved(_nonconvex(), obbt_at_root=False)
    assert r.status == "optimal" and r.algorithm_route.startswith("spatial-bb")
    assert len(said) == 1 and "the option(s) obbt_at_root, so" in str(said[0].message)
    calls = []
    for off in ({"obbt_at_root": False}, {}):  # the passes of the fixpoint loop are others
        asked.clear()
        _nonconvex().solve(solver="bb", max_nodes=1, **off)
        calls.append(len(asked))
    assert calls[0] < calls[1]


@pytest.mark.parametrize(
    "build, options, named",
    [
        (_nonconvex, {"rlt": True}, "rlt"),
        (_nonconvex, {"presolve": False, "subnlp_enabled": False}, "presolve, subnlp_enabled"),
        (_nonconvex, {"tuning": SolverTuning(root_fixpoint=False)}, "tuning"),
        (_nonconvex, {"heuristics": {"rins": False}}, "heuristics"),
        (_knapsack, {"presolve": False}, "presolve"),
        (_convex_minlp, {"pounce_options": {"tol": 1e-8}}, "pounce_options"),
    ],
)
def test_a_move_to_another_route_names_the_option_and_the_route(build, options, named):
    r, said = _solved(build(), **options)
    assert r.status == "optimal"
    assert not r.algorithm_route.startswith("rust-")
    (one,) = said  # once for a call
    text = str(one.message)
    assert f"the option(s) {named}, so" in text
    assert repr(r.algorithm_route) in text
    assert one.category is UserWarning and one.filename == __file__


@pytest.mark.parametrize(
    "build, options",
    [
        # The caller names the engine, so none of the other options chose it.
        (_nonconvex, {"solver": "bb", "rlt": True}),
        (_nonconvex, {"solver": "rust"}),
        (_convex_minlp, {"nlp_bb": True}),
        (_knapsack, {"milp_backend": "native", "presolve": False}),
        # What the Rust solver honours, or what asks for nothing.
        (_nonconvex, {"gap_tolerance": 1e-5, "max_nodes": 10**4, "deterministic": True}),
        (_nonconvex, {"presolve": True, "rlt": "auto", "ipopt_options": {}}),
        # A model that is none for it.
        (_custom, {"skip_convex_check": True}),
    ],
)
def test_nothing_is_said_where_no_option_moved_the_solve(build, options):
    r, said = _solved(build(), **options)
    assert r.x is not None
    assert not said


def test_the_pounce_options_of_a_convex_minlp_name_one_route():
    """The old text named the MIP-NLP route and NLP branch and bound; neither ran."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _convex_minlp().solve(time_limit=60, pounce_options={"tol": 1e-8})
    texts = [str(w.message) for w in caught]
    assert not [t for t in texts if "MIP-NLP" in t or "NLP branch-and-bound" in t]


class _Decay(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("decay")
        k = m.continuous("k", lb=0.01, ub=20)
        responses = {f"y{i}": dm.exp(-k * t) for i, t in enumerate((0.5, 1.0, 2.0))}
        return ExperimentModel(m, {"k": k}, {}, responses, {name: 0.1 for name in responses})


@pytest.mark.parametrize("options, named", [({}, None), ({"rlt": True}, "rlt")])
def test_an_estimate_says_nothing_of_the_options_it_sets_itself(options, named):
    """It treats every model as nonconvex and asks for Gauss-Newton; its user wrote neither."""
    data = {f"y{i}": float(np.exp(-0.7 * t)) for i, t in enumerate((0.5, 1.0, 2.0))}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = estimate_parameters(_Decay(), data, solver_options=options)
    assert found.parameters["k"] == pytest.approx(0.7, abs=1e-4)
    said = [str(w.message) for w in caught if "Rust solver" in str(w.message)]
    if named is None:
        assert not said
    else:
        assert len(said) == 1 and f"the option(s) {named}, so" in said[0]
