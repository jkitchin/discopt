"""An option that only another solver reads is reported, not dropped without a word.

``Model.solve`` takes the options of AMP and MIP-NLP for every ``solver=``. The default route
read almost none of them and did not say so: ``solve(rel_gap=1e-7)`` ended ``optimal`` with a
gap of 2.4e-5, because the default route's name for it is ``gap_tolerance``.
"""

import warnings

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.smoke


def _model(kind):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=9) if kind in ("lp", "nlp") else m.integer("x", lb=0, ub=9)
    y = m.continuous("y", lb=0, ub=9)
    m.subject_to(x + y >= 2.5)
    m.minimize(1.3 * y + (x if kind in ("lp", "milp") else x * y + x**3))
    return m


def _warned(kind, **options):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _model(kind).solve(time_limit=30, **options)
    return [str(w.message) for w in said if " ignores " in str(w.message)]


@pytest.mark.parametrize("kind", ["lp", "milp", "nlp", "minlp"])
def test_the_default_route_names_what_it_ignores(kind):
    (said,) = _warned(kind, rel_gap=1e-7, max_iter=3)
    assert said.startswith("the default solver ignores max_iter, rel_gap: ")
    assert said.endswith("Use gap_tolerance for rel_gap.")


def test_so_does_the_named_branch_and_bound():
    (said,) = _warned("milp", solver="bb", abs_tol=1e-9)
    assert said.startswith("solver='bb' ignores abs_tol: ")
    assert said.endswith("Use abs_gap_tolerance for abs_tol.")


@pytest.mark.parametrize(
    "options",
    [
        {"gap_tolerance": 1e-7, "abs_gap_tolerance": 1e-9},
        {"obbt_at_root": False},  # the default route reads it
        {"add_slack": False, "milp_solver": "auto", "gurobi_options": None},  # asks for nothing
        {"solver": "amp", "rel_gap": 1e-7},
    ],
)
def test_nothing_is_said_where_nothing_is_ignored(options):
    assert _warned("minlp", **options) == []


def test_the_name_that_is_recommended_works():
    """The model that showed it: the point of the default gap is not the best one."""
    m = dm.Model()
    i = m.integer("i", shape=(2,), lb=-(10**6), ub=10**6)
    c = m.continuous("c", shape=(6,), lb=-(10**6), ub=10**6)
    m.subject_to(i[1] - 2 * c[0] - 7 * c[1] + 4 * c[2] - 8 * c[3] - 6 * c[4] - 2 * c[5] == -140)
    m.subject_to(-6 * c[0] - 2 * c[1] - 3 * c[3] + 8 * c[4] <= 16)
    m.minimize(i[0] - 3 * i[1] - 4 * c[0] - 4 * c[1] + 2 * c[2] + 4 * c[3] - 3 * c[4] - 3 * c[5])
    r = m.solve(time_limit=30, gap_tolerance=1e-9)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-18000070.0, abs=0.1)
