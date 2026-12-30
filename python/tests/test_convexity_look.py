"""The look for a proof of convexity before the Rust solver's spatial search.

It gave up after its share of the limit, but only between rows of the classifier: the exact
rewrites before it were not counted, and it went on to the last row where the first one had no
proof. On MINLPLib that was 9 to 68 s of a look with 1 s (mbtd, meanvar-orl400_05_e_7,
pedigree_sim400, telecomsp_pacbell), out of a solve of 10. ``proved_convex`` counts the
rewrites and ends at the first part without a proof.
"""

import time

import discopt.modeling as dm
import pytest
from discopt import solver as S
from discopt._relax import objective_epigraph
from discopt._relax.convexity import rules
from discopt.convexity_report import convexity, proved_convex


def _model(goal="convex", rows=("convex",) * 3):
    m = dm.Model("look")
    x = m.continuous("x", 4, lb=0.5, ub=4)
    parts = {
        "convex": lambda k: x[k % 4] ** 2 + dm.exp(x[(k + 1) % 4]) <= 50 + k,
        "nonconvex": lambda k: x[k % 4] * x[(k + 1) % 4] <= 9 + k,
    }
    for k, kind in enumerate(rows):
        m.subject_to(parts[kind](k))
    m.minimize(x[0] ** 2 + x[1] if goal == "convex" else x[0] * x[1])
    return m


def _through_a_rewrite():
    """Convex only once ``t == x^2 + y^2`` is a ``>=`` row."""
    m = dm.Model("epigraph")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    t = m.continuous("t", lb=0, ub=100)
    m.subject_to(t == x**2 + y**2)
    m.subject_to(x + y >= 1)
    m.minimize(t)
    return m


CASES = {
    "convex": (_model, True),
    "goal": (lambda: _model(goal="nonconvex"), False),
    "first row": (lambda: _model(rows=("nonconvex", "convex", "convex")), False),
    "last row": (lambda: _model(rows=("convex", "convex", "nonconvex")), False),
    "no rows": (lambda: _model(rows=()), True),
    "rewrite": (_through_a_rewrite, True),
}


@pytest.mark.parametrize("case", CASES)
def test_the_short_look_says_what_the_report_says(case):
    build, convex = CASES[case]
    assert convexity(build()).is_convex is convex
    assert proved_convex(build(), 60.0) is convex


@pytest.mark.parametrize(
    "goal, rows, looked_at",
    [
        ("nonconvex", ("convex",) * 5, 0),
        ("convex", ("nonconvex",) + ("convex",) * 4, 1),
        ("convex", ("convex", "convex", "nonconvex", "convex", "convex"), 3),
        ("convex", ("convex",) * 5, 5),
    ],
)
def test_the_look_ends_at_the_first_part_without_a_proof(goal, rows, looked_at):
    m = _model(goal, rows)
    _, whole = rules.classify_model_parts(m, use_certificate=True)
    assert len(whole) == 5
    _, mask = rules.classify_model_parts(m, use_certificate=True, until_unproven=True)
    assert mask == whole[:looked_at]


def test_no_time_is_no_proof_and_the_model_stays():
    m = _through_a_rewrite()
    rows = list(m._constraints)
    assert proved_convex(m, 0.0) is False
    assert m._constraints == rows and getattr(m, "_solve_deadline", None) is None


def test_the_deadline_of_an_earlier_solve_does_not_count():
    m = _through_a_rewrite()
    m._solve_deadline = past = time.perf_counter() - 100.0
    assert proved_convex(m, 60.0) and convexity(m).is_convex
    assert m._solve_deadline == past


def test_the_rewrites_are_part_of_the_budget(monkeypatch):
    """A slow first pass leaves no time for the others, which are then not begun."""
    from discopt._relax import factorable_reform, soc_rewrite

    asked = []

    def slow(model, late):
        while not late():
            time.sleep(0.01)
        asked.append("entropy")
        return model

    def soc(*args):
        asked.append("cones")
        return args[0], False

    monkeypatch.setattr(factorable_reform, "canonicalize_entropy", slow)
    monkeypatch.setattr(soc_rewrite, "rewrite_squared_soc", soc)
    t = time.perf_counter()
    assert proved_convex(_through_a_rewrite(), 0.2) is False
    assert time.perf_counter() - t < 5.0
    assert asked == ["entropy"]


@pytest.mark.parametrize("answers, changed", [((), True), ((True,), False), ((False, True), False)])
def test_the_epigraph_pass_gives_up_between_rows(answers, changed):
    m = _through_a_rewrite()
    if not answers:
        assert objective_epigraph.relax_objective_defining_equality(m)[1] is changed
        return
    left = list(answers)
    out, did = objective_epigraph.relax_objective_defining_equality(m, lambda: left.pop(0))
    assert did is changed and out is m and not left


def test_the_budget_is_that_of_the_routes_for_convex_models(monkeypatch):
    """arki0021 takes 4.6 s to prove and had 4.3 s of a limit of 30 s here, though the routes
    after the crate gave the same question 6."""
    given = []
    monkeypatch.setattr(S, "_plainly_nonconvex", lambda *args: False)
    monkeypatch.setattr(S, "_proved_convex_here", lambda m, s, *tols: given.append(s) or False)
    m = _model(rows=("nonconvex",))
    b = m.binary("b")
    m.subject_to(b <= m._variables[0][0])
    m.solve(time_limit=30)
    assert given and given[0] == pytest.approx(S._convexity_budget(30.0), abs=0.5) == 6.0
    assert [S._convexity_budget(t) for t in (1.0, 10.0, 1000.0)] == [0.5, 2.0, 20.0]
