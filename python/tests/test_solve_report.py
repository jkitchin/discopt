"""``discopt report``: what it says of a solve, and that it says it of the model as given."""

from __future__ import annotations

import json
import re
from pathlib import Path

import discopt.modeling as dm
import pytest
from discopt import _explanations as words
from discopt import debug
from discopt.cli import main
from discopt.solve_report import PointError, _pace, report_on, report_on_trace
from discopt.structure_review import TAGS

pytestmark = pytest.mark.requires_rust_solver

ROOT = Path(__file__).parents[2]
#: The Rust solver alone: by default the search in Python goes on where that one has no bound.
STOPS = {"solver": "rust", "max_nodes": 200}


def _plan() -> dm.Model:
    m = dm.Model("plan")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.subject_to(x + y <= 5, name="hours")
    m.subject_to(x - y <= 3, name="slack")
    m.maximize(x + 2 * y)
    return m


def _tank() -> dm.Model:
    m = dm.Model("tank")
    r = m.continuous("radius", lb=0.5, ub=2)
    h = m.continuous("height", lb=0.5, ub=3)
    m.subject_to(3.14 * r * r * h >= 45, name="volume")
    m.minimize(r)
    return m


def _cube(bounds: bool = False) -> dm.Model:
    """The cube of a difference has no lower end: no bound, however long the search is."""
    low, high = (0, 3) if bounds else (-1e20, 1e20)
    m = dm.Model("cube")
    a = m.continuous("a", lb=low, ub=high)
    b = m.continuous("b", lb=low, ub=high)
    c = m.continuous("c", lb=-1e20, ub=1e20)
    m.subject_to(c == b**2 - a + 1, name="balance")
    m.minimize((a - 1) ** 2 + (a - b) ** 3 + (b - c) ** 4)
    return m


def test_a_solved_model_has_its_solution_and_what_is_tight():
    r = report_on(_plan(), time_limit=10)
    assert r.verdict == "solved"
    sol = r.facts["solution"]
    assert {v["name"]: round(v["value"], 6) for v in sol["values"]} == {"x": 1, "y": 4}
    assert [a["row"] for a in sol["active"]] == ["hours"]
    assert sol["active"][0]["dual"] == pytest.approx(1)
    page = r.markdown()
    assert "## The solution" in page and "hours" in page and "stuck" not in page


def test_an_infeasible_model_has_the_lines_that_contradict_each_other():
    r = report_on(_tank(), time_limit=10)
    assert r.verdict == "infeasible"
    says = [m["says"] for m in r.facts["iis"]["members"]]
    assert r.facts["iis"]["irreducible"]
    assert len(says) == 4 and says[0].startswith("volume")
    assert {"radius <= 2", "height <= 3"} <= set(says)


def _example() -> tuple[dm.Model, list[str]]:
    """The model of the example in ``docs/strategy.md``, and the lines of its report there."""
    page = (ROOT / "docs" / "strategy.md").read_text(encoding="utf-8").split("### An example")[1]
    page = page.split("`--explain` adds")[0]
    names: dict = {}
    exec(page.split("```python\n")[1].split("```")[0], names)
    return names["model"], [x[2:] for x in page.split("\n") if x.startswith("> ") and x[2:]]


def test_the_example_of_the_docs_is_what_the_command_writes():
    model, shown = _example()
    says = report_on(model, time_limit=10).markdown().split("## How this was made")[0]
    shown = shown[: shown.index("**How this was made**")]
    shown = [x for x in shown if not x.startswith("| time")]
    says = [re.sub(r"^#+ (.*)", r"**\1**", x) for x in says.split("\n")]
    assert len(shown) > 20 and [x for x in shown if x not in says] == []


def test_integers_are_in_the_conflict_where_the_model_is_linear():
    m = dm.Model("parity")
    a = m.integer("a", lb=0, ub=5)
    b = m.integer("b", lb=0, ub=5)
    m.subject_to(2 * a + 2 * b == 5, name="odd")
    m.minimize(a)
    r = report_on(m, time_limit=10)
    says = " ".join(x["says"] for x in r.facts["iis"]["members"])
    assert r.verdict == "infeasible"
    assert "odd" in says and "a" in says and "b" in says


def test_a_search_that_does_not_end_has_the_findings_and_the_way_out_works():
    r = report_on(_cube(), time_limit=20, options=STOPS)
    assert r.verdict == "stuck"
    assert r.facts["solve"]["bound"] is None
    codes = [f["code"] for f in r.facts["stuck"]["findings"]]
    assert codes[0] == "no_bound" and "open_variable" in codes
    page = r.markdown()
    assert "(a - b)^3" in page
    assert "crucible search" in page and "no-bound" in page and "open-variables" in page
    assert report_on(_cube(True), time_limit=20).verdict == "solved"


def test_a_trace_alone_is_enough(tmp_path):
    trace = tmp_path / "run.jsonl"
    _cube().solve(**STOPS, time_limit=20, debug=debug.record(trace))
    r = report_on_trace(trace)
    assert r.verdict == "stuck"
    assert r.facts["stuck"]["findings"][0]["code"] == "no_bound"
    (tmp_path / "other.jsonl").write_text("no trace\n")
    with pytest.raises((ValueError, RuntimeError)):
        report_on_trace(tmp_path / "other.jsonl")


def test_a_given_point_is_checked_before_it_is_believed():
    bad = report_on(_plan(), time_limit=5, point={"x": 4, "y": 4})
    assert "not feasible" in " ".join(bad.facts["solve"]["said"])
    good = report_on(_plan(), time_limit=5, point={"x": 1, "y": 4})
    assert good.verdict == "solved"
    with pytest.raises(PointError, match="no value for y"):
        report_on(_plan(), time_limit=5, point={"x": 1})


def test_a_feasible_point_and_a_proof_that_there_is_none_do_not_both_stand(monkeypatch):
    solve = dm.Model.solve

    def wrong(self, *args, **kwargs):
        r = solve(self, *args, **kwargs)
        r.status, r.x, r.objective, r.bound, r.gap = "infeasible", None, None, None, None
        return r

    monkeypatch.setattr(dm.Model, "solve", wrong)
    with pytest.raises(RuntimeError, match="the model has no solution"):
        report_on(_plan(), time_limit=10, point={"x": 1.0, "y": 1.0})


def test_a_good_point_is_where_the_next_solve_starts():
    first = report_on(_cube(True), time_limit=20)
    again = report_on(_cube(True), time_limit=20, point=first.point)
    assert first.verdict == again.verdict == "solved"
    assert "The solve started there" in " ".join(again.facts["solve"]["said"])
    given = {"x": 5, "y": 4}
    assert "started" not in " ".join(
        report_on(_plan(), time_limit=5, point=given).facts["solve"]["said"]
    )


def test_a_bound_from_before_the_search_is_not_given_the_pace_of_the_search():
    progress = {
        "seconds": [0.0, 5.0, 10.0],
        "bound": [-300.0, -200.0, -120.0],
        "best": [-70.0, -71.0, -71.0],
        "points": [{"seconds": 2.0}],
    }
    own = " ".join(_pace(progress, 10.0, -120.0))
    early = " ".join(_pace(progress, 10.0, -73.0))
    assert "closed" in own and "before the search" not in own
    assert "before the search" in early and "--save-point" in early and "closed" not in early


def test_the_model_is_left_as_it_was():
    m = _plan()
    before = [(v.name, float(v.lb), float(v.ub)) for v in m._variables]
    report_on(m, time_limit=5)
    assert [(v.name, float(v.lb), float(v.ub)) for v in m._variables] == before
    assert len(m._constraints) == 2


# ── explain ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("build", [_plan, _tank, _cube], ids=["solved", "infeasible", "stuck"])
def test_explanations_add_words_and_change_no_number(build):
    options = STOPS if build is _cube else None
    r = report_on(build(), time_limit=20, options=options)
    short, long = r.markdown(), r.markdown(explain=True)
    assert "## Why this method" in long and "## How to read this" in long
    assert "Why this method" not in short
    left = iter(long.splitlines())
    lost = [line for line in short.splitlines() if not any(x.startswith(line) for x in left)]
    assert not [x for x in lost if x.strip() and not x.startswith("- `")]


def test_there_are_words_for_every_finding_and_structure():
    source = (ROOT / "crates/discopt-solver/src/debug/diagnose.rs").read_text()
    codes = re.findall(r'"(\w+)"', source.split("CODES:")[1].split("];")[0])
    assert len(codes) >= 10
    assert set(words.FINDINGS) == set(codes)
    assert set(words.STRUCTURES) == set(TAGS)


def _small(kind: str) -> dm.Model:
    m = dm.Model(kind)
    x = m.continuous("x", lb=0.1, ub=4)
    whole = kind in ("milp", "minlp")
    y = m.integer("y", lb=0, ub=4) if whole else m.continuous("y", lb=0.1, ub=4)
    if kind == "lp":
        m.subject_to(x + 2 * y <= 5)
        m.maximize(x + y)
    elif kind == "milp":
        m.subject_to(2 * x + 3 * y <= 7)
        m.maximize(x + 1.3 * y)
    elif kind == "minlp":
        m.subject_to(x**2 + y**2 <= 7)
        m.minimize(-x - 1.3 * y)
    elif kind == "convex":
        m.subject_to(x**2 + y**2 <= 7)
        m.minimize(dm.exp(x) - y)
    elif kind == "geometric":
        m.subject_to(x * y >= 2)
        m.minimize(x**2 * y + 1 / y)
    else:
        m.subject_to(x * y <= 2)
        m.maximize(x + y - 0.3 * x * y)
    return m


@pytest.mark.parametrize("kind", ["lp", "milp", "minlp", "convex", "geometric", "nonconvex"])
def test_the_method_that_answered_is_explained(kind):
    r = _small(kind).solve(time_limit=10)
    assert r.gap_certified
    assert words.of_method(r.algorithm_route) != words._OTHER_METHOD, r.algorithm_route
    assert words.of_method("[presolve-apply 2->1 cols] " + r.algorithm_route) == words.of_method(
        r.algorithm_route
    )


# ── at the shell ───────────────────────────────────────────────────────────


def _run(monkeypatch, *args: str) -> None:
    monkeypatch.setattr("sys.argv", ["discopt", *args])
    main()


def test_the_commands(tmp_path, monkeypatch, capsys):
    model = tmp_path / "plan.nl"
    _plan().to_nl(str(model))
    _run(monkeypatch, "review", str(model), "--json")
    assert json.loads(capsys.readouterr().out)["size"]["variables"] == 2
    names = [v.name for v in dm.from_nl(str(model))._variables]
    point = tmp_path / "point.json"
    point.write_text(json.dumps(dict.fromkeys(names, 1.0)))
    out = tmp_path / "report.md"
    _run(monkeypatch, "report", str(model), "--point", str(point), "--explain", "--out", str(out))
    assert "solved" in capsys.readouterr().out
    assert "## How to read this" in out.read_text()
    saved = tmp_path / "best.json"
    _run(monkeypatch, "report", str(model), "--json", "--save-point", str(saved))
    assert list(json.loads(saved.read_text()).values()) == pytest.approx([1, 4])
    assert json.loads(capsys.readouterr().out)["verdict"] == "solved"


@pytest.mark.parametrize("text", ["{", "[1, 2]", '{"other": 1}', None])
def test_a_point_that_cannot_be_used_ends_in_one_line(tmp_path, monkeypatch, text):
    model, point = tmp_path / "plan.nl", tmp_path / "point.json"
    _plan().to_nl(str(model))
    if text is not None:
        point.write_text(text)
    with pytest.raises(SystemExit) as end:
        _run(monkeypatch, "report", str(model), "--point", str(point))
    assert str(end.value).startswith("Error: ") and "point.json" in str(end.value)
